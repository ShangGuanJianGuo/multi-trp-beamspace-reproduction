"""Test temporal waveform freedom at fixed observation and dispatch budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_eight"))
import geometry_factorial as latest
from basis_codec import anchors
from hybrid_precoding import energy
from segment_policy import select_segments, send, wire_values
from study import file_hash, read_json, write_json

local = latest.local
physical = latest.physical
experiment = latest.experiment
previous = latest.previous
phy = latest.phy
timing = latest.timing
stagger = latest.stagger
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
EFFECTS = ("historical", "adapted")
SPLITS = ("fixed", "two_segments")


def identity():
    return dict(parent=stagger.identity(), manifest=file_hash(stagger.DATA / "manifest.json"),
                local=local.identity(), protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                policy=file_hash(ROOT / "segment_policy.py"))


def roster():
    return [(seed, group, old, DATA / old.name)
            for seed, group, _, old in stagger.roster()]


def matched_span(reference, full_waves, ctx):
    # Take the same number of residual directions as the historical span, jointly over time.
    native = anchors(reference, ctx.online.roles, physical.BOOK)
    orig = np.concatenate([reference for _ in full_waves], axis=-1)
    desired = np.concatenate(full_waves, axis=-1)
    return local.residual_bases(native, desired, orig)


def trial(item):
    seed, group, old_file, path = item
    old = read_json(old_file)
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    n = scope["slots_per_interval"]
    wait = scope["wait_slots"]
    assert (n, wait) == (8, 2)
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    reference, _, span_bank, _, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    assert (ctx.weak, risk) == (old["weak"], old["risk"])
    cap = energy(reference).sum(axis=0)
    data = np.moveaxis(rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    shape = len(ctx.blocks), phy.USERS
    original_rank = np.full(shape, 2, dtype=np.uint8)
    initial_slots = timing.slot_rates(data[:wait], noise[:wait], ctx, reference, original_rank)
    np.testing.assert_array_equal(initial_slots, old["scores"]["eager_sensitivity"]["slots"][:wait])
    control = old["scores"]["eager_sensitivity"]
    pilot = control["pilot"]
    assert pilot == sum(q.shape[-1] for q in span_bank["sensitivity"])
    sent = scope["symbols_per_slot"] * scope["re_per_symbol"]
    pause = scope["dmrs_per_rb_per_slot"]
    post = 1 - pause / sent
    pre = np.array([post - pilot / sent, post])
    prefix = (pre[:, None] * initial_slots).sum(axis=0) / n
    target = np.asarray(control["net"])
    standard = timing.slot_rates(data[wait:], noise[wait:], ctx, reference, original_rank)
    ordinary = prefix + standard.sum(axis=0) * post / n
    windows = read_json(PROTOCOL)["times"]
    bounds = {k: [tuple(v) for v in rows] for k, rows in windows.items()}
    true_ranges = [(wait, n), *bounds["two_segments"]]
    full = timing.full_bases(len(ctx.blocks))
    design = [local.projected_design(data[a:b], ctx, full, reference, post)[-1] for a, b in true_ranges]
    spans = {"historical": span_bank["sensitivity"], "adapted": matched_span(reference, design, ctx)}
    assert sum(q.shape[-1] for q in spans["adapted"]) == pilot
    stats = {"matched": target.tolist(), "wide": old["scores"]["dense_replan"]["net"],
             "launch": ordinary.tolist()}
    resources = {}
    bands = np.arange(len(ctx.blocks))
    rx = physical.receiver_context(ctx)
    for kind, basis in spans.items():
        static = local.projected_design(data[wait:], ctx, basis, reference, post)
        lowest = {}
        for label in SPLITS:
            windows = bounds[label]
            made, rank, measured = [], [], []
            for a, b in windows:
                fresh = [] if label == "fixed" else local.projected_design(data[a:b], ctx, basis, reference, post)
                candidates, labels = local.rank_variants([reference, *static, *fresh])
                candidates = wire_values(candidates, cap)
                previous.check_waves(candidates, labels, ctx)
                table = previous.realized_library(data[a:b], noise[a:b], rx, candidates, labels)
                made.append(candidates)
                rank.append(labels)
                measured.append(table)
            frac = np.array([(b - a) * post / n for a, b in windows])
            for name, lower in (("matched_floor", target), ("launch_floor", ordinary)):
                schedule, converged = select_segments(measured, made, prefix, frac, lower, ctx.weak, cap)
                default = target if name == "matched_floor" else ordinary
                key = f"{kind}_{label}_{name}"
                bits = control["emitted_wave_bits"]
                assert bits == 2 * reference.size * 64
                returned_energy = None
                if schedule is None:
                    out = default
                    fallback = "control"
                else:
                    prescribed = [w[ix, bands] for w, ix in zip(made, schedule)]
                    selected_rank = [l[ix, bands] for l, ix in zip(rank, schedule)]
                    launched, payload_bits = send(prescribed, reference, cap)
                    assert bits == payload_bits
                    out = prefix.copy()
                    for (a, b), q, r in zip(windows, launched, selected_rank):
                        previous.check_waves(q[None], r[None], ctx)
                        rates = timing.slot_rates(data[a:b], noise[a:b], ctx, q, r)
                        out += rates.sum(axis=0) * post / n
                    other = np.arange(phy.USERS) != ctx.weak
                    assert (out[other] >= .9 * lower[other] - 3e-6).all()
                    assert out.mean() >= lower.mean() - .02 - 3e-6
                    returned_energy = energy(launched).sum(axis=1)
                    assert (returned_energy <= cap + 8e-8).all()
                    returned_energy = returned_energy.tolist()
                    fallback = "none"
                if label == "two_segments" and out[ctx.weak] < lowest[name][0][ctx.weak]:
                    out, returned_energy = lowest[name]
                    fallback = "fixed"
                if out[ctx.weak] < default[ctx.weak] - 1e-11:
                    out, returned_energy = default, None
                    fallback = "control"
                if label == "fixed":
                    lowest[name] = (out, returned_energy)
                stats[key] = out.tolist()
                resources[key] = dict(bits=bits, power=returned_energy, selector_converged=bool(converged),
                                      fallback=fallback)
    row = dict(seed=seed, group=group, risk=risk, weak=ctx.weak, scores=stats, pilots=pilot, cap=cap.tolist(),
               resources=resources, response_bits=control["response_bits"], basis_bits=control["basis_bits"])
    if path is not None:
        write_json(path, row)
    return row


def collect(upstream, workers):
    stagger.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The directory contains a different temporal study.")
    write_json(receipt, proof)
    cases = roster()
    todo = [x for x in cases if not x[-1].exists()]
    if todo:
        since = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, todo), 1):
                if i == 1 or i % 16 == 0 or i == len(todo):
                    print(i, len(todo), row["seed"], round(perf_counter() - since, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    checks = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, p in roster():
        assert checks[p.name] == file_hash(p)
        r = read_json(p)
        assert (r["seed"], r["group"]) == (seed, group)
        rows.append(r)
    return rows


def evaluate():
    rows = read_rows()
    gates = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for mode, panel in (("all", group), ("high", [r for r in group if r["risk"] >= gates[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3004791)
            options = {k: np.array([r["scores"][k] for r in panel]) for k in panel[0]["scores"]}
            peer = np.arange(phy.USERS)[None] != weak[:, None]
            method = {}
            for name, values in options.items():
                if "_two_segments_" not in name and "_fixed_" not in name:
                    continue
                fixed = name.replace("two_segments", "fixed")
                links = tuple(dict.fromkeys(("matched", "wide", "launch", fixed)))
                pairs = {k: physical.design.compare(values, options[k], weak, draws) for k in links if k != name}
                miss = {k: int((((values < .9 * options[k] - 1e-8) & peer).any(axis=1)).sum())
                        for k in links if k != name}
                fallback = {l: sum(r["resources"][name]["fallback"] == l for r in panel)
                            for l in ("none", "fixed", "control")}
                method[name] = dict(pairs=pairs, peer_misses=miss, fallback=fallback)
            result[geo][mode] = dict(n=len(panel), methods=method)
            for k in ("historical_two_segments_matched_floor", "adapted_two_segments_matched_floor",
                      "adapted_two_segments_launch_floor"):
                r = method[k]
                print(geo, mode, k, {b: round(v["relative"]["value"] * 100, 2)
                      for b, v in r["pairs"].items()}, r["fallback"], flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA/"manifest.json"), results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, geo, prior, _ in roster()[::64]:
            trial((seed, geo, prior, None))
        print("Both geometries pass data timing, same bytes, local power and true whole-interval protection.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
