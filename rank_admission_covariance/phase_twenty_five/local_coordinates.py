"""Locate missing physical degrees of freedom in a fixed-arrival replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_four"))
import direction_headroom as shared
from augmented_beams import directions, protected_direction
from basis_codec import anchors, orthogonal_part
from common_mixing import optimize as original_optimize, rank_bank
from coordination import RB_SAMPLES, design_samples
from hybrid_precoding import alternatives, energy
from projected_csi import coordinates, permitted, projected_truth, transmit
from rate_constrained import constrained_start
from streaming_study import full_bases
from study import file_hash, read_json, write_json

prior = shared.prior
physical = shared.physical
experiment = shared.experiment
previous = shared.previous
phy = shared.phy
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
MODELS = ("native", "energy_24", "interference_24", "adapted_24", "interference_32", "full")


def identity():
    return dict(parent=shared.identity(), manifest=file_hash(shared.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)))


def roster():
    return [(seed, group, clock, old, shared_row, DATA / shared_row.name)
            for seed, group, clock, old, shared_row in shared.roster()]


def projected_design(trace, ctx, span, reference, frac):
    field = projected_truth(trace, ctx.blocks, span)
    sample = field[:, ctx.blocks[:, RB_SAMPLES]].swapaxes(0, 1)
    fitted = phy.flat_channel(sample.reshape(len(ctx.blocks), -1, *field.shape[-4:]))
    reserve = np.full(fitted.shape[:2], frac)
    projected = coordinates(reference, span)
    allowed = permitted(ctx, span)
    seeds = alternatives(fitted, fitted, reserve, projected, ctx.online.roles, allowed, ctx.weak)
    changed, _ = constrained_start([fitted], reserve, projected, seeds, allowed, ctx.weak, iterations=40)
    return [transmit(v, span) for v in [*seeds, changed]]


def rank_variants(waveforms):
    allowed = (previous.PATTERNS > 0).all(axis=1)
    ranks = previous.PATTERNS[allowed]
    masks = previous.ACTIVE[allowed]
    waves = np.asarray(waveforms)
    options = (waves[:, None] * masks[None, :, None, None, None]).reshape(-1, *waves.shape[1:])
    labels = np.broadcast_to(np.tile(ranks, (len(waves), 1))[:, None],
                             (len(options), waves.shape[1], phy.USERS))
    return options, labels


def residual_bases(native, desired, reference):
    answer = []
    for l, q in enumerate(native):
        if not q.shape[-1]:
            answer.append(q)
            continue
        difference = desired[:, l] - reference[:, l]
        remaining = difference - q @ (q.conj().swapaxes(-2, -1) @ difference)
        vector, _, _ = np.linalg.svd(remaining, full_matrices=False)
        extra = np.empty((*q.shape[:2], 2), complex)
        for b, part in enumerate(vector):
            used = q[b].copy()
            for index in range(2):
                selection = orthogonal_part(part[:, index], used)
                if selection is None:
                    selection = next(v for vector in physical.BOOK.T
                                     if (v := orthogonal_part(vector, used)) is not None)
                used = np.column_stack((used, selection))
                extra[b, :, index] = selection
        answer.append(np.concatenate((q, extra), axis=-1))
    return answer


def trial(item):
    seed, group, clock, old_file, bank_file, dst = item
    timed = read_json(clock)
    old = read_json(old_file)
    ancestor = read_json(bank_file)
    settings = read_json(physical.PROTO)
    model = settings["physical_scope"]
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    W0, archive, vectors, _, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(W0).sum(axis=0)
    assert (risk, ctx.weak) == (old["risk"], old["weak"]) == (ancestor["risk"], ancestor["weak"])
    np.testing.assert_array_equal(cap, old["cap"])

    arrival = old["delivered"]
    n = model["slots_per_interval"]
    data = np.moveaxis(rays.data, -1, 1)[arrival:]
    noise = phy.receiver_noise(seed, frame)[arrival:]
    before = np.asarray(timed["default_slots"][:arrival])
    frac = 1 - model["dmrs_per_rb_per_slot"] / (model["symbols_per_slot"] * model["re_per_symbol"])
    rx = physical.receiver_context(ctx)
    bands = len(ctx.blocks)

    def actual(wave, ranks):
        previous.check_waves(wave, ranks, ctx)
        return previous.realized_library(data, noise, rx, wave, ranks)

    def effect(rate):
        return ((before.sum(axis=0) + rate * len(data)) * (frac / n)).tolist()

    # Reproduce the equivalent reference in the smaller shared-coordinate action space.
    sent = phy.model.power_project(W0.astype(np.complex64).astype(complex), (abs(W0)**2).sum(axis=-2))
    ids = np.repeat(np.arange(bands), ctx.blocks.shape[1])
    h0 = prior.flatten(prior.fields(data, sent[ids]), ctx)
    pre = np.full(h0.shape[:2], frac)
    q_old = original_optimize([h0], pre, W0, ctx.weak, True)
    _, launch_bank, launch_ranks = rank_bank(previous, W0, q_old)
    launch_rate = actual(launch_bank, launch_ranks)
    baseline = shared.physically_select(launch_rate, launch_bank, launch_ranks, ctx)
    np.testing.assert_allclose(effect(baseline[0]), ancestor["scores"]["in_span"], atol=4e-10, rtol=0.)

    own = anchors(W0, ctx.online.roles, physical.BOOK)
    full = full_bases(bands)
    full_actions = projected_design(data, ctx, full, W0, frac)
    past = archive["pencil"]
    model_past, reserve = design_samples(past[1], ctx, past[2])
    other_past, _ = design_samples(archive["phase"][1], ctx, archive["phase"][2])
    gradient = protected_direction([model_past, other_past], reserve, W0, ctx, own)
    sampled, _ = directions(W0, ctx, physical.BOOK, past, gradient)
    extended = []
    for l, span in enumerate(own):
        labels = np.flatnonzero(ctx.online.roles[:, l].repeat(2))
        cols = sampled[:, l][..., labels]
        length = np.linalg.norm(cols, axis=1, keepdims=True)
        assert not cols.size or (length > 1e-12).all()
        extended.append(np.concatenate((span, cols / np.maximum(length, 1e-20)), axis=-1))

    spans = dict(native=own, energy_24=vectors["energy"], interference_24=vectors["sensitivity"],
                 adapted_24=residual_bases(own, full_actions[-1], W0),
                 interference_32=extended, full=full)
    scores = {k: v for k, v in ancestor["scores"].items() if k in (
        "start", "in_span", "past_interference", "dense_replan", "dense_directional",
        "dense_direct", "eager_sensitivity", "sensitivity_directional", "sensitivity_direct")}
    actual_cost = {}
    common_wave, common_rank, common_value = launch_bank, launch_ranks, launch_rate
    floor = baseline
    for name in MODELS:
        span = spans[name]
        actions = full_actions if name == "full" else projected_design(data, ctx, span, W0, frac)
        emitted, layers = rank_variants(actions)
        rates = actual(emitted, layers)
        bank = np.concatenate((common_wave, emitted))
        labels = np.concatenate((common_rank, layers))
        value = np.concatenate((common_value, rates))
        chosen = shared.physically_select(value, bank, labels, ctx, floor=floor)
        if name == "native":
            common_wave, common_rank, common_value = bank, labels, value
            floor = chosen
        y = effect(chosen[0])
        target = np.asarray(scores["start"])
        peers = np.arange(phy.USERS) != ctx.weak
        assert (np.asarray(y)[peers] >= .9 * target[peers] - 1e-7).all()
        assert np.mean(y) >= target.mean() - .02 - 1e-7
        scores[name] = y
        actual_cost[name] = dict(dimensions=sum(q.shape[-1] for q in span), used=chosen[1].tolist(),
                                 rank1=int(np.count_nonzero(chosen[2] == 1)))
    assert actual_cost["native"]["dimensions"] <= 16
    assert actual_cost["energy_24"]["dimensions"] == actual_cost["adapted_24"]["dimensions"] <= 24
    assert actual_cost["interference_32"]["dimensions"] <= 32
    row = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, cap=cap.tolist(), scores=scores, cost=actual_cost)
    if dst is not None:
        write_json(dst, row)
    return row


def collect(upstream, workers):
    shared.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("Output is bound to a different local-coordinate experiment.")
    write_json(receipt, proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, result in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), result["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert identity() == read_json(DATA / "receipt.json")
    manifest = read_json(DATA / "manifest.json")
    result = []
    for seed, group, _, _, _, path in roster():
        assert manifest[path.name] == file_hash(path)
        r = read_json(path)
        assert (r["seed"], r["group"]) == (seed, group)
        result.append(r)
    return result


def evaluate():
    rows = read_rows()
    thresholds = experiment.check_lock()["threshold"]
    out = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        out[geo] = {}
        for subset, panel in (("all", group), ("high", [r for r in group if r["risk"] >= thresholds[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 2530089)
            rates = {k: np.asarray([r["scores"][k] for r in panel]) for k in panel[0]["scores"]}
            bases = ("in_span", "native", "dense_replan", "dense_directional", "dense_direct",
                     "eager_sensitivity", "sensitivity_directional", "sensitivity_direct", "energy_24")
            compare = physical.design.compare
            report = {m: {b: compare(rates[m], rates[b], weak, draws) for b in bases if b != m}
                      for m in MODELS}
            peers = np.arange(phy.USERS)[None] != weak[:, None]
            miss = {m: {b: int((((rates[m] < .90 * rates[b] - 1e-8) & peers).any(1)).sum())
                        for b in bases if b != m} for m in MODELS}
            out[geo][subset] = dict(n=len(panel), pairs=report, peer_misses=miss)
            for m in MODELS:
                print(geo, subset, m, {b: round(report[m][b]["relative"]["value"] * 100, 2)
                      for b in ("in_span", "dense_replan", "eager_sensitivity")}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, group, clock, old, inherited, _ in roster()[::64]:
            trial((seed, group, clock, old, inherited, None))
        print("Both geometries pass native/augmented power, interval timing and exact protection checks.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
