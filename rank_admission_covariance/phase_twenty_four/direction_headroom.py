"""Paired exact-channel test of one additional physical direction per stream."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_three"))
import dmrs_study as prior
from augmented_beams import directions, optimize, protected_direction
from basis_codec import anchors
from common_mixing import optimize as optimize_original, rank_bank
from coordination import design_samples, role_mask, RB_SAMPLES
from hybrid_precoding import alternatives, energy
from rate_constrained import constrained_start
from study import file_hash, read_json, write_json

physical = prior.physical
experiment = prior.experiment
previous = prior.previous
phy = prior.phy
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=prior.identity(), parent_data=file_hash(prior.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                beam_handling=file_hash(ROOT / "augmented_beams.py"))


def roster():
    return [(seed, group, time, old, DATA / old.name) for seed, group, time, _, old in prior.roster()]


def physically_select(values, bank, rank, ctx, floor=None):
    power = energy(bank)
    assert (power.sum(axis=1) <= power[0].sum(axis=0) + 8e-7).all()
    k, _ = previous.select(values, ctx.weak, np.arange(len(values)), .90, .02, power)
    bands = np.arange(len(ctx.blocks))
    value = values[k, bands].mean(axis=0)
    if floor is not None and value[ctx.weak] < floor[0][ctx.weak]:
        return floor
    used = power[k, bands].sum(axis=0)
    assert (used <= power[0].sum(axis=0) + 8e-7).all()
    return value, used, rank[k, bands]


def trial(item):
    seed, group, time_file, old_file, output = item
    old = read_json(old_file)
    timing = read_json(time_file)
    settings = read_json(physical.PROTO)
    schema = settings["physical_scope"]
    n = schema["slots_per_interval"]
    arrival = old["delivered"]
    assert arrival == 3 and n == 8
    frame, upstream = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, upstream)
    ctx = physical.reserve_context(frame, upstream, history, settings)
    reference, archive, _, _, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(reference).sum(axis=0)
    np.testing.assert_array_equal(cap, old["cap"])
    assert (ctx.weak, risk) == (old["weak"], old["risk"])
    data = np.moveaxis(rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    raw = physical.receiver_context(ctx)
    before = np.array(timing["default_slots"][:arrival])
    dmrs_fraction = 1 - schema["dmrs_per_rb_per_slot"] / (schema["symbols_per_slot"] * schema["re_per_symbol"])
    trace = data[arrival:]
    ids = ctx.blocks.ravel()
    band_id = np.repeat(np.arange(len(ctx.blocks)), ctx.blocks.shape[1])
    assert np.array_equal(ids, np.arange(len(ids)))

    def fields(wave):
        return prior.flatten(prior.fields(trace, wave[band_id]), ctx)

    def rates(waves, ranks):
        previous.check_waves(waves, ranks, ctx)
        return previous.realized_library(trace, noise[arrival:], raw, waves, ranks)

    def full_rate(value):
        return ((before.sum(0) + value * len(trace)) * dmrs_fraction / n).tolist()

    # Reproduce the exact incumbent before adding any direction.
    same_limit = (abs(reference)**2).sum(axis=-2)
    sent = phy.model.power_project(reference.astype(np.complex64).astype(complex), same_limit)
    h0 = fields(sent)
    pre = np.full(h0.shape[:2], dmrs_fraction)
    seed_mix = optimize_original([h0], pre, reference, ctx.weak, True)
    _, base_bank, base_ranks = rank_bank(previous, reference, seed_mix)
    base_table = rates(base_bank, base_ranks)
    base = physically_select(base_table, base_bank, base_ranks, ctx)
    np.testing.assert_allclose(full_rate(base[0]), old["rate"]["oracle_mix"], atol=4e-10, rtol=0)

    past = archive["pencil"]
    one, w_past = design_samples(past[1], ctx, past[2])
    two, _ = design_samples(archive["phase"][1], ctx, archive["phase"][2])
    held = anchors(reference, ctx.online.roles, physical.BOOK)
    causal_derivative = protected_direction([one, two], w_past, reference, ctx, held)
    actual = trace[:, ctx.blocks[:, RB_SAMPLES]].swapaxes(0, 1).reshape(len(ctx.blocks), -1, *trace.shape[-4:])
    actual = phy.flat_channel(actual)
    exact_derivative = protected_direction([actual], pre, reference, ctx, held)
    states = {
        "past_energy": (past, None),
        "past_interference": (past, causal_derivative),
        "true_interference": (trace, exact_derivative),
    }
    measured = {"start": old["rate"]["reference"], "in_span": full_rate(base[0])}
    ledgers = {}
    masks = previous.ACTIVE[(previous.PATTERNS > 0).all(axis=1)]
    positive_ranks = previous.PATTERNS[(previous.PATTERNS > 0).all(axis=1)]
    n_bands, _, _, streams = reference.shape
    padded = np.concatenate((seed_mix, np.zeros_like(seed_mix)), axis=1)
    for method, (snapshot, derivative) in states.items():
        extra, n_fallback = directions(reference, ctx, physical.BOOK, snapshot, derivative)
        basis = np.concatenate((reference, extra), axis=-1)
        additional = fields(extra)
        model = np.concatenate((h0, additional), axis=-1)
        found = optimize([model], pre, basis, reference, ctx.weak, [padded])
        size = len(found)
        coeff = np.asarray(found)[:, None] * masks[None, :, None, None]
        coeff = coeff.reshape(-1, n_bands, 2 * streams, streams)
        enriched = basis[None] @ coeff[:, :, None]
        new_ranks = np.broadcast_to(np.tile(positive_ranks, (size, 1))[:, None],
                                    (len(enriched), n_bands, phy.USERS))
        table = np.concatenate((base_table, rates(enriched, new_ranks)))
        waveforms = np.concatenate((base_bank, enriched))
        labels = np.concatenate((base_ranks, new_ranks))
        item = physically_select(table, waveforms, labels, ctx, floor=base)
        measured[method] = full_rate(item[0])
        ledgers[method] = dict(fallback=n_fallback, used=item[1].tolist(),
                               rank1=int(np.count_nonzero(item[2] == 1)))

    allowed = role_mask(ctx)
    proposals = alternatives(actual, actual, pre, reference, ctx.online.roles, allowed, ctx.weak)
    full, _ = constrained_start([actual], pre, reference, proposals, allowed, ctx.weak, iterations=40)
    largest = np.stack([*proposals, full])
    ranks = np.full((len(largest), n_bands, phy.USERS), 2, dtype=np.uint8)
    full_rate_table = np.concatenate((base_table, rates(largest, ranks)))
    result = physically_select(full_rate_table, np.concatenate((base_bank, largest)),
                               np.concatenate((base_ranks, ranks)), ctx, floor=base)
    measured["full_coordinates"] = full_rate(result[0])
    measured.update({m: old["rate"][m] for m in ("dense_replan", "dense_directional", "dense_direct",
                                                "eager_sensitivity", "sensitivity_directional", "sensitivity_direct")})
    old_rate = np.asarray(measured["start"])
    others = np.arange(phy.USERS) != ctx.weak
    for m in ("past_energy", "past_interference", "true_interference", "full_coordinates"):
        y = np.asarray(measured[m])
        assert (y[others] >= .90 * old_rate[others] - 1e-7).all()
        assert y.mean() >= old_rate.mean() - .02 - 1e-7
    result = dict(seed=seed, group=group, risk=risk, weak=ctx.weak, scores=measured, caps=cap.tolist(),
                  legs=ledgers, nominal_data_pilot_re=schema["dmrs_per_rb_per_slot"])
    if output is not None:
        write_json(output, result)
    return result


def collect(upstream, workers):
    prior.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("Output rows belong to another extra-direction experiment.")
    write_json(receipt, proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, value in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), value["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert identity() == read_json(DATA / "receipt.json")
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, _, p in roster():
        assert file_hash(p) == manifest[p.name]
        r = read_json(p)
        assert (r["seed"], r["group"]) == (seed, group)
        rows.append(r)
    return rows


def evaluate():
    rows = read_rows()
    limits = experiment.check_lock()["threshold"]
    summaries = {}
    for geo in ("regular", "shift"):
        items = [r for r in rows if r["group"].startswith(geo)]
        summaries[geo] = {}
        for name, group in (("all", items), ("high", [r for r in items if r["risk"] >= limits[geo]])):
            assert group
            users = np.asarray([r["weak"] for r in group])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in group]), 8000, 2441671)
            rate = {k: np.asarray([r["scores"][k] for r in group]) for k in group[0]["scores"]}
            compare = physical.design.compare
            primary = ("in_span", "dense_replan", "dense_directional", "dense_direct",
                       "eager_sensitivity", "sensitivity_directional", "sensitivity_direct")
            table = {k: {b: compare(rate[k], rate[b], users, draws) for b in primary}
                     for k in ("past_energy", "past_interference", "true_interference", "full_coordinates")}
            selectors = {k: compare(rate[k], rate["past_energy"], users, draws)
                         for k in ("past_interference", "true_interference")}
            peers = np.arange(phy.USERS)[None] != users[:, None]
            misses = {base: int((((rate["past_interference"] < .9 * rate[base] - 1e-8) & peers).any(1)).sum())
                      for base in primary}
            summaries[geo][name] = dict(n=len(group), pairing=table, selectors=selectors, peer_misses=misses)
            for k, series in table.items():
                compact = {b: round(series[b]["relative"]["value"] * 100, 2)
                           for b in ("in_span", "dense_replan", "eager_sensitivity")}
                print(geo, name, len(group), k, compact, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA/"manifest.json"), results=summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, group, clock, old, _ in roster()[::64]:
            trial((seed, group, clock, old, None))
        print("Both geometries preserve original outcomes, role restrictions, pair-pilot energy and QoS.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
