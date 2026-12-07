"""Refine two time blocks jointly under common peer QoS and separate station caps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import compact_transport
import expanded_basis as expanded
from projected_csi import permitted, transmit
from rate_constrained import evaluate as model_rate
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_mmse import RateBound, expand, fit_modes, power, solve_bound
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "spacetime_protocol.json"
DATA = ROOT / "spacetime_development"
source, ladder = expanded.source, expanded.ladder
read_json, write_json, file_hash = expanded.read_json, expanded.write_json, expanded.file_hash
BLOCKS = ((2, 5), (5, 8))


def identity():
    return dict(parent=expanded.identity(), source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                prior=file_hash(expanded.DATA / "manifest.json"))


def jobs():
    return [(s, g, DATA / p.name) for s, g, p in expanded.jobs()]


def flatten(case, forecasts, interval, full):
    a, b = interval
    blocks = case.ctx.blocks
    if not full:
        blocks = blocks[:, source.earlier.RB_SAMPLES]
    return [ladder.phy.flat_channel(h[a:b, blocks].swapaxes(0, 1).reshape(len(blocks), -1, *h.shape[-4:]))
            for h in forecasts]


def pair_arrays(case, basis, initial, rank, forecasts, full):
    view = SimpleNamespace(ctx=case.ctx, modes=basis)
    users = rank.shape[-1]
    entries = (np.arange(2) < rank[..., None]).reshape(len(rank), 2 * users)
    eligible = permitted(case.ctx, basis) & entries[:, None, None, :]
    compressed = [fit_modes(view, flatten(case, forecasts, interval, full), initial, eligible)
                  for interval in BLOCKS]
    beam, mask, channels, indices, owner = compressed[0]
    h, nband, samples, ends, width = channels.shape
    total = len(compressed)
    combined = np.zeros((h, total * nband, samples, ends, width * total), dtype=complex)
    supported = np.zeros((total * nband, width * total, 2 * users), dtype=bool)
    anchor = np.zeros(supported.shape, dtype=complex)
    owners = np.kron(np.eye(total), owner)
    for i, (state, active, model, j, local_owner) in enumerate(compressed):
        row = slice(i * nband, (i + 1) * nband)
        col = slice(i * width, (i + 1) * width)
        combined[:, row, :, :, col] = model
        supported[row, col] = active
        anchor[row, col] = state
        np.testing.assert_array_equal(j, indices)
        np.testing.assert_array_equal(local_owner, owner)
    return anchor, supported, combined, owners, indices, nband, width


def optimize(case, basis, initial, rank, forecasts, forecast_rate, references, measure=None, actual=None):
    weak = case.ctx.weak
    peers = np.arange(rank.shape[-1]) != weak
    beam, active, model, owners, indices, bands, width = pair_arrays(case, basis, initial, rank, forecasts,
                                                                    measure is not None)
    cap = np.tile(case.cap, len(BLOCKS))
    share = 6 * case.post / 8
    availability = np.full(model.shape[1:3], share)
    floors = .9 * references[:, :, peers].max(1)
    means = references.mean(2).max(1) - .02
    offset = forecast_rate - model_rate(model, availability, beam)
    state, warm, steps = forecast_rate, None, 0

    def feasible(rate):
        return (rate[:, peers] >= floors - 2e-7).all() and (rate.mean(1) >= means - 2e-7).all()

    def coordinates(value):
        return np.stack([expand(value[i * bands:(i + 1) * bands, i * width:(i + 1) * width],
                                initial.shape, indices) for i in range(len(BLOCKS))])

    if not feasible(state):
        return coordinates(beam), actual, steps
    for _ in range(12):
        objective = (state[:, weak] < state[:, weak].min() + .03).astype(float)
        objective /= objective.sum()
        candidate, warm = solve_bound(RateBound(model, beam, share), beam, active, owners, weak,
                                       floors - offset[:, peers], means - offset.mean(1), cap, objective, .02, warm)
        for scale in (1., .5, .25, .125, .0625):
            proposed = beam + scale * (candidate - beam)
            value = model_rate(model, availability, proposed)
            predicted = offset + value
            if not feasible(predicted) or predicted[:, weak].min() <= state[:, weak].min() + 1e-7:
                continue
            if measure is not None:
                measured = measure(coordinates(proposed))
                if not feasible(measured[None]) or measured[weak] <= actual[weak] + 1e-8:
                    continue
                actual, predicted = measured, measured[None]
                offset = predicted - value
            beam, state = proposed, predicted
            steps += 1
            break
        else:
            break
    mass = power(beam, owners)
    assert (mass <= 1 + 2e-7).all() and (mass.sum(0) <= cap + 2e-7).all()
    assert (beam[~active] == 0).all()
    return coordinates(beam), actual, steps


def measured(case, basis, paths, rank, budget):
    waves = np.stack([transmit(z, basis) for z in paths])
    packet = ladder.compact_coefficients(waves, basis)
    packed, _ = expanded.previous.receiver_guard.safe_packet(packet, basis, case.cap)
    return score_packet(case, basis, packed, rank, budget)


def score_packet(case, basis, packed, rank, budget):
    waves, labels, bits = compact_transport.emit(basis, packed, np.repeat(rank[None], len(BLOCKS), axis=0),
                                                 budget, case.cap)
    ladder.previous.check_waves(waves, labels, case.ctx)
    assert (ladder.energy(waves).sum(axis=1) <= case.cap + 8e-8).all()
    rates = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, w, r)[0]
             for t, (w, r) in enumerate(zip(waves, labels), start=2)]
    return case.prefix + case.post / 8 * np.sum(rates, axis=0), bits


def trial(job):
    seed, group, path = job
    case = setup(seed, group)
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    forecasts, _ = source.history.four.predict(visible, ladder)
    prior = [native_prior(visible, hist) for hist in (case.history, archive)]
    full = [complete_fields(visible, h, [p])[0] for h, p in zip(prior, forecasts)]
    budget = expanded.old_bits(case)
    basis = expanded.extra_modes(case, full, budget)
    current, prefix, targets = source.prior.expected_controls(visible, case.history, archive, forecasts)
    bank, table, frame = expanded.previous.receiver_guard.experiment.bank_from_observation(
        current, forecasts, prefix, targets)
    _, wire, coeff, _, ranks, _ = bank
    packed, physical = expanded.previous.receiver_guard.safe_packet(coeff, wire, case.cap)
    frame["energy"] = ladder.energy(physical)
    share = frame["share"]
    raw, _, _ = source.select(frame, (table, prefix, targets))
    causal = None
    if raw is not None:
        bands = np.arange(len(raw))
        rank = ranks[raw, bands]
        initial = ladder.coordinates(physical[raw, bands], basis)
        start_rate = prefix + share * table[:, raw, bands].mean(1)
        support = [ladder.projected_truth(h, case.ctx.blocks, basis) for h in full]
        causal, _, steps = optimize(case, basis, initial, rank, support, start_rate, targets)
    controls = emitted_references(case, archive)
    actual = controls[2]
    a_bits, a_steps = None, 0
    if causal is not None:
        actual, a_bits = measured(case, basis, causal, rank, budget)
        a_steps = steps
    labels = source.ranked.realized(case, (None, wire, packed, physical, ranks, None))
    truth_choice, _, _ = source.select(frame, (labels[None], case.prefix[None], controls[None]))
    weak = case.ctx.weak
    admissible = [r for r in controls[[0, 2]] if source.ranked.ceiling.protected(r, controls, weak)]
    fallback = max(admissible, key=lambda r: r[weak]) if admissible else controls[2]
    truth, bits, count = fallback, None, 0
    if truth_choice is not None:
        bands = np.arange(len(truth_choice))
        rank = ranks[truth_choice, bands]
        wave = ladder.coordinates(physical[truth_choice, bands], basis)
        initial_words = expanded.padded_packet(packed[truth_choice, bands], case.modes, basis)
        starting, bits = score_packet(case, basis, np.repeat(initial_words[None], 2, axis=0), rank, budget)
        np.testing.assert_allclose(starting, case.prefix + share * labels[truth_choice, bands].mean(0),
                                   atol=4e-7, rtol=0)
        exact = [ladder.projected_truth(case.data, case.ctx.blocks, basis)]
        assert source.ranked.ceiling.protected(starting, controls, case.ctx.weak)
        _, truth, count = optimize(case, basis, wave, rank, exact, starting[None], controls[None],
                                   measure=lambda w: measured(case, basis, w, rank, budget)[0], actual=starting)
        assert source.ranked.ceiling.protected(truth, controls, case.ctx.weak)
        if admissible and fallback[weak] > truth[weak]:
            truth, bits = fallback, None
    row = dict(seed=seed, group=group, weak=case.ctx.weak, risk=case.risk, controls=controls.tolist(),
               raw=actual.tolist(), truth=truth.tolist(), raw_bits=a_bits, truth_bits=bits,
               raw_steps=a_steps, truth_steps=count, budget=budget)
    if path is not None:
        write_json(path, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The spacetime experiment differs from the reserved run.")
    write_json(stamp, proof)
    queue = jobs()
    pending = [j for j in queue if not j[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 4 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in queue})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    old_manifest = read_json(expanded.DATA / "manifest.json")
    rows = []
    for seed, group, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        old_path = expanded.DATA / path.name
        assert file_hash(old_path) == old_manifest[path.name]
        old = read_json(old_path)
        np.testing.assert_array_equal(row["controls"], old["controls"])
        assert row["weak"] == old["weak"] and row["budget"] == old["budget"]
        row["static_truth"] = old["responses"]["expanded_truth"]["rate"]
        rows.append(row)
    cuts = ladder.experiment.check_lock()["threshold"]
    prompts = expanded.previous.receiver.field.trajectory.evaluation.NAMES
    compare = ladder.physical.design.compare
    result = {}
    for group in ("regular", "shift"):
        full = [r for r in rows if r["group"].startswith(group)]
        result[group] = {}
        for scope, panel in (("all", full), ("high", [r for r in full if r["risk"] >= cuts[group]])):
            weak = np.asarray([r["weak"] for r in panel])
            refs = np.asarray([r["controls"] for r in panel])
            peers = np.arange(refs.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            report = {}
            for arm in ("raw", "truth", "static_truth"):
                rate = np.asarray([r[arm] for r in panel])
                violations = (rate[:, None] + 4e-7 < .9 * refs) & peers[:, None]
                misses = violations.any(2).sum(0)
                pairs = {name: compare(rate, refs[:, i], weak, draws) for i, name in enumerate(prompts)}
                passed = all(p["relative"]["value"] >= .2 and p["tail"]["value"] >= .30
                             and p["tail"]["ci95"][0] > 0 and p["mean"]["ci95"][0] >= -.02
                             and misses[i] == 0 for i, p in enumerate(pairs.values()))
                report[arm] = dict(pairs=pairs, misses=int(violations.any((1, 2)).sum()), passed=passed)
                ref = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                print(group, scope, arm, ref, round(100 * pairs[ref]["relative"]["value"], 3),
                      report[arm]["misses"], flush=True)
            result[group][scope] = dict(n=len(panel), methods=report)
    write_json(ROOT / "spacetime_results.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                     results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for item in jobs()[::16]:
            row = trial((*item[:-1], None))
            print(row["seed"], row["raw_steps"], row["truth_steps"], row["raw"], row["truth"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
