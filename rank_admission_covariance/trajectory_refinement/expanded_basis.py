"""Spend compact waveform transport savings on transmit modes inferred from history."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import compact_transport
import fresh_oracle as previous
from projected_csi import transmit
from refinement_path import refine_path
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "expanded_basis_protocol.json"
DATA = ROOT / "expanded_basis_development"
source, ladder = previous.source, previous.ladder
read_json, write_json, file_hash = previous.read_json, previous.write_json, previous.file_hash
ARMS = ("measured_causal", "expanded_causal", "measured_truth", "expanded_truth")


def identity():
    return dict(previous=previous.identity(), source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                codec=file_hash(Path(compact_transport.__file__)))


def jobs():
    return [(s, g, DATA / f.name) for s, g, f in previous.jobs()]


def old_bits(case):
    bands, antennas, slots, users = len(case.ctx.blocks), ladder.phy.TX, 6, ladder.phy.USERS
    widths = sum(q.shape[-1] for q in case.modes)
    rank = (slots * bands * users * 2 + 7) // 8
    bits = widths * bands * (antennas + slots * users * 2) * 64 + rank * 8
    assert bits <= case.target["emitted_wave_bits"]
    return bits


def extra_modes(case, native, budget):
    modes = case.modes
    widths = [q.shape[-1] for q in modes]
    count = widths.copy()
    bands, antennas = modes[0].shape[:2]
    nsite, users = len(modes), ladder.phy.USERS
    active = [i for i, n in enumerate(widths) if n]
    while active and compact_transport.bits_for(sum(count) + 1, nsite, bands, antennas, users) <= budget:
        site = min(active, key=lambda i: count[i])
        count[site] += 1
        if count[site] == antennas:
            active.remove(site)
    selected = []
    for l, collection in enumerate(modes):
        if count[l] == widths[l]:
            selected.append(collection)
            continue
        added = []
        for span, rb in zip(collection, case.ctx.blocks):
            complement = np.linalg.qr(span, mode="complete")[0][:, span.shape[-1]:]
            history = np.stack([h[2:, rb, :, l] for h in native]).reshape(-1, antennas)
            projected = history @ complement
            covariance = projected.conj().T @ projected
            _, directions = np.linalg.eigh(covariance)
            add = complement @ directions[:, -(count[l] - widths[l]):]
            combined = np.column_stack((span, add))
            np.testing.assert_allclose(combined.conj().T @ combined, np.eye(count[l]), atol=2e-10, rtol=0)
            added.append(combined)
        selected.append(np.stack(added))
    assert any(a > b for a, b in zip(count, widths))
    return selected


def score_packet(case, basis, values, rank, budget):
    values = np.ascontiguousarray(values, dtype="<c8").copy()
    start = 0
    for q in basis:
        stop = start + q.shape[-1]
        block = values[..., start:stop, :]
        block *= np.linalg.norm(block, axis=-2, keepdims=True) >= 1e-12
        start = stop
    emitted, labels, bits = compact_transport.emit(
        basis, np.repeat(values[None], 2, axis=0), np.repeat(rank[None], 2, axis=0), budget, case.cap)
    ladder.previous.check_waves(emitted, labels, case.ctx)
    assert (ladder.energy(emitted).sum(axis=1) <= case.cap + 8e-8).all()
    rate = []
    for t, (v, r) in enumerate(zip(emitted, labels), start=2):
        rate.append(ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, v, r)[0])
    return case.prefix + case.post / 8 * np.sum(rate, axis=0), bits


def score(case, basis, beam, rank, budget):
    return score_packet(case, basis, ladder.compact_coefficients(transmit(beam, basis), basis),
                        rank, budget)


def padded_packet(values, original_basis, extended_basis):
    tiles = []
    start = 0
    for before, after in zip(original_basis, extended_basis):
        width = before.shape[-1]
        added = after.shape[-1] - width
        block = values[:, start:start + width]
        tiles.append(np.pad(block, ((0, 0), (0, added), (0, 0))))
        start += width
    return np.concatenate(tiles, axis=1)


def design(case, bank, table, prefix, refs, wider, native):
    _, _, _, waves, ranks, _ = bank
    share = 6 * case.post / 8
    frame = dict(energy=ladder.energy(waves), cap=case.cap, share=share, weak=case.ctx.weak)
    choice, _, _ = source.select(frame, (table, prefix, refs))
    if choice is None:
        return {}
    bands = np.arange(len(choice))
    anchor, rank = waves[choice, bands], ranks[choice, bands]
    expected = prefix + share * table[:, choice, bands].mean(1)
    proposals = {}
    for label, modes in (("measured", case.modes), ("expanded", wider)):
        view = SimpleNamespace(ctx=case.ctx, modes=modes, cap=case.cap, post=case.post)
        coords = ladder.coordinates(anchor, modes)
        model = (bank[0] if label == "measured" else source.earlier.flatten(
            [ladder.projected_truth(h, case.ctx.blocks, modes) for h in native], 2, 8, case.ctx))
        paths, accepted, _ = refine_path(view, model, coords, rank, expected, refs)
        proposals[label + "_causal"] = (modes, paths[accepted][0], rank, accepted)
    return proposals


def oracle(case, bank, controls, wider, budget):
    _, _, packed, waves, ranks, _ = bank
    weak = case.ctx.weak
    share = 6 * case.post / 8
    labels = source.ranked.realized(case, bank)
    frame = dict(energy=ladder.energy(waves), cap=case.cap, share=share, weak=weak)
    choice, _, _ = source.select(frame, (labels[None], case.prefix[None], controls[None]))
    qualifies = lambda rate: source.ranked.ceiling.protected(rate, controls, weak)
    fallbacks = [r for r in controls[[0, 2]] if qualifies(r)]
    default = max(fallbacks, key=lambda r: r[weak]) if fallbacks else controls[2]
    if choice is None:
        return {label: dict(rate=default.tolist(), bits=None, steps=0) for label in ARMS[-2:]}
    bands = np.arange(len(choice))
    anchor, rank = waves[choice, bands], ranks[choice, bands]
    results = {}
    for label, modes in (("measured", case.modes), ("expanded", wider)):
        view = SimpleNamespace(ctx=case.ctx, modes=modes, cap=case.cap, post=case.post)
        coords = ladder.coordinates(anchor, modes)
        packet = padded_packet(packed[choice, bands], case.modes, modes)
        actual, bits = score_packet(case, modes, packet, rank, budget)
        np.testing.assert_allclose(actual, case.prefix + share * labels[choice, bands].mean(0),
                                   atol=4e-7, rtol=0)
        assert qualifies(actual)
        exact = ladder.projected_truth(case.data, case.ctx.blocks, modes)
        _, rates, steps = previous.quadratic.optimize(
            view, previous.quadratic.all_rbs([exact], case.ctx), coords, rank, actual[None], controls[None],
            measure=lambda b: score(case, modes, b, rank, budget)[0], actual=actual,
        )
        if qualifies(default) and rates[weak] < default[weak]:
            rates, bits = default, None
        assert qualifies(rates)
        results[label + "_truth"] = dict(rate=rates.tolist(), bits=bits, steps=steps)
    return results


def trial(job):
    seed, group, out = job
    case = setup(seed, group)
    archive = extended_archive(case)
    observed = source.observed(case, archive)
    forecasts, _ = source.history.four.predict(observed, ladder)
    prior = [native_prior(observed, past) for past in (case.history, archive)]
    native = [complete_fields(observed, h, [p])[0] for h, p in zip(prior, forecasts)]
    budget = old_bits(case)
    wider = extra_modes(case, native, budget)
    current, prefix, refs = source.prior.expected_controls(observed, case.history, archive, forecasts)
    bank, table, _ = previous.receiver_guard.experiment.bank_from_observation(current, forecasts, prefix, refs)
    model, wire, packet, _, ranks, count = bank
    packed, decoded = previous.receiver_guard.safe_packet(packet, wire, case.cap)
    bank = model, wire, packed, decoded, ranks, count
    proposed = design(case, bank, table, prefix, refs, wider, native)
    # Freeze all causal proposals before scoring the scenario.
    controls = emitted_references(case, archive)
    results = {}
    for arm in ARMS[:2]:
        rate, bits, steps = controls[2], None, 0
        if arm in proposed:
            basis, beam, rank, steps = proposed[arm]
            rate, bits = score(case, basis, beam, rank, budget)
        results[arm] = dict(rate=rate.tolist(), bits=bits, steps=steps)
    results.update(oracle(case, bank, controls, wider, budget))
    row = dict(seed=seed, group=group, weak=case.ctx.weak, risk=case.risk, controls=controls.tolist(),
               responses=results, measured_modes=sum(q.shape[-1] for q in case.modes),
               expanded_modes=sum(q.shape[-1] for q in wider), budget=budget, radio=case.target)
    if out is not None:
        write_json(out, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The expanded transmit basis differs from its receipt.")
    write_json(stamp, proof)
    tasks = jobs()
    missing = [j for j in tasks if not j[-1].exists()]
    if missing:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, missing), 1):
                if i == 1 or i % 4 == 0 or i == len(missing):
                    print(i, len(missing), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in tasks})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        rows.append(row)
    cuts = ladder.experiment.check_lock()["threshold"]
    names = previous.receiver.field.trajectory.evaluation.NAMES
    compare = ladder.physical.design.compare
    result = {}
    for group in ("regular", "shift"):
        complete = [r for r in rows if r["group"].startswith(group)]
        result[group] = {}
        for scope, panel in (("all", complete), ("high", [r for r in complete if r["risk"] >= cuts[group]])):
            weak = np.asarray([r["weak"] for r in panel])
            control = np.asarray([r["controls"] for r in panel])
            peers = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            choices = {k: np.asarray([r["responses"][k]["rate"] for r in panel]) for k in ARMS}
            summary = {}
            for k, values in choices.items():
                misses = (values[:, None] + 4e-7 < .9 * control) & peers[:, None]
                pair = {ref: compare(values, control[:, i], weak, draws) for i, ref in enumerate(names)}
                large = all(p["relative"]["value"] >= .20 and p["tail"]["value"] >= .30
                            and p["tail"]["ci95"][0] > 0 and p["mean"]["ci95"][0] >= -.02
                            for p in pair.values())
                summary[k] = dict(pairs=pair, misses=int(misses.any((1, 2)).sum()),
                                  passed=large and not misses.any())
                ref = min(pair, key=lambda n: pair[n]["relative"]["value"])
                print(group, scope, k, ref, round(100 * pair[ref]["relative"]["value"], 3),
                      summary[k]["misses"], flush=True)
            effects = {mode: compare(choices["expanded_" + mode], choices["measured_" + mode], weak, draws)
                       for mode in ("causal", "truth")}
            result[group][scope] = dict(n=len(panel), methods=summary, expansion_effect=effects)
    write_json(ROOT / "expanded_basis.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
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
            measure = trial((*item[:-1], None))
            print(measure["seed"], measure["measured_modes"], measure["expanded_modes"], measure["responses"],
                  flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
