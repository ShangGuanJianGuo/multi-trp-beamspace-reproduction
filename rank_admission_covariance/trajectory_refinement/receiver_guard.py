"""Select jointly refined subbands using consistent predicted DMRS reception."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import forecast_end_to_end as experiment
import reference_receiver as receiver
from forecast_end_to_end import bank_from_observation
from projected_csi import transmit
from refinement_path import refine_path
from retained_history import extended_archive
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "receiver_guard_development"
PROTOCOL = ROOT / "receiver_guard_protocol.json"
source, ladder = receiver.source, receiver.ladder
read_json, write_json, file_hash = receiver.read_json, receiver.write_json, receiver.file_hash
ARMS = ("ideal", "receiver_same_bank", "receiver_expanded", "receiver_guarded", "offline_truth")


def identity():
    return dict(physical=receiver.identity(), bank=experiment.identity(), source=file_hash(Path(__file__)),
                protocol=file_hash(PROTOCOL))


def jobs():
    return [(seed, group, DATA / file.name) for seed, group, file in receiver.jobs()]


def safe_packet(values, wire, cap):
    packet = np.asarray(values, dtype="<c8").copy()
    offset = 0
    for span in wire:
        end = offset + span.shape[-1]
        block = packet[..., offset:end, :]
        block *= np.linalg.norm(block, axis=-2, keepdims=True) >= 1e-12
        offset = end
    return packet, ladder.physical_wave(packet, wire, cap)


def receiver_rates(case, forecasts, modal_waves, ranks, noise):
    ctx = case.ctx
    sample = SimpleNamespace(blocks=ctx.blocks[:, source.earlier.RB_SAMPLES],
                             availability=np.ones_like(ctx.availability))
    model = ladder.previous.realized_library
    start = ladder.coordinates(case.ref, case.modes)
    start_rank = np.full((1, len(ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
    frame, prefix = [], []
    for h in forecasts:
        values, beginnings = [], []
        for draw in noise:
            values.append(model(h[2:], draw[2:], sample, modal_waves, ranks))
            beginnings.append(sum(w * model(h[t:t + 1], draw[t:t + 1], sample,
                                             start[None], start_rank)[0].mean(0)
                                  for t, w in enumerate(case.prefix_weights)))
        frame.append(np.mean(values, axis=0))
        prefix.append(np.mean(beginnings, axis=0))
    return np.asarray(frame), np.asarray(prefix)


def traces(case, model, packed, waves, ranks, table, prefix, refs, frame):
    result, labels = [], []
    bands = np.arange(len(case.ctx.blocks))
    for guard in experiment.GUARDS.values():
        limit = experiment.field.trajectory.parent.guarded_references(refs, case.ctx.weak, guard)
        choice, _, _ = source.select(frame, (table, prefix, limit))
        if choice is None:
            continue
        anchor = ladder.coordinates(waves[choice, bands], case.modes)
        rank = ranks[choice, bands]
        expected = prefix + frame["share"] * table[:, choice, bands].mean(1)
        states, _, _ = refine_path(case, model, anchor, rank, expected, limit)
        for step, (v, _) in states.items():
            if step:
                native = transmit(v, case.modes)
                result.append(ladder.compact_coefficients(native, case.modes))
                labels.append(rank)
    if result:
        return np.asarray(result), np.asarray(labels)
    return packed[:0], ranks[:0]


def proposals(case, archive, forecasts):
    legacy, plans, native = receiver.guard_models(case, archive, forecasts)
    observed = source.observed(case, archive)
    observed.incumbents = [wave for wave, _ in plans[2]]
    before, _ = source.prior.ranked.reference_forecasts(observed, forecasts)
    bank, _, frame = bank_from_observation(observed, forecasts, before, legacy)
    model, wire, coefficients, _, ranks, _ = bank
    packed, waves = safe_packet(coefficients, wire, case.cap)
    coords = np.stack([ladder.coordinates(w, case.modes) for w in waves])
    noise = receiver.synthetic_dmrs(case)
    ideal = source.earlier.evaluate_rates(coords, model, case.ctx)
    modeled, prefix = receiver_rates(case, forecasts, coords, ranks, noise)
    expected = receiver.receiver_model(case, forecasts, plans, native, noise)
    frame["energy"] = ladder.energy(waves)
    old_states, old_labels = traces(observed, model, packed, waves, ranks,
                                    ideal, before, legacy, frame)
    calibrated_states, calibrated_labels = traces(observed, model, packed, waves, ranks,
                                                  modeled, prefix, expected, frame)
    extra_packed, extras = safe_packet(np.concatenate((old_states, calibrated_states)), wire, case.cap)
    extra_rank = np.concatenate((old_labels, calibrated_labels))
    if len(extras):
        coords = np.stack([ladder.coordinates(w, case.modes) for w in extras])
        values, _ = receiver_rates(case, forecasts, coords, extra_rank, noise)
        nominal = source.earlier.evaluate_rates(coords, model, case.ctx)
    else:
        values, nominal = modeled[:, :0], ideal[:, :0]
    available = len(packed) + len(old_states)
    packed = np.concatenate((packed, extra_packed))
    transmit_bank = np.concatenate((waves, extras))
    ranks = np.concatenate((ranks, extra_rank))
    ladder.previous.check_waves(transmit_bank, ranks, case.ctx)
    energy = ladder.energy(transmit_bank)
    ideal = np.concatenate((ideal, nominal), axis=1)
    modeled = np.concatenate((modeled, values), axis=1)
    arms = {
        "ideal": (available, ideal, before, legacy, (0., 0.)),
        "receiver_same_bank": (available, modeled, prefix, expected, (0., 0.)),
        "receiver_expanded": (len(packed), modeled, prefix, expected, (0., 0.)),
        "receiver_guarded": (len(packed), modeled, prefix, expected, (.20, .02)),
    }
    picked = {}
    for name, (count, table, prior, floor, guard) in arms.items():
        frame["energy"] = energy[:count]
        picked[name] = source.select(frame, (table[:, :count], prior, floor), guard)
    return dict(wire=wire, packed=packed, waves=transmit_bank, ranks=ranks, energy=energy,
                share=frame["share"], picks=picked, states=[len(old_states), len(calibrated_states)])


def trial(job):
    seed, group, output = job
    case = setup(seed, group)
    archive = extended_archive(case)
    forecasts = receiver.field.predictors(case, archive)[:2]
    start = perf_counter()
    generation = proposals(case, archive, forecasts)
    seconds = perf_counter() - start
    controls = emitted_references(case, archive)
    wire, packed, waves, ranks, energy, share = (generation[key] for key in (
        "wire", "packed", "waves", "ranks", "energy", "share"))
    labels = source.ranked.realized(case, (None, wire, packed, waves, ranks, None))
    frame = dict(energy=energy, share=share, weak=case.ctx.weak, cap=case.cap)
    choices = generation["picks"]
    choices["offline_truth"] = source.select(frame, (labels[None], case.prefix[None], controls[None]))
    rates = {}
    for name, (choice, status, _) in choices.items():
        rate, bits = controls[2], None
        if choice is not None:
            rate, bits, _ = source.prior.groups.score(case, wire, packed, ranks, choice)
            np.testing.assert_allclose(rate, case.prefix + share * labels[choice, np.arange(len(choice))].mean(0),
                                       atol=4e-7, rtol=0)
            assert bits <= case.target["emitted_wave_bits"]
            if name == "offline_truth":
                assert source.ranked.ceiling.protected(rate, controls, case.ctx.weak)
        rates[name] = dict(rate=rate.tolist(), bits=bits, status=status,
                           choice=None if choice is None else choice.tolist())
    row = dict(seed=seed, group=group, weak=case.ctx.weak, risk=case.risk, budget=case.target,
               controls=controls.tolist(), rates=rates, states=generation["states"], seconds=seconds)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The receiver-guard experiment differs from its receipt.")
    write_json(stamp, proof)
    tasks = jobs()
    pending = [j for j in tasks if not j[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 4 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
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
    assert len(rows) == len({r["seed"] for r in rows})
    old = experiment.field.trajectory.evaluation
    compare = ladder.physical.design.compare
    cut = ladder.experiment.check_lock()["threshold"]
    combined = {}
    for geo in ("regular", "shift"):
        full = [r for r in rows if r["group"].startswith(geo)]
        combined[geo] = {}
        groups = {"all": full, "high": [r for r in full if r["risk"] >= cut[geo]]}
        for scope, panel in groups.items():
            refs = np.asarray([r["controls"] for r in panel])
            weak = np.asarray([r["weak"] for r in panel])
            peers = np.arange(refs.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            table = {}
            for label in ARMS:
                rates = np.asarray([r["rates"][label]["rate"] for r in panel])
                harm = (rates[:, None] + old.EPSILON < .9 * refs) & peers[:, None]
                misses = harm.any(2).sum(0)
                pairs = {key: compare(rates, refs[:, j], weak, draws) for j, key in enumerate(old.NAMES)}
                passed = all(q["relative"]["value"] >= .20 and q["tail"]["value"] >= .30
                             and q["tail"]["ci95"][0] > 0 and q["mean"]["ci95"][0] >= -.02
                             and misses[i] == 0 for i, q in enumerate(pairs.values()))
                table[label] = dict(pairs=pairs, misses=int(harm.any((1, 2)).sum()), passed=passed,
                                    fallback=sum(r["rates"][label]["choice"] is None for r in panel))
                ref = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                print(geo, scope, label, ref, round(100 * pairs[ref]["relative"]["value"], 3),
                      table[label]["misses"], flush=True)
            combined[geo][scope] = dict(n=len(panel), methods=table)
    write_json(ROOT / "receiver_guard.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                  results=combined))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        row = trial((*jobs()[0][:-1], None))
        print(row["seed"], row["states"], row["rates"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
