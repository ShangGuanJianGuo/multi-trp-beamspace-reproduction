"""Freeze forecast-only inputs and separately measured candidate-rate labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty_four"))
import power_coordination as power
from decision import select
from field_power import check, improve
from projected_csi import transmit
from study import file_hash, read_json, write_json

prior = power.prior
history = prior.history
ranked = prior.ranked
ladder = prior.ladder
earlier = prior.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=prior.identity(), parent_manifest=file_hash(prior.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), power=file_hash(ROOT / "field_power.py"),
                selector=file_hash(ROOT / "decision.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*r, DATA / f"{r[0]}.npz") for r in prior.roster()]


def observed(case, archive):
    names = ("ctx", "scale", "modes", "halves", "messages", "ref", "incumbents", "widths",
             "cap", "post", "prefix_weights")
    z = {k: getattr(case, k) for k in names}
    z["history"] = archive
    z["sample_0"] = SimpleNamespace(shape=case.sample_0.shape)
    z["prior"] = np.empty_like(case.prior)
    return SimpleNamespace(**z)


def candidate_frame(case, archive):
    """Generate the complete rate and power tables before loading any labels."""
    inputs = observed(case, archive)
    forecast, _ = history.four.predict(inputs, ladder)
    current, prefix, refs = prior.expected_controls(inputs, case.history, archive, forecast)
    bank = prior.waveform_library(current, forecast)
    model, wire, coefficients, waves, ranks, positive = bank
    share = 6 * case.post / 8
    shapes = np.stack([ladder.coordinates(w, case.modes) for w in waves])
    table = earlier.evaluate_rates(shapes, model, case.ctx)
    observed_power = dict(energy=ladder.energy(waves), cap=case.cap, weak=case.ctx.weak, share=share)
    selected = [select(observed_power, (table, prefix, base))[0] for base in (refs[:, 2:3], refs)]
    packed = []
    labels = []
    bands = np.arange(len(case.ctx.blocks))
    for chosen in selected:
        if chosen is None:
            chosen = np.zeros_like(bands)
        anchor, rank = shapes[chosen, bands], ranks[chosen, bands]
        tuned = improve(anchor, model, case.cap, share, case.ctx.weak)
        beam = transmit(tuned, case.modes)
        packed.append(ladder.compact_coefficients(beam, case.modes).astype("<c8"))
        labels.append(rank)
    extra = ladder.physical_wave(np.stack(packed), wire, case.cap)
    extra_table = earlier.evaluate_rates(np.stack([ladder.coordinates(w, case.modes) for w in extra]),
                                         model, case.ctx)
    merged = (model, wire, np.concatenate((coefficients, packed)), np.concatenate((waves, extra)),
              np.concatenate((ranks, labels)), positive)
    ladder.previous.check_waves(merged[3], merged[4], case.ctx)
    return merged, np.concatenate((table, extra_table), axis=1), prefix, refs


def assert_emitted(case, bank, actual, selected):
    received, _, _ = prior.groups.score(case, bank[1], bank[2], bank[4], selected)
    mass = ladder.energy(bank[3])
    bands = np.arange(len(case.ctx.blocks))
    expected = case.prefix + (6 * case.post / 8) * actual[selected, bands].mean(0)
    np.testing.assert_allclose(received, expected, rtol=0, atol=4e-7)
    assert (mass[selected, bands].sum(0) <= case.cap + 8e-8).all()


def trial(item, audit=False):
    source, output = item[-2:]
    case = ladder.setup((*item[:4], None))
    archive = prior.extended_archive(case)
    bank, forecast, prefix, controls = candidate_frame(case, archive)
    record = read_json(source)
    acquired = np.asarray([record["controls"][k] for k in history.CONTROLS])
    measured = ranked.realized(case, bank)
    mass = ladder.energy(bank[3])
    if audit:
        n = len(case.ctx.blocks)
        for index in (0, bank[-1], len(bank[3]) - 2, len(bank[3]) - 1):
            assert_emitted(case, bank, measured, np.full(n, index))
        where, status, _ = history.four.certified_selection.choose(
            measured * ((6 * case.post / 8) / n), mass, case.prefix, case.ctx.weak, case.cap, acquired)
        if where is not None:
            assert_emitted(case, bank, measured, where)
        print("physical audit", case.seed, len(measured), status, flush=True)
    column = dict(seed=np.asarray(case.seed), group=np.asarray(case.group), weak=np.asarray(case.ctx.weak),
                  risk=np.asarray(case.risk), forecast=forecast, prefix=prefix, controls=controls,
                  received=measured, received_prefix=case.prefix, received_controls=acquired,
                  energy=mass, rank=bank[4], cap=case.cap, share=np.asarray(6 * case.post / 8),
                  pilot=np.asarray(record["budget"]["pilot"]), feedback=np.asarray(record["budget"]["feedback"]),
                  basis=np.asarray(record["budget"]["basis"]), fronthaul=np.asarray(record["budget"]["fronthaul"]))
    assert np.isfinite(forecast).all() and np.isfinite(measured).all()
    if output is not None:
        interim = output.with_suffix(".part")
        with interim.open("wb") as open_file:
            np.savez_compressed(open_file, **column)
        interim.replace(output)
    return case.seed


def collect(upstream, workers):
    prior.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The calibration corpus changed after reservation.")
    write_json(stamp, proof)
    jobs = roster()
    pending = [job for job in jobs if not job[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, seed in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), seed, round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {file.name: file_hash(file) for *_, file in jobs})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, *_, file in roster():
        assert file_hash(file) == manifest[file.name]
        with np.load(file, allow_pickle=False) as built:
            record = {k: built[k] for k in built.files}
        assert int(record["seed"]) == seed and str(record["group"]) == group
        rows.append(record)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("model_check", "smoke", "collect"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "model_check":
        check()
    elif args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for job in roster()[::64]:
            trial((*job[:-1], None), audit=True)
    else:
        collect(args.upstream, args.workers)
