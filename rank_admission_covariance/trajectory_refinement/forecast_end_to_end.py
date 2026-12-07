"""Measure the downstream effect of the frozen effective-field prediction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import field_forecast as field
from retained_history import extended_archive
from refinement_path import refine_path
from projected_csi import transmit
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_fifty_two"))
from probe_study import bank_from_observation


DATA = ROOT / "forecast_end_to_end_development"
PROTOCOL = ROOT / "forecast_end_to_end_protocol.json"
FIT = ROOT / "field_forecast.json"
source, ladder = field.source, field.ladder
read_json, write_json, file_hash = field.read_json, field.write_json, field.file_hash
GUARDS = {"nominal": (0., 0.), "guarded": (.20, .02)}
ARMS = tuple(f"{method}_{margin}" for method in ("coherent", "fused") for margin in GUARDS)


def identity():
    fitted = read_json(FIT)
    assert fitted["source"] == field.identity()
    assert fitted["manifest"] == file_hash(field.DATA / "manifest.json")
    return dict(fit=file_hash(FIT), source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                bank_source=file_hash(Path(sys.modules["probe_study"].__file__)))


def jobs():
    fitted = np.asarray(read_json(FIT)["weights"])
    return [(seed, group, fitted, DATA / path.name)
            for seed, group, split, path in field.roster() if split == "validation"]


def propose(case, archive, forecasts):
    observed = source.observed(case, archive)
    current, prefix, refs = source.prior.expected_controls(observed, case.history, archive, forecasts)
    bank, table, frame = bank_from_observation(current, forecasts, prefix, refs)
    modes, wire = current.modes, bank[1]
    bands = np.arange(len(current.ctx.blocks))
    outputs = {}
    for name, guard in GUARDS.items():
        limit = field.trajectory.parent.guarded_references(refs, current.ctx.weak, guard)
        choice, status, _ = source.select(frame, (table, prefix, limit))
        if choice is None:
            outputs[name] = None
            continue
        wave, rank = source.power.fields(current, bank, choice)
        nominal = prefix + frame["share"] * table[:, choice, bands].mean(1)
        path, accepted, _ = refine_path(current, bank[0], wave, rank, nominal, limit)
        occupied = transmit(path[accepted][0], modes)
        packed = ladder.compact_coefficients(occupied, modes).astype("<c8")
        start = 0
        for span in wire:
            end = start + span.shape[-1]
            block = packed[..., start:end, :]
            block *= np.linalg.norm(block, axis=-2, keepdims=True) >= 1e-12
            start = end
        outputs[name] = (wire, packed, rank, accepted, status)
    return outputs


def trial(job):
    seed, group, weights, out = job
    case = setup(seed, group)
    archive = extended_archive(case)
    estimates = field.predictors(case, archive)
    merged = field.blend(case, estimates, weights)
    forecasts = estimates[:2]
    revised = forecasts.copy()
    revised[:, 2:] += (merged[2:] - forecasts[:, 2:].mean(0))[None]
    np.testing.assert_allclose(revised[1] - revised[0], forecasts[1] - forecasts[0], atol=3e-13, rtol=1e-13)
    # Both algorithms generate every proposal before measuring controls or candidate labels.
    options, elapsed = {}, {}
    for label, hypotheses in (("coherent", forecasts), ("fused", revised)):
        start = perf_counter()
        options[label] = propose(case, archive, hypotheses)
        elapsed[label] = perf_counter() - start
    controls = emitted_references(case, archive)
    result = {}
    for method, proposals in options.items():
        for arm, selected in proposals.items():
            if selected is None:
                rate, bits, steps, status = controls[2], None, 0, None
            else:
                wire, packed, ranks, steps, status = selected
                picks = np.zeros(len(case.ctx.blocks), dtype=int)
                rate, bits, _ = source.prior.groups.score(case, wire, packed[None], ranks[None], picks)
                assert bits <= case.target["emitted_wave_bits"]
            result[f"{method}_{arm}"] = dict(rate=rate.tolist(), bits=bits, steps=steps,
                                              fallback=selected is None, status=status)
    row = dict(seed=seed, group=group, weak=case.ctx.weak, risk=case.risk, controls=controls.tolist(),
               choices=result, budget=case.target, seconds=elapsed)
    if out is not None:
        write_json(out, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The forecast policy differs from its reserved run.")
    write_json(stamp, proof)
    schedule = jobs()
    todo = [j for j in schedule if not j[-1].exists()]
    if todo:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, todo), 1):
                if i == 1 or i % 4 == 0 or i == len(todo):
                    print(i, len(todo), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {j[-1].name: file_hash(j[-1]) for j in schedule})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    data = []
    for seed, group, _, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        data.append(row)
    assert len(data) == len({z["seed"] for z in data}) == len(manifest)
    evaluate = field.trajectory.evaluation
    compare = ladder.physical.design.compare
    cut = ladder.experiment.check_lock()["threshold"]
    report = {}
    for group in ("regular", "shift"):
        rows = [z for z in data if z["group"].startswith(group)]
        report[group] = {}
        for cohort, panel in (("all", rows), ("high", [z for z in rows if z["risk"] >= cut[group]])):
            weak = np.asarray([z["weak"] for z in panel])
            refs = np.asarray([z["controls"] for z in panel])
            peers = np.arange(refs.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([z["group"] for z in panel]),
                                                            8000, 3529451)
            labels = {name: np.asarray([z["choices"][name]["rate"] for z in panel]) for name in ARMS}
            methods = {}
            for name, values in labels.items():
                pairs = {key: compare(values, refs[:, j], weak, draws) for j, key in enumerate(evaluate.NAMES)}
                violations = (values[:, None] + evaluate.EPSILON < .9 * refs) & peers[:, None]
                misses = violations.any(2).sum(0)
                passed = all(p["relative"]["value"] >= .20 and p["tail"]["value"] >= .30
                             and p["tail"]["ci95"][0] > 0 and p["mean"]["ci95"][0] >= -.02
                             and misses[i] == 0 for i, p in enumerate(pairs.values()))
                methods[name] = dict(pairs=pairs, missed=int(violations.any((1, 2)).sum()), passed=passed,
                                     fallback=sum(z["choices"][name]["fallback"] for z in panel))
                ref = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                print(group, cohort, name, ref, round(100 * pairs[ref]["relative"]["value"], 3),
                      methods[name]["missed"], flush=True)
            paired = {name: compare(labels["fused_" + name], labels["coherent_" + name], weak, draws)
                      for name in GUARDS}
            report[group][cohort] = dict(n=len(panel), methods=methods, forecast_effect=paired)
    write_json(ROOT / "forecast_end_to_end.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                       results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        row = trial((*jobs()[0][:-1], None))
        print(row["seed"], row["budget"], row["choices"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
