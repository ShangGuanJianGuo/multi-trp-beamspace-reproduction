"""Evaluate the same physical action pool with cross-fitted user-rate corrections."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import calibration_data as data
import rate_residual as residual
from decision import select
from study import file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parent
NAMES = data.history.CONTROLS
EPSILON = data.ranked.ceiling.EPSILON


def received(row, choice):
    if choice is None:
        return row["received_controls"][2]
    bands = np.arange(len(choice))
    power = row["energy"][choice, bands]
    assert np.all(power.sum(0) <= row["cap"] + 8e-8) and (power <= 1 + 2e-8).all()
    units = row["received"][choice, bands]
    return row["received_prefix"] + float(row["share"]) * units.mean(0)


def folds(rows):
    rng = np.random.default_rng(450641)
    split = np.empty(len(rows), dtype=int)
    for group in sorted({str(row["group"]) for row in rows}):
        eligible = [j for j, row in enumerate(rows) if str(row["group"]) == group]
        ordered = rng.permutation(eligible)
        split[ordered] = np.arange(len(ordered)) % 4
    return split


def causal_picks(frame, model, margin):
    collective = residual.apply(frame, model, False)
    expert = residual.apply(frame, model, True)
    raw = frame["forecast"], frame["prefix"], frame["controls"]
    arms = (("raw", raw, (0., 0.)), ("pooled_residual", collective, (0., 0.)),
            ("rank_experts", expert, (0., 0.)), ("rank_experts_reserved", expert, margin))
    return {name: select(frame, values, side) for name, values, side in arms}


def trial(row, model, margin):
    allowed = ("forecast", "prefix", "controls", "rank", "weak", "cap", "share", "energy")
    frame = {key: row[key] for key in allowed}
    choices = causal_picks(frame, model, margin)
    whole = row["received_controls"]
    weak = int(row["weak"])
    actual = row["received"][None], row["received_prefix"][None], whole[None]
    choices["same_bank_truth"] = select(frame, actual)
    picks = {}
    for name, (choice, status, dual) in choices.items():
        rate = received(row, choice)
        fallback = 2 if choice is None else None
        if name == "same_bank_truth":
            check = data.ranked.ceiling.protected
            if choice is not None:
                assert check(rate, whole, weak)
            for idx in (0, 2):
                valid = check(whole[idx], whole, weak)
                if valid and (not check(rate, whole, weak) or whole[idx, weak] > rate[weak]):
                    choice, rate, fallback = None, whole[idx], idx
        picks[name] = dict(rate=rate.tolist(), choice=None if choice is None else choice.tolist(),
                           fallback_reference=fallback, selection_status=status, dual=dual,
                           protected=data.ranked.ceiling.protected(rate, whole, weak))
    return picks


def solve_window(item):
    row, fold, model, margin = item
    outcome = trial(row, model, margin)
    return dict(seed=int(row["seed"]), group=str(row["group"]), weak=int(row["weak"]),
                risk=float(row["risk"]), fold=fold, controls=row["received_controls"].tolist(),
                scores=outcome)


def evaluate(workers=1):
    rows = data.read_rows()
    split = folds(rows)
    jobs, fit_log = [], {}
    for f in range(4):
        train = [r for r, k in zip(rows, split) if k not in (f, (f + 1) % 4)]
        calibration = [r for r, k in zip(rows, split) if k == (f + 1) % 4]
        testing = [r for r, k in zip(rows, split) if k == f]
        model = residual.fit(train)
        margin = residual.reserve(calibration, model)
        ids = [[int(r["seed"]) for r in group] for group in (train, calibration, testing)]
        assert sum(map(len, ids)) == len(set(sum(ids, []))) == len(rows)
        fit_log[str(f)] = dict(training=ids[0], calibration=ids[1], test=ids[2],
                               reserves=margin.tolist(), model={k: (v.tolist() if isinstance(v, np.ndarray)
                                                                   else {str(q): b.tolist() for q, b in v.items()})
                                                                 for k, v in model.items()})
        jobs.extend((row, f, model, margin) for row in testing)
        print("fold", f, "fit, reserve, test", len(train), len(calibration), len(testing), margin.tolist(), flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            observed = []
            for i, window in enumerate(executor.map(solve_window, jobs), 1):
                if i == 1 or i % 16 == 0 or i == len(jobs):
                    print("evaluated", i, len(jobs), window["seed"], flush=True)
                observed.append(window)
    else:
        observed = list(map(solve_window, jobs))
    assert len({r["seed"] for r in observed}) == len(rows)
    observed.sort(key=lambda r: r["seed"])
    cuts = data.ladder.experiment.check_lock()["threshold"]
    reports = {}
    for geo in ("regular", "shift"):
        cohort = [r for r in observed if r["group"].startswith(geo)]
        reports[geo] = {}
        for scope, panel in (("all", cohort), ("high", [r for r in cohort if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = data.ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            group = np.asarray([r["controls"] for r in panel])
            peers = np.arange(group.shape[-1])[None] != weak[:, None]
            out = {}
            for key in panel[0]["scores"]:
                rate = np.asarray([r["scores"][key]["rate"] for r in panel])
                misses = {k: int(((rate + EPSILON < .9 * group[:, j]) & peers).any(1).sum())
                          for j, k in enumerate(NAMES)}
                compare = {key: data.ladder.physical.design.compare(rate, group[:, j], weak, draws)
                           for j, key in enumerate(NAMES)}
                passes = all(z["relative"]["value"] >= .20 and z["tail"]["value"] >= .30
                             and z["tail"]["ci95"][0] > 0 and z["mean"]["ci95"][0] >= -.02
                             and misses[k] == 0 for k, z in compare.items())
                joint = int(((rate + EPSILON < .9 * group.max(1)) & peers).any(1).sum())
                fallback = sum(r["scores"][key]["choice"] is None for r in panel)
                status = [r["scores"][key]["selection_status"] for r in panel]
                out[key] = dict(pairs=compare, misses=misses, joint_peer_misses=joint, fallbacks=fallback,
                                protected_windows=sum(r["scores"][key]["protected"] for r in panel),
                                statuses={str(k): status.count(k) for k in set(status)},
                                passes_all=passes and
                                (key != "same_bank_truth" or all(r["scores"][key]["protected"] for r in panel)))
                print(geo, scope, key, round(compare["matched_history8"]["relative"]["value"] * 100, 3),
                      joint, fallback, flush=True)
            reports[geo][scope] = dict(n=len(panel), methods=out)
    sources = dict(corpus=data.identity(), manifest=file_hash(data.DATA / "manifest.json"),
                   evaluator=file_hash(Path(__file__)), model=file_hash(ROOT / "rate_residual.py"))
    write_json(ROOT / "outcomes.json", dict(sources=sources, rows=observed))
    write_json(ROOT / "results.json", dict(sources=sources, folds=fit_log, results=reports))


def verify(upstream):
    manifest = data.DATA / "manifest.json"
    observed = read_json(ROOT / "outcomes.json")
    sources = observed["sources"]
    assert sources["manifest"] == file_hash(manifest)
    assert sources["corpus"] == data.identity() and sources["evaluator"] == file_hash(Path(__file__))
    stored = {int(r["seed"]): r for r in observed["rows"]}
    records = {int(r["seed"]): r for r in data.read_rows()}
    sample = (1400000, 1400100, 1401000, 1401040)
    data.ladder.experiment.init(upstream)
    confirmations = []
    for item in data.roster():
        seed = item[0]
        if seed not in sample:
            continue
        case = data.ladder.setup((*item[:4], None))
        archive = data.prior.extended_archive(case)
        bank, prediction, prefix, reference = data.candidate_frame(case, archive)
        raw = data.ranked.realized(case, bank)
        for actual, key in ((prediction, "forecast"), (prefix, "prefix"), (reference, "controls"),
                            (raw, "received"), (bank[4], "rank")):
            np.testing.assert_allclose(actual, records[seed][key], atol=4e-7, rtol=0)
        arms = []
        for name, expected in stored[seed]["scores"].items():
            if expected["choice"] is None:
                rate = records[seed]["received_controls"][expected["fallback_reference"]]
            else:
                choice = np.asarray(expected["choice"])
                data.assert_emitted(case, bank, raw, choice)
                rate = received(records[seed], choice)
            np.testing.assert_allclose(rate, expected["rate"], atol=4e-7, rtol=0)
            arms.append(name)
        confirmations.append(dict(seed=seed, arms=arms))
        print("verified physical selected actions", seed, arms, flush=True)
    assert {r["seed"] for r in confirmations} == set(sample)
    write_json(ROOT / "packet_audit.json", dict(sources=sources,
               outcomes=file_hash(ROOT / "outcomes.json"), windows=confirmations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("evaluate", "verify"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.workers)
    else:
        verify(args.upstream)
