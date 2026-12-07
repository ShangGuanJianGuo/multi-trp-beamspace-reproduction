"""Evaluate a selector trained on the actual candidate/reference service differences."""

from pathlib import Path

import numpy as np

import guard_frontier as frontier
from calibrated_selection import EPSILON, NAMES, folds
from rate_residual import fit_blocks
from study import file_hash, write_json

ROOT = Path(__file__).resolve().parent
ladder = frontier.ladder
ARMS = ("unreserved_wmmse", "nominal_guard", "paired_fit", "paired_reserved", "frontier_truth")


def margins(rates, controls, peers):
    peer_level = .9 * controls.max(-2)[..., peers]
    net_level = controls.mean(-1).max(-1) - .02
    return np.concatenate((rates[..., peers] - peer_level,
                           (rates.mean(-1) - net_level)[..., None]), axis=-1)


def make_row(row):
    ids, active = zip(*[(i, c) for i, c in enumerate(row["candidates"]) if c is not None])
    assert ids[-2:] == (len(frontier.PROFILES), len(frontier.PROFILES) + 1)
    weak = row["weak"]
    forecast = np.asarray([r["forecast"] for r in active])
    modeled_controls = np.asarray(row["forecast_refs"])
    controls = np.asarray(row["controls"])
    actual = np.asarray([r["rate"] for r in active])
    peer = np.arange(len(actual[0])) != weak
    predicted = margins(forecast, modeled_controls, peer)
    target = margins(actual, controls, peer)
    weakest = forecast[..., weak].min(-1)
    minimum = predicted.min(1)
    dispersal = np.ptp(predicted, axis=1)
    high_reference = np.r_[.9 * modeled_controls.max((0, 1))[peer],
                           modeled_controls.mean(-1).max()]
    shape = minimum.shape
    features = np.stack((np.ones(shape), minimum / 2, dispersal / 2,
                         np.broadcast_to(high_reference / 10, shape),
                         np.broadcast_to(weakest[:, None] / 10, shape)), axis=-1)
    return dict(seed=row["seed"], group=row["group"], weak=weak, risk=row["risk"], ids=np.asarray(ids),
                controls=controls, actual=actual, features=features, predicted=minimum, target=target,
                weakest=weakest)


def fit(rows):
    groups = [[], []]
    for row in rows:
        error = row["target"] - row["predicted"]
        a = row["features"]
        groups[0].append((a[:, :-1].reshape(-1, a.shape[-1]), error[:, :-1].ravel()))
        groups[1].append((a[:, -1], error[:, -1]))
    return np.stack([fit_blocks(g) for g in groups])


def estimated(row, model):
    result = row["predicted"].copy()
    result[:, :-1] += row["features"][:, :-1] @ model[0]
    result[:, -1] += row["features"][:, -1] @ model[1]
    return result


def reserves(rows, model):
    gaps = [estimated(row, model) - row["target"] for row in rows]
    errors = np.asarray([(error[:, :-1].max(), error[:, -1].max()) for error in gaps])
    return np.maximum(np.quantile(errors, .90, axis=0, method="higher"), 0)


def choose(predicted, weak_score):
    feasible = np.flatnonzero((predicted >= -EPSILON).all(1))
    if len(feasible):
        return int(feasible[np.argmax(weak_score[feasible])])
    return len(weak_score) - 1


def evaluate_fold(row, model, reserve):
    corrected = estimated(row, model)
    budget = np.full(corrected.shape[-1], reserve[0])
    budget[-1] = reserve[1]
    weak = row["weak"]
    proposal = row["weakest"]
    raw = np.flatnonzero(row["ids"] == 0)
    choice = (int(raw[0]) if len(raw) else len(proposal) - 1,
              choose(row["predicted"], proposal),
              choose(corrected, proposal),
              choose(corrected - budget, proposal),
              choose(row["target"], row["actual"][:, weak]))
    decisions = {name: dict(option=int(row["ids"][idx]), rate=row["actual"][idx].tolist(),
                            protected=bool((row["target"][idx] >= -EPSILON).all()))
                 for name, idx in zip(ARMS, choice)}
    return dict(seed=row["seed"], group=row["group"], weak=weak, risk=row["risk"],
                controls=row["controls"].tolist(), decisions=decisions)


def summarize(rows):
    cut = ladder.experiment.check_lock()["threshold"]
    compare = ladder.physical.design.compare
    report = {}
    for geo in ("regular", "shift"):
        campaign = [r for r in rows if r["group"].startswith(geo)]
        report[geo] = {}
        for scope, panel in (("all", campaign), ("high", [r for r in campaign if r["risk"] >= cut[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            controls = np.asarray([r["controls"] for r in panel])
            peers = np.arange(controls.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(
                np.asarray([r["group"] for r in panel]), 8000, 3529451)
            outcomes = {}
            for name in ARMS:
                picks = [r["decisions"][name] for r in panel]
                rate = np.asarray([p["rate"] for p in picks])
                options = np.asarray([p["option"] for p in picks])
                pairs = {k: compare(rate, controls[:, j], weak, draws) for j, k in enumerate(NAMES)}
                violation = (rate[:, None] + EPSILON < .9 * controls) & peers[:, None]
                misses = dict(zip(NAMES, violation.any(2).sum(0).astype(int).tolist()))
                gate = all(v["relative"]["value"] >= .20 and v["tail"]["value"] >= .30 and
                           v["tail"]["ci95"][0] > 0 and v["mean"]["ci95"][0] >= -.02 and misses[k] == 0
                           for k, v in pairs.items())
                outcomes[name] = dict(pairs=pairs, peer_misses=misses, joint_misses=int(violation.any((1, 2)).sum()),
                                      passed=gate, protected=sum(p["protected"] for p in picks),
                                      option_histogram=np.bincount(options, minlength=7).tolist())
                print(geo, scope, name, round(100 * pairs["matched_history8"]["relative"]["value"], 3),
                      outcomes[name]["joint_misses"], flush=True)
            report[geo][scope] = dict(n=len(panel), methods=outcomes)
    return report


def evaluate():
    rows = [make_row(row) for row in frontier.read_rows()]
    split = folds(rows)
    scores = []
    log = {}
    for fold in range(4):
        reserve = (fold + 1) % 4
        train = [row for row, tag in zip(rows, split) if tag not in (fold, reserve)]
        cal = [row for row, tag in zip(rows, split) if tag == reserve]
        test = [row for row, tag in zip(rows, split) if tag == fold]
        ids = [list(r["seed"] for r in group) for group in (train, cal, test)]
        assert len({x for group in ids for x in group}) == len(rows) == sum(map(len, ids))
        model = fit(train)
        margin = reserves(cal, model)
        scores.extend(evaluate_fold(r, model, margin) for r in test)
        log[fold] = dict(train=ids[0], reserve=ids[1], test=ids[2], model=model.tolist(), margin=margin.tolist())
    assert len({r["seed"] for r in scores}) == len(rows)
    result = summarize(scores)
    source = dict(frontier=frontier.identity(), manifest=file_hash(frontier.DATA / "manifest.json"),
                  code=file_hash(Path(__file__)))
    write_json(ROOT / "outcomes.json", dict(source=source, rows=scores))
    write_json(ROOT / "results.json", dict(source=source, folds=log, results=result))


if __name__ == "__main__":
    evaluate()
