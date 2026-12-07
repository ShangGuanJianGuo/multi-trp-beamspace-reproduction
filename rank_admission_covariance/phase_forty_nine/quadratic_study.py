"""Whole-window WMMSE refinement on the sealed Phase 45 action choices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "phase_forty_six"
sys.path.insert(0, str(ROOT.parent / "phase_forty_five"))
import calibration_data as source
import calibrated_selection as selection
from projected_csi import permitted
from rate_constrained import evaluate as model_rate
from study import file_hash, read_json, write_json
from window_mmse import RateBound, check, expand, fit_modes, power, solve_bound

ladder = source.ladder
DATA = ROOT / "development"
CONTROLS = selection.NAMES
EPS = selection.EPSILON


def identity():
    return dict(corpus=source.identity(), manifest=file_hash(source.DATA / "manifest.json"),
                choices=file_hash(source.ROOT / "outcomes.json"), prior=file_hash(PARENT / "results.json"),
                prior_rows=file_hash(PARENT / "development" / "manifest.json"), source=file_hash(Path(__file__)),
                solver=file_hash(ROOT / "window_mmse.py"), protocol=file_hash(ROOT / "protocol.json"))


def all_rbs(forecasts, context):
    rb = context.blocks
    return [ladder.phy.flat_channel(h[2:8, rb].swapaxes(0, 1).reshape(len(rb), -1, *h.shape[-4:]))
            for h in forecasts]


def optimize(case, banks, wave, ranks, predicted, comparisons, measure=None, actual=None):
    weak = case.ctx.weak
    users = ranks.shape[-1]
    peers = np.arange(users) != weak
    rank_mask = (np.arange(2) < ranks[..., None]).reshape(len(ranks), -1)
    allowed = permitted(case.ctx, case.modes) & rank_mask[:, None, None, :]
    original = wave.shape
    beam, active, model, indices, ownership = fit_modes(case, banks, wave, allowed)
    cap = case.cap
    share = 6 * case.post / 8
    values = np.full(model.shape[1:3], share)
    floor = .9 * comparisons[:, :, peers].max(1)
    minimum = comparisons.mean(2).max(1) - .02
    offset = predicted - model_rate(model, values, beam)
    best = predicted
    dual = None
    steps = 0

    def feasible(rate):
        return (rate[:, peers] >= floor - 2e-7).all() and (rate.mean(1) >= minimum - 2e-7).all()

    if not feasible(best):
        return wave, actual, 0
    for _ in range(12):
        objective = (best[:, weak] < best[:, weak].min() + .03).astype(float)
        objective /= objective.sum()
        bound = RateBound(model, beam, share)
        candidate, dual = solve_bound(bound, beam, active, ownership, weak, floor - offset[:, peers],
                                      minimum - offset.mean(1), cap, objective, .02, dual)
        for scale in (1., .5, .25, .125, .0625):
            proposed = beam + scale * (candidate - beam)
            fit = model_rate(model, values, proposed)
            next_score = fit + offset
            if not feasible(next_score) or next_score[:, weak].min() <= best[:, weak].min() + 1e-7:
                continue
            if measure is not None:
                acquired = measure(expand(proposed, original, indices))
                if not feasible(acquired[None]) or acquired[weak] <= actual[weak] + 1e-8:
                    continue
                actual = acquired
                offset = actual[None] - fit
                next_score = actual[None]
            beam, best = proposed, next_score
            steps += 1
            break
        else:
            break
    mass = power(beam, ownership)
    assert (mass <= 1 + 2e-7).all() and (mass.sum(0) <= cap + 2e-7).all()
    assert (beam[~active] == 0).all()
    return expand(beam, original, indices), actual, steps


def physical(case, bank, record, controls):
    selection = record["choice"]
    if selection is None:
        actual = controls[record["fallback_reference"]]
    else:
        actual, _, _ = source.prior.received(case, bank, np.asarray(selection), controls[2])
    np.testing.assert_allclose(actual, record["rate"], rtol=0, atol=4e-7)
    return actual


def trial(job):
    item, frozen, previous, output = job
    case = ladder.setup((*item[:4], None))
    archive = source.prior.extended_archive(case)
    bank, forecast, before, refs = source.candidate_frame(case, archive)
    with np.load(item[-1], allow_pickle=False) as ledger:
        for value, key in ((forecast, "forecast"), (before, "prefix"), (refs, "controls"), (bank[4], "rank")):
            np.testing.assert_allclose(value, ledger[key], rtol=0, atol=4e-7)
    scores = {}
    controls = np.asarray(frozen["controls"])
    check_guard = source.ranked.ceiling.protected
    for name in ("raw", "same_bank_truth"):
        record = frozen["scores"][name]
        selected = record["choice"]
        initial = physical(case, bank, record, controls)
        final, steps, seconds = initial, 0, 0.
        if selected is not None:
            wave, ranks = source.power.fields(case, bank, np.asarray(selected))

            def receive(coordinates):
                return source.power.transmit_power(case, coordinates, ranks, bank[1])[0]

            start = perf_counter()
            if name == "raw":
                predictions = before + (6 * case.post / 8) * forecast[:, selected, np.arange(len(selected))].mean(1)
                changed, _, steps = optimize(case, bank[0], wave, ranks, predictions, refs)
                seconds = perf_counter() - start
                if steps:
                    final = receive(changed)
            else:
                actual_channels = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
                _, final, steps = optimize(case, all_rbs([actual_channels], case.ctx), wave, ranks, initial[None],
                                           controls[None], measure=receive, actual=initial)
                seconds = perf_counter() - start
                assert check_guard(final, controls, case.ctx.weak)
        scores[name] = dict(rate=final.tolist(), initial=initial.tolist(), steps=steps, seconds=seconds)
    row = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=frozen["risk"],
               controls=frozen["controls"], scores=scores, previous=previous["scores"])
    if output is not None:
        write_json(output, row)
    return row


def jobs():
    parent_scores = read_json(source.ROOT / "outcomes.json")
    assert parent_scores["sources"]["manifest"] == file_hash(source.DATA / "manifest.json")
    choices = {row["seed"]: row for row in parent_scores["rows"]}
    manifest = read_json(PARENT / "development" / "manifest.json")
    items = []
    for item in source.roster():
        seed = item[0]
        filename = f"{seed}.json"
        previous = PARENT / "development" / filename
        assert manifest[filename] == file_hash(previous)
        items.append((item, choices[seed], read_json(previous), DATA / filename))
    return items


def collect(upstream, workers):
    source.read_rows()
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The WMMSE trial changed after reservation.")
    write_json(stamp, proof)
    items = jobs()
    pending = [job for job in items if not job[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for n, row in enumerate(pool.map(trial, pending), 1):
                if n == 1 or n % 16 == 0 or n == len(pending):
                    print(n, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {job[-1].name: file_hash(job[-1]) for job in items})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for item, _, _, path in jobs():
        assert manifest[path.name] == file_hash(path)
        row = read_json(path)
        assert (row["seed"], row["group"]) == item[:2]
        rows.append(row)
    cuts = ladder.experiment.check_lock()["threshold"]
    compare = ladder.physical.design.compare
    results = {}
    for geo in ("regular", "shift"):
        full = [r for r in rows if r["group"].startswith(geo)]
        results[geo] = {}
        for scope, panel in (("all", full), ("high", [r for r in full if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            control = np.asarray([r["controls"] for r in panel])
            peers = np.arange(control.shape[-1])[None] != weak[:, None]
            boot = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            table = {}
            for name in ("raw", "same_bank_truth"):
                arm = [r["scores"][name] for r in panel]
                physical = np.asarray([s["rate"] for s in arm])
                initial = np.asarray([s["initial"] for s in arm])
                previous = np.asarray([r["previous"][name]["rate"] for r in panel])
                pairs = {k: compare(physical, control[:, j], weak, boot) for j, k in enumerate(CONTROLS)}
                violation = (physical[:, None] + EPS < .9 * control) & peers[:, None]
                misses = dict(zip(CONTROLS, violation.any(2).sum(0).astype(int).tolist()))
                full_gate = all(v["relative"]["value"] >= .20 and v["tail"]["value"] >= .30 and
                                v["tail"]["ci95"][0] > 0 and v["mean"]["ci95"][0] >= -.02 and misses[k] == 0
                                for k, v in pairs.items())
                table[name] = dict(pairs=pairs, misses=misses, joint_misses=int(violation.any((1, 2)).sum()),
                                   vs_anchor=compare(physical, initial, weak, boot),
                                   vs_local=compare(physical, previous, weak, boot),
                                   revised=sum(s["steps"] > 0 for s in arm),
                                   median_seconds=float(np.median([s["seconds"] for s in arm])), passed=full_gate)
                point = pairs["matched_history8"]["relative"]["value"]
                print(geo, scope, name, round(100 * point, 3), table[name]["joint_misses"], flush=True)
            results[geo][scope] = dict(n=len(panel), methods=table)
    write_json(ROOT / "results.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "smoke":
        check()
        ladder.experiment.init(args.upstream)
        for a, b, c, _ in jobs()[::64]:
            row = trial((a, b, c, None))
            print(row["seed"], row["scores"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
