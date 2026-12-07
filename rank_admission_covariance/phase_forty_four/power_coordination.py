"""Replay masked directions with a single coherent layer power across all TRPs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty_three"))
import joint_group_study as prior
from projected_csi import transmit
from stream_scale import PowerModel, optimize
from study import file_hash, read_json, write_json

history = prior.history
ranked = prior.ranked
ladder = prior.ladder
earlier = prior.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=prior.identity(), manifest=file_hash(prior.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), optimizer=file_hash(ROOT / "stream_scale.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in prior.roster()]


def fields(case, bank, chosen):
    idx = np.arange(len(case.ctx.blocks))
    wave = bank[3][chosen, idx]
    return ladder.coordinates(wave, case.modes), bank[4][chosen, idx]


def transmit_power(case, coordinates, rank, wire):
    shapes = transmit(coordinates, case.modes)
    packed = ladder.compact_coefficients(shapes, case.modes).astype("<c8")
    picks = np.zeros(len(case.ctx.blocks), dtype=int)
    return prior.groups.score(case, wire, packed[None], rank[None], picks)


def choose_causal_power(case, bank, pick, fallback):
    if pick is None:
        return dict(rate=fallback.tolist(), changed=False, status=None, transmitted_bits=None)
    anchor, ranks = fields(case, bank, pick)
    model, power, status = optimize(anchor, bank[0], case.cap, 6 * case.post / 8, case.ctx.weak)
    if np.array_equal(power, model.initial):
        rate, bits, _ = prior.received(case, bank, pick, fallback)
        return dict(rate=rate.tolist(), changed=False, status=status, transmitted_bits=bits)
    rate, bits, _ = transmit_power(case, model.wave(power), ranks, bank[1])
    return dict(rate=rate.tolist(), changed=True, status=status, transmitted_bits=bits)


def power_diagnostic(case, bank, controls, baseline, actual):
    weak = case.ctx.weak
    bands = np.arange(len(case.ctx.blocks))
    share = 6 * case.post / 8
    effect = actual * share / len(bands)
    pick, status, _ = history.four.certified_selection.choose(effect, ladder.energy(bank[3]), case.prefix,
                                                              weak, case.cap, controls)
    if pick is None:
        return dict(rate=baseline["rate"], changed=False, status=status, protected=baseline["protected"])
    anchor, ranks = fields(case, bank, pick)
    measured, _, _ = prior.received(case, bank, pick, controls[2])
    np.testing.assert_allclose(measured, case.prefix + effect[pick, bands].sum(0), atol=4e-7, rtol=0)
    assert ranked.ceiling.protected(measured, controls, weak)
    exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    model, p, exit_status = optimize(anchor, earlier.flatten([exact], 2, 8, case.ctx),
                                     case.cap, share, weak, measured, controls)
    result = np.asarray(baseline["rate"])
    changed = False
    if not np.array_equal(p, model.initial):
        for fraction in (1., .75, .5, .25):
            trial = model.initial + fraction * (p - model.initial)
            rates, _, _ = transmit_power(case, model.wave(trial), ranks, bank[1])
            if ranked.ceiling.protected(rates, controls, weak) and rates[weak] > result[weak] + 1e-8:
                result, changed = rates, True
    return dict(rate=result.tolist(), changed=changed, status=exit_status,
                protected=ranked.ceiling.protected(result, controls, weak))


def trial(item):
    source, output = item[-2:]
    case = ladder.setup((*item[:4], None))
    archive = prior.extended_archive(case)
    bank, picked = prior.causal(case, case.history, archive)
    parent = read_json(source)
    control = np.stack([parent["controls"][key] for key in history.CONTROLS])
    scores = {key: parent["scores"][key] for key in ("group_truth", "whole_window_truth_design")}
    replay = {}
    for k in ("group", "group_guard"):
        rate, bits, muted = prior.received(case, bank, picked[k], control[2])
        replay[k] = float(np.max(np.abs(rate - parent["scores"][k]["rate"])))
        scores[k] = dict(rate=rate.tolist(), transmitted_bits=bits, muted_bands=muted)
        scores[f"{k}_power"] = choose_causal_power(case, bank, picked[k], control[2])
    actual = ranked.realized(case, bank)
    scores["power_truth"] = power_diagnostic(case, bank, control, scores["group_truth"], actual)
    row = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=case.risk,
               controls=parent["controls"], budget=parent["budget"], scores=scores, replay=replay)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    prior.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The continuous-coordination study changed after reservation.")
    write_json(stamp, proof)
    jobs = roster()
    pending = [job for job in jobs if not job[-1].exists()]
    if pending:
        since = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for index, row in enumerate(pool.map(trial, pending), 1):
                if index == 1 or index % 16 == 0 or index == len(pending):
                    print(index, len(pending), row["seed"], round(perf_counter() - since, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in jobs})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, *_, path in roster():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    cut = ladder.experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular", "shift"):
        cohort = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for label, panel in (("all", cohort), ("high", [r for r in cohort if r["risk"] >= cut[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            peer = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            available = {k: np.asarray([r["controls"][k] for r in panel]) for k in history.CONTROLS}
            rates = {k: np.asarray([r["scores"][k]["rate"] for r in panel]) for k in panel[0]["scores"]}
            reference = {**available, **{k: rates[k] for k in ("group", "group_guard", "group_truth")}}
            assessment = {}
            for name, actual in rates.items():
                comparisons = {k: ladder.physical.design.compare(actual, v, weak, draws)
                               for k, v in reference.items() if name != k}
                misses = {k: int(((actual + 4e-7 < .9 * v) & peer).any(1).sum()) for k, v in available.items()}
                passed = all(z["relative"]["value"] >= .20 and z["tail"]["value"] >= .3
                             and z["tail"]["ci95"][0] > 0 and z["mean"]["ci95"][0] >= -.02
                             and misses[k] == 0 for k, z in comparisons.items() if k in available)
                adjusted = sum(r["scores"][name].get("changed", False) for r in panel)
                assessment[name] = dict(pairs=comparisons, peer_misses=misses, passes_all_controls=passed,
                                        adjusted_windows=adjusted)
                print(geo, label, name, {k: round(v["relative"]["value"] * 100, 3)
                                        for k, v in comparisons.items() if k in available}, misses, adjusted, flush=True)
            replay = {k: dict(differences=sum(r["replay"][k] > 4e-7 for r in panel),
                              maximum=max(r["replay"][k] for r in panel))
                      for k in ("group", "group_guard")}
            result[geo][label] = dict(n=len(panel), methods=assessment, replay=replay)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=result))


def gradient_check():
    rng = np.random.default_rng(22642)
    shape = (2, 2, 3, 8)
    anchor = .06 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    anchor[1, ..., :2] = 0
    channel = .3 * (rng.normal(size=(2, 4, 8, 6)) + 1j * rng.normal(size=(2, 4, 8, 6)))
    model = PowerModel(anchor, [channel], np.asarray([1., 1.]), .73)
    point = model.initial
    step = rng.normal(size=point.shape) * .01
    estimate, derivative = model.evaluate(point)
    hi, _ = model.evaluate(point + step * 1e-4)
    lo, _ = model.evaluate(point - step * 1e-4)
    np.testing.assert_allclose((hi - lo) / (2e-4), derivative @ step, atol=1e-9, rtol=1e-6)
    np.testing.assert_allclose(model.wave(point), anchor, atol=1e-15)
    fixed = (abs(anchor) ** 2).sum(axis=(2, 3))
    np.testing.assert_allclose(model.station @ point, np.r_[fixed.ravel(), fixed.sum(0)], atol=1e-14)
    print("Power and differential verified", estimate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        gradient_check()
        ladder.experiment.init(args.upstream)
        for job in roster()[::64]:
            row = trial((*job[:-1], None))
            print(row["seed"], {k: v for k, v in row["scores"].items() if "power" in k}, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
