"""Test two predictive waveform banks and a receiver-consistent selector."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty_nine"))
import joint_path_study as previous
from receiver_selection import samples
from study import file_hash, read_json, write_json

ranked = previous.parent
ladder = ranked.ladder
earlier = ranked.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=previous.identity(), manifest=file_hash(previous.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), receiver=file_hash(ROOT / "receiver_selection.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in previous.roster()]


def joined(first, second):
    for a, b in zip(first[1], second[1]):
        np.testing.assert_array_equal(a, b)
    coefficients, waves, ranks = (np.concatenate((first[i], second[i])) for i in (2, 3, 4))
    return first[0], first[1], coefficients, waves, ranks, (len(first[3]), len(waves))


def select(case, table, bank, previous, control, n):
    picks = earlier.select_forecast([table[:, :n]], [bank[3][:n]], previous, [6 * case.post / 8],
                                  control, case.ctx.weak, case.cap)
    return None if picks is None else picks[0]


def trial(item):
    old_path, dest = item[-2:]
    before = read_json(old_path)
    case = ladder.setup((*item[:4], None))
    fields = {k: getattr(case, k) for k in ("history", "scale", "ctx", "modes", "halves", "messages")}
    fields["sample_0"] = SimpleNamespace(shape=case.sample_0.shape)
    fields["prior"] = np.empty_like(case.prior)
    received = SimpleNamespace(**fields)
    started = perf_counter()
    coherent, _ = previous.predict(received, ladder)
    legacy, _, _ = ranked.parent.predict(received, ladder)
    first = ranked.bank_physical(case, coherent)
    second = ranked.bank_physical(case, legacy)
    bank = joined(first, second)
    marks = bank[5]
    shapes = np.stack([ladder.coordinates(w, case.modes) for w in bank[3]])
    raw_nominal = earlier.evaluate_rates(shapes, bank[0], case.ctx)
    prefix, projected_reference = ranked.reference_forecasts(case, coherent)
    old_pick = select(case, raw_nominal, bank, prefix, projected_reference, marks[0])
    picks = {"union_nominal": select(case, raw_nominal, bank, prefix, projected_reference, marks[-1])}
    modeled, startup, incumbent = samples(case, coherent, bank, shapes)
    expected = tuple(value.mean(1) for value in (modeled, startup, incumbent))
    scenarios = tuple(value.reshape(-1, *value.shape[2:]) for value in (modeled, startup, incumbent))
    for name, data, n in (("single_receiver_mean", expected, marks[0]),
                          ("union_receiver_mean", expected, marks[-1]),
                          ("union_receiver_scenarios", scenarios, marks[-1])):
        table, early, reference = data
        picks[name] = select(case, table, bank, early, reference, n)
    causal_solve_seconds = perf_counter() - started

    matched, wide = (np.asarray(before[key]) for key in ("target", "wide"))
    actual_old, _ = ranked.score_selected(case, first, old_pick, matched)
    np.testing.assert_allclose(actual_old, before["scores"]["causal"]["rate"], rtol=0, atol=4e-7)
    scores = {"coherent": before["scores"]["causal"],
              "coherent_truth": before["scores"]["same_bank_truth"],
              "legacy_truth": before["scores"]["previous_same_bank_truth"]}
    for name, selected in picks.items():
        rate, bits = ranked.score_selected(case, bank, selected, matched)
        old_bands = 0 if selected is None else int(np.count_nonzero(selected >= marks[0]))
        scores[name] = dict(rate=rate.tolist(), transmitted_bits=bits, legacy_bands=old_bands)
    realized = ranked.realized(case, bank)
    scores["union_truth"] = previous.certified_selection.scored(case, bank, realized, matched, wide)
    assert scores["union_truth"]["protected"]
    w = case.ctx.weak
    eligible = [scores[name] for name in ("coherent_truth", "legacy_truth") if scores[name]["protected"]]
    scores["whole_window_truth"] = max(eligible, key=lambda score: score["rate"][w])
    for name in ("coherent_truth", "legacy_truth"):
        old = scores[name]
        if old["protected"]:
            assert scores["union_truth"]["rate"][w] >= old["rate"][w] - ranked.ceiling.EPSILON
    row = dict(seed=case.seed, group=case.group, weak=w, risk=case.risk,
               target=matched.tolist(), wide=wide.tolist(), scores=scores, budget=before["budget"],
               counts=marks, causal_solve_seconds=causal_solve_seconds)
    if dest is not None:
        write_json(dest, row)
    return row


def collect(upstream, workers):
    previous.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The combined-policy study changed after reservation.")
    write_json(receipt, proof)
    cases = roster()
    pending = [job for job in cases if not job[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for count, row in enumerate(pool.map(trial, pending), 1):
                if count == 1 or count % 16 == 0 or count == len(pending):
                    print(count, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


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
    cuts = ladder.experiment.check_lock()["threshold"]
    output = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        output[geo] = {}
        for name, panel in (("all", group), ("high", [r for r in group if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            peers = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            controls = ("target", "wide", "coherent")
            ratings = {key: np.asarray([r[key] for r in panel]) for key in controls[:2]}
            methods = tuple(panel[0]["scores"])
            ratings.update({key: np.asarray([r["scores"][key]["rate"] for r in panel]) for key in methods})
            table = {}
            for key in methods:
                rate = ratings[key]
                pairs = {b: ladder.physical.design.compare(rate, ratings[b], weak, draws)
                         for b in controls if b != key}
                lost = {b: int(((rate + ranked.ceiling.EPSILON < .9 * ratings[b]) & peers).any(1).sum())
                        for b in controls[:2]}
                threshold = all(pairs[b]["relative"]["value"] >= .20 and
                                pairs[b]["tail"]["value"] >= .30 and
                                pairs[b]["tail"]["ci95"][0] > 0 and
                                pairs[b]["mean"]["ci95"][0] >= -.02 and lost[b] == 0 for b in controls[:2])
                table[key] = dict(pairs=pairs, peer_misses=lost, passes_threshold=threshold)
                print(geo, name, key, {b: round(v["relative"]["value"] * 100, 3) for b, v in pairs.items()},
                      lost, threshold, flush=True)
            for key in ("union_nominal", "union_receiver_mean", "union_receiver_scenarios"):
                table[key]["legacy_bands"] = sum(r["scores"][key]["legacy_bands"] for r in panel)
            output[geo][name] = dict(n=len(panel), methods=table)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for item in roster()[::64]:
            r = trial((*item[:-1], None))
            print(r["seed"], {key: value["rate"] for key, value in r["scores"].items()}, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
