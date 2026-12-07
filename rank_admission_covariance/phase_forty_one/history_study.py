"""Test robustness and candidate headroom from retaining four older snapshots."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty"))
import pooled_policy as previous
from retained_history import extended_archive, received_control, references
from study import file_hash, read_json, write_json

four = previous.previous
ranked = four.parent
ladder = ranked.ladder
earlier = ranked.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
CONTROLS = ("target", "wide", "matched_history8", "wide_history8")


def identity():
    return dict(parent=previous.identity(), manifest=file_hash(previous.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), history=file_hash(ROOT / "retained_history.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in previous.roster()]


def strict_outcome(case, bank, outcome, controls, fallback):
    bands = len(case.ctx.blocks)
    weak = case.ctx.weak
    effect = outcome * (6 * case.post / 8 / bands)
    index, status, bound = four.certified_selection.choose(effect, ladder.energy(bank[3]), case.prefix,
                                                           weak, case.cap, controls)
    rate, bits = ranked.score_selected(case, bank, index, fallback[-1])
    check = ranked.ceiling.protected
    options = [(r, None) for r in fallback if check(r, controls, weak)]
    if index is not None:
        np.testing.assert_allclose(rate, case.prefix + effect[index, np.arange(bands)].sum(0),
                                   rtol=0, atol=ranked.ceiling.EPSILON)
        assert check(rate, controls, weak)
        options.append((rate, bits))
    if options:
        rate, bits = max(options, key=lambda option: option[0][weak])
    return dict(rate=rate.tolist(), transmitted_bits=bits, status=status, bank_bound=bound,
                protected=check(rate, controls, weak))


def trial(item, verify_old=False):
    source4, source40, output = item[-3:]
    previous_rates = read_json(source40)
    earlier_row = read_json(source4)
    case = ladder.setup((*item[:4], None))
    archive = extended_archive(case)
    sparse, wide, wide_message = references(case, archive)
    if verify_old:
        previous_sparse, previous_wide, earlier_message = references(case, case.history)
        small, _ = received_control(case, previous_sparse, case.messages)
        big, _ = received_control(case, previous_wide, (earlier_message,))
        np.testing.assert_allclose(small, previous_rates["target"], atol=3e-11, rtol=0)
        np.testing.assert_allclose(big, previous_rates["wide"], atol=3e-11, rtol=0)

    permitted = {name: getattr(case, name) for name in ("scale", "ctx", "modes", "halves", "messages")}
    permitted["history"] = archive
    permitted["sample_0"] = SimpleNamespace(shape=case.sample_0.shape)
    permitted["prior"] = np.empty_like(case.prior)
    forecast, number = four.predict(SimpleNamespace(**permitted), ladder)
    air = SimpleNamespace(**vars(case))
    air.incumbents = [w for w, _ in sparse]
    bank = ranked.bank_physical(air, forecast)
    model_prefix, model_incumbent = ranked.reference_forecasts(air, forecast)
    shapes = np.stack([ladder.coordinates(w, case.modes) for w in bank[3]])
    table = earlier.evaluate_rates(shapes, bank[0], case.ctx)
    selected = earlier.select_forecast([table], [bank[3]], model_prefix, [6 * case.post / 8],
                                       model_incumbent, case.ctx.weak, case.cap)
    choice = None if selected is None else selected[0]

    named = {name: np.asarray(previous_rates[name]) for name in CONTROLS[:2]}
    named["matched_history8"], projected = received_control(case, sparse, case.messages)
    named["wide_history8"], wide_bill = received_control(case, wide, (wide_message,))
    for ledger in ("pilot", "response_bits", "basis_bits", "emitted_wave_bits"):
        assert projected[ledger] == case.target[ledger]
    assert wide_bill["time"] == [dict(acquired=0, delivered=2, pilot=128)]
    original_sparse, long_sparse = (named[name] for name in ("target", "matched_history8"))
    outcome, bits = ranked.score_selected(air, bank, choice, long_sparse)
    old_pair = np.stack([named[key] for key in CONTROLS[:2]])
    all_four = np.stack([named[key] for key in CONTROLS])
    raw = ranked.realized(air, bank)
    scores = {
        "history4_causal": earlier_row["scores"]["causal"],
        "history4_coherent_truth": earlier_row["scores"]["same_bank_truth"],
        "history4_pool_truth": previous_rates["scores"]["union_truth"],
        "history8_causal": dict(rate=outcome.tolist(), transmitted_bits=bits),
        "history8_original_pair_truth": strict_outcome(air, bank, raw, old_pair, (original_sparse, long_sparse)),
        "history8_all_controls_truth": strict_outcome(air, bank, raw, all_four, (original_sparse, long_sparse)),
    }
    exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    row = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=case.risk,
               controls={k: v.tolist() for k, v in named.items()}, scores=scores,
               old_cross_nmse=earlier_row["cross_nmse"], cross_nmse=ladder.cross_error(forecast, exact, case),
               paths=number.tolist(), budget=previous_rates["budget"],
               historical_decoded_bytes=dict(original=case.history.nbytes, extended=archive.nbytes))
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    previous.read_rows()
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The archive-retention study changed after reservation.")
    write_json(stamp, proof)
    jobs = roster()
    pending = [item for item in jobs if not item[-1].exists()]
    if pending:
        now = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - now, 1), flush=True)
    write_json(DATA / "manifest.json", {path.name: file_hash(path) for *_, path in jobs})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, *_, path in roster():
        assert manifest[path.name] == file_hash(path)
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    cuts = ladder.experiment.check_lock()["threshold"]
    report = {}
    for geo in ("regular", "shift"):
        all_rows = [r for r in rows if r["group"].startswith(geo)]
        report[geo] = {}
        for panel, group in (("all", all_rows), ("high", [r for r in all_rows if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in group])
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in group]), 8000, 3529451)
            peer = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            controls = {key: np.asarray([r["controls"][key] for r in group]) for key in CONTROLS}
            ratings = {key: np.asarray([r["scores"][key]["rate"] for r in group]) for key in group[0]["scores"]}
            compare = ladder.physical.design.compare
            table = {}
            for label, score in ratings.items():
                refs = {**controls, "history4_causal": ratings["history4_causal"]}
                pairs = {k: compare(score, ref, weak, draws) for k, ref in refs.items() if k != label}
                bad = {k: int(((score + ranked.ceiling.EPSILON < .9 * base) & peer).any(1).sum())
                       for k, base in controls.items()}
                def passes(k):
                    item = pairs[k]
                    return (item["relative"]["value"] >= .20 and item["tail"]["value"] >= .30
                            and item["tail"]["ci95"][0] > 0 and item["mean"]["ci95"][0] >= -.02 and bad[k] == 0)
                table[label] = dict(pairs=pairs, peer_misses=bad,
                                    passes_original_pair=all(passes(k) for k in CONTROLS[:2]),
                                    passes_all_controls=all(passes(k) for k in CONTROLS))
                print(geo, panel, label, {k: round(v["relative"]["value"] * 100, 3)
                                          for k, v in pairs.items() if k in CONTROLS}, bad, flush=True)
            report[geo][panel] = dict(n=len(group), methods=table,
                                      cross_nmse=np.mean([r["cross_nmse"] for r in group], axis=0).tolist(),
                                      old_cross_nmse=np.mean([r["old_cross_nmse"] for r in group], axis=0).tolist(),
                                      mean_paths=float(np.mean([r["paths"] for r in group])))
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for job in roster()[::64]:
            record = trial((*job[:-1], None), verify_old=True)
            print(record["seed"], record["old_cross_nmse"], record["cross_nmse"],
                  {k: v["rate"] for k, v in record["scores"].items() if "history8" in k}, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
