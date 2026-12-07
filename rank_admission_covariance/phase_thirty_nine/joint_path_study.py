"""Replay an equal-budget causal prediction with coherent temporal support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty_seven"))
sys.path.insert(0, str(ROOT.parent / "phase_thirty_eight"))
import rank_joint_policy as parent
import certified_selection
from coherent_path_model import forecast_link, predict
from ray_prediction import aperture, tone
from study import file_hash, read_json, write_json

ladder = parent.ladder
earlier = parent.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=parent.identity(), parent_manifest=file_hash(parent.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), estimator=file_hash(ROOT / "coherent_path_model.py"),
                solver=file_hash(Path(certified_selection.__file__)),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in parent.roster()]


def trial(item):
    previous, destination = item[-2:]
    source = read_json(previous)
    case = ladder.setup((*item[:4], None))
    permitted = {k: getattr(case, k) for k in ("history", "scale", "ctx", "modes", "halves", "messages")}
    permitted["sample_0"] = SimpleNamespace(shape=case.sample_0.shape)
    permitted["prior"] = np.empty_like(case.prior)
    forecast, paths = predict(SimpleNamespace(**permitted), ladder)
    bank = parent.bank_physical(case, forecast)
    prefix, predicted_reference = parent.reference_forecasts(case, forecast)
    coords = np.stack([ladder.coordinates(wave, case.modes) for wave in bank[3]])
    table = earlier.evaluate_rates(coords, bank[0], case.ctx)
    selection = earlier.select_forecast([table], [bank[3]], prefix, [6 * case.post / 8],
                                       predicted_reference, case.ctx.weak, case.cap)
    pick = None if selection is None else selection[0]
    target, wide = (np.asarray(source[name]) for name in ("target", "wide"))
    measured, bits = parent.score_selected(case, bank, pick, target)
    exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    raw = parent.realized(case, bank)
    ceiling = certified_selection.scored(case, bank, raw, target, wide)
    results = dict(causal=dict(rate=measured.tolist(), transmitted_bits=bits),
                   same_bank_truth=ceiling, previous=source["scores"]["rank"],
                   previous_same_bank_truth=source["scores"]["rank_same_bank_truth"],
                   full_information=source["scores"]["rank_true_channel"])
    row = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=case.risk,
               target=source["target"], wide=source["wide"], budget=source["budget"],
               scores=results, paths=paths.tolist(), cross_nmse=ladder.cross_error(forecast, exact, case))
    if destination is not None:
        write_json(destination, row)
    return row


def collect(upstream, workers, batch):
    parent.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The joint-estimation policy changed after reservation.")
    write_json(receipt, proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()][:batch]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for index, row in enumerate(pool.map(trial, pending), 1):
                if index == 1 or index % 16 == 0 or index == len(pending):
                    print(index, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    if all(r[-1].exists() for r in cases):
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
    cutoff = ladder.experiment.check_lock()["threshold"]
    output = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        output[geo] = {}
        for label, panel in (("all", group), ("high", [r for r in group if r["risk"] >= cutoff[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            names = ("causal", "same_bank_truth", "previous", "previous_same_bank_truth", "full_information")
            rates = {name: np.asarray([r["scores"][name]["rate"] for r in panel]) for name in names}
            rates.update({name: np.asarray([r[name] for r in panel]) for name in ("target", "wide")})
            peers = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            table = {}
            for name in names:
                controls = [key for key in ("target", "wide", "previous", "previous_same_bank_truth") if key != name]
                pairs = {key: ladder.physical.design.compare(rates[name], rates[key], weak, draws) for key in controls}
                lost = {key: int(((rates[name] < .9 * rates[key] - parent.ceiling.EPSILON) & peers).any(1).sum())
                        for key in ("target", "wide")}
                table[name] = dict(pairs=pairs, peer_misses=lost)
                print(geo, label, name, {k: round(v["relative"]["value"] * 100, 2)
                                        for k, v in pairs.items()}, lost, flush=True)
            passed = sum(r["scores"]["same_bank_truth"]["protected"] for r in panel)
            output[geo][label] = dict(n=len(panel), methods=table, same_bank_protected=passed,
                                     cross_nmse=np.mean([r["cross_nmse"] for r in panel], axis=0).tolist(),
                                     mean_paths=float(np.mean([r["paths"] for r in panel])))
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=output))


def synthetic():
    points = aperture((48, 4, 8))
    spatial = ([-2.13, .31, 1.24], [-2.12, .35, 1.26])
    slopes = np.asarray([-1.18, 1.02])
    library = np.stack([tone(points, state) for state in spatial], axis=1)
    gain = np.asarray([[12. + 3j, 14. + 2j], [-14. + 4j, 12. + 1j]])
    times = np.asarray([0., .25, 1.])
    phase = np.exp(1j * np.r_[np.arange(-4, 0), times][:, None] * slopes)
    signal = ((phase[:, None] * gain) @ library.T).reshape(-1, 2, 48, 32)
    blocks = np.arange(48).reshape(6, 8)
    probes = np.broadcast_to(np.eye(32)[:, :8], (6, 32, 8))
    measured = np.einsum("bfrn,bnm->bfrm", signal[4].transpose(1, 0, 2)[blocks], probes).mean(1)
    _, forecast, count = forecast_link(signal[:4].transpose(0, 1, 3, 2), measured, probes, blocks, times, points)
    truth = signal[4:].transpose(0, 2, 1, 3)
    error = np.linalg.norm(forecast - truth) / np.linalg.norm(truth)
    assert count >= 2 and error < .18, (count, error)
    print("Closely spaced two-path synthetic response", count, round(float(error), 6), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, help="Maximum missing scenes to compute in this run.")
    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be positive")
    if args.action == "smoke":
        synthetic()
        ladder.experiment.init(args.upstream)
        for item in roster()[::64]:
            row = trial((*item[:-1], None))
            print(row["seed"], row["cross_nmse"], row["scores"]["causal"]["rate"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers, args.batch)
    else:
        evaluate()
