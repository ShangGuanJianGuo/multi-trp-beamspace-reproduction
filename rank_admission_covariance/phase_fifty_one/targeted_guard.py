"""Construct two targeted protection candidates on the frozen development bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_fifty"))
import guard_frontier as parent
import paired_selector as evaluation
from anchor_replay import AnchorReplay
from study import file_hash, read_json, write_json

source = parent.source
ladder = parent.ladder
DATA = ROOT / "development"
FIELDS = ("forecast", "prefix", "controls", "rank", "energy", "cap", "share", "weak")


def identity():
    return dict(
        parent=parent.identity(),
        manifest=file_hash(parent.DATA / "manifest.json"),
        folds=file_hash(parent.ROOT / "results.json"),
        evaluation=file_hash(Path(evaluation.__file__)),
        code=file_hash(Path(__file__)),
        replay=file_hash(ROOT / "anchor_replay.py"),
        protocol=file_hash(ROOT / "protocol.json"),
    )


def protection_targets(refs, weak, peer, network):
    shifts = np.zeros(refs.shape[-1])
    mask = np.arange(shifts.size) != weak
    shifts[mask] = peer / .9
    shifts[weak] = shifts.size * network - shifts.sum()
    return refs + shifts


def targets(raw, model, reserve):
    prepared = evaluation.make_row(raw)
    origin = np.flatnonzero(prepared["ids"] == 0)
    if origin.size == 0:
        return []
    pos = origin.item()
    nominal = prepared["predicted"][pos]
    corrected = evaluation.estimated(prepared, model)[pos]
    if corrected[:-1].min() >= reserve[0] and corrected[-1] >= reserve[1]:
        return []
    extra = np.maximum(nominal - corrected, 0)
    peer = extra[:-1]
    focused = peer.copy()
    focused[corrected[:-1].argmin()] += reserve[0]
    return [(peer, extra[-1]), (focused, extra[-1])]


def plan(ledger, raw, model, reserve):
    weak = raw["weak"]
    refs, prefix, forecast = (ledger[name] for name in ("controls", "prefix", "forecast"))
    output = [None, None]
    for j, (peer, network) in enumerate(targets(raw, model, reserve)):
        shifted = protection_targets(refs, weak, peer, network)
        choice, status, _ = source.select(ledger, (forecast, prefix, shifted))
        if choice is not None:
            output[j] = (choice, shifted, status)
    return output


def design(replay, selection):
    case = replay.case
    choice, shifted, status = selection
    anchor, rank, packed = replay.anchor(choice)
    ledger = replay.ledger
    model = replay.model
    forecast = ledger["forecast"][:, choice, replay.bands].mean(1)
    nominal = ledger["prefix"] + replay.share * forecast
    altered, _, count = parent.previous.optimize(case, model, anchor, rank, nominal, shifted)
    share = np.full(model[0].shape[:2], replay.share)
    response = parent.previous.model_rate
    prediction = nominal + response(model, share, altered) - response(model, share, anchor)
    return dict(wave=altered, rank=rank, packed=packed, forecast=prediction, steps=count, status=status)


def receive(replay, proposal):
    rank = proposal["rank"]
    if proposal["steps"]:
        rate, bits, _ = source.power.transmit_power(replay.case, proposal["wave"], rank, replay.wire)
    else:
        rate, bits, _ = replay.receive_anchor(proposal["packed"], rank)
    return dict(rate=rate.tolist(), forecast=proposal["forecast"].tolist(), bits=bits,
                steps=proposal["steps"], status=proposal["status"])


def trial(job):
    item, raw, model, reserve, path, verify = job
    with np.load(item[-1], allow_pickle=False) as f:
        ledger = {key: f[key] for key in FIELDS}
    assert int(ledger["weak"]) == raw["weak"]
    started = perf_counter()
    options = plan(ledger, raw, model, reserve)
    result = [None, None]
    rebuilt = 0
    if verify or any(o is not None for o in options):
        case = ladder.setup((*item[:4], None))
        replay = AnchorReplay(case, ledger)
        if verify:
            for index in (0, 141, 157, 159, 286, 287):
                replay.anchor(np.full_like(replay.bands, index))
            refs = ledger["controls"]
            chosen, state, _ = source.select(ledger, (ledger["forecast"], ledger["prefix"], refs))
            expected = raw["candidates"][0]
            assert (chosen is None) == (expected is None)
            if chosen is not None:
                probe = receive(replay, design(replay, (chosen, refs, state)))
                np.testing.assert_allclose(probe["rate"], expected["rate"], rtol=0, atol=4e-7)
                np.testing.assert_allclose(probe["forecast"], expected["forecast"], rtol=0, atol=4e-7)
        proposals = [None if o is None else design(replay, o) for o in options]
        result = [None if proposal is None else receive(replay, proposal) for proposal in proposals]
        rebuilt = len(replay.cache)
    row = dict(seed=raw["seed"], group=raw["group"], candidates=result,
               rebuilt=rebuilt, seconds=perf_counter() - started)
    if path is not None:
        write_json(path, row)
    return row


def jobs(verify=False):
    rows = {r["seed"]: r for r in parent.read_rows()}
    folded = read_json(parent.ROOT / "results.json")
    assert folded["source"]["manifest"] == file_hash(parent.DATA / "manifest.json")
    models = {}
    for fold in folded["folds"].values():
        assert not set(fold["test"]).intersection(fold["train"] + fold["reserve"])
        models.update({seed: (np.asarray(fold["model"]), np.asarray(fold["margin"])) for seed in fold["test"]})
    selected = source.roster()[::64] if verify else source.roster()
    return [(item, rows[item[0]], *models[item[0]], None if verify else DATA / f"{item[0]}.json", verify)
            for item in selected]


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The targeted protection study changed after reservation.")
    write_json(stamp, proof)
    all_jobs = jobs()
    pending = [job for job in all_jobs if not job[-2].exists()]
    if pending:
        started = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - started, 1), flush=True)
    write_json(DATA / "manifest.json", {job[-2].name: file_hash(job[-2]) for job in all_jobs})


def merge(raw, extra):
    old = evaluation.make_row(raw)
    additional = evaluation.make_row(dict(raw, candidates=extra + [None] * 3 + raw["candidates"][-2:]))
    refs = len(parent.PROFILES)
    keep = additional["ids"] < refs
    if not keep.any():
        return old
    result = dict(old)
    fields = ("features", "predicted", "target", "weakest", "actual", "ids")
    for name in fields:
        changed = additional[name][keep]
        if name == "ids":
            changed += refs + 2
        result[name] = np.concatenate((old[name][:-2], changed, old[name][-2:]))
    return result


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    all_rows = []
    for item, raw, model, reserve, path, _ in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == item[:2]
        data = merge(raw, row["candidates"])
        scored = evaluation.evaluate_fold(data, model, reserve)
        scored["actual_admissible"] = int((data["target"] >= -evaluation.EPSILON).all(1).sum())
        scored["rebuilt"] = row["rebuilt"]
        scored["seconds"] = row["seconds"]
        all_rows.append(scored)
    assert len({r["seed"] for r in all_rows}) == 128
    write_json(ROOT / "outcomes.json", dict(source=proof, rows=all_rows))
    write_json(ROOT / "results.json", dict(
        source=proof, manifest=file_hash(DATA / "manifest.json"), results=evaluation.summarize(all_rows)
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.action == "smoke":
        with ProcessPoolExecutor(2, initializer=ladder.experiment.init, initargs=(args.upstream,)) as pool:
            for row in pool.map(trial, jobs(verify=True)):
                print(row, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
