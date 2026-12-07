"""Generate the causal rank/beam-power frontier for paired service-margin fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty_nine"))
import quadratic_study as previous
from decision import select
from study import file_hash, read_json, write_json

source = previous.source
ladder = previous.ladder
DATA = ROOT / "development"
PROFILES = ((0., 0.), (.20, .02), (.40, .04), (.60, .06), (.80, .08))


def identity():
    return dict(previous=previous.identity(),
                parent_manifest=file_hash(previous.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), protocol=file_hash(ROOT / "protocol.json"))


def guarded_references(refs, weak, margin):
    """Shift the two modeled constraint levels by the prescribed amounts."""
    peer, network = margin
    users = refs.shape[-1]
    changes = np.full(users, peer / .9)
    changes[weak] = users * network - (users - 1) * peer / .9
    shifted = refs + changes
    mask = np.arange(users) != weak
    np.testing.assert_allclose(.9 * (shifted[:, :, mask] - refs[:, :, mask]), peer, atol=1e-12, rtol=0)
    np.testing.assert_allclose(shifted.mean(-1) - refs.mean(-1), network, atol=1e-12, rtol=0)
    return shifted


def produce(case, bank, table, prefix, refs):
    weak = case.ctx.weak
    share = 6 * case.post / 8
    model = bank[0]
    availability = np.full(model[0].shape[:2], share)
    frame = dict(weak=weak, share=share, cap=case.cap, energy=ladder.energy(bank[3]))
    out = []
    for margin in PROFILES:
        guarded = guarded_references(refs, weak, margin)
        choice, status, _ = select(frame, (table, prefix, guarded))
        if choice is None:
            out.append(None)
            continue
        anchor, rank = source.power.fields(case, bank, choice)
        nominal = prefix + share * table[:, choice, np.arange(len(choice))].mean(1)
        after, _, steps = previous.optimize(case, model, anchor, rank, nominal, guarded)
        change = previous.model_rate(model, availability, after) - previous.model_rate(model, availability, anchor)
        out.append(dict(choice=choice, wave=after if steps else None, rank=rank,
                        forecast=nominal + change, status=status, steps=steps))
    return out


def trial(job):
    item, frozen, previous_result, path = job
    case = ladder.setup((*item[:4], None))
    archive = source.prior.extended_archive(case)
    bank, table, prefix, refs = source.candidate_frame(case, archive)
    with np.load(item[-1], allow_pickle=False) as data:
        for values, key in ((table, "forecast"), (prefix, "prefix"), (refs, "controls"), (bank[4], "rank")):
            np.testing.assert_allclose(values, data[key], atol=4e-7, rtol=0)
    start = perf_counter()
    candidates = produce(case, bank, table, prefix, refs)
    duration = perf_counter() - start
    actual_refs = np.asarray(frozen["controls"])
    out = []
    for candidate in candidates:
        if candidate is None:
            out.append(None)
            continue
        choice, wave, rank = (candidate[key] for key in ("choice", "wave", "rank"))
        if wave is None:
            rate, bits, _ = source.prior.received(case, bank, choice, actual_refs[2])
        else:
            rate, bits, _ = source.power.transmit_power(case, wave, rank, bank[1])
        out.append(dict(forecast=candidate["forecast"].tolist(), rate=rate.tolist(), bits=bits,
                        steps=candidate["steps"], rank=rank.tolist(), status=candidate["status"]))
    for idx in (0, 2):
        out.append(dict(forecast=refs[:, idx].tolist(), rate=actual_refs[idx].tolist(), steps=0))
    if frozen["scores"]["raw"]["choice"] is not None:
        np.testing.assert_array_equal(candidates[0]["choice"], frozen["scores"]["raw"]["choice"])
        np.testing.assert_allclose(out[0]["rate"], previous_result["scores"]["raw"]["rate"], rtol=0, atol=4e-7)
    row = dict(seed=case.seed, weak=case.ctx.weak, group=case.group, risk=frozen["risk"],
               forecast_refs=refs.tolist(), controls=actual_refs.tolist(), candidates=out, wall=duration)
    if path is not None:
        write_json(path, row)
    return row


def jobs():
    ledger = read_json(previous.DATA / "manifest.json")
    items = []
    for original, frozen, _, _ in previous.jobs():
        path = previous.DATA / f"{original[0]}.json"
        assert file_hash(path) == ledger[path.name]
        items.append((original, frozen, read_json(path), DATA / path.name))
    return items


def collect(upstream, workers):
    source.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The guard frontier changed after reservation.")
    write_json(stamp, proof)
    items = jobs()
    pending = [job for job in items if not job[-1].exists()]
    if pending:
        started = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as executor:
            for i, row in enumerate(executor.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - started, 1), flush=True)
    write_json(DATA / "manifest.json", {job[-1].name: file_hash(job[-1]) for job in items})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for item, _, _, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == item[:2]
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for item, frozen, previous_result, _ in jobs()[::64]:
            row = trial((item, frozen, previous_result, None))
            print(row["seed"], [(z["steps"], z["rate"]) if z is not None else None
                                for z in row["candidates"]], flush=True)
    else:
        collect(args.upstream, args.workers)
