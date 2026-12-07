"""Locate physical headroom from exclusive user groups on some subbands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_forty"))
import pooled_policy as previous
from group_transport import emit
from projected_csi import permitted, transmit
from rate_constrained import constrained_start
from study import file_hash, read_json, write_json

history = previous.previous
ranked = history.parent
ladder = ranked.ladder
earlier = ranked.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
ARMS = ("positive", "clip_and_reuse", "group_reoptimized")


def identity():
    return dict(parent=previous.identity(), manifest=file_hash(previous.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), codec=file_hash(ROOT / "group_transport.py"),
                protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in previous.roster()]


def banks(case, exact):
    model = earlier.flatten([exact, exact], 2, 8, case.ctx)
    positive, rank, _ = ranked.rank_bank(model, case)
    ref = ladder.coordinates(case.ref, case.modes)
    support = permitted(case.ctx, case.modes)
    peak = ladder.energy(ref)
    available = np.ones(model[0].shape[:2])
    patterns = ladder.previous.PATTERNS
    supports = patterns[(patterns == 0).any(1)]
    assert len(positive) == 158 and len(supports) == 64
    clips, revised, labels = [], [], []
    for active_rank in supports:
        active = (np.arange(2)[None] < active_rank[:, None]).ravel()
        allowed = support & active[None, None, None, :]
        mask = np.where(allowed, ref, 0)
        power = ladder.energy(mask)
        scaled = np.divide(peak, power, out=np.zeros_like(peak), where=power > 1e-20)
        anchor = mask * np.sqrt(scaled)[..., None, None]
        wave, _ = constrained_start(model, available, anchor, [], allowed, case.ctx.weak, iterations=16)
        assert (np.where(allowed, 0, wave) == 0).all()
        clips.append(transmit(anchor, case.modes))
        revised.append(transmit(wave, case.modes))
        labels.append(np.broadcast_to(active_rank, (len(case.ctx.blocks), len(active_rank))))
    support_ranks = np.stack(labels)
    shapes = np.concatenate((positive, np.stack(clips), np.stack(revised)))
    ranks = np.concatenate((rank, support_ranks, support_ranks))
    packed = ladder.compact_coefficients(shapes, case.modes).astype("<c8")
    wire = [np.ascontiguousarray(q, dtype="<c8") for q in case.modes]
    rounded = ladder.physical_wave(packed, wire, case.cap)
    ladder.previous.check_waves(rounded, ranks, case.ctx)
    return wire, packed, rounded, ranks, (len(positive), len(positive) + len(clips), len(rounded))


def score(case, wire, packed, ranks, index):
    bands = np.arange(len(case.ctx.blocks))
    label = np.repeat(ranks[index, bands][None], 6, axis=0)
    coefficients = np.repeat(packed[index, bands][None], 6, axis=0)
    waves, decoded, bits = emit(wire, coefficients, label, case.target["emitted_wave_bits"], case.cap)
    ladder.previous.check_waves(waves, decoded, case.ctx)
    assert (ladder.energy(waves).sum(axis=1) <= case.cap + 8e-8).all()
    actual = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, w, r)[0]
              for t, w, r in zip(range(2, 8), waves, decoded)]
    rate = case.prefix + case.post / 8 * np.asarray(actual).sum(0)
    return rate, bits, decoded[0]


def trial(item):
    original_bank, previous_results, output = item[-4], item[-2], item[-1]
    history_record = read_json(original_bank)
    before = read_json(previous_results)
    case = ladder.setup((*item[:4], None))
    known = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    wire, packed, shapes, ranks, counts = banks(case, known)
    sparse, wide = (np.asarray(before[key]) for key in ("target", "wide"))
    controls = np.stack((sparse, wide))
    weak = case.ctx.weak
    raw = ladder.previous.realized_library(case.data[2:], case.noise[2:],
                                           ladder.physical.receiver_context(case.ctx), shapes, ranks)
    net = raw * (6 * case.post / 8 / len(case.ctx.blocks))
    energy = ladder.energy(shapes)
    physical = ranked.ceiling.protected
    outcomes = {}
    for name, n in zip(ARMS, counts):
        select, status, bound = history.certified_selection.choose(net[:n], energy[:n], case.prefix,
                                                                   weak, case.cap, controls)
        value, bits, active = sparse, None, None
        if select is not None:
            value, bits, active = score(case, wire, packed, ranks, select)
            expected = case.prefix + net[select, np.arange(len(case.ctx.blocks))].sum(0)
            np.testing.assert_allclose(value, expected, rtol=0, atol=ranked.ceiling.EPSILON)
            assert physical(value, controls, weak)
            if physical(sparse, controls, weak) and sparse[weak] > value[weak]:
                value, bits, active = sparse, None, None
        muted = int((active == 0).any(1).sum()) if active is not None else 0
        outcomes[name] = dict(rate=value.tolist(), status=status, bank_bound=bound,
                              protected=physical(value, controls, weak), muted_bands=muted, bits=bits)
    for name in ARMS:
        assert outcomes[name]["protected"]
    prior = history_record["scores"]["rank_true_channel"]
    np.testing.assert_allclose(outcomes["positive"]["rate"][weak], prior["rate"][weak],
                               rtol=0, atol=ranked.ceiling.EPSILON)
    assert np.min(np.diff([outcomes[k]["rate"][weak] for k in ARMS])) >= -ranked.ceiling.EPSILON
    row = dict(seed=case.seed, group=case.group, weak=weak, risk=case.risk,
               target=sparse.tolist(), wide=wide.tolist(), budget=before["budget"], scores=outcomes,
               counts=counts)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    previous.read_rows()
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The zero-rank study changed after reservation.")
    write_json(stamp, proof)
    jobs = roster()
    pending = [item for item in jobs if not item[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, record in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), record["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in jobs})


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
    results = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        results[geo] = {}
        for mode, panel in (("all", group), ("high", [r for r in group if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            controls = {k: np.asarray([r[k] for r in panel]) for k in ("target", "wide")}
            ratings = {k: np.asarray([r["scores"][k]["rate"] for r in panel]) for k in ARMS}
            contrast = {**controls, "positive": ratings["positive"], "clip_and_reuse": ratings["clip_and_reuse"]}
            table = {}
            for label, actual in ratings.items():
                compare = {k: ladder.physical.design.compare(actual, reference, weak, draws)
                           for k, reference in contrast.items() if k != label}
                status = [r["scores"][label]["status"] for r in panel]
                observed = [r["scores"][label]["muted_bands"] for r in panel]
                protected = sum(r["scores"][label]["protected"] for r in panel)
                table[label] = dict(pairs=compare, guarded_windows=protected, muted_bands=sum(observed),
                                    muted_windows=sum(x > 0 for x in observed),
                                    solver_status={str(k): status.count(k) for k in set(status)})
                print(geo, mode, label, {k: round(100 * z["relative"]["value"], 3)
                                         for k, z in compare.items()}, protected, sum(observed), flush=True)
            results[geo][mode] = dict(n=len(panel), methods=table)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=results))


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
            print(r["seed"], r["counts"], r["scores"], flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
