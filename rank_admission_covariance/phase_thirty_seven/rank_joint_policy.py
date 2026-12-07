"""Experiment with one coherent beam design for each joint rank support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty_six"))
sys.path.insert(0, str(ROOT.parent / "phase_thirty_five"))
import dual_control_ceiling as ceiling
import refinement_study as parent
from projected_csi import permitted, transmit
from rate_constrained import constrained_start
from study import file_hash, read_json, write_json

ladder = parent.ladder
earlier = ladder.earlier
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(parent=parent.identity(), ceiling=ceiling.identity(),
                parent_manifest=file_hash(parent.DATA / "manifest.json"),
                ceiling_manifest=file_hash(ceiling.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, ceiling.DATA / row[-1].name, DATA / row[-1].name) for row in parent.roster()]


def rank_bank(model, case):
    ctx, modes = case.ctx, case.modes
    base, labels = earlier.make_bank(model, ctx, modes, case.ref, case.incumbents, False)
    modes_support = permitted(ctx, modes)
    reference = ladder.coordinates(case.ref, modes)
    peak = ladder.energy(reference)
    available = np.ones(model[0].shape[:2])
    powers = []
    directions = []
    ranks = []
    for rank in np.unique(labels[:, 0], axis=0):
        if (rank == 2).all():
            continue
        active = (np.arange(2) < rank[:, None]).ravel()
        allowed = modes_support & active[None, None, None, :]
        masked = np.where(allowed, reference, 0)
        energy = ladder.energy(masked)
        assert not ((energy < 1e-20) & (peak > 1e-14)).any()
        reused = masked * np.sqrt(peak / np.maximum(energy, 1e-20))[..., None, None]
        np.testing.assert_allclose(ladder.energy(reused), peak, rtol=0, atol=2e-10)
        matches = base[(labels[:, 0] == rank).all(1)]
        starts = [ladder.coordinates(w, modes) for w in matches]
        final, _ = constrained_start(model, available, reused, starts, allowed,
                                     ctx.weak, iterations=16)
        assert (np.where(allowed, 0, final) == 0).all()
        powers.append(transmit(reused, modes))
        directions.append(transmit(final, modes))
        ranks.append(np.broadcast_to(rank, (len(ctx.blocks), len(rank))))
    return (np.concatenate((base, powers, directions)),
            np.concatenate((labels, ranks, ranks)),
            (len(base), len(base) + len(powers), len(base) + 2 * len(powers)))


def bank_physical(case, models):
    packed_models = earlier.flatten(models, 2, 8, case.ctx)
    before, ranks, lengths = rank_bank(packed_models, case)
    packed = ladder.compact_coefficients(before, case.modes).astype("<c8")
    wire = [np.ascontiguousarray(q, dtype="<c8") for q in case.modes]
    waves = ladder.physical_wave(packed, wire, case.cap)
    ladder.previous.check_waves(waves, ranks, case.ctx)
    return packed_models, wire, packed, waves, ranks, lengths


def reference_forecasts(case, estimate):
    ctx, modes = case.ctx, case.modes
    ref = ladder.coordinates(case.ref, modes)[None]
    prefix = sum(weight * earlier.evaluate_rates(ref, earlier.flatten(estimate, i, i + 1, ctx), ctx)[:, 0].mean(1)
                 for i, weight in enumerate(case.prefix_weights))
    predicted = prefix.copy()
    for (a, b), wave in zip(((2, 3), (3, 8)), case.incumbents):
        fields = earlier.flatten(estimate, a, b, ctx)
        local = earlier.evaluate_rates(ladder.coordinates(wave, modes)[None], fields, ctx)[:, 0]
        predicted += (b - a) * case.post / 8 * local.mean(1)
    return prefix, predicted


def score_selected(case, bank, index, default):
    _, wire, packed, _, labels, _ = bank
    if index is None:
        return np.asarray(default), None
    bands = np.arange(len(case.ctx.blocks))
    coeff = np.repeat(packed[index, bands][None], 6, axis=0)
    rank = np.repeat(labels[index, bands][None], 6, axis=0)
    sent, decoded, bits = ladder.transport(wire, coeff, rank, case.target["emitted_wave_bits"], case.cap)
    ladder.previous.check_waves(sent, decoded, case.ctx)
    assert (ladder.energy(sent).sum(axis=1) <= case.cap + 8e-8).all()
    rate = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, w, r)[0]
            for t, w, r in zip(range(2, 8), sent, decoded)]
    return case.prefix + case.post / 8 * np.asarray(rate).sum(0), bits


def realized(case, bank):
    return ladder.previous.realized_library(case.data[2:], case.noise[2:],
                    ladder.physical.receiver_context(case.ctx), bank[3], bank[4])


def dual_rate(case, bank, limits, table, target, wide):
    effect = table[:limits] * (6 * case.post / 8 / len(case.ctx.blocks))
    all_controls = np.stack((target, wide))
    weak = case.ctx.weak
    index, status, bound = ceiling.select_bank(effect, ladder.energy(bank[3][:limits]),
                                             case.prefix, weak, case.cap, all_controls)
    rate, bits = score_selected(case, bank, index, target)
    if index is not None:
        expected = case.prefix + effect[index, np.arange(len(case.ctx.blocks))].sum(0)
        np.testing.assert_allclose(rate, expected, rtol=0, atol=ceiling.EPSILON)
        assert ceiling.protected(rate, all_controls, weak)
        if ceiling.protected(target, all_controls, weak) and target[weak] > rate[weak]:
            rate, bits = target, None
    return dict(rate=rate.tolist(), status=status, bound=bound, transmitted_bits=bits,
                protected=ceiling.protected(rate, all_controls, weak))


def trial(item):
    source, dual_source, output = item[-3:]
    before = read_json(source)
    dual = read_json(dual_source)
    c = ladder.setup((*item[:4], None))
    forecasts, _, _ = parent.predict(c, ladder)
    bank = bank_physical(c, forecasts)
    model, _, _, waves, _, sizes = bank
    coords = np.stack([ladder.coordinates(w, c.modes) for w in waves])
    model_rates = earlier.evaluate_rates(coords, model, c.ctx)
    prefix, benchmark = reference_forecasts(c, forecasts)
    share = 6 * c.post / 8
    picks = {}
    for name, n in zip(("original", "power", "rank"), sizes):
        decoded = earlier.select_forecast([model_rates[:, :n]], [waves[:n]], prefix, [share],
                                          benchmark, c.ctx.weak, c.cap)
        picks[name] = None if decoded is None else decoded[0]

    target = np.asarray(before["target"])
    wide = np.asarray(before["wide"])
    scores = {}
    for name, index in picks.items():
        rate, bits = score_selected(c, bank, index, target)
        scores[name] = dict(rate=rate.tolist(), transmitted_bits=bits,
                            new_bands=0 if index is None else int(np.count_nonzero(index >= sizes[0])))
    replay = np.max(np.abs(np.asarray(scores["original"]["rate"]) - before["scores"]["predicted"]["rate"]))
    assert replay < 4e-7

    raw = realized(c, bank)
    scores["rank_same_bank_truth"] = dual_rate(c, bank, sizes[-1], raw, target, wide)
    exact = ladder.projected_truth(c.data, c.ctx.blocks, c.modes)
    oracle = bank_physical(c, [exact, exact])
    sensitivity = realized(c, oracle)
    scores["rank_true_channel"] = dual_rate(c, oracle, sizes[-1], sensitivity, target, wide)
    old = dual["selected"]["both"]
    assert scores["rank_true_channel"]["protected"]
    assert scores["rank_true_channel"]["rate"][c.ctx.weak] >= old["rate"][c.ctx.weak] - ceiling.EPSILON
    scores["previous_true_channel"] = old
    row = dict(seed=c.seed, group=c.group, weak=c.ctx.weak, risk=c.risk, scores=scores,
               target=target.tolist(), wide=wide.tolist(), budget=before["budget"],
               counts=sizes, baseline_replay_delta=float(replay))
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    parent.read_rows()
    ceiling.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The received-CSI comparison changed after reservation.")
    write_json(receipt, proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for n, row in enumerate(pool.map(trial, pending), 1):
                if n == 1 or n % 16 == 0 or n == len(pending):
                    print(n, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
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
    result = {}
    test = ladder.experiment
    cut = test.check_lock()["threshold"]
    for geo in ("regular", "shift"):
        cohort = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for name, panel in (("all", cohort), ("high", [r for r in cohort if r["risk"] >= cut[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = test.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            peer = np.arange(ladder.phy.USERS)[None] != weak[:, None]
            rate = {k: np.asarray([r[k] for r in panel]) for k in ("target", "wide")}
            labels = tuple(panel[0]["scores"])
            rate.update({k: np.asarray([r["scores"][k]["rate"] for r in panel]) for k in labels})
            table = {}
            for key in labels:
                peers = {b: int(((rate[key] < .9 * rate[b] - ceiling.EPSILON) & peer).any(1).sum())
                         for b in ("target", "wide")}
                comparisons = {b: ladder.physical.design.compare(rate[key], rate[b], weak, draws)
                               for b in ("target", "wide", "original", "power", "previous_true_channel") if b != key}
                assert np.isfinite(rate[key]).all()
                table[key] = dict(pairs=comparisons, peer_misses=peers)
                print(geo, name, key, {b: round(v["relative"]["value"] * 100, 2)
                                      for b, v in comparisons.items()}, peers, flush=True)
            result[geo][name] = dict(n=len(panel), results=table,
                    baseline_replay_max_delta=max(r["baseline_replay_delta"] for r in panel),
                    same_bank_protected=sum(r["scores"]["rank_same_bank_truth"]["protected"] for r in panel),
                    bands_using_rank_aware_action=sum(r["scores"]["rank"]["new_bands"] for r in panel))
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for case in roster()[::64]:
            print(trial((*case[:-1], None)), flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
