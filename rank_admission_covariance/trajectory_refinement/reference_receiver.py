"""Compare predicted reference floors under matched receiver and observation assumptions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import field_forecast as field
from retained_history import extended_archive, references
from virtual_guard import complete_fields, native_prior, virtual_observation, wide_rate
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reference_receiver_development"
PROTOCOL = ROOT / "reference_receiver_protocol.json"
source, ladder = field.source, field.ladder
read_json, write_json, file_hash = field.read_json, field.write_json, field.file_hash


def all_reference_plans(case, archive, forecasts):
    old = case.history
    visible = source.observed(case, archive)
    prior4 = native_prior(visible, old)
    prior8 = native_prior(visible, archive)
    virtual4 = SimpleNamespace(**vars(visible), sampled=virtual_observation(visible, prior4))
    virtual8 = SimpleNamespace(**vars(visible), sampled=virtual_observation(visible, prior8))
    sparse4, wide4, _ = references(virtual4, old)
    sparse8, wide8, _ = references(virtual8, archive)
    full = complete_fields(visible, prior8, forecasts)
    return sparse4, wide4, sparse8, wide8, full, visible


def synthetic_dmrs(case):
    rng = np.random.default_rng(381924)
    shape = (4, 8, case.ctx.blocks.size, ladder.phy.USERS, ladder.phy.RX, ladder.phy.STREAMS, 2)
    raw = rng.standard_normal(shape, dtype=np.float32)
    return (raw[..., 0] + 1j * raw[..., 1]) / 2


def guard_models(case, archive, estimates):
    sparse4, wide4, sparse8, wide8, native, observed = all_reference_plans(case, archive, estimates)
    ctx = case.ctx
    forecast = source.prior.ranked.reference_forecasts
    s4 = SimpleNamespace(**vars(observed))
    s8 = SimpleNamespace(**vars(observed))
    s4.incumbents, s8.incumbents = [w for w, _ in sparse4], [w for w, _ in sparse8]
    ideal = np.stack((forecast(s4, estimates)[1], wide_rate(observed, native, wide4),
                      forecast(s8, estimates)[1], wide_rate(observed, native, wide8)), axis=1)
    return ideal, (sparse4, wide4, sparse8, wide8), native


def receiver_model(case, estimates, plans, native, noise):
    ctx = case.ctx
    member = SimpleNamespace(blocks=ctx.blocks[:, source.earlier.RB_SAMPLES],
                             availability=np.ones_like(ctx.availability))
    actual = ladder.previous.realized_library
    start_rank = np.full((1, len(ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
    radio = read_json(ladder.physical.PROTO)["physical_scope"]
    re_count = radio["symbols_per_slot"] * radio["re_per_symbol"]
    dense_prefix = np.array([case.post - 128 / re_count, case.post]) / 8
    start_modal = ladder.coordinates(case.ref, case.modes)
    values = []
    for small, wide in zip(estimates, native):
        batch = []
        for draw in noise:
            prefix = [
                sum(w * actual(model[t:t + 1], draw[t:t + 1], member, beam[None], start_rank)[0].mean(0)
                    for t, w in enumerate(weight))
                for model, beam, weight in ((small, start_modal, case.prefix_weights),
                                            (wide, case.ref, dense_prefix))
            ]
            scores = []
            for i, plan in enumerate(plans):
                dense = i % 2
                h = wide if dense else small
                score = prefix[dense].copy()
                for (a, b), (wave, rank) in zip(((2, 3), (3, 8)), plan):
                    v = wave if dense else ladder.coordinates(wave, case.modes)
                    group = actual(h[a:b], draw[a:b], member, v[None], rank[None])[0].mean(0)
                    score += (b - a) * case.post / 8 * group
                scores.append(score)
            batch.append(scores)
        values.append(np.mean(batch, axis=0))
    return np.asarray(values)


def jobs():
    return [(seed, group, DATA / path.name) for seed, group, split, path in field.roster()
            if split == "validation"]


def identity():
    return dict(field=field.identity(), source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def trial(job):
    seed, group, out = job
    case = setup(seed, group)
    archive = extended_archive(case)
    estimates = field.predictors(case, archive)[:2]
    ideal, plans, native = guard_models(case, archive, estimates)
    matched = receiver_model(case, estimates, plans, native, synthetic_dmrs(case))
    truth = emitted_references(case, archive)
    row = dict(seed=seed, group=group, weak=case.ctx.weak, ideal=ideal.tolist(),
               receiver=matched.tolist(), truth=truth.tolist())
    if out is not None:
        write_json(out, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The reference receiver diagnostic differs from its receipt.")
    write_json(stamp, proof)
    roster = jobs()
    pending = [job for job in roster if not job[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 4 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in roster})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        rows.append(row)
    results = {}
    for group in ("all", "regular", "shift"):
        panel = rows if group == "all" else [r for r in rows if r["group"].startswith(group)]
        real = np.asarray([r["truth"] for r in panel])
        peers = np.arange(real.shape[-1])[None] != np.asarray([r["weak"] for r in panel])[:, None]
        metrics = {}
        for name in ("ideal", "receiver"):
            modeled = np.asarray([r[name] for r in panel]).mean(1)
            difference = modeled - real
            floor = .9 * (modeled.max(1) - real.max(1))[peers]
            metrics[name] = dict(floor_bias=float(floor.mean()), floor_mae=float(abs(floor).mean()),
                                 underprediction=float(np.mean(floor < 0.)),
                                 by_reference_bias=[float(difference[:, i][peers].mean())
                                                    for i in range(difference.shape[1])],
                                 by_reference_mae=[float(abs(difference[:, i][peers]).mean())
                                                   for i in range(difference.shape[1])])
        results[group] = dict(n=len(panel), metrics=metrics)
        print(group, len(panel), metrics, flush=True)
    write_json(ROOT / "reference_receiver.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                     results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        result = trial((*jobs()[0][:-1], None))
        print(result["seed"], np.array(result["receiver"]).shape, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
