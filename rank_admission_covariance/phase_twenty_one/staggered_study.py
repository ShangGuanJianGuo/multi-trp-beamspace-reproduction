"""Test staggered sounding and feedback in the same reference and residual span."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty"))
import timed_study as timing
from hybrid_precoding import energy
from projected_csi import projected_truth
from refresh_packet import past_phase
from study import file_hash, read_json, write_json

physical = timing.physical
experiment = timing.experiment
previous = timing.previous
phy = timing.phy
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
BASELINES = ("eager_sensitivity", "eager_energy", "staged_energy", "sparse_incumbent",
             "dense_replan", "dense_incumbent", "dense_0", "dense_1")


def identity():
    return dict(timing=timing.identity(), manifest=file_hash(timing.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)))


def roster():
    return [(seed, group, old, DATA / old.name) for seed, group, _, old in timing.roster()]


def packet(snapshot, span, ctx, tick, wait, size, basis_bits):
    bits, used = physical.serialize(timing.measure(snapshot, span, ctx.blocks), physical.encode_complex, size)
    count = sum(q.shape[-1] for q in span)
    assert used <= size * 8
    return timing.Report(tick, tick + wait, bits, count, basis_bits, False)


def forecast_part(ctx, scale, history, closed, span, report, release, targets, slots, shape):
    """Only delivered packets update the forecast at this release."""
    ask = [report.acquired, *targets]
    forecast = projected_truth(np.stack([closed[t] for t in ask]), ctx.blocks, span)
    slope = past_phase(history, span, ctx.blocks, scale)
    lag = (np.asarray(targets) - report.acquired) / slots
    decoded = report.decode(release, span, ctx.blocks, shape)
    return timing.prior.innovation_model(forecast, ctx, span, decoded, slope, lag)


def join(parts, roots):
    stitched = [m.copy() for m in parts[0]]
    right = parts[1]
    for target, extra in zip(stitched, right):
        for station, root in enumerate(roots):
            target[:, :, :, station, :, root:] = extra[:, :, :, station, :, :phy.TX - root]
    return stitched


def ledger_score(raw, reports, scope, energies, wave_bits):
    total = len(raw)
    nominal = scope["symbols_per_slot"] * scope["re_per_symbol"]
    taken = np.full(total, scope["dmrs_per_rb_per_slot"])
    for item in reports:
        taken[item.acquired] += item.pilot_re
    assert (taken <= nominal).all()
    free = 1 - taken / nominal
    return dict(net=(free[:, None] * raw).mean(axis=0).tolist(), slots=raw.tolist(), pilot_per_slot=taken.tolist(),
                time=[dict(acquired=r.acquired, delivered=r.delivered, pilot=r.pilot_re) for r in reports],
                pilot=sum(r.pilot_re for r in reports), response_bits=sum(len(r.payload) * 8 for r in reports),
                basis_bits=sum(r.basis_bits for r in reports), emitted_wave_bits=wave_bits,
                station_energy=energies)


def trial(item):
    seed, group, old_file, out = item
    old = read_json(old_file)
    protocol = read_json(PROTOCOL)
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    n = scope["slots_per_interval"]
    wait = scope["wait_slots"]
    late = wait + 1
    assert (n, wait) == (8, 2)
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    scale = frame["observations"]["csi_scale"]
    reference, _, bases, indices, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(reference).sum(axis=0)
    np.testing.assert_array_equal(cap, old["cap"])
    assert (risk, ctx.weak) == (old["risk"], old["weak"])

    current = np.moveaxis(rays.acquisition, -1, 0)
    data = np.moveaxis(rays.data, -1, 1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    thermal = physical.circular_noise(rng, current.shape, 1.)
    at_zero = current.astype(complex) + thermal
    at_one = data[0].astype(complex) + thermal
    dmrs = phy.receiver_noise(seed, frame)
    ranks = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    first_two = timing.slot_rates(data[:wait], dmrs[:wait], ctx, reference, ranks)
    np.testing.assert_array_equal(first_two, old["default_slots"][:wait])

    timeline = np.array([0, 1, wait + 1, late + 1, n])
    silent = np.zeros_like(current, dtype=complex)
    archive = physical.forecast(history, silent, np.zeros_like(ctx.online.roles), scale, timeline / n)["pencil"]
    closed = dict(zip(timeline, archive))
    first_times = (wait + 1, wait + 1)
    late_times = (late + 1, n)
    dims = protocol["packets"]
    scores = {}
    message_bits = 2 * reference.size * 64

    def emit(name, span_first, model_first, span_last, model_last, reports):
        first, rank_first = timing.solve(ctx, span_first, reference, model_first)
        tail, rank_tail = timing.solve(ctx, span_last, reference, model_last)
        previous.check_waves(np.stack((first, tail)), np.stack((rank_first, rank_tail)), ctx)
        checks = np.stack((energy(first).sum(0), energy(tail).sum(0)))
        assert (checks <= cap + 8e-7).all()
        normal = timing.slot_rates(data[wait:late], dmrs[wait:late], ctx, first, rank_first)
        after = timing.slot_rates(data[late:], dmrs[late:], ctx, tail, rank_tail)
        scores[name] = ledger_score(np.concatenate((first_two, normal, after)), reports, scope, checks.tolist(),
                                    message_bits)

    def prediction(span, report, release, samples):
        return forecast_part(ctx, scale, history, closed, span, report, release, samples, n, current.shape)

    roots = (2 * ctx.online.roles.sum(axis=0)).astype(int)
    reference_span = [q[..., :r] for q, r in zip(bases["sensitivity"], roots)]
    for q, base, rank in zip(bases["energy"], reference_span, roots):
        np.testing.assert_array_equal(q[..., :rank], base)
    early = packet(at_zero, reference_span, ctx, 0, wait, dims["reference_bytes"], 0)
    base_first = prediction(reference_span, early, wait, first_times)
    base_last = prediction(reference_span, early, late, late_times)
    for method, span in bases.items():
        residual = [q[..., r:] for q, r in zip(span, roots)]
        same = packet(at_zero, residual, ctx, 0, wait, dims["residual_bytes"], len(indices[method]) * 8)
        fresh = packet(at_one, residual, ctx, 1, wait, dims["residual_bytes"], len(indices[method]) * 8)
        fully_first = join((base_first, prediction(residual, same, wait, first_times)), roots)
        fully_last = join((base_last, prediction(residual, same, late, late_times)), roots)
        fresh_last = join((base_last, prediction(residual, fresh, late, late_times)), roots)
        emit(f"eager_{method}", span, fully_first, span, fully_last, (early, same))
        emit(f"staged_{method}", reference_span, base_first, span, fresh_last, (early, fresh))

    dense = timing.full_bases(len(ctx.blocks))
    whole = timing.encode(at_zero, dense, ctx, 0, wait, None)
    emit("dense_replan", dense, prediction(dense, whole, wait, first_times),
         dense, prediction(dense, whole, late, late_times), (whole,))
    for key, info in scores.items():
        assert info["emitted_wave_bits"] == message_bits
        if key == "dense_replan":
            assert (info["pilot"], info["response_bits"]) == (128, 590336)
        else:
            assert info["pilot"] <= 24
            assert info["response_bits"] == dims["sparse_total_source_bits"]
            assert info["basis_bits"] == dims["basis_source_bits"]
    for k in ("sensitivity", "energy"):
        eager, staged = (scores[f"{a}_{k}"] for a in ("eager", "staged"))
        assert (eager["pilot"], eager["response_bits"]) == (staged["pilot"], staged["response_bits"])
        np.testing.assert_array_equal(eager["slots"][:wait], staged["slots"][:wait])
    assert scores["staged_energy"]["slots"][:late] == scores["staged_sensitivity"]["slots"][:late]
    record = dict(seed=seed, group=group, risk=risk, weak=ctx.weak, scores=scores,
                  previous={k: old["scores"][k]["net"] for k in ("sparse_incumbent", "dense_incumbent", "dense_0", "dense_1")})
    if out is not None:
        write_json(out, record)
    return record


def collect(upstream, workers):
    timing.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The staggered-probe test has different inputs.")
    write_json(stamp, proof)
    rows = roster()
    unfinished = [x for x in rows if not x[-1].exists()]
    if unfinished:
        since = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, cell in enumerate(pool.map(trial, unfinished), 1):
                if i == 1 or i % 16 == 0 or i == len(unfinished):
                    print(i, len(unfinished), cell["seed"], round(perf_counter() - since, 1), flush=True)
    write_json(DATA / "manifest.json", {dst.name: file_hash(dst) for *_, dst in rows})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    result = []
    for seed, group, _, dst in roster():
        assert manifest[dst.name] == file_hash(dst)
        item = read_json(dst)
        assert (item["seed"], item["group"]) == (seed, group)
        result.append(item)
    return result


def evaluate():
    all_rows = read_rows()
    cut = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular", "shift"):
        items = [r for r in all_rows if r["group"].startswith(geo)]
        result[geo] = {}
        for subset, rows in (("all", items), ("high", [r for r in items if r["risk"] >= cut[geo]])):
            groups = np.asarray([r["group"] for r in rows])
            draws = experiment.old.bootstrap_indices(groups, 8000, 2108039)
            weak = np.asarray([r["weak"] for r in rows])
            mask = np.arange(phy.USERS)[None] != weak[:, None]
            data = {k: np.asarray([r["scores"][k]["net"] for r in rows]) for k in rows[0]["scores"]}
            data.update({k: np.asarray([r["previous"][k] for r in rows]) for k in rows[0]["previous"]})
            target = data["staged_sensitivity"]
            contrast = {k: physical.design.compare(target, data[k], weak, draws) for k in BASELINES}
            misses = {k: int((((target < .90 * data[k] - 1e-8) & mask).any(1)).sum()) for k in BASELINES}
            stage = np.asarray([r["scores"]["staged_sensitivity"]["slots"] for r in rows])
            eager = np.asarray([r["scores"]["eager_sensitivity"]["slots"] for r in rows])
            diff = (stage - eager)[np.arange(len(rows)), :, weak].mean(axis=0)
            result[geo][subset] = dict(n=len(rows), compared=contrast, peer_misses=misses, weak_rate_by_slot=diff.tolist())
            print(geo, subset, len(rows), {k: round(v["relative"]["value"] * 100, 3) for k, v in contrast.items()},
                  flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), results=result, manifest=file_hash(DATA / "manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, group, old, _ in roster()[::64]:
            trial((seed, group, old, None))
        print("Matched bytes and pilot modes, exact startup, and fixed emitted energy pass in both geometries.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
