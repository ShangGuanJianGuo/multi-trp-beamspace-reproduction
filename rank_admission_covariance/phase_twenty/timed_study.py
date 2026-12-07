"""Audit scheduled projected pilots and report arrival with measured data-window rates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_nineteen"))
import arrival_audit as prior
from coordination import design_samples, phy
from hybrid_precoding import energy
from projected_csi import forecast_response, projected_truth
from refresh_packet import dense_snapshot, past_phase
from streaming_study import full_bases, sparse_qos
from study import file_hash, read_json, write_json

physical = prior.physical
experiment = prior.experiment
previous = physical.previous
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
CONTROLS = ("sparse_incumbent", "dense_incumbent", "dense_0", "dense_1",
            "sensitivity_0", "energy_1")


@dataclass(frozen=True)
class Report:
    acquired: int
    delivered: int
    payload: bytes
    pilot_re: int
    basis_bits: int
    dense: bool

    def decode(self, tick, span, blocks, shape):
        if tick < self.delivered:
            raise ValueError("The CSI report has not arrived.")
        if not self.dense:
            return physical.unpack(self.payload, span, phy.USERS, phy.RX, physical.decode_complex)
        values = np.empty(shape, dtype=complex)
        width = len(self.payload) // (phy.USERS * phy.TRPS)
        for u, l in np.ndindex(shape[1:3]):
            head = (u * phy.TRPS + l) * width
            values[:, u, l] = physical.decode_complex(self.payload[head:head + width - 2], values[:, u, l].shape)
        return [x.mean(axis=1) for x in measure(values, span, blocks)]


def identity():
    reused = ("phase_five/coordination.py", "phase_six/subband_study.py", "phase_seven/hybrid_precoding.py",
              "phase_eight/spectral_prediction.py", "phase_thirteen/streaming_study.py")
    return dict(parent=prior.identity(), manifest=file_hash(prior.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                reused={name: file_hash(ROOT.parent / name) for name in reused})


def roster():
    return [(seed, group, old, DATA / old.name) for seed, group, _, _, old in prior.roster()]


def measure(snapshot, span, blocks):
    zeros = [np.zeros((len(q), blocks.shape[1], phy.USERS, phy.RX, q.shape[-1])) for q in span]
    return physical.observe(snapshot, blocks, span, zeros)


def encode(snapshot, span, ctx, tick, wait, index):
    dense = index is None
    if dense:
        _, payload = dense_snapshot(snapshot)
        assert len(payload) * 8 == 590336
    else:
        payload, active = physical.serialize(measure(snapshot, span, ctx.blocks), physical.encode_complex, 1760)
        assert active <= 14080 == len(payload) * 8
    count = sum(q.shape[-1] for q in span)
    return Report(tick, tick + wait, payload, count, 0 if dense else len(index) * 8, dense)


def solve(ctx, span, reference, models):
    first, avail = design_samples(models[0][0], ctx, models[0][1])
    other, _ = design_samples(models[1][0], ctx, models[1][1])
    update, _ = sparse_qos(ctx, span, first, other, avail, reference)
    return update["qos"]


def slot_rates(data, noise, ctx, wave, rank):
    rx = physical.receiver_context(ctx)
    return np.stack([previous.realized_library(data[t:t + 1], noise[t:t + 1], rx,
                                               wave[None], rank[None])[0].mean(axis=0)
                     for t in range(len(data))])


def score(raw, report, scope):
    slots = scope["slots_per_interval"]
    per_slot = scope["symbols_per_slot"] * scope["re_per_symbol"]
    reserved = np.full(slots, scope["dmrs_per_rb_per_slot"])
    reserved[report.acquired] += report.pilot_re
    assert reserved.max() <= per_slot
    assert reserved.sum() == slots * scope["dmrs_per_rb_per_slot"] + report.pilot_re
    available = 1 - reserved / per_slot
    return dict(net=(available[:, None] * raw).mean(axis=0).tolist(),
                uniform=(available.mean() * raw.mean(axis=0)).tolist(),
                slots=raw.tolist(), pilot_per_slot=reserved.tolist())


def trial(item):
    seed, group, old_file, output = item
    settings = read_json(physical.PROTO)
    from_timing = read_json(PROTOCOL)["timing"]
    scope = settings["physical_scope"]
    wait = from_timing["feedback_wait_slots"]
    slots = from_timing["slots_per_interval"]
    assert (wait, slots) == (scope["wait_slots"], scope["slots_per_interval"])
    frame, up = physical.frame_for(group)
    assert frame["grid"]["slot_ms"] == from_timing["slot_ms"]
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    scale = frame["observations"]["csi_scale"]
    ordinary_times = np.asarray(((wait + 1) / slots, 1.))
    ref, archive, bases, bits, risk = physical.planned_wave(history, ctx, frame, np.r_[0., ordinary_times])
    exact = np.moveaxis(rays.acquisition, -1, 0)
    zeros = np.zeros_like(exact, dtype=complex)
    grid = np.moveaxis(rays.data, -1, 1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    thermal = physical.circular_noise(rng, exact.shape, 1.)
    dmrs = phy.receiver_noise(seed, frame)
    rank = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    unmodified = slot_rates(grid, dmrs, ctx, ref, rank)
    limit = energy(ref).sum(axis=0)
    bases["dense"] = full_bases(len(ctx.blocks))
    bits["dense"] = None
    timing = (from_timing["early_capture_slot"], from_timing["late_capture_slot"])
    values = {}
    ledger = {}
    for family, span in bases.items():
        phase = past_phase(history, span, ctx.blocks, scale)
        for offset in timing:
            sample = exact if offset == 0 else grid[offset - 1]
            report = encode(sample.astype(complex) + thermal, span, ctx, offset, wait, bits[family])
            assert report.acquired < report.delivered < slots
            decoded = report.decode(report.delivered, span, ctx.blocks, exact.shape)
            if family == "dense":
                decoded_coordinates, restored = dense_snapshot(sample.astype(complex) + thermal)
                assert report.payload == restored
                for given, expected in zip(decoded, measure(decoded_coordinates, span, ctx.blocks)):
                    np.testing.assert_array_equal(given, expected.mean(axis=1))
            times = np.asarray(((report.delivered + 1) / slots, 1.))
            closed = physical.forecast(history, zeros, np.zeros_like(ctx.online.roles), scale,
                                       np.r_[offset / slots, times])["pencil"]
            projected = projected_truth(closed, ctx.blocks, span)
            innovation = prior.innovation_model(projected, ctx, span, decoded, phase, times - offset / slots)
            models = {f"{family}_{offset}": innovation}
            if offset == 0 and family in {"sensitivity", "dense"}:
                name = "sparse_incumbent" if family == "sensitivity" else "dense_incumbent"
                models[name] = forecast_response(history, archive["pencil"][1:], span, decoded,
                                                 ctx.blocks, scale, times)
            for label, model in models.items():
                wave, layers = solve(ctx, span, ref, model)
                previous.check_waves(wave[None], layers[None], ctx)
                assert (energy(wave).sum(axis=0) <= limit + 8e-7).all()
                raw = np.concatenate((unmodified[:report.delivered],
                                      slot_rates(grid[report.delivered:], dmrs[report.delivered:], ctx, wave, layers)))
                values[label] = score(raw, report, scope)
                ledger[label] = dict(pilot=report.pilot_re, source_bits=len(report.payload) * 8,
                                     basis_bits=report.basis_bits, acquired=report.acquired,
                                     delivered=report.delivered, energy=energy(wave).sum(axis=0).tolist())

    old = read_json(old_file)
    old_uniform = np.asarray(old["scores"]["causal_dense"])
    sparse_uniform = np.asarray(values["sparse_incumbent"]["uniform"])
    nominal = scope["symbols_per_slot"] * scope["re_per_symbol"]
    dmrs_re = scope["dmrs_per_rb_per_slot"]
    common_fraction = 1 - (dmrs_re + 128 / slots) / nominal
    sparse_fraction = 1 - (dmrs_re + ledger["sparse_incumbent"]["pilot"] / slots) / nominal
    np.testing.assert_allclose(sparse_uniform / sparse_fraction, old_uniform / common_fraction, rtol=0., atol=3e-10)
    assert (ctx.weak, risk) == (old["weak"], old["risk"])
    row = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, scores=values, ledger=ledger,
               default_slots=unmodified.tolist(), cap=limit.tolist())
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    prior.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("A different timing test has already used the output directory.")
    write_json(stamp, proof)
    cases = roster()
    pending = [k for k in cases if not k[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {path.name: file_hash(path) for *_, path in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, path in roster():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def paired(rows, basis, seed):
    weak = np.asarray([r["weak"] for r in rows])
    draw = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in rows]), 8000, seed)
    rate = {k: np.asarray([r["scores"][k][basis] for r in rows]) for k in rows[0]["scores"]}
    comparisons = {}
    target = "sensitivity_1"
    guard = {}
    compare = physical.design.compare
    peer = np.arange(phy.USERS)[None, :] != weak[:, None]
    for base in CONTROLS:
        comparisons[base] = compare(rate[target], rate[base], weak, draw)
        guard[base] = int((((rate[target] < .9 * rate[base] - 1e-8) & peer).any(axis=1)).sum())
    timing = {selector: compare(rate[f"{selector}_1"], rate[f"{selector}_0"], weak, draw)
              for selector in ("energy", "sensitivity", "dense")}
    slot_diff = {}
    for family in ("energy", "sensitivity", "dense"):
        now = np.asarray([r["scores"][f"{family}_0"]["slots"] for r in rows])
        late = np.asarray([r["scores"][f"{family}_1"]["slots"] for r in rows])
        slot_diff[family] = (late - now)[np.arange(len(rows)), :, weak].mean(axis=0).tolist()
    return dict(comparison=comparisons, peer_misses=guard, matched_timing=timing, weak_raw_by_slot=slot_diff)


def evaluate():
    rows = read_rows()
    threshold = experiment.check_lock()["threshold"]
    report = {}
    for geo in ("regular", "shift"):
        items = [r for r in rows if r["group"].startswith(geo)]
        report[geo] = {}
        for name, chosen in (("all", items), ("high", [r for r in items if r["risk"] >= threshold[geo]])):
            study = {measure: paired(chosen, measure, 2031029) for measure in ("net", "uniform")}
            report[geo][name] = dict(n=len(chosen), **study)
            delta = study["net"]["comparison"]
            print(geo, name, len(chosen), {k: round(v["relative"]["value"] * 100, 3) for k, v in delta.items()},
                  flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), results=report, manifest=file_hash(DATA / "manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        forbidden = Report(1, 3, bytes(), 24, 240, False)
        try:
            forbidden.decode(2, [], None, ())
        except ValueError as err:
            assert str(err) == "The CSI report has not arrived."
        else:
            raise AssertionError("Premature report access succeeded.")
        for seed, group, old, _ in roster()[::64]:
            shot = trial((seed, group, old, None))
            for key, cell in shot["ledger"].items():
                assert cell["delivered"] == cell["acquired"] + 2
                np.testing.assert_array_equal(shot["scores"][key]["slots"][:cell["delivered"]],
                                              shot["default_slots"][:cell["delivered"]])
        print("Both deployment geometries pass the received-report gate, pilot placement and incumbent replay.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
