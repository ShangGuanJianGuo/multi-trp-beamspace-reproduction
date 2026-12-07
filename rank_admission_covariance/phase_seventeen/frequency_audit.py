"""Replay the fixed-span truth diagnostic with successive frequency terms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_fourteen"))
import headroom_audit as audit
from coordination import phy
from hybrid_precoding import alternatives
from projected_csi import coordinates, permitted, transmit
from rate_constrained import constrained_start
from study import file_hash, read_json, write_json

physical = audit.parent
experiment = physical.exp
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return {
        "prior": audit.identity(),
        "manifest": file_hash(audit.DATA / "manifest.json"),
        "source": file_hash(Path(__file__)),
        "protocol": file_hash(PROTOCOL),
    }


def roster():
    return [(seed, group, physical_row, truth_row, DATA / truth_row.name)
            for seed, group, physical_row, truth_row in audit.roster()]


def frequency_terms(channel, bands):
    """Separate the subband center, slope, and higher-order variation."""
    blocks = channel[:, bands].astype(complex, copy=False)
    rb_axis = np.arange(bands.shape[1], dtype=float) - (bands.shape[1] - 1) / 2
    rb_axis /= np.linalg.norm(rb_axis)
    weights = rb_axis.reshape(1, 1, -1, 1, 1, 1, 1)
    center = blocks.mean(axis=2, keepdims=True)
    slope = (blocks * weights).sum(axis=2, keepdims=True) * weights
    return center, slope, blocks - center - slope


def trial(item):
    seed, group, physical_row, truth_row, output = item
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    frame, upstream = physical.frame_for(group)
    scene = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(scene, seed, frame, upstream)
    ctx = physical.reserve_context(frame, upstream, history, settings)
    wait = scope["wait_slots"]
    length = scope["slots_per_interval"]
    periods = np.arange(wait + 1, length + 1) / length
    anchors = periods[[0, -1]]
    start, archive, bases, _, risk = physical.planned_wave(history, ctx, frame, np.r_[0., anchors])
    basis = bases["sensitivity"]
    acquired = np.moveaxis(scene.acquisition, -1, 0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    on_air = acquired.astype(complex) + physical.circular_noise(rng, acquired.shape, 1.)
    known_noise = [np.zeros((len(q), ctx.blocks.shape[1], phy.USERS, phy.RX, q.shape[-1])) for q in basis]
    measured = physical.observe(on_air, ctx.blocks, basis, known_noise)
    h, alternate, prelog, _, _, _ = physical.late_models(
        history, archive["pencil"][1:], ctx, basis, measured, frame, anchors, 1760)
    ref = coordinates(start, basis)
    support = permitted(ctx, basis)
    initial = alternatives(h, h, prelog, ref, ctx.online.roles, support, ctx.weak)
    locked, _ = constrained_start([h, alternate], prelog, ref, initial, support, ctx.weak)
    locked = transmit(locked, basis)

    data = np.moveaxis(scene.data, -1, 1)
    remaining = data[wait:]
    noise = phy.receiver_noise(seed, frame)
    rank = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    receiver = physical.receiver_context(ctx)
    early = np.stack([
        audit.previous.realized_library(data[s:s + 1], noise[s:s + 1], receiver,
                                       start[None], rank[None])[0].mean(0)
        for s in range(wait)
    ])
    causal = audit.previous.realized_library(remaining, noise[wait:], receiver, locked[None], rank[None])[0].mean(0)
    base = physical.combine(early, causal, 128, 0, scope)["uniform"]
    old = read_json(physical_row)
    truth = read_json(truth_row)
    assert risk == old["risk"] == truth["risk"] and ctx.weak == old["weak"] == truth["weak"]
    np.testing.assert_allclose(base, old["scores"]["dense_reused_sensitivity_qos"]["uniform"], atol=3e-10, rtol=0)

    actual_center, actual_slope, _ = frequency_terms(remaining, ctx.blocks)
    prior = physical.forecast(history, np.zeros_like(acquired, dtype=complex), np.zeros_like(ctx.online.roles),
                              frame["observations"]["csi_scale"], periods)["pencil"]
    _, archive_slope, archive_residual = frequency_terms(prior, ctx.blocks)
    truth_inputs = {"oracle_center": actual_center + archive_slope + archive_residual,
                    "oracle_center_linear": actual_center + actual_slope + archive_residual,
                    "oracle_per_rb": remaining[:, ctx.blocks].astype(complex)}
    scores = {"causal_dense": base}
    picks = {}
    supports = {}
    for method, grouped in truth_inputs.items():
        np.testing.assert_allclose(grouped.mean(axis=2, keepdims=True), actual_center, atol=3e-10, rtol=0)
        rebuilt = np.empty_like(remaining, dtype=complex)
        rebuilt[:, ctx.blocks] = grouped
        waveforms, _ = audit.emitted_candidates(rebuilt, ctx, basis, locked)
        actual, chosen = audit.actual_pick(remaining, noise[wait:], ctx, waveforms, locked, rank)
        scores[method] = physical.combine(early, actual, 128, 0, scope)["uniform"]
        picks[method] = chosen
        other = np.arange(phy.USERS) != ctx.weak
        supports[method] = bool((np.asarray(scores[method])[other] >= .90 * np.asarray(base)[other] - 1e-8).all())
        assert supports[method], (seed, method)
    np.testing.assert_allclose(scores["oracle_per_rb"], truth["scores"]["truth_fixed_span"], atol=3e-10, rtol=0)
    value = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, scores=scores, choices=picks,
                 protected=supports, modes=sum(q.shape[-1] for q in basis))
    if output is not None:
        write_json(output, value)
    return value


def collect(upstream, workers):
    audit.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The frozen frequency study does not match its stored rows.")
    write_json(stamp, proof)
    cases = roster()
    pending = [case for case in cases if not case[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, value in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), value["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {path.name: file_hash(path) for *_, path in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, _, path in roster():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    result = {}
    limits = experiment.check_lock()["threshold"]
    for geo in ("regular", "shift"):
        same = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for subset, selected in (("all", same), ("high", [r for r in same if r["risk"] >= limits[geo]])):
            weak = np.asarray([r["weak"] for r in selected])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in selected]), 8000, 1710230)
            score = {k: np.asarray([r["scores"][k] for r in selected]) for k in selected[0]["scores"]}
            compare = physical.design.compare
            deltas = {k: compare(v, score["causal_dense"], weak, draws) for k, v in score.items() if k != "causal_dense"}
            increments = {
                "linear_given_center": compare(score["oracle_center_linear"], score["oracle_center"], weak, draws),
                "per_rb_given_linear": compare(score["oracle_per_rb"], score["oracle_center_linear"], weak, draws),
            }
            result[geo][subset] = dict(n=len(selected), vs_causal=deltas, incremental=increments)
            print(geo, subset, len(selected),
                  {k: round(v["relative"]["value"] * 100, 2) for k, v in {**deltas, **increments}.items()}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), results=result, manifest=file_hash(DATA / "manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        seed, group, physical_row, truth_row, _ = roster()[0]
        one = trial((seed, group, physical_row, truth_row, None))
        assert one["modes"] <= 24
        print("Matched causal and per-RB oracle replay, rate floors, and shared frequency centers passed.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
