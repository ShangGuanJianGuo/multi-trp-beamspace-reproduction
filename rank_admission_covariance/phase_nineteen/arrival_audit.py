"""Separate projected measurement quality and observation age."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_seventeen"))
sys.path.insert(0, str(ROOT.parent / "phase_thirteen"))
import frequency_audit as frequency
from coordination import design_samples, phy
from hybrid_precoding import alternatives
from projected_csi import coordinates, forecast_response, permitted, projected_truth, transmit
from rate_constrained import constrained_start
from refresh_packet import past_phase
from study import file_hash, read_json, write_json

DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
physical = frequency.physical
audit = frequency.audit
experiment = frequency.experiment


def identity():
    return dict(parent=frequency.identity(), manifest=file_hash(frequency.DATA / "manifest.json"),
                packet_phase=file_hash(ROOT.parent / "phase_thirteen" / "refresh_packet.py"),
                source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def roster():
    return [(seed, group, old, freq, DATA / freq.name) for seed, group, old, _, freq in frequency.roster()]


def innovation_model(prior, context, basis, report, phase, lag):
    """Update projected band centers and propagate only the observed delta."""
    stable = prior[1:].copy()
    rotated = stable.copy()
    for l, q in enumerate(basis):
        cols = q.shape[-1]
        p = prior[:, :, :, l, :, :cols]
        constant = stable[:, :, :, l, :, :cols]
        moving = rotated[:, :, :, l, :, :cols]
        for b, rb in enumerate(context.blocks):
            anchor = p[0, rb].mean(axis=0)
            delta = report[l][b] - anchor
            spin = np.exp(1j * lag[:, None] * phase[b, :, l])
            constant[:, rb] += delta[None, None]
            moving[:, rb] += (delta[None] * spin[..., None, None])[:, None]
    return rotated, stable


def trial(item):
    seed, group, old_file, frequency_file, output = item
    prior = read_json(old_file)
    reference = read_json(frequency_file)
    scope = read_json(physical.PROTO)
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, scope)
    config = scope["physical_scope"]
    wait, slots = config["wait_slots"], config["slots_per_interval"]
    times = np.asarray(((wait + 1) / slots, 1.))
    scale = frame["observations"]["csi_scale"]
    start, archive, bases, _, risk = physical.planned_wave(history, ctx, frame, np.r_[0., times])
    basis = bases["sensitivity"]
    role = permitted(ctx, basis)

    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    instant = np.moveaxis(rays.acquisition, -1, 0)
    buffers = [np.zeros((len(q), ctx.blocks.shape[1], phy.USERS, phy.RX, q.shape[-1])) for q in basis]

    def noiseless_response(sample):
        return [m.mean(axis=1) for m in physical.observe(sample, ctx.blocks, basis, buffers)]

    noisy = instant.astype(complex) + physical.circular_noise(rng, instant.shape, 1.)
    samples = physical.observe(noisy, ctx.blocks, basis, buffers)
    packet, bits = physical.serialize(samples, physical.encode_complex, 1760)
    assert len(packet) * 8 == 14080 and bits <= 14080
    y = physical.unpack(packet, basis, phy.USERS, phy.RX, physical.decode_complex)
    exact = noiseless_response(instant)
    estimate = archive["pencil"][1:]
    noisy_model = forecast_response(history, estimate, basis, y, ctx.blocks, scale, times)
    exact_model = forecast_response(history, estimate, basis, exact, ctx.blocks, scale, times)

    def flatten(hypotheses):
        head, reserve = design_samples(hypotheses[0][0], ctx, hypotheses[0][1])
        alt, _ = design_samples(hypotheses[1][0], ctx, hypotheses[1][1])
        return [head, alt], reserve

    time_zero, reserve = flatten(noisy_model)
    initial = coordinates(start, basis)
    seeds = alternatives(time_zero[0], time_zero[0], reserve, initial, ctx.online.roles, role, ctx.weak)
    z, _ = constrained_start(time_zero, reserve, initial, seeds, role, ctx.weak)
    locked = transmit(z, basis)
    anchor = coordinates(locked, basis)
    data = np.moveaxis(rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    rank = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    rx = physical.receiver_context(ctx)
    early = np.stack([audit.previous.realized_library(data[i:i + 1], noise[i:i + 1], rx, start[None], rank[None])[0].mean(0)
                      for i in range(wait)])
    post = data[wait:]
    realized = audit.previous.realized_library(post, noise[wait:], rx, locked[None], rank[None])[0].mean(0)
    causal = physical.combine(early, realized, 128, 0, config)["uniform"]
    assert (risk, ctx.weak) == (prior["risk"], prior["weak"]) == (reference["risk"], reference["weak"])
    np.testing.assert_allclose(causal, reference["scores"]["causal_dense"], rtol=0, atol=3e-10)

    t_recent = wait / slots
    present = noiseless_response(data[wait - 1])
    closed = physical.forecast(history, np.zeros_like(instant, dtype=complex), np.zeros_like(ctx.online.roles),
                               scale, np.r_[0., t_recent, times])["pencil"]
    past = projected_truth(closed, ctx.blocks, basis)
    phase = past_phase(history, basis, ctx.blocks, scale)
    initial_prior = past[[0, 2, 3]]
    recent_prior = past[1:]
    arms = {
        "noisy_t0": noisy_model,
        "exact_t0": exact_model,
        "innovation_noisy_t0": innovation_model(initial_prior, ctx, basis, y, phase, times),
        "innovation_exact_t0": innovation_model(initial_prior, ctx, basis, exact, phase, times),
        "innovation_exact_recent": innovation_model(recent_prior, ctx, basis, present, phase, times - t_recent),
    }
    scores = dict(causal_dense=causal, exact_each_time=reference["scores"]["oracle_center"])
    picks = {}
    for key, hypotheses in arms.items():
        fields, reserve = flatten(hypotheses)
        library = alternatives(fields[0], fields[0], reserve, anchor, ctx.online.roles, role, ctx.weak)
        update, _ = constrained_start(fields, reserve, anchor, library, role, ctx.weak, iterations=30)
        emitted = [transmit(candidate, basis) for candidate in [*library, update]]
        achieved, chosen = audit.actual_pick(post, noise[wait:], ctx, emitted, locked, rank)
        value = physical.combine(early, achieved, 128, 0, config)["uniform"]
        scores[key] = value
        picks[key] = chosen
        peer = np.arange(phy.USERS) != ctx.weak
        assert (np.asarray(value)[peer] >= .9 * np.asarray(causal)[peer] - 1e-8).all()
    row = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, scores=scores, choices=picks,
               modes=sum(q.shape[-1] for q in basis), bits=len(packet) * 8)
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    frequency.read_rows()
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The arrival test was already started with different inputs.")
    write_json(stamp, proof)
    items = roster()
    pending = [x for x in items if not x[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in items})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, _, _, p in roster():
        assert file_hash(p) == manifest[p.name]
        row = read_json(p)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    thresholds = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for subset, panel in (("all", group), ("high", [r for r in group if r["risk"] >= thresholds[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 1904163)
            rates = {k: np.asarray([r["scores"][k] for r in panel]) for k in panel[0]["scores"]}

            def delta(a, b):
                return physical.design.compare(rates[a], rates[b], weak, draws)

            vs_causal = {k: delta(k, "causal_dense") for k in rates if k != "causal_dense"}
            matched = {
                "quality_forecast": delta("exact_t0", "noisy_t0"),
                "quality_innovation": delta("innovation_exact_t0", "innovation_noisy_t0"),
                "recency_given_quality": delta("innovation_exact_recent", "innovation_exact_t0"),
            }
            result[geo][subset] = dict(n=len(panel), vs_causal=vs_causal, matched=matched)
            print(geo, subset, len(panel),
                  {k: round(v["relative"]["value"] * 100, 2) for k, v in {**vs_causal, **matched}.items()}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), results=result, manifest=file_hash(DATA / "manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    if options.action == "smoke":
        experiment.init(options.upstream)
        for seed, group, old, freq, _ in roster()[::64]:
            row = trial((seed, group, old, freq, None))
            assert row["modes"] <= 24
        print("Both geometries reproduce the common waveform and mask. QoS and evidence checks passed.", flush=True)
    elif options.action == "collect":
        collect(options.upstream, options.workers)
    else:
        evaluate()
