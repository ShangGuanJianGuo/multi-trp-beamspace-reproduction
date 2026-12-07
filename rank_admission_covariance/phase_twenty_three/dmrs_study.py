"""Reuse delivered data-pilot observations for coherent stream reshaping."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_two"))
import denoising_study as denoising
from common_mixing import modeled_metrics, optimize, rank_bank
from coordination import RB_SAMPLES
from hybrid_precoding import energy
from study import file_hash, read_json, write_json

stagger = denoising.staggered
timing = denoising.timing
previous = denoising.previous
physical = denoising.physical
experiment = denoising.experiment
phy = timing.phy
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"


def identity():
    return dict(old=denoising.identity(), manifest=file_hash(denoising.DATA / "manifest.json"),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                mixing=file_hash(ROOT / "common_mixing.py"))


def roster():
    clocks = {seed: path for seed, _, _, path in timing.roster()}
    return [(seed, group, clocks[seed], denoised, DATA / denoised.name)
            for seed, group, _, _, denoised in denoising.roster()]


def fields(channel, reference):
    """All effects of the original beams, in the same receive order as the DMRS noise."""
    ports = phy.TRPS * phy.TX
    wave = reference.reshape(len(reference), ports, phy.STREAMS)
    result = phy.flat_channel(channel) @ wave
    return result.reshape(*result.shape[:-2], phy.USERS, phy.RX, phy.STREAMS)


def encode_feedback(observed, ctx):
    bands = observed[ctx.blocks].mean(axis=1)
    return b"".join(physical.encode_complex(bands[:, u]) for u in range(phy.USERS))


def decode_feedback(payload, ctx, at, acquired, wait):
    if at < acquired + wait:
        raise ValueError("The equalized pilot report has not arrived.")
    shape = len(ctx.blocks), phy.RX, phy.STREAMS
    width = len(payload) // phy.USERS
    return np.stack([physical.decode_complex(payload[u * width:(u + 1) * width], shape)
                     for u in range(phy.USERS)], axis=1)


def predict(known, phase, response, blocks, lag):
    neutral = known[1:].copy()
    shifted = neutral.copy()
    for b, rb in enumerate(blocks):
        delta = response[b] - known[0, rb].mean(axis=0)
        spin = np.exp(1j * lag[:, None, None] * phase[b])
        neutral[:, rb] += delta[None, None]
        shifted[:, rb] += (delta[None] * spin[:, :, None])[:, None]
    return shifted, neutral


def flatten(known, ctx):
    b = len(ctx.blocks)
    selection = ctx.blocks[:, RB_SAMPLES]
    slices = known[:, selection].swapaxes(0, 1)
    return slices.reshape(b, -1, phy.USERS * phy.RX, phy.STREAMS)


def solve(hypotheses, prelog, reference, ctx, mixer, realized=None):
    fitted = optimize(hypotheses, prelog, reference, ctx.weak, mixer)
    matrices, waves, ranks = rank_bank(previous, reference, fitted)
    previous.check_waves(waves, ranks, ctx)
    amount = energy(waves)
    assert (amount.sum(axis=1) <= amount[0].sum(axis=0) + 8e-7).all()
    expected = modeled_metrics(hypotheses, prelog, matrices, ctx.weak) if realized is None else realized(waves, ranks)
    picks, _ = previous.select(expected, ctx.weak, np.arange(len(waves)), .9, .02, amount)
    b = np.arange(len(ctx.blocks))
    final, labels = waves[picks, b], ranks[picks, b]
    assert (energy(final).sum(axis=0) <= amount[0].sum(axis=0) + 8e-7).all()
    return final, labels


def trial(item):
    seed, group, time_file, source_file, output = item
    recorded = read_json(time_file)
    denoised = read_json(source_file)
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    wait, n = scope["wait_slots"], scope["slots_per_interval"]
    assert (n, wait) == (8, 2)
    capture = 1
    arrival = capture + wait
    time = np.asarray((capture, arrival + 1, n)) / n
    frame, up = physical.frame_for(group)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    reference, _, _, _, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(reference).sum(axis=0)
    assert (risk, ctx.weak) == (recorded["risk"], recorded["weak"])
    np.testing.assert_array_equal(cap, recorded["cap"])
    dims = reference.shape
    limits = (abs(reference)**2).sum(axis=-2)
    sent = phy.model.power_project(reference.astype(np.complex64).astype(complex), limits)
    ids = np.repeat(np.arange(len(ctx.blocks)), ctx.blocks.shape[1])
    assert np.array_equal(ctx.blocks.ravel(), np.arange(len(ids)))
    by_rb = sent[ids]
    grid = np.moveaxis(rays.data, -1, 1)
    dmrs = phy.receiver_noise(seed, frame)
    true_current_use = fields(grid[capture - 1], by_rb)
    packet = encode_feedback(true_current_use + dmrs[capture - 1], ctx)
    assert len(packet) * 8 == 4672
    delivered = decode_feedback(packet, ctx, arrival, capture, wait)
    scale = frame["observations"]["csi_scale"]
    prior = physical.forecast(history, np.zeros_like(grid[0], dtype=complex), np.zeros_like(ctx.online.roles),
                              scale, time)["pencil"]
    aged = fields(np.moveaxis(history, -1, 1) / scale, by_rb)
    old = aged[:, ctx.blocks].mean(axis=2)
    phase = np.clip(np.angle((old[1:] * old[:-1].conj()).sum(axis=(0, 3))), -1.55, 1.55)
    estimated = fields(prior, by_rb)
    predicted = predict(estimated, phase, delivered, ctx.blocks, time[1:] - time[0])
    causal = [flatten(y, ctx) for y in predicted]
    dmrs_fraction = 1 - scope["dmrs_per_rb_per_slot"] / (scope["symbols_per_slot"] * scope["re_per_symbol"])
    availability = np.full(causal[0].shape[:2], dmrs_fraction)
    startup = np.array(recorded["default_slots"])
    selected = {
        "dmrs_power": solve(causal, availability, reference, ctx, False),
        "dmrs_mix": solve(causal, availability, reference, ctx, True),
    }

    def physical_score(waves, ranks):
        return previous.realized_library(grid[arrival:], dmrs[arrival:], physical.receiver_context(ctx), waves, ranks)

    true_assist = [flatten(fields(grid[arrival:], by_rb), ctx)]
    oracle_prelog = np.full(true_assist[0].shape[:2], dmrs_fraction)
    for name, mixer in (("oracle_power", False), ("oracle_mix", True)):
        selected[name] = solve(true_assist, oracle_prelog, reference, ctx, mixer, realized=physical_score)
    base = dmrs_fraction * startup.mean(axis=0)
    rate = dict(reference=base.tolist())
    budgets, applied_ranks = {}, {}
    for name, (wave, rank_used) in selected.items():
        per_site = energy(wave).sum(axis=0)
        assert (per_site <= cap + 8e-7).all()
        previous.check_waves(wave[None], rank_used[None], ctx)
        late = timing.slot_rates(grid[arrival:], dmrs[arrival:], ctx, wave, rank_used)
        score = dmrs_fraction * np.concatenate((startup[:arrival], late)).mean(axis=0)
        rate[name] = score.tolist()
        if name.startswith("oracle_"):
            others = np.arange(phy.USERS) != ctx.weak
            assert (score[others] >= .9 * base[others] - 1e-7).all()
            assert score.mean() >= base.mean() - .02 - 1e-7
        budgets[name] = per_site.tolist()
        applied_ranks[name] = rank_used.tolist()

    rate.update({m: denoised["scores"][m] for m in ("sensitivity_direct", "sensitivity_directional", "dense_direct",
                                                  "dense_directional", "dense_replan", "eager_sensitivity")})
    item = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, rate=rate, budgets=budgets,
                cap=cap.tolist(), direction_dims=dims[-1], ranks=applied_ranks,
                feedback_bits=len(packet) * 8, extra_pilots=0, dmrs_per_rb=scope["dmrs_per_rb_per_slot"],
                captured=capture, delivered=arrival)
    if output is not None:
        write_json(output, item)
    return item


def collect(upstream, workers):
    denoising.read_rows()
    DATA.mkdir(exist_ok=True)
    proof = identity()
    receipt = DATA / "receipt.json"
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The delivered effective-channel test has a different identity.")
    write_json(receipt, proof)
    cases = roster()
    todo = [x for x in cases if not x[-1].exists()]
    if todo:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, todo), 1):
                if i == 1 or i % 16 == 0 or i == len(todo):
                    print(i, len(todo), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert identity() == read_json(DATA / "receipt.json")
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
    threshold = experiment.check_lock()["threshold"]
    result = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for subset, panel in (("all", group), ("high", [r for r in group if r["risk"] >= threshold[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 2323101)
            rates = {k: np.asarray([r["rate"][k] for r in panel]) for k in panel[0]["rate"]}
            mask = np.arange(phy.USERS)[None] != weak[:, None]
            compare = physical.design.compare
            contrast = {k: compare(rates["dmrs_mix"], r, weak, draws) for k, r in rates.items() if k != "dmrs_mix"}
            truth = {k: compare(rates["oracle_mix"], rates[k], weak, draws)
                     for k in ("oracle_power", "reference", "sensitivity_direct", "dense_replan")}
            misses = {k: int((((rates["dmrs_mix"] < .9 * y - 1e-8) & mask).any(axis=-1)).sum())
                      for k, y in rates.items()}
            rank1 = {k: int(np.count_nonzero([np.asarray(r["ranks"][k]) == 1 for r in panel]))
                     for k in panel[0]["ranks"]}
            result[geo][subset] = dict(n=len(panel), observation=contrast, diagnostics=truth,
                                       actual_peer_misses=misses, rank1=rank1)
            print(geo, subset, len(panel), {k: round(contrast[k]["relative"]["value"] * 100, 2)
                  for k in ("dmrs_power", "reference", "sensitivity_directional", "dense_replan")},
                  "oracle", {k: round(v["relative"]["value"] * 100, 2) for k, v in truth.items()}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        try:
            decode_feedback(bytes(), None, 2, 1, 2)
        except ValueError as err:
            assert str(err) == "The equalized pilot report has not arrived."
        else:
            raise AssertionError("Report has passed before its delivery slot.")
        for seed, group, clock, old, _ in roster()[::64]:
            trial((seed, group, clock, old, None))
        print("Both geometries pass DMRS bytes, arrival, transmitted role and joint station caps.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
