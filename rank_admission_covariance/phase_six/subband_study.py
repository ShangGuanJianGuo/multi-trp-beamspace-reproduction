"""Matched-resource subband scheduling over jointly designed physical waves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_five"))
import experiment as exp
from coordination import design_samples, fit_beams, gradient_and_rates, phy, role_mask
from envelope import lower_tail_envelope
from evaluate import compare, summarize, tail
from study import decode_forecast, directions, file_hash, read_json, realized, write_json

PROTOCOL = ROOT / "protocol.json"
DATA = ROOT / "development"
USERS = phy.USERS
LAYERS = phy.RX
STREAMS = USERS * LAYERS
PATTERNS = np.array(list(product(range(LAYERS + 1), repeat=USERS))[1:], dtype=np.uint8)
ACTIVE = (np.arange(LAYERS) < PATTERNS[..., None]).reshape(len(PATTERNS), STREAMS)
CONTROL = "incumbent"


def identity():
    return dict(phase_five_lock=file_hash(exp.LOCK), prior=exp.identity(),
                protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                envelope=file_hash(ROOT / "envelope.py"))


def roster():
    return [(seed, group, DATA / f"{seed}.json")
            for group, span in read_json(PROTOCOL)["development"].items() for seed in range(*span)]


def initial_waves(channel, context):
    """Build leakage-aware directions for each active user set and scale coherently."""
    groups, source = np.unique(PATTERNS > 0, axis=0, return_inverse=True)
    directions_by_group = np.stack([directions(channel * group[None, :, None, None, None],
                                                context, True) for group in groups])
    unit = directions_by_group[source]
    mass = (abs(unit)**2).sum(axis=(-3, -2), keepdims=True)
    unit = unit / np.sqrt(np.maximum(mass, 1e-20))
    weight = np.ones(USERS)
    weight[context.weak] = 1.5
    share = (weight / np.maximum(PATTERNS, 1)).repeat(LAYERS, axis=-1)
    basis = unit * (share**.5 * ACTIVE)[:, None, None, None]
    power = (abs(basis)**2).sum(axis=(-2, -1))
    return basis / np.sqrt(np.maximum(power.max(axis=-1), 1e-20))[..., None, None, None]


def fit_library(channel, samples, availability, context, ref, model_noise):
    start = initial_waves(channel, context)
    modes, bands = start.shape[:2]
    allowed = role_mask(context) & ACTIVE[:, None, None, :]
    # Batch sizes keep the memory footprint stable when data-time samples are used.
    parts = []
    for low in range(0, modes, 20):
        sl = slice(low, low + 20)
        n = len(start[sl])
        beams = start[sl].reshape(n * bands, *start.shape[2:])
        mask = np.repeat(allowed[sl], bands, axis=0)
        channel_batch = np.tile(samples, (n, 1, 1, 1))
        reserve_batch = np.tile(availability, (n, 1))
        fitted = fit_beams(channel_batch, reserve_batch, beams, context, mask,
                           4., 10, .86, noise=model_noise)
        parts.append(fitted.reshape(start[sl].shape))
    rank = np.broadcast_to(PATTERNS[:, None, :], (modes, bands, USERS))
    full = np.concatenate((ref[None], start, np.concatenate(parts)), axis=0)
    ranks = np.concatenate((np.full((1, bands, USERS), LAYERS, dtype=np.uint8), rank, rank), axis=0)
    check_waves(full, ranks, context)
    return full, ranks


def check_waves(beams, ranks, context):
    active = (np.arange(LAYERS) < ranks[..., None]).reshape(*ranks.shape[:2], STREAMS)
    supported = active[:, :, None, None, :] & role_mask(context)[None]
    np.testing.assert_allclose(beams, np.where(supported, beams, 0), rtol=0, atol=1e-12)
    np.testing.assert_array_less((abs(beams)**2).sum(axis=(-2, -1)), 1 + 2e-8)
    assert np.isfinite(beams).all() and np.all(ranks.sum(axis=-1) > 0)


def causal_waves(channel, alternate, context):
    previous, _, risk = exp.schedule(context, channel, alternate)
    samples, available = design_samples(channel, context, alternate)
    waves, ranks = fit_library(channel, samples, available, context, previous["select_all"], 3.)
    n, b = waves.shape[:2]
    # Scoring uses exactly the same arrived forecasts for all options.
    predictions = gradient_and_rates(
        np.tile(samples, (n, 1, 1, 1)), waves.reshape(n * b, *waves.shape[2:]),
        np.tile(available, (n, 1)), context.weak, 2., False)[1]
    return waves, ranks, predictions.reshape(n, b, USERS), risk


def realized_library(data, noise, context, waves, ranks):
    """Use the frozen noisy receiver with one extra legal state: UE rank zero."""
    quota = (abs(waves)**2).sum(axis=-2)
    transmitted = phy.model.power_project(waves.astype(np.complex64).astype(complex), quota)
    m, bands = ranks.shape[:2]
    s = data.shape[0]
    flat = phy.flat_channel(data)
    rates = np.empty((m, bands, USERS))
    for band, rb in enumerate(context.blocks):
        phi = phy.beam_fields(flat[:, rb][None], transmitted[:, band, None, None])
        active = (np.arange(LAYERS) < ranks[:, band, :, None]).reshape(m, STREAMS)
        eps = noise[:, rb][None] * active[:, None, None, None, None, :]
        eps = eps.reshape(m, s, len(rb), USERS, LAYERS, USERS, LAYERS).swapaxes(-3, -2)
        own, interference = phy.desired_and_interference(phi)
        filters = phy.estimate_combiners(phi + eps, ranks[:, band, None, None], 2)
        actual = phy.fixed_receiver_rate(own, interference, filters)
        rates[:, band] = (actual * context.availability[None, None, rb, -1, None]).mean(axis=(1, 2))
    assert np.isfinite(rates).all() and (rates >= -1e-12).all()
    np.testing.assert_allclose(rates[ranks == 0], 0, rtol=0, atol=1e-12)
    return rates


def oracle_waves(data, context, ref):
    # Full-rate evaluation still runs all RBs and slots with noisy pilots.
    # Only this offline optimizer sees the chosen data-time subband snapshots.
    instants = (0, 3, 7)
    rb = context.blocks[:, (0, 2, 5, 7)]
    h = data[np.array(instants)][:, rb].swapaxes(0, 1)
    sample = phy.flat_channel(h.reshape(len(rb), -1, *data.shape[-4:]))
    available = np.tile(context.availability[rb, -1], (1, len(instants)))
    return fit_library(data[3], sample, available, context, ref, 1.)


def select(rates, weak, indices, service_fraction, mean_loss, power=None):
    """Choose one waveform per subband, protecting the whole-window rates."""
    _, bands, users = rates.shape
    base = rates[0].mean(axis=0)
    checked = rates[indices].transpose(1, 0, 2).reshape(-1, users).T / bands
    non_target = np.arange(users) != weak
    constraints = [np.kron(np.eye(bands), np.ones((1, len(indices)))),
                   checked[non_target], checked.mean(axis=0, keepdims=True)]
    lower = np.r_[np.ones(bands), base[non_target] * service_fraction, base.mean() - mean_loss]
    upper = np.r_[np.ones(bands), np.full(users, np.inf)]
    if power is not None:
        energy = power[indices].transpose(1, 0, 2).reshape(-1, power.shape[-1]).T / bands
        constraints.append(energy)
        lower = np.r_[lower, np.zeros(len(energy))]
        upper = np.r_[upper, power[0].mean(axis=0) + 1e-9]
    A = np.vstack(constraints)
    if len(indices) == 1:
        return np.zeros(bands, dtype=int), True
    result = milp(-checked[weak], integrality=np.ones(checked.shape[-1]),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(A, lower, upper),
                  options={"time_limit": 1.0, "mip_rel_gap": 0.001})
    if result.x is None:
        return np.zeros(bands, dtype=int), False
    indicator = np.rint(result.x)
    actual = A @ indicator
    if (actual < lower - 1e-7).any() or (actual > upper + 1e-7).any():
        return np.zeros(bands, dtype=int), False
    choice = indices[indicator.reshape(bands, -1).argmax(axis=1)]
    return choice, bool(result.success)


def collect_one(job):
    seed, group, path = job
    frame, (context, inp) = exp.eval_context(seed, group)
    history = decode_forecast(context, inp.history, frame["observations"]["csi_scale"])[0]
    wave, ranks, predicted, risk = causal_waves(history["selective"], history["rotate"], context)
    data = np.moveaxis(inp.rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    measured = realized_library(data, noise, context, wave, ranks)
    future_waves, future_ranks = oracle_waves(data, context, wave[0])
    np.testing.assert_array_equal(ranks, future_ranks)
    future_rates = realized_library(data, noise, context, future_waves, ranks)
    np.testing.assert_array_equal(measured[0], future_rates[0])
    energies = (abs(wave)**2).sum(axis=(-2, -1))
    row = dict(seed=seed, group=group, weak=context.weak, risk=risk, ranks=ranks[:, 0].tolist(),
               predicted=predicted.tolist(), rates=measured.tolist(), future=future_rates.tolist(),
               energy=energies.tolist())
    if path is not None:
        write_json(path, row)
    return row


def collect(upstream, workers):
    exp.check_lock()
    DATA.mkdir(exist_ok=True)
    signed = identity()
    reception = DATA / "receipt.json"
    if reception.exists() and read_json(reception) != signed:
        raise ValueError("Cannot continue a different locked experiment.")
    write_json(reception, signed)
    todo = [job for job in roster() if not job[-1].exists()]
    start = perf_counter()
    if todo:
        with ProcessPoolExecutor(workers, initializer=exp.init, initargs=(upstream,)) as pool:
            for count, row in enumerate(pool.map(collect_one, todo), 1):
                if count == 1 or count % 16 == 0 or count == len(todo):
                    print("development", count, len(todo), row["seed"], round(perf_counter()-start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in roster()})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    paths = roster()
    checksums = read_json(DATA / "manifest.json")
    assert set(checksums) == {p.name for _, _, p in paths}
    rows = []
    for seed, group, path in paths:
        assert file_hash(path) == checksums[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    assert len({row["seed"] for row in rows}) == len(rows)
    return rows


def mode_sets(ranks):
    return dict(two=np.flatnonzero((ranks == LAYERS).all(axis=-1)),
                rank12=np.flatnonzero((ranks > 0).all(axis=-1)),
                groups=np.arange(len(ranks)))


def evaluate_one(row, protocol):
    ranks = np.asarray(row["ranks"])
    sets = mode_sets(ranks)
    observed = np.asarray(row["rates"])
    energy = np.asarray(row["energy"])
    predicted = np.asarray(row["predicted"])
    future = np.asarray(row["future"])
    bands = np.arange(observed.shape[1])
    scores = {CONTROL: observed[0].mean(axis=0)}
    choices = {CONTROL: np.zeros(len(bands), dtype=int)}
    solved = {}
    configurations = [
        ("causal_two", predicted, observed, sets["two"], None),
        ("causal_rank12", predicted, observed, sets["rank12"], None),
        ("causal_groups", predicted, observed, sets["groups"], None),
        ("oracle_two", observed, observed, sets["two"], None),
        ("oracle_rank12", observed, observed, sets["rank12"], None),
        ("oracle_groups", observed, observed, sets["groups"], None),
        ("oracle_groups_energy_match", observed, observed, sets["groups"], energy),
        ("truth_two", future, future, sets["two"], None),
        ("truth_groups", future, future, sets["groups"], None),
    ]
    for name, values, actual, ix, cap in configurations:
        selection, optimal = select(values, row["weak"], ix, protocol["non_target_rate_fraction"],
                                    -protocol["gate"]["mean_ci_lower"], cap)
        scores[name] = actual[selection, bands].mean(axis=0)
        choices[name] = selection
        solved[name] = optimal
    row.update(scores={k:v.tolist() for k,v in scores.items()},
               actions={k:v.tolist() for k,v in choices.items()}, completed=solved)
    return row


def summarize_set(rows, protocol):
    weak = np.asarray([r["weak"] for r in rows])
    boot = exp.old.bootstrap_indices(np.asarray([r["group"] for r in rows]), 8_000, 1302342)
    scores = {name:np.asarray([r["scores"][name] for r in rows]) for name in rows[0]["scores"]}
    summary = {name:{**summarize(value, weak), "actual_worst_tail":float(tail(value.min(axis=-1)))}
               for name, value in scores.items()}
    comparisons = {name:compare(value, scores[CONTROL], weak, boot)
                   for name, value in scores.items() if name != CONTROL}
    group_difference = {
        "causal_vs_rank12":compare(scores["causal_groups"], scores["causal_rank12"], weak, boot),
        "oracle_vs_rank12":compare(scores["oracle_groups"], scores["oracle_rank12"], weak, boot),
        "truth_vs_two":compare(scores["truth_groups"], scores["truth_two"], weak, boot),
        "truth_csi_vs_observed_csi_rank2":compare(scores["truth_two"], scores["oracle_two"], weak, boot),
    }
    observed = np.asarray([r["rates"] for r in rows])
    future = np.asarray([r["future"] for r in rows])
    sets = mode_sets(np.asarray(rows[0]["ranks"]))
    limit = protocol["non_target_rate_fraction"]
    loss = -protocol["gate"]["mean_ci_lower"]
    envelope = {k:lower_tail_envelope(value, weak, limit, loss)
                for k, value in (("causal_waves_rank12", observed[:, sets["rank12"]]),
                                 ("causal_waves_all_groups", observed),
                                 ("truth_waves_two", future[:, sets["two"]]),
                                 ("truth_waves_all_groups", future))}
    rates = scores["causal_groups"]
    non_target = np.arange(USERS)[None] != weak[:, None]
    miss = ((rates < limit * scores[CONTROL] - 1e-8) & non_target).any(axis=1)
    duty = {name:float(np.mean([np.any(np.asarray(r["ranks"])[r["actions"][name]] == 0, axis=-1).mean()
                               for r in rows])) for name in ["causal_groups","oracle_groups","truth_groups"]}
    trp_energy = []
    for r in rows:
        original = np.asarray(r["energy"])
        bands = np.arange(original.shape[1])
        delta = (original[r["actions"]["oracle_groups_energy_match"], bands] - original[0]).mean(axis=0)
        assert delta.max() <= 1.1e-7
        trp_energy.append(delta)
    gate = protocol["gate"]
    def hit(pair):
        return bool(pair["relative"]["value"] >= gate["relative_tail"]
                    and pair["tail"]["value"] >= gate["absolute_tail"]
                    and pair["tail"]["ci95"][0] > 0
                    and pair["mean"]["ci95"][0] >= gate["mean_ci_lower"])
    return dict(scenes=len(rows), metrics=summary, comparisons=comparisons, rank_ablation=group_difference,
                envelopes=envelope, mute_band_fraction=duty, causal_other_service_misses=int(miss.sum()),
                energy_matched_trp_delta=np.mean(trp_energy, axis=0).tolist(),
                solved={k:sum(r["completed"][k] for r in rows) for k in rows[0]["completed"]},
                large_gate={k:hit(p) for k,p in {**comparisons,**group_difference}.items()})


def evaluate():
    limit = exp.check_lock()["threshold"]
    protocol = read_json(PROTOCOL)
    rows = [evaluate_one(row, protocol) for row in read_rows()]
    result = {}
    for geo in ("regular", "shift"):
        whole = [row for row in rows if row["group"].startswith(geo)]
        result[geo] = {}
        for condition, selected in (("all", whole), ("high", [r for r in whole if r["risk"] >= limit[geo]])):
            stats = summarize_set(selected, protocol)
            result[geo][condition] = stats
            print(geo, condition, stats["scenes"],
                  {k:round(v["relative"]["value"]*100, 2) for k,v in stats["comparisons"].items()},
                  {k:round(v["relative_upper"]*100, 2) for k,v in stats["envelopes"].items()}, flush=True)
    write_json(ROOT / "development_results.json",
               dict(sources=identity(), manifest_sha256=file_hash(DATA/"manifest.json"), results=result,
                    actions=[{k:r[k] for k in ("seed","group","weak","actions","completed")} for r in rows]))


def smoke(upstream):
    exp.init(upstream)
    config = read_json(PROTOCOL)
    for seed, group in ((1299000,"regular_uniform"), (1299100,"shift_uniform")):
        frame, (context, inp) = exp.eval_context(seed, group)
        models = decode_forecast(context, inp.history, frame["observations"]["csi_scale"])[0]
        bank, ranks, predictions, risk = causal_waves(models["selective"], models["rotate"], context)
        if group == "regular_uniform":
            _, up, recovery, _ = exp.STATE
            blind_ctx, blind = exp.prepare(seed, "uniform", frame, up, recovery, include_data=False)
            assert blind.rays.data is None
            prior = decode_forecast(blind_ctx, blind.history, frame["observations"]["csi_scale"])[0]
            replay = causal_waves(prior["selective"], prior["rotate"], blind_ctx)
            for expected, result in zip((bank, ranks, predictions, risk), replay):
                np.testing.assert_array_equal(result, expected)
        data = np.moveaxis(inp.rays.data, -1, 1)
        noise = phy.receiver_noise(seed, frame)
        rates = realized_library(data, noise, context, bank, ranks)
        scale = len(context.blocks)
        legal = (ranks > 0).all(axis=(1,2))
        for index in np.flatnonzero(legal)[::8]:
            rank_ids = np.argmax(np.all(phy.model.PATTERNS[None] == ranks[index,:,None], axis=-1), axis=-1)
            expected = realized(data, noise, context, bank[index], rank_ids)[0]
            expected = expected.reshape(len(expected), scale, -1, USERS).mean(axis=(0, 2))
            np.testing.assert_allclose(expected, rates[index], atol=1e-10, rtol=0)
        result = collect_one((seed, group, None))
        evaluated = evaluate_one(result, config)
        summary = summarize_set([evaluated], config)
        assert all(np.isfinite(p["relative_upper"]) for p in summary["envelopes"].values())
        print("smoke", group, len(ranks), "per-subband noisy min rate", rates.min(),
              "causal grouping actions", evaluated["actions"]["causal_groups"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke","collect","evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args()
    if opts.action == "smoke":
        smoke(opts.upstream)
    elif opts.action == "collect":
        collect(opts.upstream, opts.workers)
    else:
        evaluate()
