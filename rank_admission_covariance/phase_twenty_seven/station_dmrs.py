"""Separate the responses of serving TRPs with the two existing pilot repetitions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_five"))
import local_coordinates as headroom
from basis_codec import anchors
from coordination import design_samples
from hybrid_precoding import energy, rates_and_gradient
from projected_csi import coordinates, projected_truth, transmit
from refresh_packet import past_phase
from study import file_hash, read_json, write_json

shared = headroom.shared
prior = headroom.prior
timing = prior.timing
physical = prior.physical
experiment = prior.experiment
previous = prior.previous
phy = prior.phy
PROTOCOL = ROOT / "protocol.json"
DATA = ROOT / "development"


def identity():
    return dict(parent=headroom.identity(), parent_data=file_hash(headroom.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def roster():
    return [(seed, group, clock, old, expanded, DATA / expanded.name)
            for seed, group, clock, old, _, expanded in headroom.roster()]


def split(reference, roles):
    second = np.zeros((reference.shape[1], reference.shape[-1]), dtype=bool)
    dual = np.zeros(reference.shape[-1], dtype=bool)
    for u, mask in enumerate(roles):
        sites = np.flatnonzero(mask)
        assert len(sites) in (1, 2)
        if len(sites) == 2:
            second[sites[1], 2 * u:2 * u + 2] = True
            dual[2 * u:2 * u + 2] = True
    return reference * second[None, :, None, :], dual


def fixed_combiner_rate(channel, observed, variance):
    def arrangement(field):
        return field.reshape(*field.shape[:-1], phy.USERS, 2).swapaxes(-3, -2)

    G, C = phy.desired_and_interference(arrangement(channel))
    X, D = phy.desired_and_interference(arrangement(observed))
    M = phy.model
    cross_variance = variance.sum() - variance.reshape(phy.USERS, 2).sum(axis=1)
    vals, vectors = np.linalg.eigh(D - cross_variance[:, None, None] * M.IDENTITY)
    noise = (vectors * np.maximum(vals, 0)[..., None, :]) @ M.adjoint(vectors)
    filters = M.inverse2(M.IDENTITY + noise + M.gram(X)) @ X
    return phy.fixed_receiver_rate(G, C, filters).mean(axis=0)


def decode(payload, ctx, release, snapshot, delay):
    assert len(payload) == 2 * 584
    first = prior.decode_feedback(payload[:584], ctx, release, snapshot, delay)
    second = prior.decode_feedback(payload[584:], ctx, release, snapshot, delay)
    return np.concatenate((first, second), axis=-1)


def fitted_means(observation, projected, basis, field_map, ctx):
    """Condition the per-station coordinates on the signal actually encoded by the UE."""
    sizes = [q.shape[-1] for q in basis]
    active = [field_map[:, l, :m] for l, m in enumerate(sizes)]
    mapping = np.concatenate(active, axis=1)
    # The band average of two unit-noise pilot repetitions has variance 1/(2*RBs).
    ridge = 1 / (2 * ctx.blocks.shape[1])
    before = [projected[0, :, :, l, :, :m][ctx.blocks].mean(axis=1) for l, m in enumerate(sizes)]
    mean = np.concatenate(before, axis=-1)
    adjoint = mapping.conj().swapaxes(-2, -1)
    system = mapping @ adjoint + ridge * np.eye(mapping.shape[1])
    gain = np.linalg.solve(system, mapping).conj().swapaxes(-2, -1)
    extra = observation - mean @ mapping[:, None]
    after = mean + extra @ gain[:, None]
    return np.split(after, np.cumsum(sizes)[:-1], axis=-1)


def choose_causal(models, ctx, span, reference):
    first, available = design_samples(models[0][0], ctx, models[0][1])
    second, _ = design_samples(models[1][0], ctx, models[1][1])
    proposed, _ = timing.sparse_qos(ctx, span, first, second, available, reference)
    main = coordinates(proposed["qos"][0], span)
    anchor = coordinates(reference, span)
    support = (previous.PATTERNS > 0).all(axis=1)
    patterns, on = previous.PATTERNS[support], previous.ACTIVE[support]
    ranks = np.concatenate((np.full((1, phy.USERS), 2, dtype=np.uint8), patterns, patterns))
    options = np.concatenate((anchor[None], anchor[None] * on[:, None, None, None],
                              main[None] * on[:, None, None, None]))
    candidates = np.stack([transmit(v, span) for v in options])
    rates = []
    for w in options:
        a = rates_and_gradient(first, first, available, w, ctx.weak, 2.)[1]
        b = rates_and_gradient(second, second, available, w, ctx.weak, 2.)[1]
        rates.append(np.minimum(a, b))
    power = energy(candidates)
    indices, _ = previous.select(np.stack(rates), ctx.weak, np.arange(len(candidates)), .90, .02, power)
    b = np.arange(len(ctx.blocks))
    return candidates[indices, b], ranks[indices]


def trial(spec):
    seed, group, clock, old_file, local_file, output = spec
    timed, old, offline = (read_json(f) for f in (clock, old_file, local_file))
    settings = read_json(physical.PROTO)
    scope = settings["physical_scope"]
    frame, up = physical.frame_for(group)
    n, wait = scope["slots_per_interval"], scope["wait_slots"]
    capture = 1
    release = capture + wait
    assert (n, wait, release) == (8, 2, 3)
    rays = physical.ray_scene(seed, group.split("_")[1], frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, settings)
    reference, _, _, _, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(reference).sum(axis=0)
    assert (risk, ctx.weak) == (old["risk"], old["weak"]) == (offline["risk"], offline["weak"])
    np.testing.assert_array_equal(cap, old["cap"])
    data = np.moveaxis(rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    wire = phy.model.power_project(reference.astype(np.complex64).astype(complex), (abs(reference)**2).sum(-2))
    secondary, dual = split(wire, ctx.online.roles)
    neg = wire - 2 * secondary
    np.testing.assert_array_equal(energy(neg), energy(wire))
    b = np.repeat(np.arange(len(ctx.blocks)), ctx.blocks.shape[1])

    current = prior.fields(data[capture - 1], wire[b])
    negative = prior.fields(data[capture - 1], neg[b])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2715129]))
    difference = physical.circular_noise(rng, noise[capture - 1].shape, .5)
    ordinary = current + noise[capture - 1]
    plus = ordinary + difference
    minus = negative + noise[capture - 1] - difference
    positive_part = .5 * (plus + minus)
    negative_part = .5 * (plus - minus) * dual
    fused = positive_part + negative_part
    np.testing.assert_allclose(fused, np.where(dual, plus, ordinary), rtol=0., atol=5e-13)
    receive_noise = .5 + .5 * dual
    regular_rx = fixed_combiner_rate(current, ordinary, np.full(phy.STREAMS, .5))
    first = np.asarray(timed["default_slots"])
    np.testing.assert_allclose(regular_rx, first[capture - 1], rtol=0., atol=3e-10)
    custom_rx = fixed_combiner_rate(current, fused, receive_noise)

    zero = np.zeros_like(ordinary)
    wire_bits = {
        "sum": prior.encode_feedback(ordinary, ctx) + prior.encode_feedback(zero, ctx),
        "separated": prior.encode_feedback(positive_part, ctx) + prior.encode_feedback(negative_part, ctx),
    }
    assert {len(c) for c in wire_bits.values()} == {1168}
    basis = anchors(wire, ctx.online.roles, physical.BOOK)
    scale = frame["observations"]["csi_scale"]
    times = np.asarray((capture, release + 1, n)) / n
    known = physical.forecast(history, np.zeros_like(data[0]), np.zeros_like(ctx.online.roles), scale, times)["pencil"]
    q = projected_truth(known, ctx.blocks, basis)
    phase = past_phase(history, basis, ctx.blocks, scale)
    received = {k: decode(p, ctx, release, capture, wait) for k, p in wire_bits.items()}
    root = coordinates(wire, basis)
    other = coordinates(secondary, basis)
    mapping = {"sum": root, "separated": np.concatenate((root - other, other), axis=-1)}
    frac = 1 - scope["dmrs_per_rb_per_slot"] / (scope["symbols_per_slot"] * scope["re_per_symbol"])
    rate, tx, rank1 = {}, {}, {}
    for name, estimate in received.items():
        fields = fitted_means(estimate[..., :mapping[name].shape[-1]], q, basis, mapping[name], ctx)
        predictions = timing.prior.innovation_model(q, ctx, basis, fields, phase, times[1:] - times[0])
        wave, rank = choose_causal(predictions, ctx, basis, reference)
        previous.check_waves(wave[None], rank[None], ctx)
        money = energy(wave).sum(axis=0)
        assert (money <= cap + 8e-7).all()
        early = first[:release].copy()
        if name == "separated":
            early[capture - 1] = custom_rx
        post = timing.slot_rates(data[release:], noise[release:], ctx, wave, rank)
        rate[name] = (frac * np.concatenate((early, post)).mean(axis=0)).tolist()
        tx[name] = money.tolist()
        rank1[name] = int(np.count_nonzero(rank == 1))

    rate.update({k: old["rate"][k] for k in ("dmrs_power", "dmrs_mix", "dense_replan", "dense_directional",
                                           "eager_sensitivity", "sensitivity_directional")})
    rate["exact_local"] = offline["scores"]["native"]
    row = dict(seed=seed, group=group, weak=ctx.weak, risk=risk, rates=rate, tx=tx, energy=cap.tolist(), rank1=rank1,
               dmrs_re=scope["dmrs_per_rb_per_slot"], pilot_excess=0, response_bits=9344,
               observed=capture, delivered=release, split_layers=int(dual.sum()),
               first_slot_cost=(custom_rx - regular_rx).tolist())
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, jobs):
    headroom.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    receipt_data = identity()
    if receipt.exists() and read_json(receipt) != receipt_data:
        raise ValueError("The sign-pilot trial has different frozen definitions.")
    write_json(receipt, receipt_data)
    scenarios = roster()
    missing = [s for s in scenarios if not s[-1].exists()]
    if missing:
        start = perf_counter()
        with ProcessPoolExecutor(jobs, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, r in enumerate(pool.map(trial, missing), 1):
                if i == 1 or i % 16 == 0 or i == len(missing):
                    print(i, len(missing), r["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in scenarios})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    hashes = read_json(DATA / "manifest.json")
    rows = []
    for id, group, _, _, _, p in roster():
        assert hashes[p.name] == file_hash(p)
        row = read_json(p)
        assert (row["seed"], row["group"]) == (id, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    cuts = experiment.check_lock()["threshold"]
    out = {}
    for geo in ("regular", "shift"):
        group = [r for r in rows if r["group"].startswith(geo)]
        out[geo] = {}
        for name, panel in (("all", group), ("high", [r for r in group if r["risk"] >= cuts[geo]])):
            chosen = np.asarray([r["weak"] for r in panel])
            ranks = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 2712687)
            rates = {k: np.asarray([r["rates"][k] for r in panel]) for k in panel[0]["rates"]}
            own = rates["separated"]
            pairs = {k: physical.design.compare(own, value, chosen, ranks) for k, value in rates.items()
                     if k != "separated"}
            peers = np.arange(phy.USERS)[None] != chosen[:, None]
            misses = {k: int((((own < .9 * values - 1e-8) & peers).any(1)).sum())
                      for k, values in rates.items() if k != "separated"}
            raw_cost = np.asarray([r["first_slot_cost"] for r in panel])
            out[geo][name] = dict(n=len(panel), pairs=pairs, peer_misses=misses,
                                  mean_first_slot_rx_loss=float(raw_cost.mean()),
                                  weak_first_slot_rx_loss=float(raw_cost[np.arange(len(panel)), chosen].mean()))
            print(geo, name, len(panel), {k: round(pairs[k]["relative"]["value"] * 100, 2)
                  for k in ("sum", "dmrs_mix", "dense_replan", "eager_sensitivity", "exact_local")}, flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"), results=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        for seed, group, clock, old, axis, _ in roster()[::64]:
            trial((seed, group, clock, old, axis, None))
        print("Both geometries match exact conventional DMRS scoring, signed energy and decoded timing.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
