"""Factorial development check of mobility and station spacing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_twenty_seven"))
import station_dmrs as parent
from basis_codec import anchors
from hybrid_precoding import energy
from study import file_hash, read_json, write_json

local = parent.headroom
shared = local.shared
timing = parent.timing
physical = parent.physical
experiment = parent.experiment
previous = parent.previous
phy = parent.phy
stagger = parent.prior.denoising.staggered
DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
OFFLINE = ("native", "history_24", "adapted_24", "full")


def identity():
    return dict(parent=parent.identity(), protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)))


def roster():
    settings = read_json(PROTOCOL)["cohort"]
    return [(seed, layout, DATA / f"{seed}.json")
            for layout, (lo, hi) in settings.items() for seed in range(lo, hi)]


def actual_control(ctx, reference, span, q_parts, forecast, times, settings, data, noise, raw):
    wait = settings["wait_slots"]
    slots = settings["slots_per_interval"]

    def model(part, release, targets):
        p, base = part
        return stagger.forecast_part(ctx, forecast["scale"], forecast["past"], forecast["closed"], base, p,
                                     release, targets, slots, forecast["shape"])

    if len(q_parts) == 1:
        first = model(q_parts[0], wait, (wait + 1, wait + 1))
        later = model(q_parts[0], wait + 1, (wait + 2, slots))
    else:
        first = stagger.join([model(p, wait, (wait + 1, wait + 1)) for p in q_parts], times)
        later = stagger.join([model(p, wait + 1, (wait + 2, slots)) for p in q_parts], times)
    a, ra = timing.solve(ctx, span, reference, first)
    b, rb = timing.solve(ctx, span, reference, later)
    previous.check_waves(np.stack((a, b)), np.stack((ra, rb)), ctx)
    capacity = energy(reference).sum(axis=0)
    assert (np.stack((energy(a).sum(axis=0), energy(b).sum(axis=0))) <= capacity + 8e-7).all()
    early = timing.slot_rates(data[wait:wait + 1], noise[wait:wait + 1], ctx, a, ra)
    late = timing.slot_rates(data[wait + 1:], noise[wait + 1:], ctx, b, rb)
    weights = np.full(slots, settings["dmrs_per_rb_per_slot"])
    pilots = sum(p.pilot_re for p, _ in q_parts)
    weights[0] += pilots
    grid = settings["symbols_per_slot"] * settings["re_per_symbol"]
    assert (weights <= grid).all()
    res = np.concatenate((raw[:wait], early, late))
    return (res * (1 - weights[:, None] / grid)).mean(axis=0).tolist(), pilots


def cell(seed, layout, variation):
    cfg = read_json(physical.PROTO)
    settings = cfg["physical_scope"]
    frame, up, _, _ = experiment.STATE
    frame = {**frame, "geometry": {**frame["geometry"], **variation}}
    slots = settings["slots_per_interval"]
    wait = settings["wait_slots"]
    assert (slots, wait) == (8, 2)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 141951]))
    rays = physical.ray_scene(seed, layout, frame, include_data=True)
    history = physical.closed_archive(rays, seed, frame, up)
    ctx = physical.reserve_context(frame, up, history, cfg)
    start, _, basis, basis_id, risk = physical.planned_wave(history, ctx, frame, (0., .375, 1.))
    cap = energy(start).sum(axis=0)
    grid = np.moveaxis(rays.data, -1, 1)
    noise = phy.receiver_noise(seed, frame)
    rank = np.full((len(ctx.blocks), phy.USERS), 2, dtype=np.uint8)
    startup = timing.slot_rates(grid, noise, ctx, start, rank)
    at0 = np.moveaxis(rays.acquisition, -1, 0)
    raw = at0.astype(complex) + physical.circular_noise(rng, at0.shape, 1.)
    scale = frame["observations"]["csi_scale"]
    instants = np.array([0, wait + 1, wait + 2, slots])
    forecasts = physical.forecast(history, np.zeros_like(at0), np.zeros_like(ctx.online.roles),
                                  scale, instants / slots)["pencil"]
    forecast = dict(scale=scale, past=history, closed=dict(zip(instants, forecasts)), shape=at0.shape)
    truth_core = basis["sensitivity"]
    roots = (2 * ctx.online.roles.sum(axis=0)).astype(int)
    early = [q[..., :r] for q, r in zip(truth_core, roots)]
    rest = [q[..., r:] for q, r in zip(truth_core, roots)]
    root_report = stagger.packet(raw, early, ctx, 0, wait, 1184, 0)
    rest_report = stagger.packet(raw, rest, ctx, 0, wait, 648, len(basis_id["sensitivity"]) * 8)
    assert (len(root_report.payload) + len(rest_report.payload)) * 8 == 14656
    sparse, n_pilots = actual_control(ctx, start, truth_core, ((root_report, early), (rest_report, rest)),
                                       forecast, roots, settings, grid, noise, startup)
    wide = timing.full_bases(len(ctx.blocks))
    dense_report = timing.encode(raw, wide, ctx, 0, wait, None)
    dense, wide_pilots = actual_control(ctx, start, wide, ((dense_report, wide),), forecast, roots,
                                       settings, grid, noise, startup)
    assert n_pilots <= 24 and wide_pilots == 128
    scores = dict(projected=sparse, dense=dense)
    delay = wait + 1
    data = grid[delay:]
    physical_rx = physical.receiver_context(ctx)
    normal = settings["symbols_per_slot"] * settings["re_per_symbol"]
    pre = 1 - settings["dmrs_per_rb_per_slot"] / normal
    baseline = previous.realized_library(data, noise[delay:], physical_rx, start[None], rank[None])
    full = local.projected_design(data, ctx, wide, start, pre)
    native = anchors(start, ctx.online.roles, physical.BOOK)
    vectors = {"native": native, "history_24": truth_core,
               "adapted_24": local.residual_bases(native, full[-1], start), "full": wide}
    for kind, direction in vectors.items():
        generated = full if kind == "full" else local.projected_design(data, ctx, direction, start, pre)
        candidate, ranks = local.rank_variants(generated)
        previous.check_waves(candidate, ranks, ctx)
        observed = previous.realized_library(data, noise[delay:], physical_rx, candidate, ranks)
        result = shared.physically_select(np.concatenate((baseline, observed)),
                                          np.concatenate((start[None], candidate)),
                                          np.concatenate((rank[None], ranks)), ctx)
        assert (result[1] <= cap + 8e-7).all()
        prefix = startup[:delay].sum(axis=0)
        raw_score = prefix + len(data) * result[0]
        scores[kind] = (pre * raw_score / slots).tolist()
        if kind in {"history_24", "adapted_24", "full"}:
            count = 128 if kind == "full" else n_pilots
            scores[f"{kind}_charged"] = ((pre * raw_score - count / normal * startup[0]) / slots).tolist()
        same = baseline[0].mean(axis=0)
        other = np.arange(phy.USERS) != ctx.weak
        assert (result[0][other] >= .90 * same[other] - 1e-7).all()
        assert result[0].mean() >= same.mean() - .02 - 1e-7
    return dict(risk=risk, weak=ctx.weak, cap=cap.tolist(), scores=scores,
                pilots={"projected":n_pilots, "dense":wide_pilots})


def job(item):
    seed, layout, path = item
    cells = {name: cell(seed, layout, env) for name, env in read_json(PROTOCOL)["cells"].items()}
    out = dict(seed=seed, layout=layout, cells=cells)
    if path is not None:
        write_json(path, out)
    return out


def collect(upstream, workers):
    parent.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise RuntimeError("A different factorial study used the output directory.")
    write_json(receipt, proof)
    cases = roster()
    pending = [r for r in cases if not r[-1].exists()]
    if pending:
        since = perf_counter()
        with ProcessPoolExecutor(workers, initializer=experiment.init, initargs=(upstream,)) as pool:
            for i, r in enumerate(pool.map(job, pending), 1):
                if i == 1 or i % 8 == 0 or i == len(pending):
                    print(i, len(pending), r["seed"], round(perf_counter() - since, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, p in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    hashes = read_json(DATA / "manifest.json")
    records = []
    for seed, layout, p in roster():
        assert file_hash(p) == hashes[p.name]
        row = read_json(p)
        assert (row["seed"], row["layout"]) == (seed, layout)
        records.append(row)
    return records


def evaluate():
    rows = read_rows()
    labels = [r["layout"] for r in rows]
    draws = experiment.old.bootstrap_indices(np.asarray(labels), 8000, 2808445)
    reported = {}
    gaps = {}
    tail = experiment.tail
    for cell_name in read_json(PROTOCOL)["cells"]:
        panel = [r["cells"][cell_name] for r in rows]
        weak = np.asarray([r["weak"] for r in panel])
        values = {k: np.array([row["scores"][k] for row in panel]) for k in panel[0]["scores"]}
        pairs = {a: {k: physical.design.compare(values[a], values[k], weak, draws) for k in ("dense", "projected")}
                 for a in (*OFFLINE, "history_24_charged", "adapted_24_charged", "full_charged")}
        absolute = {a: float(tail(values[a][np.arange(len(weak)), weak])) for a in values}
        peers = np.arange(phy.USERS)[None] != weak[:, None]
        misses = {a: {b: int((((values[a] < .90 * values[b] - 1e-8) & peers).any(1)).sum())
                      for b in ("dense", "projected")} for a in pairs}
        reported[cell_name] = dict(n=len(panel), weak_tail=absolute, oracle=pairs, peer_misses=misses)
        compare_a = values["adapted_24_charged"][np.arange(len(weak)), weak]
        compare_b = values["projected"][np.arange(len(weak)), weak]
        gaps[cell_name] = (tail(compare_a) - tail(compare_b), tail(compare_a[draws]) - tail(compare_b[draws]))
        head = pairs["adapted_24_charged"]["projected"]
        print(cell_name, round(100 * head["relative"]["value"], 2), round(head["tail"]["value"], 4),
              [round(x, 4) for x in head["tail"]["ci95"]], flush=True)

    details = {}
    for name, weights in {
        "speed_at_180": {"near_fast": 1, "near_slow": -1},
        "speed_at_235": {"far_fast": 1, "far_slow": -1},
        "spacing_slow": {"far_slow": 1, "near_slow": -1},
        "spacing_fast": {"far_fast": 1, "near_fast": -1},
        "interaction": {"far_fast": 1, "far_slow": -1, "near_fast": -1, "near_slow": 1},
    }.items():
        value = sum(s * gaps[g][0] for g, s in weights.items())
        effects = sum(s * gaps[g][1] for g, s in weights.items())
        details[name] = dict(value=float(value), ci95=np.quantile(effects, [.025, .975]).tolist())
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
                                         results=reported, gap_factor_effects=details))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "collect", "evaluate"))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "smoke":
        experiment.init(args.upstream)
        seed, layout, _ = roster()[0]
        for name, settings in read_json(PROTOCOL)["cells"].items():
            row = cell(seed, layout, settings)
            print(name, row["pilots"], flush=True)
        print("Four crossed cells pass the same paired noise, emissions, budget and protection checks.", flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
