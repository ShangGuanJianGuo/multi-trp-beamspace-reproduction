"""Joint Rank and beam generation with noisy DMRS scoring and matched guards."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import frequency_rank_study as freq
import noisy_receiver_wmmse as rx
import rank_restoration_study as previous
import restoring_wmmse as restore
from retained_history import extended_archive, references
from virtual_guard import complete_fields, native_prior, virtual_observation
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "receiver_aware_rank_protocol.json"
DATA = ROOT / "receiver_aware_rank_development"
RESULT = ROOT / "receiver_aware_rank_results.json"
CONFIG = freq.read(PROTOCOL)["settings"]
BLOCKS = freq.preceding.BLOCKS
ARMS = ("locked", "joint")


def identity():
    return dict(protocol=freq.sha(PROTOCOL), source=freq.sha(Path(__file__)),
                optimizer=freq.sha(Path(rx.__file__)), parent=previous.identity(),
                parent_manifest=freq.sha(previous.DATA / "manifest.json"))


def published_roster():
    past = {a["seed"]: (a, b) for a, b in previous.load_previous()}
    ledger = freq.read(previous.DATA / "manifest.json")
    assert len(ledger) == 32 and freq.read(previous.DATA / "receipt.json") == previous.identity()
    return [(*past[row["seed"]], row)
            for name, d in sorted(ledger.items()) if (row := previous.check(previous.DATA / name, d))]


def causal_fields(visible, short_history, pilots):
    """Only arrived sparse reports and closed history are present in this namespace."""
    assert all(msg.delivered <= 2 for msg in visible.messages)
    assert not hasattr(visible, "data") and not hasattr(visible, "noise")
    modal, _ = freq.source.history.four.predict(visible, freq.ladder)
    priors = [native_prior(visible, archive) for archive in (short_history, visible.history)]
    channels = [complete_fields(visible, h, [m])[0] for h, m in zip(priors, modal)]
    full = np.full((len(visible.ctx.blocks), rx.phy.USERS), 2)
    startup = np.stack([rx.per_band(rx.samples(visible, channels, pilots, (slot, slot + 1)),
                                    visible.ref, full).mean(1) for slot in (0, 1)])
    prefix = (startup * visible.prefix_weights[:, None, None]).sum(0)
    radio = freq.read(freq.ladder.physical.PROTO)["physical_scope"]
    nre = radio["symbols_per_slot"] * radio["re_per_symbol"]
    ref_models = [rx.samples(visible, channels, pilots, time) for time in ((2, 3), (3, 8))]
    scores = []
    for archive, prior in zip((short_history, visible.history), priors):
        ghost = SimpleNamespace(**vars(visible), sampled=virtual_observation(visible, prior))
        sparse, wide, wide_report = references(ghost, archive)
        wide_weights = np.array([(visible.post - wide_report.pilot_re / nre) / 8, visible.post / 8])
        wide_prefix = (startup * wide_weights[:, None, None]).sum(0)
        for plan, start in ((sparse, prefix), (wide, wide_prefix)):
            score = start + sum((b - a) * visible.post / 8 * rx.per_band(model, beam, rank).mean(1)
                                for (a, b), model, (beam, rank) in zip(((2, 3), (3, 8)), ref_models, plan))
            scores.append(score)
    return channels, prefix, np.stack(scores, axis=1)


def lock_alternative(wave, rank, alternative, user):
    """Give matched locked beams the same dominant direction and a usable second column."""
    span = slice(2 * user, 2 * user + 2)
    old, edited = wave[..., span], alternative[..., span]
    power = (abs(old)**2).sum((-2, -1))
    dominant = edited[..., 0]
    unit = np.divide(dominant, np.linalg.norm(dominant, axis=-1, keepdims=True),
                     out=np.zeros_like(dominant), where=np.linalg.norm(dominant, axis=-1, keepdims=True) > 1e-18)
    residual = old - unit[..., None] * (unit[..., None].conj() * old).sum(-2, keepdims=True)
    carry = (abs(residual)**2).sum(-2).argmax(-1)
    secondary = np.take_along_axis(residual, carry[..., None, None], axis=-1)[..., 0]
    secondary = freq.moves.assign_site_power(secondary, .22 * power, old[..., 1])
    primary = freq.moves.assign_site_power(dominant, .78 * power, old[..., 0])
    changed = np.stack((primary, secondary), axis=-1)
    single = freq.moves.assign_site_power(edited[..., 0] + .35 * edited[..., 1], power, old[..., 0])
    unchanged_rank = old.copy()
    unchanged_rank[..., 0] = np.where((rank[..., user] == 1)[..., None, None], single, old[..., 0])
    out = wave.copy()
    out[..., span] = np.where((rank[..., user] == 2)[..., None, None, None], changed, unchanged_rank)
    return out


def make_banks(view, models, wave, rank, prefix, refs):
    wave = freq.half_round(wave, view.cap)
    channels = np.asarray([h for h, _ in models])
    neighbor, updated_rank = freq.moves.possible_edits(view, wave, rank, channels, freq.preceding.TUNING)

    occupied = prefix + 3 * view.post / 8 * sum(rx.per_band(m, w, r).mean(1)
                                                for m, w, r in zip(models, wave, rank))
    weak = view.ctx.weak
    peer, floor, _ = restore.floors(refs, weak)
    prioritize = np.ones(rank.shape[-1])
    prioritize[peer] += np.clip((floor - occupied[:, peer]).max(0) + .18, 0., .8) * 3
    target = prioritize.copy()
    target[weak] = 4.0
    profiles = (prioritize, target)

    banks = {}
    for arm in ARMS:
        seeds = [(wave, rank)]
        for u in range(rank.shape[-1]):
            if arm == "joint":
                sl = slice(2 * u, 2 * u + 2)
                changed, tags = wave.copy(), rank.copy()
                changed[..., sl], tags[..., u] = neighbor[..., sl], updated_rank[..., u]
            else:
                changed, tags = lock_alternative(wave, rank, neighbor, u), rank
            seeds.append((freq.half_round(changed, view.cap), tags))
        waves, ranks = [], []
        for seed, tags in seeds:
            waves.append(seed)
            ranks.append(tags)
            for weights in profiles:
                waves.append(rx.preview(view, models, seed, tags, weights))
                ranks.append(tags)
        w, r = np.stack(waves, axis=1), np.stack(ranks, axis=1)
        # Preserve the original peak test after half-precision encoding.
        over_peak = freq.ladder.energy(w) >= 1.0 + 2e-8
        if over_peak.any():
            w[over_peak] = freq.fp16(.999 * w[over_peak])
        for segment, tags in zip(w, r):
            freq.ladder.previous.check_waves(segment, tags, view.ctx)
        rates = np.stack([np.stack([rx.per_band(model, v, ls) for v, ls in zip(ws, lengths)], axis=1)
                          for model, ws, lengths in zip(models, w, r)])
        banks[arm] = dict(waves=w, ranks=r, rates=rates)
    return banks


def seed_choice(view, bank, prefix, refs, budget):
    """QoS-aware assignment. Penalized slacks permit infeasible starts for repair."""
    table, rank, wave = (bank[a] for a in ("rates", "ranks", "waves"))
    t, h, a, b, users = table.shape
    weak = view.ctx.weak
    peers, floor, mean_floor = restore.floors(refs, weak)
    slots, dimensions = t * b, t * b * a
    sites = len(view.cap)
    value = table.transpose(1, 4, 0, 3, 2).reshape(h, users, dimensions) * (3 * view.post / 8 / b)
    mass = freq.ladder.energy(wave).transpose(0, 3, 2, 1)
    energy = np.zeros((t * sites, dimensions))
    for q in range(t):
        energy[q * sites:(q + 1) * sites, q * b * a:(q + 1) * b * a] = mass[q].reshape(sites, -1)
    wire = freq.coefficient_bits(view, rank).transpose(0, 2, 1).reshape(1, dimensions) / 1000
    base = np.vstack((np.kron(np.eye(slots), np.ones((1, a))), energy, wire))
    service = np.concatenate((value[:, peers], value.mean(1, keepdims=True)), axis=1).reshape(h * users, dimensions)
    need = np.column_stack((floor - prefix[:, peers], mean_floor - prefix.mean(-1))).ravel()
    matrix = np.block([[base, np.zeros((len(base), len(need)))], [service, np.eye(len(need))]])
    lower = np.r_[np.ones(slots), np.zeros(len(energy) + 1), need]
    upper = np.r_[np.ones(slots), np.tile(view.cap, t) + 4e-8, (budget - freq.bit_header(view)) / 1000,
                  np.full(len(need), np.inf)]
    penalty = np.tile([3.] * (users - 1) + [7.], h) / h
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*", category=RuntimeWarning)
        result = milp(np.r_[-value[:, weak].mean(0), penalty],
                      integrality=np.r_[np.ones(dimensions), np.zeros(len(need))],
                      bounds=Bounds(0, np.r_[np.ones(dimensions), np.full(len(need), np.inf)]),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options=dict(threads=1, node_limit=1024, mip_rel_gap=1e-7))
    if result.x is None:
        return np.zeros((t, b), dtype=int), int(result.status)
    z = np.r_[np.rint(result.x[:dimensions]), result.x[dimensions:]]
    if not ((matrix @ z >= lower - 1e-7) & (matrix @ z <= upper + 1e-7)).all():
        return np.zeros((t, b), dtype=int), int(result.status)
    return z[:dimensions].reshape(t, b, a).argmax(-1), int(result.status)


def design(view, channels, pilots, wave, rank, prefix, refs, budget, reserves):
    weak = view.ctx.weak
    adjust = freq.port.BASE.field.trajectory.parent.guarded_references
    model = [rx.samples(view, channels, pilots, interval) for interval in BLOCKS]
    wave = freq.half_round(wave, view.cap)
    banks = make_banks(view, model, wave, rank, prefix, adjust(refs, weak, next(iter(reserves.values()))))
    base = prefix + 3 * view.post / 8 * sum(rx.per_band(m, w, r).mean(1)
                                            for m, w, r in zip(model, wave, rank))
    answers = {}
    for regime, margin in reserves.items():
        service = adjust(refs, weak, margin)
        target = restore.floors(service, weak)

        def priority(score):
            miss = np.maximum(-restore.margins(score, target), 0.)
            return -float(miss.sum() + miss[:, -1].sum()), float(score[:, weak].min())

        for name, bank in banks.items():
            choice, status = seed_choice(view, bank, prefix, service, budget)
            t, b = np.indices(choice.shape)
            tags = bank["ranks"][t, choice, b]
            start = freq.half_round(bank["waves"][t, choice, b], view.cap)
            refined, estimate, trace, path = rx.optimize(view, model, start, tags, prefix, service, CONFIG)
            fallback = regime != "exact" and priority(estimate) < priority(base)
            if fallback:
                refined, estimate, tags = wave, base, rank
            answers[f"{name}_{regime}"] = dict(wave=refined, rank=tags, forecast=estimate.tolist(), trace=trace,
                                              path=path if regime == "exact" else None, status=status,
                                              model_qos=restore.feasible(estimate, target), fallback=fallback,
                                              edits=int(np.count_nonzero(tags != rank)))
    return answers


def initial_exact(parent, past, old):
    pool = [(past["responses"][m]["rate"], m) for m in ("locked_exact", "relocated_exact")]
    pool.extend((parent["responses"][n]["rate"], n) for n in ("fine_locked_exact", "fine_joint_exact"))
    rate, origin = max(pool, key=lambda row: row[0][parent["weak"]])
    if origin.startswith("fine"):
        wave, rank, _ = previous.previous_packet(parent, old, origin)
    else:
        with np.load(previous.DATA / f"{parent['seed']}.npz", allow_pickle=False) as item:
            wave, rank = item[f"{origin}_wave"], item[f"{origin}_rank"]
    return wave, rank, rate


def trial(item):
    parent, old, previous_run, output, mode = item
    case = setup(parent["seed"], parent["group"])
    assert case.target == parent["budget"] and case.ctx.weak == parent["weak"]
    budget = parent["waveform_budget"]
    discarded = extended_archive(case)
    arrived = freq.source.observed(case, discarded)
    visible = freq.split_view(arrived)
    wave, rank, prior = previous.previous_packet(parent, old, "fine_joint_causal")
    noise = rx.pilot_draws(parent["seed"], 8, len(case.ctx.blocks.ravel()), CONFIG["noise_draws"],
                          CONFIG["virtual_noise_seed"])
    begin = perf_counter()
    channels, prefix, refs = causal_fields(arrived, case.history, noise)
    reserves = dict(causal=(CONFIG["peer_reserve"], CONFIG["mean_reserve"]),
                    conservative=(CONFIG["extra_peer_reserve"], CONFIG["extra_mean_reserve"]))
    plans = design(visible, channels, noise, wave, rank, prefix, refs, budget, reserves)
    wall = perf_counter() - begin

    # No physical receive result is available to the design above.
    fine = freq.split_view(case)
    controls = np.asarray(parent["controls"])
    outcomes, artifact = {}, {}

    def emit(key, action):
        value, bits, sent = freq.send(fine, action["wave"], action["rank"], budget)
        if action["path"] is not None:
            alternatives = [freq.send(fine, wave, action["rank"], budget) for wave in action["path"][:-1]]
            eligible = [z for z in [*alternatives, (value, bits, sent)] if freq.port.protected(case, z[0], controls)]
            action["physically_eligible_iterates"] = len(eligible)
            if eligible:
                value, bits, sent = max(eligible, key=lambda z: z[0][case.ctx.weak])
        artifact[key] = sent, action["rank"]
        outcomes[key] = dict(rate=value.tolist(), bits=bits, protected=freq.port.protected(case, value, controls),
                             **{k: v for k, v in action.items() if k not in ("wave", "rank", "path")})

    for arm, plan in plans.items():
        emit(arm, plan)
    warm_wave, warm_rank, incumbent = initial_exact(parent, previous_run, old)
    if mode == "full":
        exact = design(fine, [case.data], noise, warm_wave, warm_rank, case.prefix[None], controls[None],
                       budget, dict(exact=(CONFIG["exact_peer_reserve"], CONFIG["exact_mean_reserve"])))
        for arm, plan in exact.items():
            emit(arm, plan)
    frame = dict(**{k: parent[k] for k in ("seed", "group", "risk", "weak", "budget", "controls")},
                 waveform_budget=budget, responses=outcomes, previous=previous_run["responses"]["relocated_causal"]["rate"],
                 parent_exact=incumbent, parent_causal=prior["rate"], virtual_refs=refs.tolist(),
                 virtual_prefix=prefix.tolist(), causal_seconds=wall)
    if output is not None:
        frame["waveform_sha256"] = freq.preceding.pack_artifact(output, artifact)
        freq.write(output, frame)
    return frame


def checked(path, digest=None):
    value = freq.read(path)
    assert value["seed"] == int(path.stem)
    if digest is not None:
        assert freq.sha(path) == digest
    assert freq.sha(path.with_suffix(".npz")) == value["waveform_sha256"]
    assert all(0 < x["bits"] <= value["waveform_budget"] for x in value["responses"].values())
    return value


def collect(upstream, workers, smoke, mode):
    freq.port.power.verify_reference(upstream)
    items = published_roster()
    if smoke:
        freq.ladder.experiment.init(upstream)
        for group in ("regular", "shift"):
            picked = next(x for x in items if x[0]["group"].startswith(group))
            result = trial((*picked, None, mode))
            print(result["seed"], result["causal_seconds"],
                  {k: (round(x["rate"][result["weak"]], 5), x["protected"], x["model_qos"], x["edits"])
                   for k, x in result["responses"].items()}, flush=True)
        return
    DATA.mkdir(exist_ok=True)
    check, manifest_file = DATA / "receipt.json", DATA / "manifest.json"
    source = dict(**identity(), mode=mode)
    if check.exists() and freq.read(check) != source:
        raise ValueError("Receiver-aware results already exist under another protocol")
    freq.write(check, source)
    manifest = freq.read(manifest_file) if manifest_file.exists() else {}
    work = []
    for item in items:
        path = DATA / f"{item[0]['seed']}.json"
        if path.exists():
            checked(path, manifest.get(path.name))
            manifest[path.name] = freq.sha(path)
        else:
            assert path.name not in manifest
            work.append((*item, path, mode))
    freq.write(manifest_file, manifest)
    print("Verified", len(manifest), "pending", len(work), flush=True)
    if work:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=freq.ladder.experiment.init, initargs=(upstream,)) as pool:
            pending = {pool.submit(trial, args): args[-2] for args in work}
            for n, job in enumerate(as_completed(pending), 1):
                row, path = job.result(), pending[job]
                manifest[path.name] = freq.sha(path)
                freq.write(manifest_file, manifest)
                if n == 1 or n % 4 == 0 or n == len(work):
                    print(n, len(work), row["seed"], round(perf_counter() - start, 1), flush=True)


def evaluate():
    ledger = freq.read(DATA / "manifest.json")
    receipt = freq.read(DATA / "receipt.json")
    assert len(ledger) == 32 and {k: v for k, v in receipt.items() if k != "mode"} == identity()
    rows = [checked(DATA / key, value) for key, value in sorted(ledger.items())]
    rates = {key: [x["responses"][key]["rate"] for x in rows] for key in rows[0]["responses"]}
    for k in ("parent_causal", "previous", "parent_exact"):
        rates[k] = [v[k] for v in rows]
    if receipt["mode"] == "full":
        rates["locked_exact_union"], rates["joint_exact_union"] = [], []
        for row in rows:
            weak = row["weak"]
            base = max((row["parent_exact"], row["responses"]["locked_exact"]["rate"])
                       if row["responses"]["locked_exact"]["protected"] else [row["parent_exact"]],
                       key=lambda r: r[weak])
            enhanced = max((base, row["responses"]["joint_exact"]["rate"])
                           if row["responses"]["joint_exact"]["protected"] else [base], key=lambda r: r[weak])
            rates["locked_exact_union"].append(base)
            rates["joint_exact_union"].append(enhanced)
    rates["causal_hindsight"] = []
    for row in rows:
        r = np.asarray(row["controls"])
        latest = [v["rate"] for k, v in row["responses"].items()
                  if not k.endswith("_exact") and v["protected"]]
        latest.extend(v for v in (row["parent_causal"], r[2].tolist())
                      if freq.source.ranked.ceiling.protected(np.asarray(v), r, row["weak"]))
        rates["causal_hindsight"].append(max(latest, key=lambda v: v[row["weak"]]) if latest else r[2].tolist())
    results = freq.port.power.summarize(rows, rates)
    for g, panels in results.items():
        for key, m in panels["all"]["methods"].items():
            p = min(m["pairs"].values(), key=lambda x: x["relative"]["value"])
            print(g, key, round(p["relative"]["value"] * 100, 5), round(p["tail"]["value"], 6),
                  m["joint_misses"], flush=True)
    freq.write(RESULT, dict(source=receipt, manifest=freq.sha(DATA / "manifest.json"), results=results, outcomes=rates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--mode", choices=("causal", "full"), default="full")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke", args.mode)
