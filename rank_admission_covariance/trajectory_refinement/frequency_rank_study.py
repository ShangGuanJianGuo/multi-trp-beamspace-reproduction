"""Test interference-directed Rank and beam updates on split subbands."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import rank_beam_coupling_study as preceding
from hybrid_precoding import NOISE
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "frequency_rank_protocol.json"
DATA = ROOT / "frequency_rank_development"
RESULT = ROOT / "frequency_rank_results.json"
read, write, sha = preceding.read_json, preceding.write_json, preceding.file_hash
SPEC = read(PROTOCOL)
POLISH = SPEC["profiles"]["polish_steps"]
port, moves = preceding.port, preceding.moves
phy, source, ladder = moves.phy, moves.source, moves.ladder
transport = port.transport
ARMS = ("coarse", "fine_locked", "fine_joint")


def identity():
    return dict(source=sha(Path(__file__)), protocol=sha(PROTOCOL),
                previous=preceding.identity(), previous_manifest=sha(preceding.DATA / "manifest.json"))


def split_view(case):
    fine = case.ctx.blocks.reshape(-1, 4)
    ctx = SimpleNamespace(**{**vars(case.ctx), "blocks": fine})
    return SimpleNamespace(**{**vars(case), "ctx": ctx, "cap": 2 * case.cap})


def fp16(waves):
    with np.errstate(under="ignore"):
        return waves.real.astype("<f2").astype(float) + 1j * waves.imag.astype("<f2").astype(float)


def half_round(waves, cap):
    rounded = fp16(waves)
    clipped = moves.wire_values(rounded, cap)
    # Leave enough room to encode a clipped coefficient without rounding past the cap.
    changed = np.any(abs(clipped - rounded) > 5e-9, axis=(-2, -1), keepdims=True)
    return fp16(np.where(changed, clipped * .999, rounded))


def bit_header(case):
    users, sites = case.ctx.online.roles.shape
    bands = len(case.ctx.blocks)
    return 8 * sum(transport.byte_count(n) for n in (users * sites, 4 * bands * users, 6 * bands))


def coefficient_bits(case, rank):
    return (rank * case.ctx.online.roles.sum(1)).sum(-1) * 32 * phy.TX


def send(case, wave, rank, budget):
    labels = rank.transpose(1, 0, 2)
    atoms = half_round(wave, case.cap).transpose(1, 0, 2, 3, 4)
    roles = case.ctx.online.roles
    support = transport.supported(roles, labels, phy.TX)
    if np.any(atoms[~support] != 0):
        raise ValueError("Frequency packet contains unsupported coefficients")
    if not np.isfinite(atoms).all() or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Illegal fine-frequency waveform or rank")
    sequence = np.repeat(np.arange(2, dtype=np.uint8), 3)
    schedule = np.broadcast_to(sequence[:, None], (6, len(labels)))
    data = atoms[support]
    header = [
        np.packbits(roles.ravel()),
        np.packbits(np.stack((labels // 2, labels % 2), axis=-1).ravel()),
        np.packbits(schedule.ravel()),
    ]
    quantized = np.stack((data.real, data.imag), axis=-1).astype("<f2")
    packet = b"".join(x.tobytes() for x in (*header, quantized))
    bits = 8 * len(packet)
    expected = bit_header(case) + int(coefficient_bits(case, rank).sum())
    if bits != expected or bits > budget:
        raise ValueError("Frequency packet exceeds the original waveform bit cap")
    header_view = np.frombuffer(packet, dtype=np.uint8)
    role_end = len(header[0])
    rank_end = role_end + len(header[1])
    start = rank_end + len(header[2])
    rr = np.unpackbits(header_view[:role_end], count=roles.size).reshape(roles.shape).astype(bool)
    margin = np.unpackbits(header_view[role_end:rank_end], count=2 * labels.size).reshape(labels.shape + (2,))
    decoded_rank = 2 * margin[..., 0] + margin[..., 1]
    time_index = np.unpackbits(header_view[rank_end:start], count=schedule.size).reshape(schedule.shape)
    np.testing.assert_array_equal(rr, roles)
    np.testing.assert_array_equal(decoded_rank, labels)
    np.testing.assert_array_equal(time_index, schedule)

    content = np.frombuffer(packet, dtype="<f2", offset=start).astype(np.float32).reshape(-1, 2)
    decoded = np.zeros_like(atoms)
    decoded[transport.supported(rr, decoded_rank, phy.TX)] = content[:, 0] + 1j * content[:, 1]
    ids = np.arange(len(labels))[None]
    sent = moves.wire_values(decoded[ids, time_index], case.cap)
    sent_rank = decoded_rank[ids, time_index]
    ladder.previous.check_waves(sent, sent_rank, case.ctx)
    assert np.all(ladder.energy(sent).sum(1) <= case.cap + 8e-8)
    values = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, w, r)[0]
              for t, w, r in zip(range(2, 8), sent, sent_rank)]
    return case.prefix + case.post * np.asarray(values).sum(0) / 8, bits, sent[[0, 3]]


def unpack_models(case, channels, full=True):
    return np.asarray([port.solver.spacetime.flatten(case, channels, part, full) for part in preceding.BLOCKS])


def leakage(case, models, wave):
    """Coherent projected leakage of each user's two layers into the weak user."""
    ntime, hypotheses, bands, samples, rows, dims = models.shape
    channels = models.reshape(ntime, hypotheses, bands, samples, rows // 2, 2, dims)
    fields = channels[..., case.ctx.weak, :, :] @ wave.reshape(ntime, bands, dims, rows)[:, None, :, None]
    desired = fields[..., 2 * case.ctx.weak:2 * case.ctx.weak + 2]
    receive = np.linalg.solve(NOISE * np.eye(2) + fields @ moves.adjoint(fields), desired)
    projected = moves.adjoint(receive) @ fields
    return (abs(projected.reshape(*projected.shape[:-1], rows // 2, 2))**2).sum((-3, -1)).mean((1, 3))


def pressure_move(case, wave, ranks, donor, focus, neighbors, open_weak):
    weak = case.ctx.weak
    reduced, raised = neighbors
    edited = wave.copy()
    next_rank = ranks.copy()
    j = 2 * donor
    donated = np.where((ranks[..., donor] == 2)[..., None, None, None], reduced[..., j:j + 2], 0.)
    columns = (slice(None), slice(None), slice(None), slice(None), slice(j, j + 2))
    old = wave[columns]
    edited[columns] = np.where(focus[..., None, None, None], donated, old)
    next_rank[..., donor] -= focus.astype(np.uint8)
    released = np.maximum((abs(old)**2 - abs(edited[columns])**2).sum((-2, -1)), 0.)
    own = slice(2 * weak, 2 * weak + 2)
    if open_weak:
        widened = focus & (ranks[..., weak] < 2)
        edited[..., own] = np.where(widened[..., None, None, None], reduced[..., own], edited[..., own])
        next_rank[..., weak] = np.where(widened, raised[..., weak], next_rank[..., weak])
    existing = (abs(edited[..., own])**2).sum((-2, -1))
    patch = np.divide(released, existing, out=np.zeros_like(existing), where=existing > 1e-24)
    edited[..., own] *= np.sqrt(1 + patch)[..., None, None]
    return moves.wire_values(edited, case.cap), next_rank


def build(case, wave, rank, models, fine):
    users = rank.shape[-1]
    peers = [u for u in range(users) if u != case.ctx.weak]
    scores = SPEC["profiles"]
    weak_first = np.ones(users)
    weak_first[case.ctx.weak] = scores["weak_weight"]
    repairs = {j: np.ones(users) for j in peers}
    for j in peers:
        repairs[j][j] = scores["peer_weight"]

    waves, ranks, kinds = [], [], []

    def add(seed, tags, label):
        waves.append(half_round(seed, case.cap))
        ranks.append(tags)
        kinds.append(label)

    add(wave, rank, "incumbent")
    for label, weights in [("balanced", np.ones(users)), ("weak", weak_first), *repairs.items()]:
        update = moves.shortlist(case, wave, rank, models, weights, preceding.TUNING["preview_ridge"])
        for scale in scores["fixed_scales"]:
            add(wave + scale * (update - wave), rank, f"locked_{label}_{scale:g}")
    fixed = len(waves)

    if fine:
        harm = leakage(case, models, wave)
        neighbors = moves.possible_edits(case, wave, rank, models, preceding.TUNING)
        for j in peers:
            # Turn off one stream only in the half causing the most leakage.
            pair = harm[..., j].reshape(*harm.shape[:1], -1, 2)
            mask = (np.arange(2) == pair.argmax(-1)[..., None]).reshape(rank.shape[:2])
            focus = mask & (rank[..., j] > 0)
            for expand in (False, True):
                edited, tag = pressure_move(case, wave, rank, j, focus, neighbors, expand)
                add(edited, tag, f"rank_{j}_{int(expand)}")
                target = moves.shortlist(case, edited, tag, models, weak_first, preceding.TUNING["preview_ridge"])
                restoration = moves.shortlist(case, edited, tag, models, repairs[j], preceding.TUNING["preview_ridge"])
                both = np.where(focus[..., None, None, None], target, restoration)
                add(moves.wire_values(both, case.cap), tag, f"joint_{j}_{int(expand)}")
    waves, ranks = np.stack(waves, axis=1), np.stack(ranks, axis=1)
    for w, r in zip(waves, ranks):
        ladder.previous.check_waves(w, r, case.ctx)
    return dict(waves=waves, ranks=ranks, kinds=kinds, fixed=fixed, models=models)


def select(case, bank, table, prefix, refs, budget, subset):
    waves, ranks = bank["waves"][:, subset], bank["ranks"][:, subset]
    blocks, options, bands = ranks.shape[:3]
    stations = len(case.cap)
    mass = np.zeros((options, blocks * bands, blocks * stations + 1))
    energies = ladder.energy(waves)
    cost = coefficient_bits(case, ranks) / 1000
    for block in range(blocks):
        selection = slice(block * bands, (block + 1) * bands)
        mass[:, selection, block * stations:(block + 1) * stations] = energies[block]
        mass[:, selection, -1] = cost[block]
    frame = dict(weak=case.ctx.weak, cap=np.r_[np.tile(case.cap, blocks), (budget - bit_header(case)) / 1000],
                 energy=mass, share=6 * case.post / 8)
    scores = np.concatenate(list(table[:, :, subset]), axis=2)
    picked, status, _ = source.select(frame, (scores, prefix, refs))
    return (None if picked is None else subset[picked.reshape(blocks, bands)]), status


def score(bank, index, table, prefix, case):
    wave, rank = bank["waves"], bank["ranks"]
    t, b = np.indices(index.shape)
    return wave[t, index, b], rank[t, index, b], preceding.scored(case, table, index, prefix)


def forecast(case, old, initial):
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    current, modal, prefix, references, rates, frame, *_ = port.previous.seed_bank(visible, case.history, archive)
    index, floor, _, _ = port.pick_current(frame, rates, prefix, references)
    assert index is not None
    check = old["first_causal_bank"]
    np.testing.assert_allclose(prefix, check["prefix"], rtol=0, atol=4e-7)
    np.testing.assert_allclose(references, check["references"], rtol=0, atol=4e-7)
    history = (native_prior(visible, z) for z in (case.history, archive))
    models = [complete_fields(visible, h, [m])[0] for h, m in zip(history, modal)]
    anchor_wave, rank = initial
    state = np.asarray(old["responses"]["joint_causal"]["model"])
    original_model = unpack_models(current, models, full=False)
    samples = preceding.modeled(current, original_model, anchor_wave[:, None])
    zero = np.zeros(rank.shape[:2], int)
    offset = state - preceding.scored(current, samples, zero, prefix)
    return current, models, prefix + offset, floor, references


def proposals(case, channels, wave, ranks):
    fine = split_view(case)
    banks = {}
    for label, view, anchor, tag in (("coarse", case, wave, ranks),
                                     ("fine", fine, np.repeat(wave, 2, axis=1), np.repeat(ranks, 2, axis=1))):
        models = unpack_models(view, channels)
        banks[label] = build(view, anchor, tag, models, fine=label == "fine")
    return banks


def pick(cases, banks, tables, prefix, refs, budget):
    plan = {}
    for name in ARMS:
        coarse = name == "coarse"
        label = "coarse" if coarse else "fine"
        bank, view, table = banks[label], cases[label], tables[label]
        subset = np.arange(bank["fixed"] if name != "fine_joint" else len(bank["kinds"]))
        choice, status = select(view, bank, table, prefix, refs, budget, subset)
        plan[name] = (None if choice is None else score(bank, choice, table, prefix, view), status, choice)
    return plan


def adjust(case, channels, plan, prefix, refs, budget, bank, exact):
    if plan is None:
        return None, 0
    wave, rank, state = plan
    if not preceding.allowed(state, refs, case.ctx.weak):
        return plan, 0
    work = case
    if len(case.ctx.blocks) == 12 and not exact:
        # The frozen coarse optimizer samples indices 0, 2, 5 and 7.
        # Repeating four RBs makes those indices cover the actual fine subband.
        ctx = SimpleNamespace(**{**vars(case.ctx), "blocks": np.repeat(case.ctx.blocks, 2, axis=1)})
        work = SimpleNamespace(**{**vars(case), "ctx": ctx})
    basis = port.canonical_ports(work)

    def measure(value):
        return send(case, value, rank, budget)[0]

    update, _, steps = port.solver.refine(work, basis, wave, rank, channels, state, refs,
                                         POLISH, measure if exact else None)
    if steps:
        update = half_round(update, case.cap)
        if exact:
            new = measure(update)[None]
        else:
            table = preceding.modeled(case, bank["models"], np.stack((wave, update), axis=1))
            original = preceding.scored(case, table, np.zeros(rank.shape[:2], dtype=int), prefix)
            measured = preceding.scored(case, table, np.ones(rank.shape[:2], dtype=int), prefix)
            new = state + measured - original
        weak = case.ctx.weak
        if preceding.allowed(new, refs, weak) and new[:, weak].min() > state[:, weak].min() + 1e-8:
            return (update, rank, new), steps
    return plan, 0


def score_final(case, plan, prior, budget, proofs, label, exact=False, same_bank=False):
    controls = np.asarray(prior["controls"])
    if plan is None:
        if same_bank:
            rate = controls[2]
            return dict(rate=rate.tolist(), predicted=None, bits=None, fallback=True,
                        protected=port.protected(case, rate, controls))
        old = prior["responses"]["joint_exact" if exact else "joint_causal"]
        return dict(rate=old["rate"], predicted=None, bits=old["bits"], fallback=True,
                    protected=old["protected"])
    wave, rank, forecast = plan
    rate, bits, sent = send(case, wave, rank, budget)
    allowed = port.protected(case, rate, controls)
    if exact and not allowed:
        return score_final(case, None, prior, budget, proofs, label, exact=True, same_bank=same_bank)
    if exact:
        np.testing.assert_allclose(rate, forecast[0], rtol=0, atol=4e-7)
    proofs[label] = (sent, rank)
    return dict(rate=rate.tolist(), predicted=forecast.tolist(), bits=bits, fallback=False, protected=allowed)


def trial(task):
    old, path = task
    start = perf_counter()
    case = setup(old["seed"], old["group"])
    assert case.target == old["budget"] and case.ctx.weak == old["weak"]
    with np.load(preceding.DATA / f"{old['seed']}.npz", allow_pickle=False) as artifact:
        causal = tuple(artifact[f"joint_causal_{field}"] for field in ("wave", "rank"))
    budget = old["waveform_budget"]
    current, channels, prefix, refs, references = forecast(case, old, causal)
    views = dict(coarse=current, fine=split_view(current))
    banks = proposals(current, channels, *causal)
    modeled = {key: preceding.modeled(views[key], bank["models"], bank["waves"]) for key, bank in banks.items()}
    planned = pick(views, banks, modeled, prefix, refs, budget)
    estimates = {}
    steps = {}
    for name, (plan, _, _) in planned.items():
        loc = "coarse" if name == "coarse" else "fine"
        estimates[name], steps[name] = adjust(views[loc], channels, plan, prefix, refs, budget, banks[loc], False)
        weak = case.ctx.weak
        if estimates[name] is not None:
            proposed = estimates[name][2]
            warm = np.asarray(old["responses"]["joint_causal"]["model"])
            if not preceding.allowed(proposed, refs, weak) or proposed[:, weak].min() < warm[:, weak].min():
                estimates[name], steps[name] = None, 0
    elapsed = perf_counter() - start

    # Everything below this point is masked from the causal choice.
    controls = np.asarray(old["controls"])[None]
    actual_prefix = case.prefix[None]
    actual = dict(coarse=case, fine=split_view(case))
    proof, output = {}, {}
    for name, plan in estimates.items():
        loc = "coarse" if name == "coarse" else "fine"
        label = f"{name}_causal"
        output[label] = score_final(actual[loc], plan, old, budget, proof, label)
        output[label]["steps"] = steps[name]

    def truth_tables(portfolio):
        return {loc: preceding.emitted_table(actual[loc], entry["waves"], entry["ranks"], [])
                for loc, entry in portfolio.items()}

    hindsight = pick(actual, banks, truth_tables(banks), actual_prefix, controls, budget)
    for name, (plan, status, _) in hindsight.items():
        loc = "coarse" if name == "coarse" else "fine"
        label = f"{name}_same_bank"
        output[label] = score_final(actual[loc], plan, old, budget, proof, label, exact=True, same_bank=True)
        output[label]["status"] = status

    with np.load(preceding.DATA / f"{old['seed']}.npz", allow_pickle=False) as artifact:
        exact = tuple(artifact[f"joint_exact_{field}"] for field in ("wave", "rank"))
    oracle = proposals(case, [case.data], *exact)
    chosen = pick(actual, oracle, truth_tables(oracle), actual_prefix, controls, budget)
    for name, (plan, status, _) in chosen.items():
        loc = "coarse" if name == "coarse" else "fine"
        label = f"{name}_exact"
        polished, count = adjust(actual[loc], [case.data], plan, actual_prefix, controls, budget, oracle[loc], True)
        prior_output = score_final(actual[loc], plan, old, budget, {}, label, True)
        output[label] = score_final(actual[loc], polished, old, budget, proof, label, True)
        if (output[label]["fallback"] or output[label]["rate"][case.ctx.weak] < prior_output["rate"][case.ctx.weak]):
            output[label] = score_final(actual[loc], plan, old, budget, proof, label, True)
        output[label]["status"] = status
        output[label]["steps"] = count
        output[label]["rank_edits"] = 0 if polished is None or output[label]["fallback"] else int(
            (proof[label][1] != (exact[1] if loc == "coarse" else np.repeat(exact[1], 2, axis=1))).sum())
    fields = {key: old[key] for key in ("seed", "group", "weak", "risk", "budget", "controls")}
    row = dict(**fields, responses=output, waveform_budget=budget, forecast_references=references.tolist(),
               previous=old["responses"], time_seconds=elapsed)
    if path is not None:
        row["waveform_sha256"] = preceding.pack_artifact(path, proof)
        write(path, row)
    return row


def checked(filename, expected=None):
    row = read(filename)
    if expected is not None and sha(filename) != expected:
        raise ValueError(f"Changed result {filename}")
    if sha(filename.with_suffix(".npz")) != row["waveform_sha256"]:
        raise ValueError(f"Changed waveform {filename}")
    for k, v in row["responses"].items():
        assert v["bits"] is None or 0 < v["bits"] <= row["waveform_budget"]
        assert not k.endswith("_exact") or v["protected"]
    return row


def collect(upstream, workers, smoke):
    port.power.verify_reference(upstream)
    rows = preceding.aggregate()
    if smoke:
        ladder.experiment.init(upstream)
        for group in ("regular", "shift"):
            old = next(x for x in rows if x["group"].startswith(group))
            result = trial((old, None))
            print(result["seed"], {n: (round(v["rate"][old["weak"]], 6), v["protected"], v["fallback"])
                                   for n, v in result["responses"].items()}, flush=True)
        return
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    if stamp.exists() and read(stamp) != identity():
        raise ValueError("Existing evidence uses another frequency protocol")
    write(stamp, identity())
    manifest = DATA / "manifest.json"
    found = read(manifest) if manifest.exists() else {}
    work = []
    for row in rows:
        path = DATA / f"{row['seed']}.json"
        if path.exists():
            assert checked(path, found.get(path.name))["seed"] == row["seed"]
            found[path.name] = sha(path)
        else:
            assert path.name not in found
            work.append((row, path))
    write(manifest, found)
    print("Reused", len(found), "remaining", len(work), flush=True)
    if work:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            jobs = {pool.submit(trial, task): task[1] for task in work}
            for number, job in enumerate(as_completed(jobs), 1):
                path = jobs[job]
                row = job.result()
                found[path.name] = sha(path)
                write(manifest, found)
                if number == 1 or number % 4 == 0 or number == len(work):
                    print(number, len(work), row["seed"], round(perf_counter() - start, 1), flush=True)


def evaluate():
    manifest = read(DATA / "manifest.json")
    assert read(DATA / "receipt.json") == identity() and len(manifest) == 32
    rows = [checked(DATA / k, v) for k, v in sorted(manifest.items())]
    names = tuple(rows[0]["responses"])
    point = {name: [row["responses"][name]["rate"] for row in rows] for name in names}
    for key in ("joint_causal", "joint_exact"):
        point["previous_" + key] = [row["previous"][key]["rate"] for row in rows]
    extra = []
    for row in rows:
        w = row["weak"]
        original = row["previous"]["joint_exact"]["rate"]
        baseline = max((original, row["responses"]["coarse_exact"]["rate"],
                        row["responses"]["fine_locked_exact"]["rate"]), key=lambda a: a[w])
        joint = max((baseline, row["responses"]["fine_joint_exact"]["rate"]), key=lambda a: a[w])
        extra.append(dict(seed=row["seed"], baseline=baseline, strengthened=joint, change=joint[w] - baseline[w]))
    point["locked_protected_union"] = [r["baseline"] for r in extra]
    point["joint_protected_union"] = [r["strengthened"] for r in extra]
    report = port.power.summarize(rows, point)
    gate = SPEC["gate"]
    for group, panels in report.items():
        for name, method in panels["all"]["methods"].items():
            pair = method["pairs"].values()
            method["passed"] = method["joint_misses"] == 0 and all(
                z["relative"]["value"] >= gate["relative"] and z["tail"]["value"] >= gate["absolute_tail"]
                and z["tail"]["ci95"][0] > 0 and z["mean"]["ci95"][0] >= gate["mean_ci_floor"] for z in pair)
            print(group, name, round(100 * min(z["relative"]["value"] for z in pair), 4),
                  method["joint_misses"], method["passed"], flush=True)
    write(RESULT, dict(source=identity(), manifest=sha(DATA / "manifest.json"), results=report, union=extra))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "smoke", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke")
