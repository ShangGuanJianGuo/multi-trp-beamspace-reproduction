"""Time-share a two-atom per-subband WMMSE dictionary under the previous bit cap."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

import directed_beam as beam
import directed_power as power
import spacetime_study as spacetime
import dictionary_schedule_codec as codec
from anchor_replay import sparse_incumbents
from projected_csi import transmit
from refinement_path import refine_path
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "dictionary_schedule_protocol.json"
DATA = ROOT / "dictionary_schedule_development"
RESULT = ROOT / "dictionary_schedule_results.json"
SPEC = power.read_json(PROTOCOL)
ladder, source = power.ladder, power.source
base, expanded = power.base, spacetime.expanded
SLOTS = codec.SLOTS
read_json, write_json, file_hash = power.read_json, power.write_json, power.file_hash
safe_packet = expanded.previous.receiver_guard.safe_packet


def identity():
    return dict(source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                codec=file_hash(Path(codec.__file__)), spacetime=spacetime.identity(),
                beam=beam.identity(), original_wmmse=base.identity())


def rate_table(case, hypotheses, waves):
    coords = np.stack([ladder.coordinates(w, case.modes) for w in waves])
    return np.stack([source.earlier.evaluate_rates(coords, spacetime.flatten(case, hypotheses, (t, t + 1), False),
                                                   case.ctx) for t in range(2, 8)], axis=1)


def dictionary_packet(waves, basis, cap):
    packet = ladder.compact_coefficients(np.stack(waves), basis)
    return safe_packet(packet, basis, cap)


def seed_bank(visible, history, archive):
    """Every input here is an arrived observation or a declared physical limit."""
    assert all(message.delivered <= 2 for message in visible.messages)
    forecasts, _ = source.history.four.predict(visible, ladder)
    current, prefix, refs = source.prior.expected_controls(visible, history, archive, forecasts)
    bank, table, frame = base.bank_from_observation(current, forecasts, prefix, refs)
    _, _, packet, _, ranks, _ = bank
    packed, waves = safe_packet(packet, bank[1], current.cap)
    frame["energy"] = ladder.energy(waves)
    return current, forecasts, prefix, refs, table, frame, waves, ranks, packed


def causal_atoms(visible, history, archive, budget):
    case, forecasts, prefix, refs, table, frame, anchors, seed_ranks, seed_packet = seed_bank(
        visible, history, archive)
    known = [native_prior(visible, snapshots) for snapshots in (history, archive)]
    native = [complete_fields(visible, channel, [h])[0] for channel, h in zip(known, forecasts)]
    basis = expanded.extra_modes(visible, native, budget - codec.index_bits(len(visible.ctx.blocks)))
    wire = [np.ascontiguousarray(part, dtype="<c8") for part in basis]
    model = [ladder.projected_truth(h, visible.ctx.blocks, basis) for h in native]
    layout = SimpleNamespace(ctx=visible.ctx, modes=basis, cap=visible.cap, post=visible.post)
    full = np.full(seed_ranks.shape[1:], 2, dtype=np.uint8)
    waves = [visible.ref, *sparse_incumbents(visible, archive)]
    labels = [full.copy() for _ in waves]
    names = ["startup", "matched_early", "matched_late"]
    diagnostics = {}
    wide_index = np.arange(len(visible.ctx.blocks))
    native_model = source.earlier.flatten(forecasts, 2, 8, visible.ctx)
    for label, guard in base.GUARDS.items():
        floors = base.field.trajectory.parent.guarded_references(refs, visible.ctx.weak, guard)
        choice, status, _ = source.select(frame, (table, prefix, floors))
        diagnostics[label] = dict(status=status, feasible=choice is not None)
        if choice is None:
            continue
        original = anchors[choice, wide_index]
        rank = seed_ranks[choice, wide_index]
        estimate = prefix + frame["share"] * table[:, choice, wide_index].mean(1)
        path, steps, _ = refine_path(case, native_model, ladder.coordinates(original, case.modes),
                                     rank, estimate, floors)
        waves.append(transmit(path[steps][0], case.modes))
        labels.append(rank.copy())
        names.append(f"{label}_native_wmmse")
        pair, _, count = spacetime.optimize(layout, basis, ladder.coordinates(original, basis), rank,
                                             model, estimate, floors)
        for i, wave in enumerate(pair):
            waves.append(transmit(wave, basis))
            labels.append(rank.copy())
            names.append(f"{label}_wide_block{i + 1}")
        diagnostics[label]["native_steps"] = steps
        diagnostics[label]["wide_steps"] = count
    packet, emitted = dictionary_packet(waves, wire, layout.cap)
    ranks = np.asarray(labels)
    ladder.previous.check_waves(emitted, ranks, visible.ctx)
    plan = dict(basis=basis, wire=wire, waves=emitted, ranks=ranks, packet=packet, names=names)
    bank = dict(anchors=anchors, ranks=seed_ranks, packet=seed_packet, frame=frame)
    return plan, rate_table(layout, model, emitted), prefix, refs, bank, diagnostics


def choose(table, prefix, refs, energy, cap, share, weak, groups, count):
    """MILP with one choice per time/frequency cell and two distinct choices per band."""
    h, _, atoms, bands, users = table.shape
    periods = len(groups)
    repeats = np.array(groups)
    split = np.split(table, np.cumsum(groups)[:-1], axis=1)
    # A variable applies to every individual slot in its group.
    local = np.stack([v.mean(1) for v in split], axis=1)
    local *= (share * repeats / SLOTS / bands)[None, :, None, None, None]
    per_cell = bands * atoms
    n_slots = periods * per_cell
    data = local.transpose(0, 4, 1, 3, 2).reshape(h, users, n_slots)
    peers = np.arange(users) != weak
    occupancy = sparse.kron(sparse.eye(periods * bands), np.ones((1, atoms)), format="csr")
    station = energy.transpose(2, 1, 0).reshape(len(cap), per_cell)
    physical = sparse.kron(sparse.eye(periods), station, format="csr")
    floor = .90 * refs[:, :, peers].max(1) - prefix[:, peers]
    mean_floor = refs.mean(2).max(1) - .02 - prefix.mean(1)
    matrix = sparse.vstack((occupancy, sparse.csr_matrix(data[:, peers].reshape(-1, n_slots)),
                            sparse.csr_matrix(data.mean(1)), physical), format="csr")
    lower = np.r_[np.ones(periods * bands), floor.ravel(), mean_floor, np.zeros(periods * len(cap))]
    upper = np.r_[np.ones(periods * bands), np.full(h * users, np.inf), np.tile(cap, periods) + 4e-8]
    merit = -data[:, weak].mean(0)
    if count is not None and periods > count:
        marker = sparse.eye(per_cell, format="csr")
        limits = sparse.hstack((sparse.csr_matrix((bands, n_slots)),
                                sparse.kron(sparse.eye(bands), np.ones((1, atoms)))), format="csr")
        link = sparse.hstack((sparse.eye(n_slots),
                              sparse.vstack([-marker] * periods)), format="csr")
        matrix = sparse.vstack((sparse.hstack((matrix, sparse.csr_matrix((matrix.shape[0], per_cell)))),
                                link, limits), format="csr")
        lower = np.r_[lower, np.full(n_slots, -np.inf), np.zeros(bands)]
        upper = np.r_[upper, np.zeros(n_slots), np.full(bands, count)]
        merit = np.r_[merit, np.zeros(per_cell)]
    options = dict(node_limit=SPEC["solver_nodes"], threads=1, mip_rel_gap=1e-7,
                   mip_feasibility_tolerance=1e-8)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*",
                                category=RuntimeWarning)
        solved = milp(merit, integrality=np.ones(len(merit)), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix.tocsc(), lower, upper), options=options)
    choice = None
    if solved.x is not None:
        integer = np.rint(solved.x)
        certificate = matrix @ integer
        if (certificate >= lower - 7e-8).all() and (certificate <= upper + 7e-8).all():
            group_pick = integer[:n_slots].reshape(periods, bands, atoms).argmax(-1)
            choice = np.repeat(group_pick, repeats, axis=0)
    return choice, int(solved.status)


def predicted_rate(table, choice, prefix, share):
    times = np.arange(SLOTS)[:, None]
    bins = np.arange(choice.shape[1])[None]
    return prefix + share * table[:, times, choice, bins].mean((1, 2))


def decide(case, table, prefix, refs, plan):
    weak = case.ctx.weak
    share = SLOTS * case.post / 8
    energy = ladder.energy(plan["waves"])
    axes = {"fixed": (6,), "three_slots": (3, 3), "dictionary": (1,) * SLOTS}
    choices = {name: choose(table, prefix, refs, energy, case.cap, share, weak, groups, codec.ATOMS)
               for name, groups in axes.items()}
    # The older time plans are legally representable by the dictionary.
    for label, baseline in (("three_slots", "fixed"), ("dictionary", "three_slots")):
        target, status = choices[label]
        before = choices[baseline][0]
        objective = lambda action: predicted_rate(table, action, prefix, share)[:, weak].mean()
        if before is not None and (target is None or objective(before) > objective(target) + 1e-8):
            choices[label] = before.copy(), status
    return choices


def labels(case, plan):
    receiver = ladder.physical.receiver_context(case.ctx)
    return np.stack([ladder.previous.realized_library(case.data[t:t + 1], case.noise[t:t + 1],
                                                       receiver, plan["waves"], plan["ranks"])
                     for t in range(2, 8)])


def deploy(case, plan, choice, budget):
    packet, ranks, order = codec.pack_selection(plan["packet"], plan["ranks"], choice)
    emitted, decided, bits = codec.emit(plan["wire"], packet, ranks, order, budget, case.cap)
    ladder.previous.check_waves(emitted, decided, case.ctx)
    if np.any(ladder.energy(emitted).sum(1) > case.cap + 8e-8):
        raise AssertionError("Deployed dictionary exceeded a per-slot station cap")
    rates = np.stack([ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx,
                                              wave, rank)[0]
                      for t, wave, rank in zip(range(2, 8), emitted, decided)])
    return case.prefix + case.post * rates.sum(0) / 8, bits


def outcome(case, plan, truth, options, controls, budget, offline):
    share = SLOTS * case.post / 8
    row = {}
    for name, (choice, status) in options.items():
        rate, bits = controls[2], None
        if choice is not None:
            rate, bits = deploy(case, plan, choice, budget)
            np.testing.assert_allclose(rate, predicted_rate(truth[None], choice, case.prefix[None], share)[0],
                                       atol=4e-7, rtol=0)
        protected = source.ranked.ceiling.protected(rate, controls, case.ctx.weak)
        if offline and choice is not None and not protected:
            raise AssertionError("Same-packet offline choice violates actual service protection")
        row[name] = dict(rate=rate.tolist(), bits=bits, feasible=choice is not None, status=status,
                         protected=protected, choice=None if choice is None else choice.tolist())
    return row


def exact_atoms(case, plan, bank, controls, budget):
    """Add the physically checked two-block truth witness, for offline diagnosis only."""
    anchors, ranks, frame = (bank[k] for k in ("anchors", "ranks", "frame"))
    y = source.ranked.realized(case, (None, None, None, anchors, ranks, None))
    picked, _, _ = source.select(frame, (y[None], case.prefix[None], controls[None]))
    if picked is None:
        return plan, 0
    bands = np.arange(len(picked))
    rank = ranks[picked, bands]
    basis = plan["basis"]
    current = ladder.coordinates(anchors[picked, bands], basis)
    starting_packet = expanded.padded_packet(bank["packet"][picked, bands], case.modes, basis)
    initial = np.repeat(starting_packet[None], 2, axis=0)
    actual, _ = spacetime.score_packet(case, basis, initial, rank, budget)
    np.testing.assert_allclose(actual, case.prefix + frame["share"] * y[picked, bands].mean(0),
                               rtol=0, atol=4e-7)
    if not source.ranked.ceiling.protected(actual, controls, case.ctx.weak):
        return plan, 0
    channels = [ladder.projected_truth(case.data, case.ctx.blocks, basis)]
    def measure(v):
        return spacetime.measured(case, basis, v, rank, budget)[0]
    paths, _, steps = spacetime.optimize(case, basis, current, rank, channels, actual[None], controls[None],
                                          measure=measure, actual=actual)
    if steps:
        packet, values = dictionary_packet([transmit(v, basis) for v in paths], plan["wire"], case.cap)
    else:
        packet, values = safe_packet(initial, plan["wire"], case.cap)
    result = {**plan, "packet": np.concatenate((plan["packet"], packet)),
              "waves": np.concatenate((plan["waves"], values)),
              "ranks": np.concatenate((plan["ranks"], np.repeat(rank[None], 2, axis=0))),
              "names": [*plan["names"], "exact_block1", "exact_block2"]}
    ladder.previous.check_waves(result["waves"], result["ranks"], case.ctx)
    return result, steps


def trial(item):
    old, adjustments, path = item
    case = setup(old["seed"], old["group"])
    assert case.target == old["budget"]
    past = extended_archive(case)
    visible = source.observed(case, past)
    budget = expanded.old_bits(case)
    start = perf_counter()
    plan, predicted, prefix, references, native, diagnostics = causal_atoms(
        visible, case.history, past, budget)
    decisions = {f"{name}_causal": value for name, value in
                 decide(visible, predicted, prefix, references, plan).items()}
    for head, margin in adjustments.items():
        choices = decide(visible, predicted, prefix + margin, references, plan)
        decisions[head] = choices["dictionary"]
    elapsed = perf_counter() - start

    # The selections above are frozen before reading any current suffix rate.
    controls = np.asarray(old["controls"])
    truth = labels(case, plan)
    sparse = np.repeat([[1] * len(case.ctx.blocks), [2] * len(case.ctx.blocks)], (1, 5), axis=0)
    expect = predicted_rate(truth[None], sparse, case.prefix[None], SLOTS * case.post / 8)[0]
    np.testing.assert_allclose(expect, controls[2], rtol=0, atol=4e-6)
    answers = outcome(case, plan, truth, decisions, controls, budget, False)
    oracle = {f"{name}_same_bank": value for name, value in
              decide(visible, truth[None], case.prefix[None], controls[None], plan).items()}
    answers.update(outcome(case, plan, truth, oracle, controls, budget, True))
    expanded_plan, accepted = exact_atoms(case, plan, native, controls, budget - codec.index_bits(len(sparse[0])))
    expanded_truth = labels(case, expanded_plan)
    oracle = {f"{name}_exact_bank": value for name, value in
              decide(visible, expanded_truth[None], case.prefix[None], controls[None], expanded_plan).items()}
    answers.update(outcome(case, expanded_plan, expanded_truth, oracle, controls, budget, True))
    record = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=case.risk,
                  budget=case.target, waveform_budget=budget, bits=codec.bits_for(
                      sum(q.shape[-1] for q in plan["wire"]), len(case.cap), len(sparse[0]),
                      ladder.phy.TX, ladder.phy.USERS),
                  controls=controls.tolist(), actions=plan["names"], exact_actions=expanded_plan["names"],
                  responses=answers, diagnostics=diagnostics, exact_refine_steps=accepted,
                  observed=dict(modeled=predicted.tolist(), prefix=prefix.tolist(),
                                references=references.tolist(), energy=ladder.energy(plan["waves"]).tolist()),
                  measured=dict(rates=truth.tolist(), prefix=case.prefix.tolist()),
                  proposal_seconds=elapsed)
    if path is not None:
        write_json(path, record)
    return record


def collect(upstream, workers, smoke=False):
    power.verify_reference(upstream)
    rows = power.verified_rows("validation")
    if smoke:
        rows = [next(r for r in rows if r["group"].startswith(group)) for group in ("regular", "shift")]
    estimates = beam.estimate_guards(rows)
    if smoke:
        ladder.experiment.init(upstream)
        for row, guard in zip(rows, estimates):
            observed = trial((row, guard, None))
            weak = observed["weak"]
            print(observed["seed"], observed["bits"], observed["waveform_budget"], observed["actions"],
                  {name: round(v["rate"][weak], 4) for name, v in observed["responses"].items()}, flush=True)
        return

    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("Reserved run uses different source inputs")
    write_json(stamp, proof)
    ledger = DATA / "manifest.json"
    manifest = read_json(ledger) if ledger.exists() else {}
    missing = []
    for row, guard in zip(rows, estimates):
        path = DATA / f"{row['seed']}.json"
        if not path.exists():
            missing.append((row, guard, path))
            continue
        current = file_hash(path)
        if manifest.get(path.name, current) != current:
            raise ValueError(f"Dictionary record hash changed in {path}")
        manifest[path.name] = current
    print("Verified", len(manifest), "pending", len(missing), flush=True)
    start = perf_counter()
    if missing:
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            futures = {pool.submit(trial, job): job[-1] for job in missing}
            for i, task in enumerate(as_completed(futures), 1):
                row = task.result()
                path = futures[task]
                manifest[path.name] = file_hash(path)
                write_json(ledger, manifest)
                if i == 1 or i % 4 == 0 or i == len(missing):
                    print(i, len(missing), row["seed"], round(perf_counter() - start, 1), flush=True)


def evaluate():
    receipt = read_json(DATA / "receipt.json")
    if receipt != identity():
        raise ValueError("Run receipt does not match the current code")
    manifest = read_json(DATA / "manifest.json")
    parents = power.verified_rows("validation")
    if len(manifest) != len(parents):
        raise ValueError("A validation window is missing")
    rows = []
    for old in parents:
        path = DATA / f"{old['seed']}.json"
        if file_hash(path) != manifest[path.name]:
            raise ValueError(f"Run window hash changed in {path}")
        row = read_json(path)
        assert all(row[key] == old[key] for key in ("seed", "group", "weak", "budget", "controls"))
        assert row["bits"] <= row["waveform_budget"]
        assert all(v["bits"] in (None, row["bits"]) for v in row["responses"].values())
        rows.append(row)
    rank = read_json(beam.rank_time.DATA / "manifest.json")
    existing = [beam.prior_union({**row, "outcomes": {name: response for name, response in row["responses"].items()
                                                   if response["bits"] is not None}}, rank)
                for row in rows]
    values = {name: [row["responses"][name]["rate"] for row in rows] for name in rows[0]["responses"]}
    values["previous_protected_union"] = existing
    values["new_protected_union"] = []
    gains = []
    for row, incumbent in zip(rows, existing):
        options = [v["rate"] for name, v in row["responses"].items()
                   if ("same_bank" in name or "exact_bank" in name) and v["protected"]]
        best = max([incumbent, *options], key=lambda v: v[row["weak"]])
        values["new_protected_union"].append(best)
        if best != incumbent:
            gains.append(dict(seed=row["seed"], weak_gain=best[row["weak"]] - incumbent[row["weak"]]))
    wmmse_ledger = read_json(base.DATA / "manifest.json")
    values["guarded_wmmse"] = [power.fixed_wmmse(row, wmmse_ledger) for row in rows]
    results = power.summarize(rows, values)
    gate = SPEC["gate"]
    for group, panels in results.items():
        for panel, record in panels.items():
            for method, summary in record["methods"].items():
                stats = summary["pairs"]
                summary["passed"] = summary["peer_misses"] == 0 and all(
                    m["relative"]["value"] >= gate["relative"] and m["tail"]["value"] >= gate["absolute_tail"]
                    and m["tail"]["ci95"][0] > 0 and m["mean"]["ci95"][0] >= gate["mean_ci_floor"]
                    for m in stats.values())
                worst = min(stats, key=lambda k: stats[k]["relative"]["value"])
                if panel == "all":
                    print(group, method, worst, round(100 * stats[worst]["relative"]["value"], 3),
                          summary["joint_misses"], summary["passed"], flush=True)
    write_json(RESULT, dict(source=receipt, manifest=file_hash(DATA / "manifest.json"),
                            union_gains=gains, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "smoke", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke")
