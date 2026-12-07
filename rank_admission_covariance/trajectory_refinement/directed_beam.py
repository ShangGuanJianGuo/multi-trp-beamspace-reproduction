"""Test energy-matched, interference-directed corrections to the two-dispatch precoder."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import directed_power as power
import rank_time_study as rank_time
from anchor_replay import sparse_incumbents
from projected_csi import permitted, transmit
from rate_constrained import evaluate as modeled_gradient
from retained_history import extended_archive
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "directed_beam_protocol.json"
DATA = ROOT / "directed_beam_development"
RESULT = ROOT / "directed_beam_results.json"
source, ladder, phy = power.source, power.ladder, power.phy
read_json, file_hash, write_json = power.read_json, power.file_hash, power.write_json
SETTINGS = read_json(PROTOCOL)
BLOCKS = power.BLOCKS
FRACTIONS = power.FRACTIONS
STEPS = SETTINGS["actions"]["step_fractions"]
REPEATS = SETTINGS["actions"]["repeated_weak_steps"]


def identity():
    return dict(source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                previous=power.identity(), power_labels=file_hash(power.DATA / "manifest.json"),
                rank_union=file_hash(rank_time.DATA / "manifest.json"),
                guard_calibration=file_hash(ROOT / "directed_power_model.pt"))


def squared_norm(x, axes):
    return (abs(x)**2).sum(axes, keepdims=True)


def tangent(beam, gradient, mask):
    """Remove changes in a station's allocated energy to first order."""
    gradient = gradient * mask
    used = squared_norm(beam, (-1, -2))
    dot = (beam.conj() * gradient).real.sum((-1, -2), keepdims=True)
    return gradient - beam * dot / np.maximum(used, 1e-30)


def rotation_direction(wave, gradient, allowed, weak, streams, owner=None):
    anchor = wave[..., streams]
    mask = allowed[..., streams]
    weak_gradient = gradient[:, weak][..., streams].mean(0)
    direction = tangent(anchor, weak_gradient, mask)
    if owner is not None:
        # Keep the donor's own SE from falling to first order in either model.
        guards = [tangent(anchor, one[..., streams], mask) for one in gradient[:, owner]]
        for _ in range(4):
            for guard in guards:
                dot = (guard.conj() * direction).real.sum((1, 2, 3), keepdims=True)
                direction -= np.minimum(dot, 0) * guard / np.maximum(squared_norm(guard, (1, 2, 3)), 1e-30)
    return direction


def turn(wave, direction, streams, amount):
    """Retract the tangent update to the original per-TRP power sphere."""
    anchor = wave[..., streams]
    local = squared_norm(anchor, (-2, -1))
    band_norm = np.sqrt(squared_norm(anchor, (1, 2, 3)))
    change_norm = np.sqrt(squared_norm(direction, (1, 2, 3)))
    step = np.divide(band_norm, change_norm, out=np.zeros_like(band_norm), where=change_norm > 1e-14)
    target = anchor + amount * step * direction
    target *= np.sqrt(local / np.maximum(squared_norm(target, (-2, -1)), 1e-30))
    edited = wave.copy()
    edited[..., streams] = target
    return edited


def block_directions(case, estimates, anchor, bounds):
    """A small action library generated entirely from the supplied hypotheses."""
    weak = case.ctx.weak
    allowed = permitted(case.ctx, case.modes)
    model = source.earlier.flatten(estimates, *bounds, case.ctx)
    weights = np.ones(model[0].shape[:2])
    coordinate = ladder.coordinates(anchor, case.modes)
    _, gradient = modeled_gradient(model, weights, coordinate, True)
    desired = slice(2 * weak, 2 * weak + 2)

    weak_direction = rotation_direction(coordinate, gradient, allowed, weak, desired)
    short = [turn(coordinate, weak_direction, desired, step) for step in STEPS]
    final = short[0]
    for _ in range(REPEATS - 1):
        _, slope = modeled_gradient(model, weights, final, True)
        change = rotation_direction(final, slope, allowed, weak, desired)
        final = turn(final, change, desired, STEPS[0])

    versions = [anchor, *(transmit(w, case.modes) for w in short), transmit(final, case.modes)]
    moves = [dict(kind="anchor"), *(dict(kind="weak", step=step, repeats=1) for step in STEPS),
             dict(kind="weak", step=STEPS[0], repeats=REPEATS)]
    non_target = [j for j in range(phy.STREAMS) if j // 2 != weak]
    for stream, strength in product(non_target, STEPS):
        group = slice(stream, stream + 1)
        change = rotation_direction(coordinate, gradient, allowed, weak, group, stream // 2)
        alone = turn(coordinate, change, group, strength)
        combined = alone.copy()
        combined[..., desired] = final[..., desired]
        versions.extend((transmit(alone, case.modes), transmit(combined, case.modes)))
        moves.extend(dict(kind=name, aggressor=stream, step=strength) for name in ("donor", "joint"))

    bank = np.stack(versions)
    np.testing.assert_allclose(ladder.energy(bank),
                               np.broadcast_to(ladder.energy(anchor), ladder.energy(bank).shape),
                               rtol=0, atol=5e-12)
    return bank, moves


def build_plan(case, estimates, anchors, cap, evaluate=True):
    banks = [block_directions(case, estimates, anchor, block) for block, anchor in zip(BLOCKS, anchors)]
    if banks[0][1] != banks[1][1]:
        raise ValueError("Time blocks did not use the same action order")
    moves = banks[0][1]
    basis = case.modes
    wire = [np.ascontiguousarray(span, dtype="<c8") for span in basis]
    packed = ladder.compact_coefficients(np.stack([entry[0] for entry in banks]), basis).astype("<c8")
    decoded = ladder.physical_wave(packed, wire, cap)
    ranks = np.full(decoded.shape[1:3] + (phy.USERS,), 2, dtype=np.uint8)
    for block in decoded:
        ladder.previous.check_waves(block, ranks, case.ctx)
    local = ladder.energy(decoded)
    if np.any(local.sum(2) > cap + 8e-8) or np.max(abs(local - local[:, :1])) > 4e-7:
        raise AssertionError("Emitted direction library exceeds equal-energy tolerance")
    energy = local.transpose(1, 2, 0, 3).reshape(*ranks.shape[:2], -1)
    plan = dict(wire=wire, packed=packed, waves=decoded, ranks=ranks, moves=moves, power=energy)
    if evaluate:
        rates = [power.modeled_block(case, estimates, wave, block)[0]
                 for wave, block in zip(decoded, BLOCKS)]
        plan["model"] = sum(weight * table for weight, table in zip(FRACTIONS, rates))
    return plan


def pick(table, plan, prefix, refs, cap, share, weak, group):
    # Preserve the no-op option and use one candidate index per subband.
    choices = np.array([i for i, action in enumerate(plan["moves"])
                        if i == 0 or group == "all" or action["kind"] == group], dtype=int)
    found, status, bound = power.select(table[:, choices], prefix, refs, plan["power"][choices],
                                         cap, share, weak)
    return (None if found is None else choices[found], status, bound)


def estimate_guards(rows):
    """Use just the two frozen V2 protection heads and their observable features."""
    import torch
    import directed_power_learning as learned

    torch.set_num_threads(1)
    bundle = torch.load(learned.MODEL, weights_only=True, map_location="cpu")
    if bundle["source"] != learned.identity() or set(bundle["fit_seeds"]) & {r["seed"] for r in rows}:
        raise ValueError("Guard model provenance or fit separation failed")
    inputs = [learned.features(row) for row in rows]
    stack = learned.stack_inputs(inputs)
    ridge = learned.linear_features(stack[1]) @ bundle["ridge"][1].numpy()
    fed = learned.neural_prediction(bundle["models"]["federated"], stack)[1].numpy()

    def expand(difference, order):
        offset = np.empty(len(order))
        offset[order[1:]] = difference[:-1]
        offset[order[0]] = len(order) * difference[-1] - difference[:-1].sum()
        return offset

    return [{name: expand(values[i], entry["order"])
             for name, values in (("ridge_guard", ridge), ("federated_guard", fed))}
            for i, entry in enumerate(inputs)]


def trial(job):
    prior, offsets, output = job
    seed, group = prior["seed"], prior["group"]
    case = setup(seed, group)
    archive = extended_archive(case)
    weak = case.ctx.weak
    share = 6 * case.post / 8
    start = perf_counter()
    visible = source.observed(case, archive)
    hypotheses, _ = source.history.four.predict(visible, ladder)
    _, prefix, refs = source.prior.expected_controls(visible, case.history, archive, hypotheses)
    anchors = sparse_incumbents(visible, archive)
    plan = build_plan(visible, hypotheses, anchors, case.cap)
    np.testing.assert_allclose(plan["model"][:, 0], np.asarray(prior["predicted"])[:, 0], atol=4e-8, rtol=0)
    np.testing.assert_array_equal(prefix, prior["prefix"])
    np.testing.assert_array_equal(refs, prior["references"])
    selection = {f"{category}_causal": pick(plan["model"], plan, prefix, refs, case.cap, share, weak,
                                            category)
                 for category in ("donor", "weak", "all")}
    selection.update({name: pick(plan["model"], plan, prefix + correction, refs, case.cap, share, weak, "all")
                      for name, correction in offsets.items()})
    seconds = perf_counter() - start

    # Nothing above consumes the payload channel or the actual received scores.
    controls = np.asarray(prior["controls"])
    labels = power.received_table(case, plan)
    fallback = np.zeros(len(case.ctx.blocks), dtype=int)
    np.testing.assert_allclose(power.from_table(labels, fallback, case.prefix, share),
                               controls[2], atol=4e-6, rtol=0)
    selection.update({f"{category}_oracle": pick(labels[None], plan, case.prefix[None], controls[None],
                                                case.cap, share, weak, category)
                      for category in ("donor", "weak", "all")})
    outcomes = {name: power.outcome(case, plan, labels, controls, option, fallback)
                for name, option in selection.items()}

    exact = ladder.projected_truth(case.data, case.ctx.blocks, case.modes)
    offline = build_plan(visible, [exact], anchors, case.cap, evaluate=False)
    offline_labels = power.received_table(case, offline)
    option = pick(offline_labels[None], offline, case.prefix[None], controls[None],
                  case.cap, share, weak, "all")
    outcomes["true_field_design"] = power.outcome(case, offline, offline_labels, controls, option, fallback)
    for label, result in outcomes.items():
        if (label.endswith("_oracle") or label == "true_field_design") and result["feasible"]:
            assert result["protected"]
        assert result["bits"] == prior["causal"]["bits"]
    record = dict(seed=seed, group=group, weak=weak, risk=case.risk, controls=prior["controls"],
                  actions=plan["moves"], budget=case.target, outcomes=outcomes, proposal_seconds=seconds)
    if output is not None:
        write_json(output, record)
    return record


def collect(upstream, workers, smoke=False):
    power.verify_reference(upstream)
    rows = power.verified_rows("validation")
    if smoke:
        rows = [next(row for row in rows if row["group"].startswith(p)) for p in ("regular", "shift")]
    offsets = estimate_guards(rows)
    if smoke:
        ladder.experiment.init(upstream)
        for job in zip(rows, offsets):
            sample = trial((*job, None))
            print(sample["seed"], {key: (v["rate"][sample["weak"]], v["protected"])
                                   for key, v in sample["outcomes"].items()}, flush=True)
        return

    DATA.mkdir(exist_ok=True)
    proof = identity()
    receipt = DATA / "receipt.json"
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("Current directional run differs from its receipt")
    write_json(receipt, proof)
    ledger = DATA / "manifest.json"
    recorded = read_json(ledger) if ledger.exists() else {}
    missing = []
    for row, offset in zip(rows, offsets):
        path = DATA / f"{row['seed']}.json"
        if not path.exists():
            missing.append((row, offset, path))
            continue
        if recorded.get(path.name, file_hash(path)) != file_hash(path):
            raise ValueError(f"Directional record hash mismatch in {path}")
        recorded[path.name] = file_hash(path)
    print("Verified", len(recorded), "pending", len(missing), flush=True)
    start = perf_counter()
    if missing:
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            futures = {pool.submit(trial, job): job[-1] for job in missing}
            for count, task in enumerate(as_completed(futures), 1):
                record = task.result()
                path = futures[task]
                recorded[path.name] = file_hash(path)
                write_json(ledger, recorded)
                if count == 1 or count % 4 == 0 or count == len(missing):
                    print(count, len(missing), record["seed"], round(perf_counter() - start, 1), flush=True)


def prior_union(row, ledger):
    path = rank_time.DATA / f"{row['seed']}.json"
    if file_hash(path) != ledger[path.name]:
        raise ValueError(f"Prior union record changed in {path}")
    prior = read_json(path)
    assert (prior["seed"], prior["group"], prior["weak"]) == (row["seed"], row["group"], row["weak"])
    np.testing.assert_array_equal(prior["controls"], row["controls"])
    assert all(result["bits"] <= prior["budget"] for result in row["outcomes"].values())
    return prior["responses"]["free_union"]["rate"]


def evaluate():
    proof = identity()
    if read_json(DATA / "receipt.json") != proof:
        raise ValueError("Current sources do not match the directional records")
    ledger = read_json(DATA / "manifest.json")
    power_rows = power.verified_rows("validation")
    if len(ledger) != 32 or len(power_rows) != 32:
        raise ValueError("Directional window count differs from the fixed panel")
    rows = []
    for reference in power_rows:
        path = DATA / f"{reference['seed']}.json"
        if file_hash(path) != ledger[path.name]:
            raise ValueError(f"Directional record changed in {path}")
        row = read_json(path)
        assert (row["seed"], row["group"], row["weak"], row["budget"], row["controls"]) == (
            reference["seed"], reference["group"], reference["weak"], reference["budget"], reference["controls"])
        rows.append(row)
    rates = {name: [row["outcomes"][name]["rate"] for row in rows] for name in rows[0]["outcomes"]}
    old_index = read_json(rank_time.DATA / "manifest.json")
    rates["prior_protected_union"] = [prior_union(row, old_index) for row in rows]
    rates["new_protected_union"] = []
    gains = []
    for row, previous in zip(rows, rates["prior_protected_union"]):
        best = previous
        for name in ("all_oracle", "true_field_design"):
            current = row["outcomes"][name]
            if current["protected"] and current["rate"][row["weak"]] > best[row["weak"]] + 1e-8:
                best = current["rate"]
        rates["new_protected_union"].append(best)
        if best != previous:
            gains.append(dict(seed=row["seed"], gain=best[row["weak"]] - previous[row["weak"]]))
    rates["power_causal"] = [row["causal"]["rate"] for row in power_rows]
    rates["power_oracle"] = [row["oracle"]["rate"] for row in power_rows]
    fixed = read_json(power.base.DATA / "manifest.json")
    rates["guarded_wmmse"] = [power.fixed_wmmse(row, fixed) for row in rows]
    report = power.summarize(rows, rates)
    gate = SETTINGS["gate"]
    for group, entries in report.items():
        for panel, section in entries.items():
            for name, method in section["methods"].items():
                pairs = method["pairs"]
                worst = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                method["passes"] = method["peer_misses"] == 0 and all(
                    x["relative"]["value"] >= gate["relative"] and x["tail"]["value"] >= gate["absolute_tail"]
                    and x["tail"]["ci95"][0] > 0 and x["mean"]["ci95"][0] >= gate["mean_ci_floor"]
                    for x in pairs.values())
                print(group, panel, name, worst, round(100 * pairs[worst]["relative"]["value"], 3),
                      method["joint_misses"], method["passes"], flush=True)
    write_json(RESULT, dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                            validation=len(rows), union_window_gains=gains, results=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke")
