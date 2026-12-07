"""Measure per-band counterfactuals for fixed-beam, directed power control."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

import forecast_end_to_end as base
from anchor_replay import sparse_incumbents
from group_transport import emit
from retained_history import extended_archive
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "directed_power_protocol.json"
DATA = ROOT / "directed_power_development"
RESULT = ROOT / "directed_power_results.json"
FIELD = base.field
source, ladder = base.source, base.ladder
phy = ladder.phy
read_json, write_json, file_hash = base.read_json, base.write_json, base.file_hash
evaluation = FIELD.trajectory.evaluation
BLOCKS = ((2, 3), (3, 8))
FRACTIONS = np.array([b - a for a, b in BLOCKS], dtype=float) / 6
EPS = evaluation.EPSILON


def identity():
    return dict(physical=base.identity(), source=file_hash(Path(__file__)),
                protocol=file_hash(PROTOCOL),
                fixed_wmmse_manifest=file_hash(base.DATA / "manifest.json"))


def actions(weak):
    keep = read_json(PROTOCOL)["actions"]["keep_aggressor_power"]
    moves = [dict(aggressor=-1, keep=1., target=-1)]
    for stream in range(phy.STREAMS):
        if stream // 2 == weak:
            continue
        moves.extend(dict(aggressor=stream, keep=p, target=target)
                     for p in keep for target in (-1, 2 * weak, 2 * weak + 1))
    return moves


def power_bank(anchors, moves):
    """Scale each stream coherently and spend no more than each anchor station."""
    energy = np.sum(abs(anchors)**2, axis=-2)
    waveforms = [anchors]
    for move in moves[1:]:
        donor, keep, target = (move[key] for key in ("aggressor", "keep", "target"))
        next_wave = anchors.copy()
        next_wave[..., donor] *= np.sqrt(keep)
        if target >= 0:
            released = (1 - keep) * energy[..., donor]
            original = energy[..., target]
            active = original > 1e-24
            ratios = np.divide(released, original, out=np.full_like(released, np.inf), where=active)
            addition = np.where(active.any(-1), ratios.min(-1), 0.)
            next_wave[..., target] *= np.sqrt(1 + addition)[..., None, None]
        if np.any(ladder.energy(next_wave) > ladder.energy(anchors) + 2e-12):
            raise AssertionError("Directed power edit exceeds the local anchor")
        waveforms.append(next_wave)
    return np.stack(waveforms, axis=1)


def modeled_block(case, hypotheses, decoded, block):
    """Score the realized coefficient values against only the arrived hypotheses."""
    a, b = block
    context = case.ctx
    coords = np.stack([ladder.coordinates(wave, case.modes) for wave in decoded])
    predicted, exposure = [], []
    for estimate in hypotheses:
        samples = phy.flat_channel(estimate[a:b, context.blocks])
        fields = phy.beam_fields(samples[None], coords[:, None, :, None])
        own, cross = phy.desired_and_interference(fields)
        predicted.append(phy.model.rates(own, cross, "linear_mmse").mean((1, 3)))
        # Rx energy of each coherently received transmit stream at each UE.
        head = (abs(fields[0])**2).sum(-2).mean((0, 2))
        exposure.append(head.reshape(len(context.blocks), phy.USERS, phy.STREAMS))
    return np.stack(predicted), np.stack(exposure)


def construct(visible, short_archive, archive, cap):
    """Generate the complete fixed-beam bank before looking at true outcomes."""
    hypotheses, _ = source.history.four.predict(visible, ladder)
    _, prefix, refs = source.prior.expected_controls(visible, short_archive, archive, hypotheses)
    anchors = np.stack(sparse_incumbents(visible, archive))
    moves = actions(visible.ctx.weak)
    wire = [np.ascontiguousarray(span, dtype="<c8") for span in visible.modes]
    packed = ladder.compact_coefficients(power_bank(anchors, moves), visible.modes).astype("<c8")
    decoded = ladder.physical_wave(packed, wire, cap)
    ranks = np.full(decoded.shape[1:3] + (phy.USERS,), 2, dtype=np.uint8)
    for block in decoded:
        ladder.previous.check_waves(block, ranks, visible.ctx)
    if np.any(ladder.energy(decoded) > ladder.energy(decoded[:, :1]) + 4e-7):
        raise AssertionError("Wire-decoded edit exceeds the local anchor")
    response = [modeled_block(visible, hypotheses, wave, bounds)
                for bounds, wave in zip(BLOCKS, decoded)]
    table = sum(weight * result[0] for weight, result in zip(FRACTIONS, response))
    exposure = sum(weight * result[1] for weight, result in zip(FRACTIONS, response))
    local = ladder.energy(decoded)
    if np.any(local.sum(2) > cap + 8e-8):
        raise AssertionError("Intervention bank exceeds the station budget")
    limits = local.transpose(1, 2, 0, 3).reshape(*ranks.shape[:2], -1)
    return dict(wire=wire, packed=packed, waves=decoded, ranks=ranks, moves=moves,
                model=table, exposure=exposure, prefix=prefix, refs=refs, power=limits)


def select(table, prefix, references, power, cap, share, weak):
    case = dict(weak=weak, energy=power, cap=np.tile(cap, len(BLOCKS)), share=share)
    return source.select(case, (table, prefix, references))


def received_table(case, plan):
    context = ladder.physical.receiver_context(case.ctx)
    by_block = [ladder.previous.realized_library(case.data[a:b], case.noise[a:b], context,
                                                 wave, plan["ranks"])
                for (a, b), wave in zip(BLOCKS, plan["waves"])]
    return sum(weight * value for weight, value in zip(FRACTIONS, by_block))


def from_table(table, choice, prefix, share):
    return prefix + share * table[choice, np.arange(table.shape[1])].mean(0)


def transmit(case, plan, choice):
    bands = np.arange(len(choice))
    chosen = plan["packed"][:, choice, bands]
    labels = plan["ranks"][choice, bands]
    repeats = [b - a for a, b in BLOCKS]
    waves, ranks, bits = emit(plan["wire"], np.repeat(chosen, repeats, axis=0),
                              np.repeat(labels[None], 6, axis=0),
                              case.target["emitted_wave_bits"], case.cap)
    ladder.previous.check_waves(waves, ranks, case.ctx)
    if np.any(ladder.energy(waves).sum(1) > case.cap + 8e-8):
        raise AssertionError("Emitted waveform exceeds the station cap")
    rate = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1],
                                   case.ctx, wave, rank)[0]
            for t, wave, rank in zip(range(2, 8), waves, ranks)]
    return case.prefix + case.post * np.sum(rate, axis=0) / 8, bits


def outcome(case, plan, table, controls, picked, fallback):
    choice, status, bound = picked
    chosen = fallback if choice is None else choice
    expected = from_table(table, chosen, case.prefix, 6 * case.post / 8)
    actual, bits = transmit(case, plan, chosen)
    np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=0)
    return dict(choice=chosen.tolist(), rate=actual.tolist(), bits=bits,
                feasible=choice is not None, status=status, objective_dual_bound=bound,
                protected=source.ranked.ceiling.protected(actual, controls, case.ctx.weak))


def trial(job):
    seed, group, split, output = job
    start = perf_counter()
    case = setup(seed, group)
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    plan = construct(visible, case.history, archive, case.cap)
    share = 6 * case.post / 8
    weak = case.ctx.weak
    causal = select(plan["model"], plan["prefix"], plan["refs"], plan["power"], case.cap, share, weak)
    seconds = perf_counter() - start

    controls = emitted_references(case, archive)
    labels = received_table(case, plan)
    fallback = np.zeros(len(case.ctx.blocks), dtype=int)
    exact = select(labels[None], case.prefix[None], controls[None],
                   plan["power"], case.cap, share, weak)
    np.testing.assert_allclose(from_table(labels, fallback, case.prefix, share),
                               controls[2], atol=4e-6, rtol=0)
    physics = outcome(case, plan, labels, controls, causal, fallback)
    oracle = outcome(case, plan, labels, controls, exact, fallback)
    if oracle["feasible"] and not oracle["protected"]:
        raise AssertionError("Truth-assisted selection violates the realized floors")
    row = dict(seed=seed, group=group, split=split, weak=weak, risk=case.risk,
               actions=plan["moves"], predicted=plan["model"].tolist(), exposure=plan["exposure"].tolist(),
               prefix=plan["prefix"].tolist(), references=plan["refs"].tolist(),
               actual_prefix=case.prefix.tolist(), actual=labels.tolist(), controls=controls.tolist(),
               share=share, energy=plan["power"].tolist(), cap=case.cap.tolist(), budget=case.target,
               causal=physics, oracle=oracle, setup_and_select_seconds=seconds)
    if output is not None:
        write_json(output, row)
    return row


def jobs(splits):
    return [(seed, group, split, DATA / f"{seed}.json")
            for seed, group, split, _ in FIELD.roster() if split in splits]


def verify_reference(upstream):
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    expected = read_json(PROTOCOL)["collect"]["upstream_commit"]
    if actual != expected:
        raise ValueError(f"Expected source commit {expected}, found {actual}")


def collect(upstream, workers, splits):
    verify_reference(upstream)
    proof = identity()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("Development data was collected with different inputs")
    write_json(receipt, proof)
    complete = jobs(("fit", "validation"))
    ledger = DATA / "manifest.json"
    manifest = read_json(ledger) if ledger.exists() else {}
    for seed, group, split, path in complete:
        if not path.exists():
            continue
        row = read_json(path)
        if (row["seed"], row["group"], row["split"]) != (seed, group, split):
            raise ValueError(f"Window identity changed in {path}")
        current = file_hash(path)
        if manifest.get(path.name, current) != current:
            raise ValueError(f"Window hash changed in {path}")
        manifest[path.name] = current
    todo = [job for job in jobs(splits) if job[-1].name not in manifest]
    print("Verified windows", len(manifest), "pending", len(todo), flush=True)
    if todo:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            pending = {pool.submit(trial, job): job[-1] for job in todo}
            for i, task in enumerate(as_completed(pending), 1):
                row = task.result()
                path = pending[task]
                manifest[path.name] = file_hash(path)
                write_json(ledger, manifest)
                if i == 1 or i % 8 == 0 or i == len(todo):
                    print(i, len(todo), row["seed"], round(perf_counter() - start, 1), flush=True)


def verified_rows(split):
    if read_json(DATA / "receipt.json") != identity():
        raise ValueError("Development receipt does not match current sources")
    manifest = read_json(DATA / "manifest.json")
    result = []
    for seed, group, tag, path in jobs((split,)):
        if file_hash(path) != manifest[path.name]:
            raise ValueError(f"Unexpected window hash in {path}")
        row = read_json(path)
        if (row["seed"], row["group"], row["split"]) != (seed, group, tag):
            raise ValueError(f"Unexpected window identity in {path}")
        result.append(row)
    return result


def report_panel(rows, choices):
    dims = np.asarray([row["group"] for row in rows])
    controls = np.asarray([row["controls"] for row in rows])
    weak = np.asarray([row["weak"] for row in rows])
    peers = np.arange(controls.shape[-1])[None] != weak[:, None]
    boot = read_json(PROTOCOL)["bootstrap"]
    draws = ladder.experiment.old.bootstrap_indices(dims, boot["draws"], boot["seed"])
    results = {}
    for name, array in choices.items():
        rates = np.asarray(array)
        pair = {key: ladder.physical.design.compare(rates, controls[:, j], weak, draws)
                for j, key in enumerate(evaluation.NAMES)}
        fail = ((rates[:, None] < .90 * controls - EPS) & peers[:, None]).any((1, 2))
        mean_fail = rates.mean(1) < controls.mean(2).max(1) - .02 - EPS
        results[name] = dict(pairs=pair, peer_misses=int(fail.sum()), mean_misses=int(mean_fail.sum()),
                             joint_misses=int((fail | mean_fail).sum()))
    return results


def summarize(rows, rates):
    cut = ladder.experiment.check_lock()["threshold"]
    groups = np.asarray([row["group"] for row in rows])
    risk = np.asarray([row["risk"] for row in rows])
    report = {}
    for name, limit in cut.items():
        full = np.char.startswith(groups, name)
        report[name] = {}
        for bucket, mask in (("all", full), ("high", full & (risk >= limit))):
            selected = [row for row, use in zip(rows, mask) if use]
            pair = report_panel(selected, {key: np.asarray(x)[mask] for key, x in rates.items()})
            report[name][bucket] = dict(n=len(selected), methods=pair)
    return report


def fixed_wmmse(row, manifest):
    path = base.DATA / f"{row['seed']}.json"
    if file_hash(path) != manifest[path.name]:
        raise ValueError(f"Unexpected fixed WMMSE hash in {path}")
    old = read_json(path)
    assert (old["seed"], old["group"], old["weak"], old["budget"]) == (
        row["seed"], row["group"], row["weak"], row["budget"])
    np.testing.assert_array_equal(old["controls"], row["controls"])
    return old["choices"]["coherent_guarded"]["rate"]


def evaluate():
    rows = verified_rows("validation")
    manifest = read_json(base.DATA / "manifest.json")
    rates = {mode: [row[mode]["rate"] for row in rows] for mode in ("causal", "oracle")}
    rates["guarded_wmmse"] = [fixed_wmmse(row, manifest) for row in rows]
    report = summarize(rows, rates)
    for group, panels in report.items():
        for subset, panel in panels.items():
            for name, method in panel["methods"].items():
                pairs = method["pairs"]
                worst = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                print(group, subset, name, worst, round(100 * pairs[worst]["relative"]["value"], 3),
                      f"{method['joint_misses']}/{panel['n']} joint misses", flush=True)
    write_json(RESULT, dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
                            results=report, actions=len(rows[0]["actions"]),
                            label_windows=len(rows), exact_feasible=sum(row["oracle"]["feasible"] for row in rows),
                            causal_feasible=sum(row["causal"]["feasible"] for row in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--split", choices=("all", "fit", "validation"), default="all")
    args = parser.parse_args()
    splits = ("fit", "validation") if args.split == "all" else (args.split,)
    if args.action == "smoke":
        verify_reference(args.upstream)
        ladder.experiment.init(args.upstream)
        for group in ("regular", "shift"):
            job = next(item for item in jobs(("validation",)) if item[1].startswith(group))
            row = trial((*job[:-1], None))
            print({key: row[key] for key in ("seed", "group", "budget", "causal", "oracle")}, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers, splits)
    else:
        evaluate()
