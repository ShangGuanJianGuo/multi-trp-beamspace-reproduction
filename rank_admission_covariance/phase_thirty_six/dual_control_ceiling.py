"""Offline feasibility and rate ceiling for a fixed waveform library."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_thirty_three"))
import information_ladder as ladder
from study import file_hash, read_json, write_json

DATA = ROOT / "development"
PROTOCOL = ROOT / "protocol.json"
EPSILON = 4e-7


def identity():
    return dict(parent=ladder.identity(), manifest=file_hash(ladder.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL))


def roster():
    return [(*row, DATA / row[-1].name) for row in ladder.roster()]


def select_bank(net_effect, wave_energy, prefix, weak, cap, references):
    """Maximize the weak user's rate across bands with the original power budget."""
    candidates, bands, users = net_effect.shape
    rates = net_effect.transpose(2, 1, 0).reshape(users, -1)
    power = wave_energy.transpose(2, 1, 0).reshape(len(cap), -1)
    peers = np.arange(users) != weak
    peer_floor = .9 * references[:, peers].max(0)
    mean_floor = references.mean(1).max() - .02
    occupancy = np.kron(np.eye(bands), np.ones((1, candidates)))
    matrix = np.vstack((occupancy, rates[peers], rates.mean(0), power))
    lower = np.r_[np.ones(bands), peer_floor - prefix[peers],
                  mean_floor - prefix.mean(), np.zeros(len(cap))]
    upper = np.r_[np.ones(bands), np.full(users, np.inf), cap + 4e-8]
    size = rates.shape[1]
    result = milp(-rates[weak], integrality=np.ones(size), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": 5., "mip_rel_gap": 1e-7})
    index = None
    if result.x is not None:
        candidate = np.rint(result.x)
        cert = matrix @ candidate
        if (cert < lower - 7e-8).any() or (cert > upper + 7e-8).any():
            raise AssertionError("Mixed-integer candidate violates a power or service constraint.")
        index = candidate.reshape(bands, candidates).argmax(1)
    bound = getattr(result, "mip_dual_bound", None)
    total_bound = float(prefix[weak] - bound) if bound is not None and np.isfinite(bound) else None
    return index, int(result.status), total_bound


def protected(rate, controls, weak):
    peers = np.arange(rate.size) != weak
    return bool((rate[peers] >= .9 * controls[:, peers].max(0) - EPSILON).all()
                and rate.mean() >= controls.mean(1).max() - .02 - EPSILON)


def trial(item):
    source, output = item[-2:]
    proof = read_json(source)
    c = ladder.setup((*item[:4], None))
    modes = c.modes
    exact = ladder.projected_truth(c.data, c.ctx.blocks, modes)
    model = ladder.earlier.flatten([exact, exact], 2, 8, c.ctx)
    bank, ranks = ladder.earlier.make_bank(model, c.ctx, modes, c.ref, c.incumbents, False)
    packed = ladder.compact_coefficients(bank, modes).astype("<c8")
    wire = [np.ascontiguousarray(q, dtype="<c8") for q in modes]
    wave = ladder.physical_wave(packed, wire, c.cap)
    ladder.previous.check_waves(wave, ranks, c.ctx)
    raw = ladder.previous.realized_library(c.data[2:], c.noise[2:],
                    ladder.physical.receiver_context(c.ctx), wave, ranks)
    count = len(c.ctx.blocks)
    share = 6 * c.post / 8
    effect = raw * share / count
    power = ladder.energy(wave)
    band = np.arange(count)
    target = np.asarray(proof["target"])
    wide = np.asarray(proof["wide"])
    selected = {}
    for name, controls in (("matched_only", target[None]), ("both", np.stack((target, wide)))):
        index, status, upper = select_bank(effect, power, c.prefix, c.ctx.weak, c.cap, controls)
        rate = None
        bits = None
        fallback = False
        if index is not None:
            coeff = np.repeat(packed[index, band][None], 6, axis=0)
            r = np.repeat(ranks[index, band][None], 6, axis=0)
            emitted, active, bits = ladder.transport(wire, coeff, r, c.target["emitted_wave_bits"], c.cap)
            ladder.previous.check_waves(emitted, active, c.ctx)
            assert (ladder.energy(emitted).sum(axis=1) <= c.cap + 8e-8).all()
            realized = [ladder.timing.slot_rates(c.data[t:t+1], c.noise[t:t+1], c.ctx, w, r)[0]
                        for t, w, r in zip(range(2, 8), emitted, active)]
            rate = c.prefix + c.post / 8 * np.asarray(realized).sum(0)
            np.testing.assert_allclose(rate, c.prefix + effect[index, band].sum(0), rtol=0, atol=EPSILON)
            assert protected(rate, controls, c.ctx.weak)
        if protected(target, controls, c.ctx.weak):
            upper = float(max(upper, target[c.ctx.weak])) if upper is not None else None
            if rate is None or target[c.ctx.weak] > rate[c.ctx.weak]:
                rate, bits, fallback = target.copy(), None, True
        selected[name] = dict(rate=None if rate is None else rate.tolist(), status=status,
                              bound=upper, eligible_fallback=fallback, transmitted_bits=bits)
    assert selected["matched_only"]["rate"] is not None
    previous = np.asarray(proof["curves"]["exact_future_rb"]["same_bank_truth"]["rate"])
    difference = selected["matched_only"]["rate"][c.ctx.weak] - previous[c.ctx.weak]
    assert difference >= -EPSILON
    row = dict(seed=c.seed, group=c.group, weak=c.ctx.weak, risk=c.risk, target=target.tolist(),
               wide=wide.tolist(), budget=proof["budget"], selected=selected,
               matched_objective_gain_over_phase33=float(difference))
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    ladder.read_rows()
    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    proof = identity()
    if receipt.exists() and read_json(receipt) != proof:
        raise ValueError("The cohort or diagnostic changed after the evidence was reserved.")
    write_json(receipt, proof)
    cases = roster()
    pending = [row for row in cases if not row[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for count, row in enumerate(pool.map(trial, pending), 1):
                if count == 1 or count % 16 == 0 or count == len(pending):
                    print(count, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in cases})


def read_rows():
    assert read_json(DATA / "receipt.json") == identity()
    fingerprint = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, *_, path in roster():
        assert file_hash(path) == fingerprint[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == (seed, group)
        rows.append(row)
    return rows


def evaluate():
    rows = read_rows()
    experiment = ladder.experiment
    cutoff = experiment.check_lock()["threshold"]
    results = {}
    for geometry in ("regular", "shift"):
        cohort = [r for r in rows if r["group"].startswith(geometry)]
        results[geometry] = {}
        for name, panel in (("all", cohort), ("high", [r for r in cohort if r["risk"] >= cutoff[geometry]])):
            weak = np.asarray([r["weak"] for r in panel])
            matched = np.asarray([r["target"] for r in panel])
            wide = np.asarray([r["wide"] for r in panel])
            admitted = [r["selected"]["both"] for r in panel]
            has_action = np.asarray([r["rate"] is not None for r in admitted])
            outcome = np.asarray([r["rate"] if ok else fallback
                                  for ok, r, fallback in zip(has_action, admitted, matched)])
            former = np.asarray([r["selected"]["matched_only"]["rate"] for r in panel])
            draws = experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            compare = ladder.physical.design.compare
            pairs = {label: compare(outcome, rate, weak, draws)
                     for label, rate in (("target", matched), ("wide", wide), ("matched_only", former))}
            status = {str(i): sum(r["status"] == i for r in admitted) for i in (0, 1, 2, 3, 4)}
            peer_misses = ((outcome < .9 * np.maximum(matched, wide) - EPSILON)
                           & (np.arange(outcome.shape[1])[None] != weak[:, None])).any(1)
            mean_misses = outcome.mean(1) < np.maximum(matched.mean(1), wide.mean(1)) - .02 - EPSILON
            assert (~has_action == (peer_misses | mean_misses)).all()
            results[geometry][name] = dict(n=len(panel), admitted=int(has_action.sum()),
                    infeasible=int(sum(r["status"] == 2 and not ok for r, ok in zip(admitted, has_action))),
                    status=status, peer_misses=int(peer_misses.sum()), mean_misses=int(mean_misses.sum()),
                    full_panel_with_matched_substitution=pairs,
                    eligible_fallback=int(sum(r["eligible_fallback"] for r in admitted)))
            print(geometry, name, results[geometry][name], flush=True)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
              max_matched_objective_gain_over_phase33=max(r["matched_objective_gain_over_phase33"] for r in rows),
              results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for item in roster()[::64]:
            print(trial((*item[:-1], None)), flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
