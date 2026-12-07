"""Compare matched tied and time-varying layer assignments on the expanded transmit basis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import compact_transport
import spacetime_study as spacetime
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import emitted_references, setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "rank_time_protocol.json"
DATA = ROOT / "rank_time_development"
expanded = spacetime.expanded
source, ladder = spacetime.source, spacetime.ladder
read_json, write_json, file_hash = spacetime.read_json, spacetime.write_json, spacetime.file_hash
ARMS = ("tied_causal", "free_causal", "tied_same_bank", "free_same_bank",
        "tied_truth", "free_truth", "tied_union", "free_union")


def identity():
    return dict(parent=spacetime.identity(), source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                spacetime=file_hash(spacetime.DATA / "manifest.json"),
                prior_union=file_hash(ROOT / "fresh_feasible_union.json"))


def jobs():
    return [(seed, group, DATA / path.name) for seed, group, path in spacetime.jobs()]


def block_bank(case, basis, channels, interval):
    a, b = interval
    view = SimpleNamespace(ctx=case.ctx, modes=basis, ref=case.ref, incumbents=case.incumbents, cap=case.cap)
    repeated = [np.concatenate((h[:2], h[a:b], h[a:b]), axis=0) for h in channels]
    model, wire, packet, _, rank, _ = source.prior.waveform_library(view, repeated)
    packet, waves = expanded.previous.receiver_guard.safe_packet(packet, wire, case.cap)
    ladder.previous.check_waves(waves, rank, case.ctx)
    coords = np.stack([ladder.coordinates(w, basis) for w in waves])
    prediction = source.earlier.evaluate_rates(coords, model, case.ctx)
    return dict(packet=packet, waves=waves, rank=rank, energy=ladder.energy(waves), prediction=prediction)


def choose(banks, tables, prefix, references, case, tied):
    h, count, bands, users = tables[0].shape
    assert all(p.shape == (h, count, bands, users) for p in tables)
    cells = 2 * bands
    size = cells * count
    peers = np.arange(users) != case.ctx.weak
    units = 6 * case.post / 8 / cells
    values = np.concatenate(tables, axis=2).transpose(0, 3, 2, 1).reshape(h, users, size) * units
    energy = np.zeros((2 * len(case.cap), size))
    width = bands * count
    for k, bank in enumerate(banks):
        sites = slice(k * len(case.cap), (k + 1) * len(case.cap))
        block = slice(k * width, (k + 1) * width)
        energy[sites, block] = bank["energy"].transpose(2, 1, 0).reshape(len(case.cap), width)
    floor = .90 * references[:, :, peers].max(1) - prefix[:, peers]
    mean = references.mean(2).max(1) - .02 - prefix.mean(1)
    checks = [np.kron(np.eye(cells), np.ones((1, count))), values[:, peers].reshape(-1, size),
              values.mean(1), energy]
    lower = np.r_[np.ones(cells), floor.ravel(), mean, np.zeros(len(energy))]
    upper = np.r_[np.ones(cells), np.full(h * users, np.inf), np.tile(case.cap, 2) + 4e-8]
    if tied:
        # Equality of each UE's integer rank at the two blocks, per frequency subband.
        equality = np.zeros((bands * users, size))
        for band in range(bands):
            out = slice(band * users, (band + 1) * users)
            first = slice(band * count, (band + 1) * count)
            second = slice(width + first.start, width + first.stop)
            equality[out, first] = banks[0]["rank"][:, band].T
            equality[out, second] = -banks[1]["rank"][:, band].T.astype(float)
        checks.append(equality)
        lower = np.r_[lower, np.zeros(len(equality))]
        upper = np.r_[upper, np.zeros(len(equality))]
    matrix = np.vstack(checks)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*mip_feasibility_tolerance",
                                category=RuntimeWarning)
        result = milp(-values[:, case.ctx.weak].mean(0), integrality=np.ones(size), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options=dict(node_limit=4096, threads=1, mip_rel_gap=1e-7, mip_feasibility_tolerance=1e-8))
    choice = None
    if result.x is not None:
        selected = np.rint(result.x)
        proof = matrix @ selected
        if np.all(proof >= lower - 7e-8) and np.all(proof <= upper + 7e-8):
            choice = selected.reshape(2, bands, count).argmax(-1)
    bound = getattr(result, "mip_dual_bound", None)
    upper_weak = None if bound is None or not np.isfinite(bound) else float(prefix[:, case.ctx.weak].mean() - bound)
    return choice, int(result.status), upper_weak


def score(case, basis, banks, choices, labels, budget):
    bands = np.arange(len(case.ctx.blocks))
    packet = np.stack([bank["packet"][option, bands] for bank, option in zip(banks, choices)])
    ranks = np.stack([bank["rank"][option, bands] for bank, option in zip(banks, choices)])
    waves, decoded, bits = compact_transport.emit(basis, packet, ranks, budget, case.cap)
    ladder.previous.check_waves(waves, decoded, case.ctx)
    assert (ladder.energy(waves).sum(axis=1) <= case.cap + 8e-8).all()
    realized = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1], case.ctx, w, r)[0]
                for t, (w, r) in enumerate(zip(waves, decoded), start=2)]
    actual = case.prefix + case.post / 8 * np.sum(realized, axis=0)
    expected = case.prefix + 3 * case.post / 8 * sum(y[i, bands].mean(0) for y, i in zip(labels, choices))
    np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=0)
    return actual, ranks, bits


def actual_tables(case, banks):
    context = ladder.physical.receiver_context(case.ctx)
    return [ladder.previous.realized_library(case.data[a:b], case.noise[a:b], context,
                                              bank["waves"], bank["rank"])
            for bank, (a, b) in zip(banks, spacetime.BLOCKS)]


def outcome(case, basis, banks, picked, labels, budget, controls, offline, tied):
    choice, status, bound = picked
    weak = case.ctx.weak
    qualifies = lambda r: source.ranked.ceiling.protected(r, controls, weak)
    if choice is None:
        valid = [v for v in controls[[0, 2]] if qualifies(v)] if offline else []
        rate = max(valid, key=lambda v: v[weak]) if valid else controls[2]
        ranks, bits = None, None
    else:
        rate, ranks, bits = score(case, basis, banks, choice, labels, budget)
        if tied:
            np.testing.assert_array_equal(ranks[0], ranks[1])
        if offline:
            assert qualifies(rate)
    return dict(rate=rate.tolist(), status=status, model_upper_weak=bound, bits=bits,
                rank_changes=None if ranks is None else int(np.count_nonzero(ranks[0] != ranks[1])),
                feasible_choice=choice is not None)


def best(arms, fallback, controls, weak):
    feasible = [a for a in arms if source.ranked.ceiling.protected(np.asarray(a["rate"]), controls, weak)]
    return max(feasible, key=lambda a: a["rate"][weak]).copy() if feasible else fallback.copy()


def trial(job):
    seed, group, prior, path = job
    case = setup(seed, group)
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    forecasts, _ = source.history.four.predict(visible, ladder)
    priors = [native_prior(visible, hist) for hist in (case.history, archive)]
    full = [complete_fields(visible, h, [p])[0] for h, p in zip(priors, forecasts)]
    budget = expanded.old_bits(case)
    basis = expanded.extra_modes(case, full, budget)
    _, prefix, targets = source.prior.expected_controls(visible, case.history, archive, forecasts)
    estimated = [ladder.projected_truth(h, case.ctx.blocks, basis) for h in full]
    banks = [block_bank(case, basis, estimated, block) for block in spacetime.BLOCKS]
    predicted = [bank["prediction"] for bank in banks]
    guard = (("tied", True), ("free", False))
    causal = {name: choose(banks, predicted, prefix, targets, case, tied) for name, tied in guard}

    controls = emitted_references(case, archive)
    np.testing.assert_array_equal(prior["controls"], controls)
    assert (prior["seed"], prior["group"], prior["weak"]) == (seed, group, case.ctx.weak)
    labels = actual_tables(case, banks)
    responses = {}
    for name, tied in guard:
        responses[name + "_causal"] = outcome(case, basis, banks, causal[name], labels, budget, controls, False, tied)
        exact_pick = choose(banks, [x[None] for x in labels], case.prefix[None], controls[None], case, tied)
        responses[name + "_same_bank"] = outcome(case, basis, banks, exact_pick, labels, budget, controls, True, tied)
    del banks
    exact = ladder.projected_truth(case.data, case.ctx.blocks, basis)
    banks = [block_bank(case, basis, [exact, exact], block) for block in spacetime.BLOCKS]
    labels = actual_tables(case, banks)
    for name, tied in guard:
        pick = choose(banks, [x[None] for x in labels], case.prefix[None], controls[None], case, tied)
        responses[name + "_truth"] = outcome(case, basis, banks, pick, labels, budget, controls, True, tied)
    # A previous witnessed packet remains an eligible offline choice without changing controls.
    protected_prior = dict(rate=prior["rate"], status=None, bits=None, rank_changes=None, feasible_choice=True)
    for name in ("tied", "free"):
        all_policies = [protected_prior, responses["tied_truth"], responses["tied_same_bank"]]
        if name == "free":
            all_policies.extend((responses["free_truth"], responses["free_same_bank"]))
        responses[name + "_union"] = best(all_policies, responses[name + "_truth"], controls, case.ctx.weak)
    row = dict(seed=seed, group=group, risk=case.risk, weak=case.ctx.weak, controls=controls.tolist(),
               budget=budget, responses=responses)
    if path is not None:
        write_json(path, row)
    return row


def roster():
    index = {row["seed"]: row for row in read_json(ROOT / "fresh_feasible_union.json")["rows"]}
    return [(seed, group, index[seed], path) for seed, group, path in jobs()]


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The rank-time run differs from the sealed protocol.")
    write_json(stamp, proof)
    schedule = roster()
    pending = [j for j in schedule if not j[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 4 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for *_, p in schedule})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for seed, group, path in jobs():
        assert manifest[path.name] == file_hash(path)
        row = read_json(path)
        assert (seed, group) == (row["seed"], row["group"])
        rows.append(row)
    assert len(rows) == len({r["seed"] for r in rows}) == 32
    cuts = ladder.experiment.check_lock()["threshold"]
    names = expanded.previous.receiver.field.trajectory.evaluation.NAMES
    compare = ladder.physical.design.compare
    result = {}
    for geo in ("regular", "shift"):
        full = [r for r in rows if r["group"].startswith(geo)]
        result[geo] = {}
        for scope, panel in (("all", full), ("high", [r for r in full if r["risk"] >= cuts[geo]])):
            weak = np.asarray([r["weak"] for r in panel])
            refs = np.asarray([r["controls"] for r in panel])
            peers = np.arange(refs.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([r["group"] for r in panel]), 8000, 3529451)
            report = {}
            for name in ARMS:
                candidates = [r["responses"][name] for r in panel]
                rates = np.asarray([r["rate"] for r in candidates])
                misses = (rates[:, None] + 4e-7 < .90 * refs) & peers[:, None]
                pairs = {reference: compare(rates, refs[:, j], weak, draws) for j, reference in enumerate(names)}
                pass_gate = all(p["relative"]["value"] >= .20 and p["tail"]["value"] >= .30
                                and p["tail"]["ci95"][0] > 0 and p["mean"]["ci95"][0] >= -.02
                                for p in pairs.values()) and not misses.any()
                report[name] = dict(pairs=pairs, misses=int(misses.any((1, 2)).sum()), passed=pass_gate,
                                    switches=sum((r["rank_changes"] or 0) > 0 for r in candidates),
                                    unresolved=sum(r["status"] not in (0, None) for r in candidates))
                ref = min(pairs, key=lambda k: pairs[k]["relative"]["value"])
                print(geo, scope, name, ref, round(100 * pairs[ref]["relative"]["value"], 3),
                      report[name]["misses"], report[name]["switches"], flush=True)
            result[geo][scope] = dict(n=len(panel), methods=report)
    write_json(ROOT / "rank_time_results.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                                      results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for item in roster()[::16]:
            result = trial((*item[:-1], None))
            weak = result["weak"]
            print(result["seed"], {k: (round(v["rate"][weak], 5), v["rank_changes"], v["status"])
                                   for k, v in result["responses"].items()},
                  flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
