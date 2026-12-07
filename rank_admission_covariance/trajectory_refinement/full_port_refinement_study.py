"""Compare matched WMMSE refinements with restricted and full antenna-port support."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

import dictionary_schedule_study as previous
import directed_power as power
import role_sparse_port_transport as transport
import two_block_wmmse as solver
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "full_port_refinement_protocol.json"
DATA = ROOT / "full_port_refinement_development"
RESULT = ROOT / "full_port_refinement_results.json"
BASE = previous.base
ladder, source = power.ladder, power.source
read_json, write_json, file_hash = power.read_json, power.write_json, power.file_hash
CONFIG = read_json(PROTOCOL)
MAX_STEPS = CONFIG["max_steps"]
SIZES = [b - a for a, b in solver.BLOCKS]


def identity():
    return dict(source=file_hash(Path(__file__)), protocol=file_hash(PROTOCOL),
                transport=file_hash(Path(transport.__file__)), optimizer=file_hash(Path(solver.__file__)),
                transport_audit=file_hash(transport.RESULT), previous=previous.identity(),
                prior_manifest=file_hash(previous.DATA / "manifest.json"))


def canonical_ports(case):
    bands, ports = len(case.ctx.blocks), ladder.phy.TX
    return [np.broadcast_to(np.eye(ports, dtype=complex), (bands, ports, ports))
            for _ in case.modes]


def remaining_power(waves, subspace):
    overall, off_span = 0., 0.
    for station, q in enumerate(subspace):
        w = waves[:, :, station]
        projection = q @ (q.conj().swapaxes(-2, -1) @ w)
        off_span += float(np.sum(abs(w - projection)**2))
        overall += float(np.sum(abs(w)**2))
    return off_span / max(overall, 1e-20)


def send(case, atoms, ranks, budget):
    labels = ranks.transpose(1, 0, 2)
    native = atoms.transpose(1, 0, 2, 3, 4)
    role = case.ctx.online.roles
    allowed = transport.supported(role, labels, native.shape[-2])
    if np.any(abs(native[~allowed]) > 1e-12):
        raise AssertionError("Refined wave assigned energy to a masked link")
    sequence = np.repeat(np.arange(len(SIZES), dtype=np.uint8), SIZES)
    schedule = np.broadcast_to(sequence[:, None], (transport.SLOTS, len(case.ctx.blocks)))
    waves, decoded, bits = transport.emit(np.where(allowed, native, 0.), labels, role,
                                          schedule, budget, case.cap)
    ladder.previous.check_waves(waves, decoded, case.ctx)
    if np.any(ladder.energy(waves).sum(1) > case.cap + 8e-8):
        raise AssertionError("Physically decoded port packet exceeds a station cap")
    value = [ladder.timing.slot_rates(case.data[t:t + 1], case.noise[t:t + 1],
                                     case.ctx, wave, rank)[0]
             for t, wave, rank in zip(range(2, 8), waves, decoded)]
    rate = case.prefix + case.post * np.asarray(value).sum(0) / 8
    return rate, bits, waves[np.r_[0, np.cumsum(SIZES)[:-1]]]


def protected(case, rate, controls):
    return source.ranked.ceiling.protected(np.asarray(rate), controls, case.ctx.weak)


def outcome(case, prediction, controls, subspace):
    rate, bits, waves = prediction
    return dict(rate=rate.tolist(), bits=bits, protected=protected(case, rate, controls),
                outside_subspace=remaining_power(waves, subspace))


def pick_current(frame, original, prefix, refs):
    weak = frame["weak"]
    for name in ("guarded", "nominal"):
        floor = BASE.field.trajectory.parent.guarded_references(refs, weak, BASE.GUARDS[name])
        index, status, _ = source.select(frame, (original, prefix, floor))
        if index is not None:
            return index, floor, name, status
    return None, refs, "fallback", status


def packed_seed(waves, ranks, index):
    bands = np.arange(len(index))
    wave, rank = waves[index, bands], ranks[index, bands]
    return np.repeat(wave[None], len(SIZES), axis=0), np.repeat(rank[None], len(SIZES), axis=0)


def trial(item):
    old, output = item
    case = setup(old["seed"], old["group"])
    assert case.target == old["budget"] and case.ctx.weak == old["weak"]
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    start = perf_counter()
    current, forecast, prefix, refs, table, frame, waves, ranks, _ = previous.seed_bank(
        visible, case.history, archive)
    budget = previous.expanded.old_bits(case)
    histories = [native_prior(visible, history) for history in (case.history, archive)]
    channels = [complete_fields(visible, model, [projected])[0] for model, projected in zip(histories, forecast)]
    subspace = previous.expanded.extra_modes(visible, channels, budget)
    supports = {"expanded": subspace, "full_port": canonical_ports(visible)}
    causal = {}
    picked, limit, first, status = pick_current(frame, table, prefix, refs)
    if picked is not None:
        start_waves, causal_ranks = packed_seed(waves, ranks, picked)
        projected = prefix + frame["share"] * table[:, picked, np.arange(len(picked))].mean(1)
        for name, basis in supports.items():
            started = perf_counter()
            atoms, scores, steps = solver.refine(current, basis, start_waves, causal_ranks, channels,
                                                 projected, limit, MAX_STEPS)
            causal[name] = (atoms, scores, steps, perf_counter() - started)
    causal_proposal_seconds = perf_counter() - start

    # Only this section observes actual receive rates/CSI. Both causal choices are frozen.
    controls = np.asarray(old["controls"])
    fallback = dict(rate=controls[2].tolist(), bits=None, outside_subspace=None, steps=0, fallback=True,
                    predicted=None, protected=protected(case, controls[2], controls))
    methods = {name + "_causal": fallback.copy() for name in supports}
    for name, (atoms, scores, steps, elapsed) in causal.items():
        methods[name + "_causal"] = dict(**outcome(case, send(case, atoms, causal_ranks, budget), controls, subspace),
                                        predicted=scores.tolist(), steps=steps, seconds=elapsed, fallback=False)

    labels = source.ranked.realized(case, (None, None, None, waves, ranks, None))
    start_index, truth_status, _ = source.select(frame, (labels[None], case.prefix[None], controls[None]))
    for name in ("exact_anchor", "expanded_exact", "full_port_exact", "expanded_after_expanded",
                 "full_port_after_expanded"):
        methods[name] = fallback.copy()
    if start_index is not None:
        start_waves, exact_ranks = packed_seed(waves, ranks, start_index)
        initial = send(case, start_waves, exact_ranks, budget)
        expected = case.prefix + frame["share"] * labels[start_index, np.arange(len(start_index))].mean(0)
        np.testing.assert_allclose(initial[0], expected, rtol=0, atol=4e-7)
        assert protected(case, initial[0], controls)
        methods["exact_anchor"] = dict(**outcome(case, initial, controls, subspace), steps=0, fallback=False)
        best = {}

        def measure(candidate):
            return send(case, candidate, exact_ranks, budget)[0]

        def exact(label, basis, seed):
            started = perf_counter()
            outputs, score, accepted = solver.refine(case, basis, seed[2], exact_ranks,
                                                     [case.data], seed[0][None], controls[None],
                                                     MAX_STEPS, measure)
            actual = send(case, outputs, exact_ranks, budget) if accepted else seed
            np.testing.assert_allclose(actual[0], score[0], rtol=0, atol=4e-7)
            assert protected(case, actual[0], controls)
            methods[label] = dict(**outcome(case, actual, controls, subspace), steps=accepted, fallback=False,
                                  seconds=perf_counter() - started)
            return actual

        for name, basis in supports.items():
            best[name] = exact(name + "_exact", basis, initial)
        exact("expanded_after_expanded", supports["expanded"], best["expanded"])
        exact("full_port_after_expanded", supports["full_port"], best["expanded"])
    record = dict(seed=case.seed, group=case.group, weak=case.ctx.weak, risk=case.risk,
                  budget=case.target, waveform_budget=budget, measured_modes=sum(q.shape[-1] for q in case.modes),
                  expanded_modes=sum(q.shape[-1] for q in subspace), full_modes=ladder.phy.TX * len(case.modes),
                  controls=controls.tolist(), seed_profile=first, causal_seed_status=status,
                  exact_seed_status=truth_status, causal_proposal_seconds=causal_proposal_seconds,
                  responses=methods)
    if output is not None:
        write_json(output, record)
    return record


def collect(upstream, workers, smoke=False):
    power.verify_reference(upstream)
    work = power.verified_rows("validation")
    if smoke:
        ladder.experiment.init(upstream)
        for group in ("regular", "shift"):
            row = next(item for item in work if item["group"].startswith(group))
            result = trial((row, None))
            weak = result["weak"]
            print(row["seed"], {name: (round(arm["rate"][weak], 4), arm["protected"], arm["steps"])
                                for name, arm in result["responses"].items()}, flush=True)
        return
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("A different study is already recorded in the full-port ledger")
    write_json(stamp, proof)
    ledger = DATA / "manifest.json"
    manifest = read_json(ledger) if ledger.exists() else {}
    todo = []
    for row in work:
        path = DATA / f"{row['seed']}.json"
        if path.exists():
            digest = file_hash(path)
            if manifest.get(path.name, digest) != digest:
                raise ValueError(f"Changed full-port record {path}")
            manifest[path.name] = digest
        else:
            todo.append((row, path))
    print("Verified", len(manifest), "pending", len(todo), flush=True)
    start = perf_counter()
    if todo:
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            futures = {pool.submit(trial, job): job[-1] for job in todo}
            for i, finished in enumerate(as_completed(futures), 1):
                row = finished.result()
                path = futures[finished]
                manifest[path.name] = file_hash(path)
                write_json(ledger, manifest)
                if i == 1 or i % 4 == 0 or i == len(todo):
                    print(i, len(todo), row["seed"], round(perf_counter() - start, 1), flush=True)


def verified_rows():
    if read_json(DATA / "receipt.json") != identity():
        raise ValueError("Full-port evidence provenance is out of date")
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for item in power.verified_rows("validation"):
        path = DATA / f"{item['seed']}.json"
        if manifest[path.name] != file_hash(path):
            raise ValueError(f"Changed rate ledger {path}")
        row = read_json(path)
        for key in ("seed", "group", "weak", "budget", "controls"):
            assert row[key] == item[key]
        if any(z["bits"] is not None and not 0 < z["bits"] <= row["waveform_budget"]
               for z in row["responses"].values()):
            raise ValueError("Invalid transmitting packet size")
        rows.append(row)
    assert len(rows) == len(manifest) == 32
    return rows


def prior(row, dictionary_manifest, rank_manifest):
    path = previous.DATA / f"{row['seed']}.json"
    if file_hash(path) != dictionary_manifest[path.name]:
        raise ValueError(f"Changed previous WMMSE candidate ledger {path}")
    old = read_json(path)
    assert row["controls"] == old["controls"] and row["waveform_budget"] == old["waveform_budget"]
    base = previous.beam.prior_union({**old, "outcomes": {}}, rank_manifest)
    choices = [arm["rate"] for label, arm in old["responses"].items()
               if ("same_bank" in label or "exact_bank" in label) and arm["protected"]]
    return max([base, *choices], key=lambda rate: rate[row["weak"]])


def evaluate():
    rows = verified_rows()
    dictionary = read_json(previous.DATA / "manifest.json")
    rank = read_json(previous.beam.rank_time.DATA / "manifest.json")
    methods = {name: [row["responses"][name]["rate"] for row in rows] for name in rows[0]["responses"]}
    methods["prior_union"] = [prior(row, dictionary, rank) for row in rows]
    methods["expanded_union"] = []
    methods["full_port_union"] = []
    added = []
    for row, earlier in zip(rows, methods["prior_union"]):
        arms = row["responses"]
        def union(names, saved):
            available = [arms[name]["rate"] for name in names if arms[name]["protected"]]
            return max([saved, *available], key=lambda rate: rate[row["weak"]])

        extended = union(("expanded_exact", "expanded_after_expanded"), earlier)
        methods["expanded_union"].append(extended)
        best = union(("full_port_exact", "full_port_after_expanded"), extended)
        methods["full_port_union"].append(best)
        if best[row["weak"]] > extended[row["weak"]] + 1e-7:
            added.append(dict(seed=row["seed"], weak_gain=best[row["weak"]] - extended[row["weak"]]))
    stats = power.summarize(rows, methods)
    gate = CONFIG["gate"]
    for group, panels in stats.items():
        for label, rec in panels.items():
            for name, arm in rec["methods"].items():
                pairs = arm["pairs"]
                arm["passed"] = arm["peer_misses"] == 0 and all(
                    m["relative"]["value"] >= gate["relative"] and m["tail"]["value"] >= gate["absolute_tail"]
                    and m["tail"]["ci95"][0] > 0 and m["mean"]["ci95"][0] >= gate["mean_ci_floor"]
                    for m in pairs.values())
                if label == "all":
                    limit = min(pairs, key=lambda ref: pairs[ref]["relative"]["value"])
                    print(group, name, limit, round(100 * pairs[limit]["relative"]["value"], 3),
                          arm["joint_misses"], arm["passed"], flush=True)
    write_json(RESULT, dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
                            strengthened=added, results=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "smoke", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke")
