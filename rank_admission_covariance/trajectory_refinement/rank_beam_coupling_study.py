"""Test alternating Rank and beam updates with emitted-packet QoS certification."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

import full_port_refinement_study as port
import rank_beam_moves as moves
from retained_history import extended_archive
from virtual_guard import complete_fields, native_prior
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "rank_beam_coupling_protocol.json"
DATA = ROOT / "rank_beam_coupling_development"
RESULT = ROOT / "rank_beam_coupling_results.json"
ladder, source = port.ladder, port.source
read_json, file_hash, write_json = port.read_json, port.file_hash, port.write_json
SPEC = read_json(PROTOCOL)
TUNING = SPEC["parameters"]
ARMS = ("locked_rank", "rank_only", "joint")
BLOCKS = port.solver.BLOCKS


def identity():
    return dict(protocol=file_hash(PROTOCOL), source=file_hash(Path(__file__)),
                moves=file_hash(Path(moves.__file__)), upstream=port.identity(),
                upgraded_full_port=file_hash(port.DATA / "manifest.json"))


def modeled(case, models, bank):
    return np.asarray([source.earlier.evaluate_rates(wave, list(fields), case.ctx)
                       for wave, fields in zip(bank, models)])


def measure_with_zero_padding(wave, evaluate, repairs):
    try:
        return evaluate(wave)
    except ValueError as error:
        if str(error) != "A serving beam has zero norm.":
            raise
        norms = np.linalg.norm(wave, axis=-2)
        tiny = (norms > 0) & (norms <= 2e-15)
        if not tiny.any():
            raise
        # The transport accepts exact zeros. The receiver rejects sub-threshold
        # nonzero columns during its FP32 round trip.
        result = evaluate(np.where(tiny[..., None, :], 0., wave))
        repairs.append(int(tiny.sum()))
        return result


def emitted_table(case, bank, ranks, repairs):
    receiver = ladder.physical.receiver_context(case.ctx)
    blocks = []
    for (a, b), wave, rank in zip(BLOCKS, bank, ranks):
        def score(value):
            return ladder.previous.realized_library(case.data[a:b], case.noise[a:b], receiver, value, rank)

        blocks.append(measure_with_zero_padding(wave, score, repairs))
    return np.asarray(blocks)[:, None]


def scored(case, table, choice, prefix):
    left, _, _, bands, _ = table.shape
    slices = [table[t][:, choice[t], np.arange(bands)] for t in range(left)]
    grouped = np.stack(slices)
    return prefix + (case.post * 3 / 8) * grouped.mean(-2).sum(0)


def allowed(values, refs, weak):
    peers = np.arange(refs.shape[-1]) != weak
    return bool((values[:, peers] >= .9 * refs[:, :, peers].max(1) - 2e-7).all()
                and (values.mean(-1) >= refs.mean(-1).max(1) - .02 - 2e-7).all())


def continued(case, basis, state, ranks, channels, references, steps, measure):
    inputs, score = state
    if measure is not None:
        rate, _, dispatched = measure(inputs, ranks)
        np.testing.assert_allclose(rate, score[0], rtol=0, atol=4e-7)
        inputs = dispatched

    def label(w):
        return measure(w, ranks)[0]

    wave, update, accepted = port.solver.refine(case, basis, inputs, ranks, channels, score, references,
                                                steps, None if measure is None else label)
    return (wave, update) if accepted else (inputs, score), accepted


def rounds(case, basis, seed, channels, prefix, refs, measure=None, repairs=None):
    current, labels, anchor = seed
    exact = measure is not None
    models = np.asarray([port.solver.spacetime.flatten(case, channels, block, exact) for block in BLOCKS])

    def build(wave, rank, present, mode):
        bank, ranks, kinds = moves.make_bank(case, wave, rank, models, present, refs, TUNING, mode)
        values = emitted_table(case, bank, ranks, repairs) if exact else modeled(case, models, bank)
        return bank, ranks, kinds, values

    common = build(current, labels, anchor, "joint")
    methods = {}
    for mode in ARMS:
        wave, rank, state = current, labels, anchor
        trace = []
        for step in range(TUNING["rounds"]):
            bank, patterns, kinds, values = common if step == 0 else build(wave, rank, state, mode)
            subset = np.array([i for i, (rank_edit, kind) in enumerate(kinds)
                               if mode == "joint" or (mode == "rank_only" and kind == "seed")
                               or (mode == "locked_rank" and not rank_edit)], dtype=int)
            if exact:
                offset = prefix
                np.testing.assert_allclose(scored(case, values, np.zeros(rank.shape[:2], int), prefix),
                                           state, atol=4e-7, rtol=0)
            else:
                baseline = scored(case, values, np.zeros(rank.shape[:2], int), prefix)
                offset = prefix + state - baseline
            t, b = np.indices(rank.shape[:2])
            candidate, status = moves.choose(case, offset, refs, values[:, :, subset], bank[:, subset])
            selected = False
            before = state.copy()
            changed = 0
            edited = None
            if candidate is not None:
                edited = subset[candidate]
                proposed = scored(case, values, edited, offset)
                weak = case.ctx.weak
                if allowed(proposed, refs, weak) and proposed[:, weak].min() > state[:, weak].min() + 1e-8:
                    next_wave = bank[t, edited, b]
                    next_rank = patterns[t, edited, b]
                    changed = int(np.count_nonzero(next_rank != rank))
                    if exact:
                        actual, _, next_wave = measure(next_wave, next_rank)
                        np.testing.assert_allclose(actual, proposed[0], atol=4e-7, rtol=0)
                        proposed = actual[None]
                    if allowed(proposed, refs, weak) and proposed[:, weak].min() > state[:, weak].min() + 1e-8:
                        wave, rank, state = next_wave, next_rank, proposed
                        selected = True
            accepted = 0
            if mode != "rank_only":
                outcome, accepted = continued(case, basis, (wave, state), rank, channels, refs,
                                              TUNING["polish_steps"], measure)
                wave, state = outcome
            trace.append(dict(status=status, selected=selected, rank_changes=changed if selected else 0,
                              polish=accepted, candidates=len(subset),
                              weak_before=float(before[:, case.ctx.weak].min()),
                              weak_after=float(state[:, case.ctx.weak].min()),
                              selected_actions=None if not selected else edited.tolist()))
        if mode == "locked_rank":
            np.testing.assert_array_equal(rank, labels)
        methods[mode] = (wave, rank, state, trace)
    return methods, common


def prior_seed(index, previous, manifest):
    path = port.DATA / f"{index}.json"
    if file_hash(path) != manifest[path.name]:
        raise ValueError(f"Changed authoritative full-port seed {path}")
    old = read_json(path)
    assert all(old[k] == previous[k] for k in ("seed", "group", "weak", "budget", "controls"))
    return old


def pack_artifact(path, waves):
    target = path.with_suffix(".npz")
    temporary = target.with_suffix(".pending")
    payload = {}
    for name, (wave, rank) in waves.items():
        payload[f"{name}_wave"] = wave.astype("<c8")
        payload[f"{name}_rank"] = rank.astype(np.uint8)
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(target)
    return file_hash(target)


def trial(task):
    old, parent, output = task
    begin = perf_counter()
    case = setup(old["seed"], old["group"])
    assert case.target == old["budget"] and case.ctx.weak == old["weak"]
    archive = extended_archive(case)
    visible = source.observed(case, archive)
    current, forecast, prefix, refs, table, frame, native, ranks, _ = port.previous.seed_bank(
        visible, case.history, archive)
    budget = port.previous.expanded.old_bits(case)
    history = [native_prior(visible, record) for record in (case.history, archive)]
    channels = [complete_fields(visible, model, [estimated])[0] for model, estimated in zip(history, forecast)]
    expanded = port.previous.expanded.extra_modes(visible, channels, budget)
    basis = port.canonical_ports(visible)

    proposed, common, baseline = {}, None, None
    index, floor, seed_name, status = port.pick_current(frame, table, prefix, refs)
    if index is not None:
        anchor, initial_rank = port.packed_seed(native, ranks, index)
        initial_rates = prefix + frame["share"] * table[:, index, np.arange(len(index))].mean(1)
        wave, rates, warm_steps = port.solver.refine(current, basis, anchor, initial_rank, channels,
                                                     initial_rates, floor, port.MAX_STEPS)
        baseline = (wave, initial_rank, rates, [dict(previous_wmmse_steps=warm_steps)])
        proposed, common = rounds(current, basis, (wave, initial_rank, rates), channels, prefix, floor)
    proposal_seconds = perf_counter() - begin

    # Actual reference outcomes and payload channels are only used from here onward.
    controls = np.asarray(old["controls"])
    artifacts = {}
    repairs = []
    restored_parent_warm_start = False
    fallback = dict(rate=controls[2].tolist(), bits=None, protected=port.protected(case, controls[2], controls),
                    rank=None, trace=[], fallback=True)
    observed = {f"{name}_{kind}": fallback.copy()
                for kind in ("causal", "exact") for name in ("warm", *ARMS)}

    def send(wave, rank):
        return measure_with_zero_padding(wave, lambda value: port.send(case, value, rank, budget), repairs)

    def record(name, policy):
        wave, rank, rates, trace = policy
        actual, bits, dispatched = send(wave, rank)
        if name.endswith("_exact"):
            np.testing.assert_allclose(actual, rates[0], rtol=0, atol=4e-7)
            assert port.protected(case, actual, controls)
        observed[name] = dict(rate=actual.tolist(), model=rates.tolist(), bits=bits,
                              protected=port.protected(case, actual, controls), rank=rank.tolist(),
                              trace=trace, fallback=False)
        artifacts[name] = (dispatched, rank)

    if baseline is not None:
        record("warm_causal", baseline)
        np.testing.assert_allclose(observed["warm_causal"]["rate"],
                                   parent["responses"]["full_port_causal"]["rate"], rtol=0, atol=4e-7)
        for label, policy in proposed.items():
            record(f"{label}_causal", policy)

    actual = source.ranked.realized(case, (None, None, None, native, ranks, None))
    index, exact_status, _ = source.select(frame, (actual[None], case.prefix[None], controls[None]))
    if index is not None:
        wave, rank = port.packed_seed(native, ranks, index)
        delivered, _, initial = send(wave, rank)
        assert port.protected(case, delivered, controls)
        first, one = continued(case, expanded, (initial, delivered[None]), rank, [case.data], controls[None],
                               port.MAX_STEPS, send)
        last, two = continued(case, basis, first, rank, [case.data], controls[None], port.MAX_STEPS, send)
        warm, rates = last
        expected = parent["responses"]["full_port_after_expanded"]["rate"]
        if not np.allclose(send(warm, rank)[0], expected, rtol=0, atol=4e-7):
            # The parent used each already decoded packet directly as the
            # optimizer seed. Repeating transport before each solve can alter
            # the numerical line-search trajectory.
            def restore(active_basis, start_rate, start_wave):
                out, score, count = port.solver.refine(case, active_basis, start_wave, rank, [case.data],
                                                       start_rate[None], controls[None], port.MAX_STEPS,
                                                       lambda value: send(value, rank)[0])
                rate, _, decoded = send(out, rank) if count else (start_rate, None, start_wave)
                np.testing.assert_allclose(rate, score[0], rtol=0, atol=4e-7)
                return rate, decoded, count

            intermediate_rate, intermediate, one = restore(expanded, delivered, initial)
            parent_rate, warm, two = restore(basis, intermediate_rate, intermediate)
            rates = parent_rate[None]
            restored_parent_warm_start = True
        record("warm_exact", (warm, rank, rates, [dict(previous_wmmse_steps=[one, two])]))
        np.testing.assert_allclose(observed["warm_exact"]["rate"], expected, rtol=0, atol=4e-7)
        oracle, _ = rounds(case, basis, (warm, rank, rates), [case.data], case.prefix[None], controls[None],
                           send, repairs)
        for label, policy in oracle.items():
            record(f"{label}_exact", policy)

    options = None
    if common is not None:
        wave, rank, tags, estimates = common
        measured = emitted_table(case, wave, rank, repairs)
        options = dict(kinds=tags, ranks=rank.tolist(), modeled=estimates.tolist(),
                       measured=measured[:, 0].tolist(), prefix=prefix.tolist(),
                       measured_prefix=case.prefix.tolist(), references=refs.tolist(),
                       energy=ladder.energy(wave).tolist())
    row = dict(seed=case.seed, group=case.group, risk=case.risk, weak=case.ctx.weak,
               controls=controls.tolist(), budget=case.target, waveform_budget=budget,
               causal_seconds=proposal_seconds, seed_profile=seed_name, seed_status=status,
               exact_seed_status=exact_status, responses=observed, first_causal_bank=options,
               subthreshold_wire_retries=repairs, restored_parent_warm_start=restored_parent_warm_start)
    if output is not None:
        row["waveform_sha256"] = pack_artifact(output, artifacts)
        write_json(output, row)
    return row


def check_record(path, item):
    stored = read_json(path)
    assert all(stored[k] == item[k] for k in ("seed", "group", "weak", "controls", "budget"))
    assert file_hash(path.with_suffix(".npz")) == stored["waveform_sha256"]
    for method, data in stored["responses"].items():
        assert data["bits"] is None or 0 < data["bits"] <= stored["waveform_budget"]
        if method.endswith("_exact") and not data["fallback"]:
            assert data["protected"]
    return stored


def collect(upstream, workers, smoke=False):
    port.power.verify_reference(upstream)
    rows = port.power.verified_rows("validation")
    anchor = read_json(port.DATA / "manifest.json")
    if smoke:
        ladder.experiment.init(upstream)
        for group in ("regular", "shift"):
            old = next(z for z in rows if z["group"].startswith(group))
            result = trial((old, prior_seed(old["seed"], old, anchor), None))
            weak = result["weak"]
            print(result["seed"], {n: (round(d["rate"][weak], 5), d["protected"],
                                       sum(t.get("rank_changes", 0) for t in d["trace"]))
                                   for n, d in result["responses"].items()}, flush=True)
        return
    DATA.mkdir(exist_ok=True)
    lock = DATA / "receipt.json"
    proof = identity()
    if lock.exists() and read_json(lock) != proof:
        raise ValueError("Rank–beam evidence is bound to another source revision")
    write_json(lock, proof)
    ledger = DATA / "manifest.json"
    old = read_json(ledger) if ledger.exists() else {}
    pending = []
    for case in rows:
        name = DATA / f"{case['seed']}.json"
        if name.exists():
            check_record(name, case)
            digest = file_hash(name)
            if old.get(name.name, digest) != digest:
                raise ValueError(f"Rewritten rank–beam record {name}")
            old[name.name] = digest
        else:
            pending.append((case, prior_seed(case["seed"], case, anchor), name))
    print("Verified", len(old), "pending", len(pending), flush=True)
    write_json(ledger, old)
    start = perf_counter()
    if pending:
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            futures = {pool.submit(trial, item): item[-1] for item in pending}
            for i, task in enumerate(as_completed(futures), 1):
                row = task.result()
                path = futures[task]
                old[path.name] = file_hash(path)
                write_json(ledger, old)
                if i == 1 or i % 4 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)


def aggregate():
    indices = read_json(DATA / "manifest.json")
    assert read_json(DATA / "receipt.json") == identity() and len(indices) == 32
    original = port.power.verified_rows("validation")
    rows = []
    for row in original:
        path = DATA / f"{row['seed']}.json"
        if file_hash(path) != indices[path.name]:
            raise ValueError(f"Changed rank–beam finding {path}")
        rows.append(check_record(path, row))
    assert len(rows) == len({r["seed"] for r in rows}) == 32
    return rows


def evaluate():
    rows = aggregate()
    parent = {r["seed"]: r for r in port.verified_rows()}
    dictionary = read_json(port.previous.DATA / "manifest.json")
    rank = read_json(port.previous.beam.rank_time.DATA / "manifest.json")
    arms = {name: [row["responses"][name]["rate"] for row in rows] for name in rows[0]["responses"]}
    for name in ("previous_union", "equal_round_locked_union", "rank_only_union", "joint_rank_beam_union"):
        arms[name] = []
    improvement = []
    for row in rows:
        weak, old = row["weak"], parent[row["seed"]]
        primary = port.prior(old, dictionary, rank)
        prior_models = [a["rate"] for k, a in old["responses"].items() if "_causal" not in k and a["protected"]]
        base = max([primary, *prior_models], key=lambda r: r[weak])
        arms["previous_union"].append(base)
        for tag, solution in (("equal_round_locked_union", "locked_rank_exact"),
                              ("rank_only_union", "rank_only_exact"), ("joint_rank_beam_union", "joint_exact")):
            answer = row["responses"][solution]
            value = answer["rate"] if answer["protected"] else base
            arms[tag].append(max((base, value), key=lambda r: r[weak]))
        neutral = max((arms["equal_round_locked_union"][-1], arms["rank_only_union"][-1]), key=lambda r: r[weak])
        actual = max((arms["joint_rank_beam_union"][-1], neutral), key=lambda r: r[weak])
        arms["joint_rank_beam_union"][-1] = actual
        if actual[weak] > neutral[weak] + 1e-7:
            improvement.append(dict(seed=row["seed"], gain=actual[weak] - neutral[weak]))
    stat = port.power.summarize(rows, arms)
    gate = SPEC["gate"]
    for reg, panels in stat.items():
        for panel, section in panels.items():
            for name, arm in section["methods"].items():
                arm["passed"] = arm["joint_misses"] == 0 and all(
                    m["relative"]["value"] >= gate["relative"] and m["tail"]["value"] >= gate["absolute_tail"]
                    and m["tail"]["ci95"][0] > 0 and m["mean"]["ci95"][0] >= gate["mean_ci_floor"]
                    for m in arm["pairs"].values())
                if panel == "all":
                    minimum = min(pair["relative"]["value"] for pair in arm["pairs"].values())
                    print(reg, name, round(100 * minimum, 4), arm["joint_misses"], arm["passed"], flush=True)
    write_json(RESULT, dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
                            improved_over_both_controls=improvement, results=stat))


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
