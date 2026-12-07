"""Move peer streams across subbands, then restore and verify QoS."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import frequency_rank_study as freq
import restoring_wmmse as recovery
from window_setup import setup


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "rank_restoration_protocol.json"
DATA = ROOT / "rank_restoration_development"
RESULT = ROOT / "rank_restoration_results.json"
read, write, sha = freq.read, freq.write, freq.sha
SPEC = read(PROTOCOL)
CONFIG = SPEC["settings"]
ARMS = ("locked", "relocated")


def identity():
    return dict(source=sha(Path(__file__)), protocol=sha(PROTOCOL),
                repair_source=sha(Path(recovery.__file__)), frequency=freq.identity(),
                frequency_manifest=sha(freq.DATA / "manifest.json"))


def load_previous():
    ledger = read(freq.DATA / "manifest.json")
    assert len(ledger) == 32 and read(freq.DATA / "receipt.json") == freq.identity()
    historical = {row["seed"]: row for row in freq.preceding.aggregate()}
    results = [freq.checked(freq.DATA / key, digest) for key, digest in sorted(ledger.items())]
    return [(row, historical[row["seed"]]) for row in results]


def previous_packet(row, source, name):
    path = freq.DATA / f"{row['seed']}.npz"
    candidate = row["responses"][name]
    if candidate["fallback"]:
        path = freq.preceding.DATA / path.name
        name = "joint_exact" if name.endswith("_exact") else "joint_causal"
        candidate = source["responses"][name]
    with np.load(path, allow_pickle=False) as saved:
        wave, rank = saved[f"{name}_wave"], saved[f"{name}_rank"]
    if wave.shape[1] == 6:
        wave, rank = np.repeat(wave, 2, axis=1), np.repeat(rank, 2, axis=1)
    return wave, rank, candidate


def exchange(wave, weak, donor, drop):
    """Move power at shared TRPs while keeping all the original rank labels."""
    before, after = (donor, weak) if drop else (weak, donor)
    source, destination = slice(2 * before, 2 * before + 2), slice(2 * after, 2 * after + 2)
    local = (abs(wave[..., source])**2).sum((-2, -1))
    room = (abs(wave[..., destination])**2).sum((-2, -1))
    lend = .35 * (room > 1e-20)
    take = np.divide(lend * local, room, out=np.zeros_like(room), where=room > 1e-20)
    target = wave.copy()
    target[..., source] *= np.sqrt(1 - lend)[..., None, None]
    target[..., destination] *= np.sqrt(1 + take)[..., None, None]
    return target


def candidates(case, wave, rank, models):
    support = case.ctx.online.roles
    weak = case.ctx.weak
    neighbor = freq.moves.possible_edits(case, wave, rank, models, freq.preceding.TUNING)
    raised, ranks_next = neighbor
    wave_bank, locked, tags = [wave], [wave], [rank]
    eligible = [np.ones(rank.shape[:2], bool)]
    for donor in range(rank.shape[-1]):
        if donor == weak or not support[donor].any():
            continue
        drop = rank[..., donor] > 0
        cut, lower = freq.pressure_move(case, wave, rank, donor, drop, neighbor, False)
        add = rank[..., donor] < 2
        trial, higher = wave.copy(), rank.copy()
        section = slice(2 * donor, 2 * donor + 2)
        trial[..., section] = np.where(add[..., None, None, None], raised[..., section], wave[..., section])
        higher[..., donor] = np.where(add, ranks_next[..., donor], rank[..., donor])
        wave_bank.extend((cut, trial))
        locked.extend((exchange(wave, weak, donor, True), exchange(wave, weak, donor, False)))
        tags.extend((lower, higher))
        eligible.extend((drop, add))
    states = freq.half_round(np.stack(wave_bank, axis=1), case.cap)
    static = freq.half_round(np.stack(locked, axis=1), case.cap)
    tags, eligible = np.stack(tags, axis=1), np.stack(eligible, axis=1)
    for w, r in zip(states, tags):
        freq.ladder.previous.check_waves(w, r, case.ctx)
    return states, static, tags, eligible


def propose(case, table, waves, rank, tags, eligible, prefix, references):
    """Choose paired drop/add operations with a bounded temporary service deficit."""
    weak = case.ctx.weak
    t, h, k, b, users = table.shape
    peers, floor, mean_floor = recovery.floors(references, weak)
    cells, n = t * b, t * b * k
    stations = len(case.cap)
    occupancy = np.kron(np.eye(cells), np.ones((1, k)))
    value = table.transpose(1, 4, 0, 3, 2).reshape(h, users, n) * (3 * case.post / 8 / b)
    delta = tags.astype(int) - rank[:, None].astype(int)
    conserve = delta.transpose(3, 0, 2, 1).reshape(users, n)[peers]
    moves = (delta != 0).any(-1).transpose(0, 2, 1).reshape(1, n)
    power = np.zeros((t * stations, n))
    mass = freq.ladder.energy(waves).transpose(0, 3, 2, 1)
    for q in range(t):
        power[q * stations:(q + 1) * stations, q * b * k:(q + 1) * b * k] = mass[q].reshape(stations, -1)

    service = np.concatenate((value[:, peers], value.mean(1, keepdims=True)), axis=1).reshape(h * users, n)
    need = np.column_stack((floor - prefix[:, peers], mean_floor - prefix.mean(-1))).ravel()
    base = np.vstack((occupancy, conserve, moves, power))
    zero = np.zeros(conserve.shape[0])
    matrix = np.block([[base, np.zeros((len(base), len(need)))], [service, np.eye(len(need))]])
    lower = np.r_[np.ones(cells), zero, CONFIG["min_edits"], np.zeros(len(power)), need]
    upper = np.r_[np.ones(cells), zero, CONFIG["max_edits"], np.tile(case.cap, t) + 4e-8,
                  np.full(len(need), np.inf)]
    slack_cap = np.tile([CONFIG["max_seed_peer_slack"]] * (users - 1) + [CONFIG["max_seed_mean_slack"]], h)
    penalties = np.tile([CONFIG["seed_slack_cost"]] * (users - 1)
                        + [2 * CONFIG["seed_slack_cost"]], h) / h
    objective = np.r_[-value[:, weak].mean(0), penalties]
    valid = eligible.transpose(0, 2, 1).ravel().astype(float)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        result = milp(objective, integrality=np.r_[np.ones(n), np.zeros(len(need))],
                      bounds=Bounds(0, np.r_[valid, slack_cap]),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options=dict(threads=1, node_limit=1024, mip_rel_gap=1e-7, mip_feasibility_tolerance=1e-8))
    if result.x is None:
        return None, int(result.status)
    z = np.r_[np.rint(result.x[:n]), result.x[n:]]
    if not ((matrix @ z >= lower - 8e-8) & (matrix @ z <= upper + 8e-8)).all():
        return None, int(result.status)
    choice = z[:n].reshape(t, b, k).argmax(-1)
    return choice, int(result.status)


def compare_arms(case, channels, start, refs, prefix, budget, exact, anchor_prediction=None):
    wave, rank = start
    wave = freq.half_round(wave, case.cap)
    model = freq.unpack_models(case, channels)
    waves, locked, tags, eligible = candidates(case, wave, rank, model)
    states = (freq.preceding.emitted_table(case, waves, tags, []) if exact
              else freq.preceding.modeled(case, model, waves))
    base_choice = np.zeros(rank.shape[:2], dtype=int)
    base = freq.preceding.scored(case, states, base_choice, prefix)
    if not exact:
        prefix = prefix + anchor_prediction - base
        base = anchor_prediction
    choice, status = propose(case, states, waves, rank, tags, eligible, prefix, refs)
    if choice is None:
        choice = base_choice
    t, b = np.indices(choice.shape)
    ranks = tags[t, choice, b]
    np.testing.assert_array_equal(rank.sum((0, 1)), ranks.sum((0, 1)))
    assert int(freq.coefficient_bits(case, rank).sum()) == int(freq.coefficient_bits(case, ranks).sum())
    alter = int(np.count_nonzero(ranks != rank))
    if alter:
        locked_assigned = freq.half_round(locked[t, choice, b], case.cap)
        changed = freq.half_round(waves[t, choice, b], case.cap)
    else:
        locked_assigned, changed = wave, wave

    def score(w, labels):
        if exact:
            return freq.send(case, w, labels, budget)[0][None]
        present = freq.preceding.modeled(case, model, w[:, None])
        return freq.preceding.scored(case, present, base_choice, prefix)

    outcomes = {}
    target = recovery.floors(refs, case.ctx.weak)
    for method, initial, labels in zip(ARMS, (locked_assigned, changed), (rank, ranks)):
        state = score(initial, labels)

        def send(value):
            return freq.send(case, value, labels, budget)[0]

        new, predicted, trace = recovery.optimize(case, initial, labels, channels, state, refs, CONFIG,
                                                  send if exact else None)
        publish = recovery.feasible(predicted, target)
        if recovery.feasible(base, target) and predicted[:, case.ctx.weak].min() < base[:, case.ctx.weak].min():
            publish = False
        outcomes[method] = dict(wave=new if publish else wave, rank=labels if publish else rank,
                                prediction=predicted if publish else base, publish=publish, trace=trace,
                                restored=(not recovery.feasible(state, target) and recovery.feasible(predicted, target)),
                                rank_edits=alter if publish and method == "relocated" else 0)
        if not alter:
            outcomes["relocated"] = outcomes[method].copy()
            break
    return outcomes, status, alter


def trial(item):
    row, source, path = item
    case = setup(row["seed"], row["group"])
    assert case.target == row["budget"] and case.ctx.weak == row["weak"]
    budget = row["waveform_budget"]
    prev_wave, prev_rank, parent = previous_packet(row, source, "fine_joint_causal")
    with np.load(freq.preceding.DATA / f"{row['seed']}.npz", allow_pickle=False) as old:
        original = old["joint_causal_wave"], old["joint_causal_rank"]
    before = perf_counter()
    current, channels, prefix, refs, _ = freq.forecast(case, source, original)
    visible = freq.split_view(current)
    estimate = np.asarray(parent.get("predicted", parent.get("model")))
    agreement, status, moves = compare_arms(visible, channels, (prev_wave, prev_rank), refs, prefix, budget, False,
                                           estimate)
    duration = perf_counter() - before

    # Real channel and achieved rates are first used after the causal waveforms are fixed.
    fine = freq.split_view(case)
    controls = np.asarray(row["controls"])
    reference = np.asarray(row["controls"])[None]
    waves_out, reports = {}, {}
    for label, arm in agreement.items():
        name = label + "_causal"
        if arm["publish"]:
            value, bits, sent = freq.send(fine, arm["wave"], arm["rank"], budget)
            waves_out[name] = sent, arm["rank"]
        else:
            value, bits = np.asarray(parent["rate"]), parent["bits"]
        reports[name] = dict(rate=value.tolist(), bits=bits, protected=freq.port.protected(case, value, controls),
                             **{k: arm[k] for k in ("publish", "trace", "restored", "rank_edits")})

    # Both diagnostic arms start from the same strongest previously protected fine packet.
    exact_name = max(("fine_locked_exact", "fine_joint_exact"),
                     key=lambda name: row["responses"][name]["rate"][row["weak"]])
    wave, rank, truth_base = previous_packet(row, source, exact_name)
    exact, exact_status, edits = compare_arms(fine, [case.data], (wave, rank), reference,
                                             case.prefix[None], budget, True)
    for label, arm in exact.items():
        name = label + "_exact"
        value, bits, sent = freq.send(fine, arm["wave"], arm["rank"], budget)
        np.testing.assert_allclose(value, arm["prediction"][0], atol=4e-7, rtol=0)
        assert freq.port.protected(case, value, controls)
        waves_out[name] = sent, arm["rank"]
        reports[name] = dict(rate=value.tolist(), bits=bits, protected=True,
                             **{k: arm[k] for k in ("publish", "trace", "restored", "rank_edits")})
    result = dict(**{k: row[k] for k in ("seed", "group", "risk", "weak", "controls", "budget", "waveform_budget")},
                  parent=parent["rate"], responses=reports, previous_exact=truth_base["rate"],
                  causal_seed_status=status, exact_seed_status=exact_status, proposed_edits=[moves, edits],
                  causal_seconds=duration)
    if path is not None:
        result["waveform_sha256"] = freq.preceding.pack_artifact(path, waves_out)
        write(path, result)
    return result


def check(path, digest=None):
    row = read(path)
    assert path.stem == str(row["seed"])
    if digest is not None:
        assert sha(path) == digest
    assert sha(path.with_suffix(".npz")) == row["waveform_sha256"]
    for name, candidate in row["responses"].items():
        assert 0 < candidate["bits"] <= row["waveform_budget"]
        assert not name.endswith("exact") or candidate["protected"]
    return row


def collect(upstream, workers, smoke):
    freq.port.power.verify_reference(upstream)
    rows = load_previous()
    if smoke:
        freq.ladder.experiment.init(upstream)
        for group in ("regular", "shift"):
            item = next(x for x in rows if x[0]["group"].startswith(group))
            answer = trial((*item, None))
            print(answer["seed"], {k: (v["rate"][answer["weak"]], v["protected"], v["rank_edits"], v["restored"])
                                   for k, v in answer["responses"].items()}, flush=True)
        return

    DATA.mkdir(exist_ok=True)
    receipt = DATA / "receipt.json"
    if receipt.exists() and read(receipt) != identity():
        raise ValueError("Restoration evidence was computed under a different protocol")
    write(receipt, identity())
    ledger = DATA / "manifest.json"
    manifest = read(ledger) if ledger.exists() else {}
    tasks = []
    for row, prior in rows:
        path = DATA / f"{row['seed']}.json"
        if path.exists():
            check(path, manifest.get(path.name))
            manifest[path.name] = sha(path)
        else:
            assert path.name not in manifest
            tasks.append((row, prior, path))
    write(ledger, manifest)
    print("Existing checks", len(manifest), "pending", len(tasks), flush=True)
    if tasks:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=freq.ladder.experiment.init, initargs=(upstream,)) as pool:
            runs = {pool.submit(trial, item): item[-1] for item in tasks}
            for i, done in enumerate(as_completed(runs), 1):
                value = done.result()
                path = runs[done]
                manifest[path.name] = sha(path)
                write(ledger, manifest)
                if i == 1 or i % 4 == 0 or i == len(tasks):
                    print(i, len(tasks), value["seed"], round(perf_counter() - start, 1), flush=True)


def evaluate():
    manifest = read(DATA / "manifest.json")
    assert len(manifest) == 32 and read(DATA / "receipt.json") == identity()
    rows = [check(DATA / name, digest) for name, digest in sorted(manifest.items())]
    old = {x["seed"]: x for x in read(freq.RESULT)["union"]}
    methods = {name: [z["responses"][name]["rate"] for z in rows] for name in rows[0]["responses"]}
    methods["previous"] = [z["parent"] for z in rows]
    methods["protected_previous"] = [old[z["seed"]]["strengthened"] for z in rows]
    methods["protected_locked_union"], methods["protected_rank_union"], methods["causal_feasible_union"] = [], [], []
    for i, row in enumerate(rows):
        weak = row["weak"]
        baseline = methods["protected_previous"][i]
        locked = max((baseline, methods["locked_exact"][i]), key=lambda value: value[weak])
        strongest = max((locked, methods["relocated_exact"][i]), key=lambda value: value[weak])
        methods["protected_locked_union"].append(locked)
        methods["protected_rank_union"].append(strongest)
        prior = np.asarray(row["controls"])
        available = [v["rate"] for key, v in row["responses"].items() if key.endswith("causal") and v["protected"]]
        for rate in (row["parent"], prior[2]):
            if freq.source.ranked.ceiling.protected(np.asarray(rate), prior, weak):
                available.append(list(rate))
        methods["causal_feasible_union"].append(max(available, key=lambda value: value[weak])
                                                if available else prior[2].tolist())
    report = freq.port.power.summarize(rows, methods)
    for reg, panels in report.items():
        for section in panels.values():
            for key, result in section["methods"].items():
                result["passed"] = result["joint_misses"] == 0 and all(
                    z["relative"]["value"] >= SPEC["gate"]["relative"]
                    and z["tail"]["value"] >= SPEC["gate"]["absolute_tail"] and z["tail"]["ci95"][0] > 0
                    and z["mean"]["ci95"][0] >= SPEC["gate"]["mean_ci_floor"] for z in result["pairs"].values())
        for name, result in panels["all"]["methods"].items():
            value = min(z["relative"]["value"] for z in result["pairs"].values())
            print(reg, name, round(100 * value, 4), result["joint_misses"], result["passed"], flush=True)
    write(RESULT, dict(source=identity(), manifest=sha(DATA / "manifest.json"), results=report,
                       endpoint_results={key: rows[i]["responses"] for i, key in enumerate(str(r["seed"]) for r in rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        collect(args.upstream, args.workers, args.action == "smoke")
