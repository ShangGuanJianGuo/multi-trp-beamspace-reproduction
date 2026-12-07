"""Replay forecast-only WMMSE trajectories with the original Phase 45 measurement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_fifty_one"))
import targeted_guard as prior
from anchor_replay import AnchorReplay
from projected_csi import transmit
from study import file_hash, read_json, write_json

from refinement_path import CHECKPOINTS, refine_path


source = prior.source
ladder = prior.ladder
parent = prior.parent
evaluation = prior.evaluation
DATA = ROOT / "development"
ARMS = ("raw", "whole_window_truth", "subband_causal", "subband_truth")


def identity():
    return dict(parent=parent.identity(), bank_manifest=file_hash(source.DATA / "manifest.json"),
                parent_manifest=file_hash(parent.previous.DATA / "manifest.json"),
                anchor=file_hash(ROOT.parent / "phase_fifty_one" / "anchor_replay.py"),
                source=file_hash(Path(__file__)), path=file_hash(ROOT / "refinement_path.py"),
                protocol=file_hash(ROOT / "protocol.json"))


def jobs():
    manifest = read_json(source.DATA / "manifest.json")
    for item, original, upstream, _ in parent.jobs():
        assert file_hash(item[-1]) == manifest[item[-1].name]
        yield item, original, upstream, DATA / f"{item[0]}.json"


def create_traces(case, ledger, replay, original):
    # This function uses only forecast, physical constraints and packed observations.
    table, prefix, controls = (ledger[k] for k in ("forecast", "prefix", "controls"))
    start = perf_counter()
    states, labels, trace = [], [], []
    for branch, amount in (("nominal", (0., 0.)), ("protected", (.20, .02))):
        branch_start = perf_counter()
        refs = parent.guarded_references(controls, case.ctx.weak, amount)
        choice, status, _ = source.select(ledger, (table, prefix, refs))
        if branch == "nominal":
            expected = original["scores"]["raw"]["choice"]
            assert (choice is None) == (expected is None)
            if choice is not None:
                np.testing.assert_array_equal(choice, expected)
        if choice is None:
            trace.append(dict(branch=branch, status=status, choices=[], finals=None,
                              seconds=perf_counter() - branch_start))
            continue
        anchor, rank, _ = replay.anchor(choice)
        predicted = prefix + replay.share * table[:, choice, replay.bands].mean(1)
        setup = perf_counter() - branch_start
        path, accepted, duration = refine_path(case, replay.model, anchor, rank, predicted, refs)
        indices = {}
        for step, (wave, seconds) in sorted(path.items()):
            indices[step] = len(states)
            states.append(wave)
            labels.append(rank)
        trace.append(dict(branch=branch, status=status, choices=choice.tolist(), finals=indices[accepted],
                          checkpoints={str(b): indices[max(i for i in indices if i <= b)] for b in CHECKPOINTS},
                          checkpoint_seconds={str(b): setup + (
                              duration if b > accepted else path[max(i for i in indices if i <= b)][1])
                                              for b in CHECKPOINTS},
                          iteration_indices=indices,
                          setup_seconds=setup, seconds=setup + duration, accepted=accepted))
    # The per-window physical library can be empty when both modeled anchor searches fail.
    waves = np.asarray(states) if states else np.empty((0, *replay.reference.shape), dtype=complex)
    ranks = np.asarray(labels) if labels else np.empty((0, *ledger["rank"].shape[1:]), dtype=np.uint8)
    return waves, ranks, trace, perf_counter() - start


def evaluate_bank(case, replay, waves, ranks):
    if len(waves) == 0:
        ledger = replay.ledger
        return (np.empty_like(ledger["forecast"][:, :0]), np.empty_like(ledger["forecast"][0, :0]),
                np.empty_like(ledger["energy"][:0]), None)
    transmitted = np.stack([transmit(wave, case.modes) for wave in waves])
    packed = ladder.compact_coefficients(transmitted, case.modes).astype("<c8")
    physical = ladder.physical_wave(packed, replay.wire, case.cap)
    ladder.previous.check_waves(physical, ranks, case.ctx)
    coordinates = np.stack([ladder.coordinates(wave, case.modes) for wave in physical])
    model = source.earlier.evaluate_rates(coordinates, replay.model, case.ctx)
    received = source.ranked.realized(case, (replay.model, replay.wire, packed, physical, ranks, None))
    return model, received, ladder.energy(physical), packed


def choose_whole(received, controls, weak, prefix, share, primary):
    rates = np.concatenate((prefix[None] + share * received.mean(1), controls[[0, 2]]))
    net = evaluation.margins(rates, controls, np.arange(rates.shape[-1]) != weak)
    eligible = np.flatnonzero((net >= -evaluation.EPSILON).all(1))
    index = int(eligible[np.argmax(rates[eligible, weak])]) if eligible.size else len(rates) - 1
    if source.ranked.ceiling.protected(primary, controls, weak) and (
        not eligible.size or primary[weak] > rates[index, weak]
    ):
        return primary, None, True
    return rates[index], index, bool(eligible.size)


def send_selected(case, replay, choice, ranks, packed, received):
    base = len(replay.ledger["rank"])
    native = choice < base
    packet = np.empty((len(choice), sum(q.shape[-1] for q in replay.wire), ranks.shape[-1] * 2),
                      dtype="<c8")
    for band, index in enumerate(choice):
        packet[band] = (replay.candidate(int(index))[1][band] if native[band]
                        else packed[index - base, band])
    choice_rank = ranks[choice, replay.bands]
    rate, bits, _ = replay.receive_anchor(packet, choice_rank)
    expected = case.prefix + replay.share * received[choice, replay.bands].mean(0)
    np.testing.assert_allclose(rate, expected, atol=4e-7, rtol=0)
    return rate, bits


def trial(job):
    item, prior_selection, upstream, output = job
    with np.load(item[-1], allow_pickle=False) as data:
        ledger = {k: data[k] for k in data.files}
    case = ladder.setup((*item[:4], None))
    inputs = {k: ledger[k] for k in prior.FIELDS}
    start = perf_counter()
    replay = AnchorReplay(case, inputs)
    replay_seconds = perf_counter() - start
    waves, ranks, trace, construction_seconds = create_traces(case, inputs, replay, prior_selection)
    forecasts, labels, energy, packed = evaluate_bank(case, replay, waves, ranks)
    actual_controls = ledger["received_controls"]
    np.testing.assert_array_equal(actual_controls, upstream["controls"])
    np.testing.assert_allclose(case.prefix, ledger["received_prefix"], atol=4e-7, rtol=0)
    weak, prefix, share = case.ctx.weak, case.prefix, replay.share
    best_raw = trace[0]["finals"]
    raw = actual_controls[2] if best_raw is None else prefix + share * labels[best_raw].mean(0)
    np.testing.assert_allclose(raw, upstream["scores"]["raw"]["rate"], atol=4e-7, rtol=0)
    best_prior = np.asarray(prior_selection["scores"]["same_bank_truth"]["rate"])
    whole, whole_choice, whole_protected = choose_whole(labels, actual_controls, weak, prefix, share, best_prior)
    full_rank = np.concatenate((ledger["rank"], ranks))
    full_labels = np.concatenate((ledger["received"], labels))
    features = np.concatenate((ledger["forecast"], forecasts), axis=1)
    frame = {**ledger, "energy": np.concatenate((ledger["energy"], energy))}
    selections = {}
    for name, data in (("subband_causal", (features, ledger["prefix"], ledger["controls"])),
                       ("subband_truth", (full_labels[None], prefix[None], actual_controls[None]))):
        start = perf_counter()
        choice, status, bound = source.select(frame, data)
        elapsed = perf_counter() - start
        if choice is None:
            rate, bits = actual_controls[2], None
        else:
            rate, bits = send_selected(case, replay, choice, full_rank, packed, full_labels)
            assert bits <= int(ledger["fronthaul"])
            if name == "subband_truth":
                assert source.ranked.ceiling.protected(rate, actual_controls, weak)
        if name == "subband_truth" and whole_protected and (
            not source.ranked.ceiling.protected(rate, actual_controls, weak) or whole[weak] > rate[weak]
        ):
            rate, bits, choice = whole, None, None
            kind = "whole"
        else:
            kind = "sparse_fallback" if choice is None else "stitched"
        selections[name] = dict(rate=rate.tolist(), option=kind, status=status, seconds=elapsed, bound=bound,
                                bits=bits, choice=None if choice is None else choice.tolist())
    selections["raw"] = dict(rate=raw.tolist())
    selections["whole_window_truth"] = dict(rate=whole.tolist(), choice=whole_choice, protected=whole_protected)
    row = dict(seed=case.seed, group=case.group, weak=weak, risk=prior_selection["risk"],
               controls=actual_controls.tolist(), selections=selections, trace=trace,
               replay_seconds=replay_seconds, construction_seconds=construction_seconds, new_forecast=forecasts.tolist(),
               new_rate=labels.tolist(), new_energy=energy.tolist(), new_rank=ranks.tolist(),
               budget={k: int(ledger[k]) for k in ("pilot", "feedback", "basis", "fronthaul")})
    if output is not None:
        write_json(output, row)
    return row


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    stamp = DATA / "receipt.json"
    proof = identity()
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The trajectory experiment differs from the sealed run.")
    write_json(stamp, proof)
    tasks = list(jobs())
    pending = [job for job in tasks if not job[-1].exists()]
    if pending:
        start = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 8 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - start, 1), flush=True)
    write_json(DATA / "manifest.json", {p.name: file_hash(p) for _, _, _, p in tasks})


def evaluate():
    assert read_json(DATA / "receipt.json") == identity()
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for item, _, _, path in jobs():
        assert file_hash(path) == manifest[path.name]
        row = read_json(path)
        assert (row["seed"], row["group"]) == item[:2]
        rows.append(row)
    assert len(rows) == len({row["seed"] for row in rows}) == 128
    compare = ladder.physical.design.compare
    cuts = ladder.experiment.check_lock()["threshold"]
    output = {}
    for group in ("regular", "shift"):
        full = [x for x in rows if x["group"].startswith(group)]
        groups = dict(all=full, high=[x for x in full if x["risk"] >= cuts[group]])
        output[group] = {}
        for scope, panel in groups.items():
            true = np.asarray([x["controls"] for x in panel])
            weak = np.asarray([x["weak"] for x in panel])
            peers = np.arange(true.shape[-1])[None] != weak[:, None]
            draws = ladder.experiment.old.bootstrap_indices(np.asarray([x["group"] for x in panel]), 8000, 3529451)
            methods = {}
            for name in ARMS:
                rates = np.asarray([x["selections"][name]["rate"] for x in panel])
                violation = (rates[:, None] + evaluation.EPSILON < .9 * true) & peers[:, None]
                pairs = {key: compare(rates, true[:, i], weak, draws) for i, key in enumerate(evaluation.NAMES)}
                misses = dict(zip(evaluation.NAMES, violation.any(2).sum(0).astype(int).tolist()))
                gate = all(v["relative"]["value"] >= .20 and v["tail"]["value"] >= .30
                           and v["tail"]["ci95"][0] > 0 and v["mean"]["ci95"][0] >= -.02
                           and misses[key] == 0 for key, v in pairs.items())
                protected = sum(source.ranked.ceiling.protected(rate, refs, w)
                                for rate, refs, w in zip(rates, true, weak))
                methods[name] = dict(pairs=pairs, peer_misses=misses, joint_misses=int(violation.any((1, 2)).sum()),
                                     protected=protected, passed=gate)
                ref = min(pairs, key=lambda key: pairs[key]["relative"]["value"])
                print(group, scope, name, ref, round(100 * pairs[ref]["relative"]["value"], 3),
                      methods[name]["joint_misses"], flush=True)
            output[group][scope] = dict(n=len(panel), methods=methods)
    write_json(ROOT / "results.json", dict(source=identity(), manifest=file_hash(DATA / "manifest.json"),
                                           results=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "smoke":
        ladder.experiment.init(args.upstream)
        for job in list(jobs())[::64]:
            result = trial((*job[:-1], None))
            print("smoke", result["seed"], [(t["branch"], t.get("accepted")) for t in result["trace"]],
                  {name: row["rate"] for name, row in result["selections"].items()}, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
