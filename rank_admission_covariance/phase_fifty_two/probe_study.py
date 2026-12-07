"""Replay the locked windows with the victim-directed residual pilot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase_fifty_one"))
import targeted_guard as targeted
from anchor_replay import sparse_incumbents
from probe_design import encoded_observation, shadow_controls, target_basis
from projected_csi import transmit
from study import file_hash, read_json, write_json

source = targeted.source
parent = targeted.parent
ladder = targeted.ladder
evaluation = targeted.evaluation
DATA = ROOT / "development"
OPTIONS = ("raw", "targeted_reserve", "startup", "sparse")


def identity():
    return dict(parent=targeted.identity(), manifest=file_hash(targeted.DATA / "manifest.json"),
                source=file_hash(Path(__file__)), measure=file_hash(ROOT / "probe_design.py"),
                protocol=file_hash(ROOT / "protocol.json"))


def bank_from_observation(case, forecasts, prefix, controls):
    bank = source.prior.waveform_library(case, forecasts)
    model, wire, pack, waves, rank, _ = bank
    coordinates = np.stack([ladder.coordinates(w, case.modes) for w in waves])
    evaluated = source.earlier.evaluate_rates(coordinates, model, case.ctx)
    share = 6 * case.post / 8
    original = dict(energy=ladder.energy(waves), cap=case.cap, weak=case.ctx.weak, share=share)
    selected = [source.select(original, (evaluated, prefix, ref))[0]
                for ref in (controls[:, 2:3], controls)]
    bands = np.arange(len(case.ctx.blocks))
    packed, labels = [], []
    for choice in selected:
        choice = np.zeros_like(bands) if choice is None else choice
        anchor = coordinates[choice, bands]
        tuned = source.improve(anchor, model, case.cap, share, case.ctx.weak)
        wave = transmit(tuned, case.modes)
        packed.append(ladder.compact_coefficients(wave, case.modes).astype("<c8"))
        labels.append(rank[choice, bands])
    extra = ladder.physical_wave(np.stack(packed), wire, case.cap)
    more = source.earlier.evaluate_rates(np.stack([ladder.coordinates(w, case.modes) for w in extra]),
                                        model, case.ctx)
    bank = (model, wire, np.concatenate((pack, packed)), np.concatenate((waves, extra)),
            np.concatenate((rank, labels)), bank[-1])
    ladder.previous.check_waves(bank[3], bank[4], case.ctx)
    table = np.concatenate((evaluated, more), axis=1)
    return bank, table, dict(energy=ladder.energy(bank[3]), cap=case.cap, share=share, weak=case.ctx.weak)


def forecast_margins(forecasts, refs, weak, model):
    users = forecasts.shape[-1]
    peers = np.arange(users) != weak
    margins = evaluation.margins(forecasts, refs, peers)
    nominal = margins.min(1)
    uncertainty = np.ptp(margins, axis=1)
    weak_score = forecasts[..., weak].min(1)
    reference = np.r_[.9 * refs.max((0, 1))[peers], refs.mean(-1).max()]
    features = np.stack((np.ones(nominal.shape), nominal / 2, uncertainty / 2,
                         np.broadcast_to(reference / 10, nominal.shape),
                         np.broadcast_to(weak_score[:, None] / 10, nominal.shape)), axis=-1)
    corrected = evaluation.estimated(dict(predicted=nominal, features=features), model)
    return nominal, corrected, weak_score


def optimize_candidate(case, bank, table, prefix, frame, floors):
    choice, status, _ = source.select(frame, (table, prefix, floors))
    if choice is None:
        return None
    model = bank[0]
    wave, rank = source.power.fields(case, bank, choice)
    selected = table[:, choice, np.arange(len(choice))]
    nominal = prefix + frame["share"] * selected.mean(1)
    optimized, _, steps = parent.previous.optimize(case, model, wave, rank, nominal, floors)
    share = np.full(model[0].shape[:2], frame["share"])
    response = parent.previous.model_rate
    predicted = nominal + response(model, share, optimized) - response(model, share, wave)
    return dict(predicted=predicted, choice=choice, wave=optimized, rank=rank, steps=steps, status=status)


def ordinary_candidate(case, model, wave, prefix):
    coordinates = ladder.coordinates(wave, case.modes)
    forecast = source.earlier.evaluate_rates(coordinates[None], model, case.ctx)[:, 0].mean(1)
    predicted = prefix + (6 * case.post / 8) * forecast
    rank = np.full((len(case.ctx.blocks), ladder.phy.USERS), 2, dtype=np.uint8)
    return dict(predicted=predicted, choice=None, wave=coordinates, rank=rank, steps=0, status=None)


def produce(observed, forecast, prefix, refs, victim, model, reserve):
    bank, table, frame = bank_from_observation(observed, forecast, prefix, refs)
    raw = optimize_candidate(observed, bank, table, prefix, frame, refs)
    start = ordinary_candidate(observed, bank[0], observed.ref, prefix)
    sparse = ordinary_candidate(observed, bank[0], observed.incumbents[-1], prefix)
    weak = observed.ctx.weak
    anchor = sparse if raw is None else raw
    nominal, corrected, _ = forecast_margins(anchor["predicted"][None], refs, weak, model)
    by_peer = np.maximum(nominal[0] - corrected[0], 0)
    threatened = int(np.count_nonzero(np.arange(victim) != weak))
    by_peer[threatened] += reserve[0]
    tight = targeted.protection_targets(refs, weak, by_peer[:-1], by_peer[-1])
    guarded = optimize_candidate(observed, bank, table, prefix, frame, tight)
    return bank, (raw, guarded, start, sparse)


def selection(proposals, refs, weak, model, reserve):
    options = np.flatnonzero([proposal is not None for proposal in proposals])
    forecasts = np.asarray([proposals[i]["predicted"] for i in options])
    nominal, corrected, score = forecast_margins(forecasts, refs, weak, model)
    margin = np.full(nominal.shape[-1], reserve[0])
    margin[-1] = reserve[1]
    picks = dict(
        unreserved_wmmse=0 if proposals[0] is not None else 3,
        nominal_guard=int(options[evaluation.choose(nominal, score)]),
        paired_fit=int(options[evaluation.choose(corrected, score)]),
        paired_reserved=int(options[evaluation.choose(corrected - margin, score)]),
    )
    return options, picks


def measure(case, bank, proposal):
    choice = proposal["choice"]
    if choice is None or proposal["steps"]:
        rate, bits, _ = source.power.transmit_power(case, proposal["wave"], proposal["rank"], bank[1])
    else:
        rate, bits, _ = source.prior.groups.score(case, bank[1], bank[2], bank[4], choice)
    return dict(rate=rate.tolist(), forecast=proposal["predicted"].tolist(), bits=bits,
                status=proposal["status"], steps=proposal["steps"])


def validate_original(case, archive, raw, ledger):
    original = source.observed(case, archive)
    modal, _ = source.history.four.predict(original, ladder)
    modeled = shadow_controls(original, case.modes, case.history, archive, modal, int(ledger["pilot"]))
    np.testing.assert_allclose(modeled, raw["forecast_refs"], rtol=0, atol=5e-7)


def trial(job):
    item, raw, model, reserve, path, verify = job
    case = ladder.setup((*item[:4], None))
    archive = source.prior.extended_archive(case)
    original = source.observed(case, archive)
    with np.load(item[-1], allow_pickle=False) as f:
        pilot, feedback, basis, wire = [int(f[k]) for k in ("pilot", "feedback", "basis", "fronthaul")]
        if verify:
            validate_original(case, archive, raw, f)
    started = perf_counter()
    victim, modes, basis_packet = target_basis(original, archive)
    observed = encoded_observation(original, modes, case.sampled, len(basis_packet) * 8)
    assert sum(report.pilot_re for report in observed.messages) == pilot <= 24
    assert sum(len(report.payload) * 8 for report in observed.messages) == feedback == 14656
    assert sum(report.basis_bits for report in observed.messages) == basis == 240
    assert all((r.acquired, r.delivered) == (0, 2) for r in observed.messages)
    observed.incumbents = sparse_incumbents(observed, archive)
    physical = SimpleNamespace(**{
        **vars(case), "modes": modes, "halves": observed.halves, "messages": observed.messages,
    })
    forecast, _ = source.history.four.predict(observed, ladder)
    prefix, _ = source.ranked.reference_forecasts(observed, forecast)
    refs = shadow_controls(observed, case.modes, case.history, archive, forecast, pilot)
    bank, proposals = produce(observed, forecast, prefix, refs, victim, model, reserve)
    weak = observed.ctx.weak
    options, picks = selection(proposals, refs, weak, model, reserve)
    duration = perf_counter() - started

    actual = {int(i): measure(physical, bank, proposals[i]) for i in options}
    assert all(entry["bits"] <= wire for entry in actual.values())
    controls = np.asarray(raw["controls"])
    actual_rates = np.asarray([actual[i]["rate"] for i in options])
    peers = np.arange(actual_rates.shape[-1]) != weak
    guard = evaluation.margins(actual_rates, controls, peers)
    picks["frontier_truth"] = int(options[evaluation.choose(guard, actual_rates[:, weak])])
    decisions = {
        arm: dict(option=option, rate=actual[option]["rate"],
                  protected=bool((guard[np.flatnonzero(options == option).item()] >= -evaluation.EPSILON).all()))
        for arm, option in picks.items()
    }
    row = dict(seed=raw["seed"], group=raw["group"], risk=raw["risk"], weak=weak, victim=victim,
               controls=controls.tolist(), decisions=decisions, measured=actual, wall=duration,
               modes_changed=sum(int((abs(np.sum(a.conj() * b, axis=1)) < 1 - 1e-9).sum())
                                 for a, b in zip(case.modes, modes)),
               budget=dict(pilot=pilot, feedback=feedback, basis=basis, wire=wire),
               admissible=int((guard >= -evaluation.EPSILON).all(1).sum()))
    if path is not None:
        write_json(path, row)
    return row


def jobs(verify=False):
    original = targeted.jobs(verify)
    return [(item, raw, model, reserve, None if verify else DATA / f"{item[0]}.json", verify)
            for item, raw, model, reserve, _, _ in original]


def collect(upstream, workers):
    DATA.mkdir(exist_ok=True)
    proof = identity()
    stamp = DATA / "receipt.json"
    if stamp.exists() and read_json(stamp) != proof:
        raise ValueError("The directed pilot study differs from its reservation.")
    write_json(stamp, proof)
    all_jobs = jobs()
    pending = [job for job in all_jobs if not job[-2].exists()]
    if pending:
        started = perf_counter()
        with ProcessPoolExecutor(workers, initializer=ladder.experiment.init, initargs=(upstream,)) as pool:
            for i, row in enumerate(pool.map(trial, pending), 1):
                if i == 1 or i % 16 == 0 or i == len(pending):
                    print(i, len(pending), row["seed"], round(perf_counter() - started, 1), flush=True)
    write_json(DATA / "manifest.json", {job[-2].name: file_hash(job[-2]) for job in all_jobs})


def evaluate():
    proof = identity()
    assert read_json(DATA / "receipt.json") == proof
    manifest = read_json(DATA / "manifest.json")
    rows = []
    for item, _, _, _, path, _ in jobs():
        assert manifest[path.name] == file_hash(path)
        row = read_json(path)
        assert (row["seed"], row["group"]) == item[:2]
        rows.append(row)
    assert len({r["seed"] for r in rows}) == len(rows) == 128
    write_json(ROOT / "results.json", dict(source=proof, manifest=file_hash(DATA / "manifest.json"),
                                          options=OPTIONS, results=evaluation.summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "collect", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "smoke":
        with ProcessPoolExecutor(2, initializer=ladder.experiment.init, initargs=(args.upstream,)) as pool:
            for row in pool.map(trial, jobs(verify=True)):
                compact = {key: row[key] for key in ("seed", "victim", "modes_changed", "budget", "admissible")}
                print(compact, flush=True)
    elif args.action == "collect":
        collect(args.upstream, args.workers)
    else:
        evaluate()
