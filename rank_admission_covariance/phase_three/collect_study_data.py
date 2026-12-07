"""Build fixed-beam observations for development and collect sealed new scenarios."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from limited_precoding import (CandidateSolver, PHASE_TWO, PROBE, ROOT, feedback_record, full_forecasts,
                               phy, prepare, projected_nominal)
from collect_candidates import (LOCKED_RECOVERY, PHASE_ONE, file_hash, filename_for, inputs_receipt, list_seeds,
                                offline_scores, phase_one_protocol, read_json, write_json)
from upstream_inputs import open_reference


PROTOCOL = ROOT / "protocol.json"
OLD_PROTOCOL = PHASE_TWO / "protocol.json"
OLD_BANK = PHASE_TWO / "candidate_bank"
FIT = ROOT / "locked_policy.json"
SOURCE_FILES = (
    ROOT / "limited_precoding.py", Path(__file__), ROOT / "limited_admission.py", ROOT / "run_study.py",
    PHASE_TWO / "collect_candidates.py", PHASE_TWO / "decision_inputs.py",
    PHASE_TWO / "admission_policy.py", PHASE_TWO / "run_method_study.py",
    PHASE_ONE / "phase_one_geometry.py", PHASE_ONE / "upstream_inputs.py",
    PHASE_ONE / "rank_execution.py", PHASE_ONE / "run_phase_one.py",
    ROOT.parent / "run_experiment.py", ROOT.parent / "run_single_report.py",
)


def source_hashes():
    return {str(path.relative_to(ROOT.parent)).replace("\\", "/"): file_hash(path) for path in SOURCE_FILES}


def contracts():
    protocol = read_json(PROTOCOL)
    parent = read_json(OLD_PROTOCOL)
    if read_json(OLD_BANK / "receipt.json")["inputs"] != inputs_receipt(OLD_PROTOCOL):
        raise ValueError("Phase 2 bank no longer matches its frozen inputs.")
    frame = phase_one_protocol(protocol)
    old_seeds = {s for name in parent["seeds"] for s, _ in list_seeds(parent, name)}
    new_seeds = {s for name in protocol["seeds"] for s, _ in list_seeds(protocol, name)}
    if old_seeds & new_seeds:
        raise ValueError("Confirmation must use new seeds.")
    return protocol, parent, frame


def common_identity(frame):
    return dict(phase_one_sha256=file_hash(PHASE_ONE / "protocol.json"),
                parent_bank_sha256=file_hash(OLD_BANK / "manifest.json"),
                recovery_sha256=file_hash(LOCKED_RECOVERY),
                protocol_sha256=file_hash(PROTOCOL), upstream_commit=frame["upstream_commit"],
                numpy=np.__version__, torch=str(torch.__version__))


def lock_identity(frame):
    return dict(**common_identity(frame), source_sha256=source_hashes())


def probe_identity(frame):
    # This auxiliary table does not depend on policy tuning or any new labels.
    return dict(**common_identity(frame), precoding_sha256=file_hash(ROOT / "limited_precoding.py"))


def load_upstream(reference, frame):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    upstream = open_reference(reference, frame)
    recoverer = upstream.recovery.LongTermConditionedRecoverer.load_checkpoint(LOCKED_RECOVERY, "cpu").eval()
    return upstream, recoverer


def fixed_beam_row(context, probe):
    estimate = projected_nominal(context, probe)
    return dict(projected=estimate, **feedback_record(context))


def collect_probe(seed, layout, frame, upstream, recoverer):
    context, _ = prepare(seed, layout, frame, upstream, recoverer, include_data=False)
    bands = np.arange(len(context.blocks))
    probe = CandidateSolver(context).solve(bands, np.full(len(bands), PROBE))
    return fixed_beam_row(context, probe)


def collect_full(seed, layout, frame, upstream, recoverer):
    context, inputs = prepare(seed, layout, frame, upstream, recoverer, include_data=True)
    nominal, features, beams = full_forecasts(context)
    raw, effective = offline_scores(inputs.rays, beams, context.online, context.availability,
                                    phy.receiver_noise(seed, frame), frame)
    return dict(nominal=nominal, features=features, actual_raw=raw, actual_eff=effective,
                **fixed_beam_row(context, beams[:, PROBE]))


_STATE = None


def initialize(reference, frame, shift):
    global _STATE
    shifted = {**frame, "geometry": {**frame["geometry"], **shift}}
    _STATE = frame, shifted, *load_upstream(reference, frame)


def one_job(spec):
    stage, path, split, seed, layout = spec
    frame, shifted, upstream, recoverer = _STATE
    handler = collect_probe if stage == "development" else collect_full
    row = handler(seed, layout, shifted if split == "shift" else frame, upstream, recoverer)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, seed=np.array(seed), layout=np.array(layout), **row)
    tmp.replace(path)
    return seed


def manifest_for(bank, planned, receipt):
    return dict(input_sha256=file_hash(receipt),
                counts={name: len(paths) for name, paths in planned.items()},
                files_sha256={str(p.relative_to(bank)).replace("\\", "/"): file_hash(p)
                              for paths in planned.values() for p in paths})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("development", "confirm"), required=True)
    cli.add_argument("--upstream", required=True, type=Path)
    cli.add_argument("--workers", default=4, type=int)
    args = cli.parse_args()
    protocol, parent, frame = contracts()
    if args.stage == "development":
        ranges, splits = parent, ("train", "validation")
        identity = probe_identity(frame)
        bank = ROOT / "development_observations"
    else:
        fitted = read_json(FIT)
        if fitted["inputs"] != lock_identity(frame):
            raise ValueError("Policy sources and configuration must match the validation lock.")
        ranges, splits = protocol, tuple(protocol["seeds"])
        identity = dict(**fitted["inputs"], lock_sha256=file_hash(FIT))
        bank = ROOT / "confirmation_scenarios"
    bank.mkdir(parents=True, exist_ok=True)
    receipt = bank / "receipt.json"
    if receipt.exists():
        if read_json(receipt) != identity:
            raise ValueError("The existing scenario bank belongs to a different study.")
    else:
        write_json(receipt, identity)
    planned = {}
    jobs = []
    for split in splits:
        folder = bank / split
        folder.mkdir(exist_ok=True)
        planned[split] = []
        for seed, layout in list_seeds(ranges, split):
            path = filename_for(bank, split, layout, seed)
            planned[split].append(path)
            if not path.exists():
                jobs.append((args.stage, path, split, seed, layout))
    total = sum(map(len, planned.values()))
    start = perf_counter()
    print(f"{total - len(jobs)}/{total} already collected", flush=True)
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.upstream, frame, protocol["shift"])) as pool:
            for count, seed in enumerate(pool.map(one_job, jobs, chunksize=1), start=1):
                if count == 1 or count % 32 == 0 or count == len(jobs):
                    print(f"{count}/{len(jobs)} last={seed} elapsed={perf_counter()-start:.1f}s", flush=True)
    manifest = manifest_for(bank, planned, receipt)
    write_json(bank / "manifest.json", manifest)
    print(f"Collected all {total} scenarios in {perf_counter()-start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
