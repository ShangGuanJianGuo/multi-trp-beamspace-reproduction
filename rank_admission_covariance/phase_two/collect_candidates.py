"""Collect fixed-observation rank candidates and separate offline pilot scores."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from decision_inputs import FEATURE_NAMES, PHASE_ONE, make_observation, phy, verify_moments
from run_phase_one import acquisition_resources
from upstream_inputs import execute, make_inputs, open_reference


ROOT = Path(__file__).resolve().parent
LOCKED_RECOVERY = PHASE_ONE / "recovery" / "recovery_model.pt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def list_seeds(protocol, split):
    return [(seed, layout) for layout, (start, stop) in protocol["seeds"][split].items() for seed in range(start, stop)]


def phase_one_protocol(protocol):
    filename = (ROOT / protocol["phase_one"]).resolve()
    evidence = read_json(PHASE_ONE / "phase_one_results.json")
    fitted = read_json(PHASE_ONE / "recovery" / "recovery_manifest.json")
    chosen = file_hash(LOCKED_RECOVERY)
    assert protocol["feedback_format"] == "2+2"
    assert evidence["protocol_sha256"] == file_hash(filename) == fitted["protocol_sha256"]
    assert evidence["checkpoint_sha256"] == chosen == fitted["sha256"]["recovery_model.pt"]
    # Refuse to mix a differently implemented Phase 1 with its evidence.
    for name, digest in evidence["source_sha256"].items():
        parent = (PHASE_ONE / name, PHASE_ONE.parent / name, PHASE_ONE / "recovery" / name)
        if not any(p.is_file() and file_hash(p) == digest for p in parent):
            raise ValueError(f"Phase 1 evidence does not match {name}")
    a = [seed for split in protocol["seeds"] for seed, _ in list_seeds(protocol, split)]
    config = read_json(filename)
    b = {seed for split in config["seeds"] for seed, _ in list_seeds(config, split)}
    if len(a) != len(set(a)) or set(a) & b:
        raise ValueError("The new study must use disjoint scene seeds.")
    return config


def online_for(inputs, config, upstream, recoverer):
    result = execute(inputs, upstream, recoverer)
    online = phy.closed_history_cpi(inputs, result, upstream, config)
    ledger, reserved = acquisition_resources(upstream, inputs, config)
    available = phy.dl_availability(config, reserved)
    history_power = (np.abs(inputs.history)**2).sum(axis=(0, 3, 4, 5))
    service_history_gain = (online.roles * history_power).sum(axis=1)
    service_density = result.stage2.plan.feedback_masks.mean(axis=(-2, -1)).sum(axis=1) / online.roles.sum(axis=1)
    observation, candidate_beams = make_observation(
        online, available, service_density, service_history_gain, config["execution"]["precoder_iterations"])
    return observation, candidate_beams, online, ledger, available


def offline_scores(rays, beams, online, available, receiver_noise, config):
    """All 16 counterfactual outcomes, scored off line using common pilot draws."""
    quota = phy.model.beam_power_quotas(online.roles)
    physical = phy.model.power_project(beams.astype(np.complex64).astype(np.complex128), quota)
    np.testing.assert_allclose((np.abs(physical)**2).sum(axis=-2),
                               np.broadcast_to(quota, physical.shape[:2] + quota.shape[1:]), atol=1e-11)
    if quota.sum(axis=-1).max() > 1 + 1e-12:
        raise ValueError("An offline candidate exceeds per-TRP power.")
    _, groups = phy.grids(config)
    dat = np.moveaxis(rays.data, -1, 1)
    fields = phy.beam_fields(phy.flat_channel(dat)[:, :, None], physical[groups])
    noise = receiver_noise[:, :, None] * phy.ACTIVE[None, None, :, None, None, :]
    noise = noise.reshape(*noise.shape[:-2], phy.RX, phy.USERS, phy.RX).swapaxes(-3, -2)
    own, interference = phy.desired_and_interference(fields)
    demod = phy.estimate_combiners(fields + noise, phy.model.PATTERNS, config["observations"]["dmrs_repetitions_per_layer"])
    raw_rb = phy.fixed_receiver_rate(own, interference, demod).mean(axis=0)
    eff_rb = raw_rb * available[..., None]
    return (np.array([raw_rb[block].mean(axis=0) for block in online.blocks]),
            np.array([eff_rb[block].mean(axis=0) for block in online.blocks]))


def wire_digest(report):
    contiguous = b"".join(bytes(edge) + packet for edge, packet in sorted(report.items()))
    return sha256(contiguous).hexdigest()


def collect_one(seed, layout, config, upstream, recoverer):
    inputs = make_inputs(seed, layout, config, upstream, include_data=True)
    obs, beams, online, ledger, available = online_for(inputs, config, upstream, recoverer)
    actual_raw, actual_eff = offline_scores(inputs.rays, beams, online, available, phy.receiver_noise(seed, config), config)
    packets = online.packets["2+2"]
    assert all(len(packet) == 5 for packet in packets.values())
    block_count = len(online.blocks)
    payload = sum(8 * len(packet) for packet in packets.values())
    assert payload == 40 * online.accepted.sum() * block_count
    return dict(seed=np.array(seed), layout=np.array(layout), weak=np.array(obs.weak), anchor=obs.anchor,
                nominal=obs.nominal, features=obs.features, sigma_paired=obs.sigma_paired,
                sigma_independent=obs.sigma_independent, actual_raw=actual_raw, actual_eff=actual_eff,
                cpi_bits=np.array(payload), accepted_edges=online.accepted, roles=online.roles,
                cpi_digest=np.array(wire_digest(packets)),
                archived_source_bits=np.array(ledger["archive_csi_payload_bits_per_update"]),
                service_source_bits=np.array(ledger["service_csi_payload_bits"] + ledger["service_csi_scale_bits"]))


def audit_before_collection(config, upstream, recoverer):
    truth = read_json(PHASE_ONE / "phase_one_results.json")
    sample = [next(row for row in truth["rows"] if row["layout"] == name) for name in ("uniform", "central")]
    replay_error = {}
    for frozen in sample:
        seed, layout = frozen["seed"], frozen["layout"]
        redo = collect_one(seed, layout, config, upstream, recoverer)
        ref = frozen["stages"]["recovered_tx_pilot_rx"]["2+2"]
        np.testing.assert_array_equal(redo["anchor"], ref["actions"])
        assert int(redo["weak"]) == frozen["weak_user"]
        assert int(redo["cpi_bits"]) == ref["resources"]["cpi_bits"]
        expected = {tuple(map(int, edge.split(","))): bytes.fromhex(value)
                    for edge, value in frozen["cpi_payload"]["2+2"].items()}
        assert str(redo["cpi_digest"]) == wire_digest(expected)
        index = np.arange(len(redo["anchor"]))
        y = redo["actual_eff"][index, redo["anchor"]].mean(axis=0)
        y0 = redo["actual_raw"][index, redo["anchor"]].mean(axis=0)
        np.testing.assert_allclose(y, ref["dl_effective"], rtol=0, atol=2e-10)
        np.testing.assert_allclose(y0, ref["raw"], rtol=0, atol=2e-10)
        replay_error[str(seed)] = float(np.max(np.abs(y - ref["dl_effective"])))

    # A hidden current-channel change must affect offline grading without
    # changing any feature that can enter the new admission policy.
    seed = sample[0]["seed"]
    inputs = make_inputs(seed, sample[0]["layout"], config, upstream, include_data=True)
    first, beams, online, _, availability = online_for(inputs, config, upstream, recoverer)
    altered = inputs.pilots.copy()
    altered[~online.roles] *= -1j
    hidden = online.roles[..., None, None, None]
    new_rays = replace(inputs.rays,
                       acquisition=np.where(hidden, inputs.rays.acquisition, -1j * inputs.rays.acquisition),
                       data=np.where(hidden[None], inputs.rays.data, -1j * inputs.rays.data))
    changed, b2, o2, _, av2 = online_for(replace(inputs, pilots=altered, rays=new_rays), config, upstream, recoverer)
    for attr in ("nominal", "features", "sigma_paired", "sigma_independent", "anchor"):
        np.testing.assert_array_equal(getattr(first, attr), getattr(changed, attr))
    np.testing.assert_array_equal(beams, b2)
    assert online.packets["2+2"] == o2.packets["2+2"] and first.weak == changed.weak
    noise = phy.receiver_noise(seed, config)
    old = offline_scores(inputs.rays, beams, online, availability, noise, config)[1]
    new = offline_scores(new_rays, b2, o2, av2, noise, config)[1]
    delta = float(np.max(np.abs(new - old)))
    assert delta > 1e-6
    return dict(phase_one_replay_max_abs=replay_error, observable_recomputed_unchanged=True, offline_change=delta,
                moments=verify_moments())


def filename_for(folder, split, layout, seed):
    return folder / split / f"{seed}_{layout}.npz"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


_STATE = None


def initialize(root, protocol, config):
    global _STATE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    upstream = open_reference(root, config)
    model = upstream.recovery.LongTermConditionedRecoverer.load_checkpoint(LOCKED_RECOVERY, "cpu").eval()
    shift = {**config, "geometry": {**config["geometry"], **protocol["shift"]}}
    _STATE = (config, shift, upstream, model)


def one_job(spec):
    path, split, seed, layout = spec
    config, shift, upstream, model = _STATE
    row = collect_one(seed, layout, shift if split == "shift" else config, upstream, model)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **row)
    tmp.replace(path)
    return seed


def inputs_receipt(protocol_path):
    deps = {"method_protocol": protocol_path, "collector": ROOT / "collect_candidates.py",
            "causal_features": ROOT / "decision_inputs.py", "recovery": LOCKED_RECOVERY,
            "phase_one_results": PHASE_ONE / "phase_one_results.json", "phase_one_protocol": PHASE_ONE / "protocol.json"}
    return dict(source_sha256={name: file_hash(p) for name, p in deps.items()}, torch=str(torch.__version__),
                numpy=np.__version__, feature_names=list(FEATURE_NAMES))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    cli.add_argument("--bank", type=Path, default=ROOT / "candidate_bank")
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    protocol = read_json(args.protocol)
    config = phase_one_protocol(protocol)
    initialize(args.upstream, protocol, config)
    if args.check_only:
        print(json.dumps(audit_before_collection(config, *_STATE[2:]), indent=2))
        return
    args.bank.mkdir(parents=True, exist_ok=True)
    path = args.bank / "receipt.json"
    identity = inputs_receipt(args.protocol)
    if path.exists():
        existing = read_json(path)
        if existing["inputs"] != identity:
            raise ValueError("Candidate-bank inputs changed. Use a distinct output directory.")
        audit = existing["checks"]
    else:
        audit = audit_before_collection(config, *_STATE[2:])
        write_json(path, {"inputs": identity, "checks": audit})
    print(json.dumps(audit), flush=True)
    tasks, files = [], {}
    completed = 0
    for split in protocol["seeds"]:
        (args.bank / split).mkdir(exist_ok=True)
        files[split] = []
        for seed, layout in list_seeds(protocol, split):
            one = filename_for(args.bank, split, layout, seed)
            files[split].append(one)
            if one.exists():
                completed += 1
            else:
                tasks.append((one, split, seed, layout))
    n = completed + len(tasks)
    print(f"{completed} existing, {len(tasks)} pending", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.upstream, protocol, config)) as pool:
        for seed in pool.map(one_job, tasks, chunksize=1):
            completed += 1
            if completed == 1 or completed % 16 == 0 or completed == n:
                print(f"{completed}/{n} last={seed} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    manifest = dict(counts={kind: len(items) for kind, items in files.items()},
                    evidence_sha256={str(p.relative_to(args.bank)).replace("\\", "/"): file_hash(p)
                                     for group in files.values() for p in group},
                    receipt_sha256=file_hash(path), seconds=time.perf_counter() - start)
    write_json(args.bank / "manifest.json", manifest)
    print(f"Candidate bank complete: {n} scenes", flush=True)


if __name__ == "__main__":
    main()
