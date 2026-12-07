"""Run the pinned CSI pipeline and matched Rank 1/2 resource-accounted comparisons."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from upstream_inputs import execute, identity, make_inputs, open_reference, read_protocol, seeds
import rank_execution as phy


ROOT = Path(__file__).resolve().parent
METHODS = (*phy.FORMATS, "rank1", "rank2", "service_only")
STAGES = ("ideal_tx_ideal_rx", "recovered_tx_ideal_rx", "recovered_tx_pilot_rx")
COMPARISONS = (("2+2", "4+0"), ("joint", "2+2"), ("2+2", "rank1"), ("2+2", "rank2"),
               ("2+2", "service_only"))


def acquisition_resources(upstream, inputs, protocol):
    grid = protocol["grid"]
    plan = inputs.plan
    profiles = {int(res.resource_id): res for res in upstream.stage1_profiles.NR_CSIRS_PROFILE_BANK}
    csi_rs_re = np.zeros(grid["rbs"], dtype=int)
    for v, l in np.argwhere(plan.candidate_mask):
        profile_id = int(plan.stage1.profile_ids[v, l])
        resource = upstream.stage1_profiles.materialize_nr_csirs_resource(
            profiles[profile_id], num_rb=grid["rbs"], num_ports=grid["tx"], num_rx_ant=grid["rx"],
            scs_hz=grid["subcarrier_spacing_hz"], num_ofdm_symbols=grid["symbols_per_slot"],
        )
        plan_re = plan.stage1.profile_meta[v][l]["dl_pilot_re_count_per_occasion"]
        if resource.re_count_per_occasion != plan_re or not np.array_equal(resource.logical_mask, plan.stage1.pilot_masks[v, l]):
            raise AssertionError("Resource ledger disagrees with the committed pilot plan.")
        csi_rs_re += np.bincount(resource.re_positions[:, 1], minlength=grid["rbs"])
    memory_re = grid["trps"] * grid["tx"] * protocol["observations"]["archive_pilot_repetitions_per_port"]
    historical_re = np.full_like(csi_rs_re, memory_re)
    numerator = int(np.count_nonzero(plan.stage2.feedback_masks))
    service_count = int(plan.stage2.sparse_role.sum())
    bits = upstream.method.stage2.quantization_bits_per_real
    archive_bits = protocol["observations"]["archive_bits_per_real"]
    edges = int(plan.candidate_mask.sum())
    # Shapes and masks are derivable from the committed history and indices.
    desc = dict(csi_rs_re_per_rb=csi_rs_re.tolist(), archive_re_per_rb=historical_re.tolist(),
                service_csi_payload_bits=2 * bits * numerator,
                service_csi_scale_bits=32 * service_count, service_csi_complex_entries=numerator,
                archive_csi_payload_bits_per_update=edges * (2 * archive_bits * grid["rx"] * grid["tx"] * grid["rbs"] + 32),
                role_bits=2 * edges, csi_rs_profile_bits=16 * edges,
                sparse_density_bits=int(np.ceil(np.log2(len(upstream.method.stage2.density_levels)))) * service_count,
                basis_bits=0, basis_rule="deterministic from the same archived quantized CSI at UE and coordinator")
    if np.max(plan.stage1.profile_ids) >= 2**16:
        raise AssertionError("A profile ID does not fit its declared control field.")
    return desc, csi_rs_re + historical_re


def method_budget(actions, roles, online, fmt, protocol):
    grid = protocol["grid"]
    ranks = phy.model.PATTERNS[actions]
    streams_by_trp = ranks @ roles.astype(int)
    _, group = phy.grids(protocol)
    dmrs_re = protocol["observations"]["dmrs_repetitions_per_layer"] * ranks.sum(axis=-1)[group]
    cpi_bits = 0 if fmt == "service_only" else sum(len(message) * 8 for message in online.packets[fmt].values())
    if fmt != "service_only" and cpi_bits != 40 * len(online.blocks) * online.accepted.sum():
        raise AssertionError("Wrong CPI source budget.")
    rank_bits = grid["users"] * grid["subbands"]
    return dict(cpi_bits=int(cpi_bits), format_bits=0, rank_map_dl_bits=rank_bits,
                dl_dmrs_re_per_rb_per_slot=dmrs_re.tolist(),
                coordinator_to_trp_beam_bits=int(64 * grid["tx"] * streams_by_trp.sum()),
                coordinator_to_trp_rank_bits=grid["trps"] * rank_bits)


def rank1_original(inputs, result, protocol, upstream):
    scale = protocol["observations"]["csi_scale"]
    h = inputs.rays.data[0] * scale
    r = upstream.driver.score_single_method(h, result, upstream.noise_power, upstream.method, upstream.raw["evaluation"])
    beams, q = result.stage3.beams, result.stage3.receive_combiners
    power = upstream.raw["evaluation"]["user_power"] / result.stage2.plan.sparse_role.sum(axis=1)
    fields = np.einsum("vlnmb,klmb,k->bvkn", h.astype(complex), beams.astype(complex), np.sqrt(power), optimize=True)
    projection = np.einsum("vnb,bvkn->bvk", q.conj(), fields)
    selected = np.abs(projection)**2
    own = np.diagonal(selected, axis1=-2, axis2=-1)
    background = np.einsum("bvk,vk->bv", selected, phy.model.NONDESIRED) + upstream.noise_power
    reproduced = np.log2(1 + own / background).mean(axis=0)
    np.testing.assert_allclose(reproduced, r["raw_se_bps_hz"], rtol=1e-6, atol=2e-6)
    return float(np.max(np.abs(reproduced - r["raw_se_bps_hz"])))


def causal_check(inputs, result, online, available, recoverer, protocol, upstream):
    noise = inputs.pilots.copy()
    noise[~online.roles] *= 1j
    # The closed plan repeats exactly. The perturbation changes non-service
    # current measurements, leaving the serving-link observations unchanged.
    again = upstream.pipeline.plan_interval(inputs.history, inputs.plan.candidate_mask,
                                             upstream.noise_power, inputs.ages_ms)
    np.testing.assert_array_equal(again.stage1.profile_ids, inputs.plan.stage1.profile_ids)
    np.testing.assert_array_equal(again.stage2.sparse_role, inputs.plan.stage2.sparse_role)
    np.testing.assert_array_equal(again.stage2.cpi_role, inputs.plan.stage2.cpi_role)
    service = online.roles[..., None, None, None]
    altered_rays = replace(inputs.rays,
                           acquisition=np.where(service, inputs.rays.acquisition, 1j * inputs.rays.acquisition),
                           data=np.where(service[None], inputs.rays.data, 1j * inputs.rays.data))
    alternate = replace(inputs, rays=altered_rays, pilots=noise, plan=again)
    updated = execute(alternate, upstream, recoverer)
    obs = phy.closed_history_cpi(alternate, updated, upstream, protocol)
    np.testing.assert_array_equal(online.visible, obs.visible)
    np.testing.assert_array_equal(online.bases, obs.bases)
    np.testing.assert_array_equal(online.accepted, obs.accepted)
    if online.packets != obs.packets:
        raise AssertionError("A future observation affected a serialized CPI packet.")
    for edge in np.argwhere(result.stage2.plan.cpi_role):
        v, l = edge
        upstream_gate = upstream.stage3.cpi_gate(result.stage3.cpi_reports[v][l], upstream.method.stage3)
        np.testing.assert_allclose(online.gates[v, l], upstream_gate, atol=1e-12)
    b1, a1 = phy.design_policy(online.visible, online.roles, online.reports["2+2"], online.blocks, available, 4)
    b2, a2 = phy.design_policy(obs.visible, obs.roles, obs.reports["2+2"], obs.blocks, available, 4)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)
    # Same baseline mathematical objective with independent single-subband code.
    b = online.blocks[0]
    center = online.visible[b[len(b)//2]]
    quota = phy.model.beam_power_quotas(online.roles)
    init = phy.model.initial_beams(SimpleNamespace(roles=online.roles, visible=center), quota)
    reference, _ = phy.model.coordinated_beams(SimpleNamespace(roles=online.roles, visible=center),
                                               init, quota, online.reports["2+2"][0], 4)
    np.testing.assert_allclose(b1[0], reference, rtol=2e-9, atol=1e-10)
    before = phy.selected_scores(inputs.rays, b1, a1, online.blocks, online.roles, available, None, protocol, False)
    after = phy.selected_scores(altered_rays, b2, a2, online.blocks, online.roles, available, None, protocol, False)
    scoring_change = np.max(np.abs(np.array(before["ideal_rx"]["raw"]) - after["ideal_rx"]["raw"]))
    return dict(legacy_rank1_max_abs_se=rank1_original(inputs, result, protocol, upstream),
                accepted_edges=int(online.accepted.sum()), closed_history_replayed=True,
                unchanged_after_hidden_pilot_rotation=True, original_gate_equal=True, original_precoder_batch_equal=True,
                hidden_rotation_scoring_change=float(scoring_change))


def evaluate_case(seed, layout, protocol, upstream, recoverer, integration):
    inputs = make_inputs(seed, layout, protocol, upstream, include_data=True)
    result = execute(inputs, upstream, recoverer)
    obs = phy.closed_history_cpi(inputs, result, upstream, protocol)
    ledger, rs_per_rb = acquisition_resources(upstream, inputs, protocol)
    available = phy.dl_availability(protocol, rs_per_rb)
    history_power = (np.abs(inputs.history)**2).sum(axis=(0, 3, 4, 5))
    weak = int(np.argmin((history_power * obs.roles).sum(axis=-1)))
    scale = protocol["observations"]["csi_scale"]
    h_at_acquisition = inputs.rays.acquisition.reshape(result.stage2.recovered_channels.shape) * scale
    observed = result.stage2.plan.feedback_masks > .5
    consistency = float(np.max(np.abs(result.stage2.recovered_channels[observed] - result.stage2.sparse_reports[observed])))
    if consistency > 1e-7:
        raise AssertionError("Recovery did not keep received quantized entries.")
    selected = result.stage2.plan.sparse_role
    errors = (np.abs(result.stage2.recovered_channels[selected] - h_at_acquisition[selected])**2).sum(axis=(1, 2))
    power = (np.abs(h_at_acquisition[selected])**2).sum(axis=(1, 2))
    recovery_nmse = float(np.mean(errors / np.maximum(power, 1e-12)))
    truth_only_service = np.where(obs.roles[..., None, None, None], inputs.rays.acquisition, 0)
    truth_only_service = np.moveaxis(truth_only_service, -1, 0)
    rx_noise = phy.receiver_noise(seed, protocol)
    stages = {phase: {} for phase in STAGES}
    for ideal_tx, visible in ((True, truth_only_service), (False, obs.visible)):
        side_info = {**obs.reports, "service_only": np.zeros_like(obs.reports["2+2"])}
        for fmt, covariance in side_info.items():
            beam, actions = phy.design_policy(visible, obs.roles, covariance, obs.blocks, available,
                                              protocol["execution"]["precoder_iterations"])
            alternatives = {fmt: actions}
            if fmt == "2+2":
                alternatives |= {"rank1": np.zeros_like(actions), "rank2": np.full_like(actions, len(phy.model.PATTERNS)-1)}
            for method, r in alternatives.items():
                scores = phy.selected_scores(inputs.rays, beam, r, obs.blocks, obs.roles, available,
                                             rx_noise, protocol, run_pilots=not ideal_tx)
                extra = dict(actions=r.tolist(), resources=method_budget(r, obs.roles, obs, fmt, protocol))
                stage = STAGES[0] if ideal_tx else STAGES[1]
                stages[stage][method] = {**scores["ideal_rx"], **extra}
                if not ideal_tx:
                    stages[STAGES[2]][method] = {**scores["pilot_rx"], **extra}
    if integration:
        checks = causal_check(inputs, result, obs, available, recoverer, protocol, upstream)
    else:
        checks = {}
    packets = {fmt: {f"{b},{v},{l}": payload.hex() for (b, v, l), payload in mapping.items()}
               for fmt, mapping in obs.packets.items()}
    return dict(seed=seed, layout=layout, weak_user=weak, upstream_history=inputs.plan.history_digest,
                history_ages_ms=inputs.ages_ms.tolist(), recovery_nmse=recovery_nmse, consistency_error=consistency,
                roles=obs.roles.astype(int).tolist(), cpi_role=result.stage2.plan.cpi_role.astype(int).tolist(),
                accepted=obs.accepted.astype(int).tolist(), gates=obs.gates.tolist(),
                cpi_payload=packets, acquisition=ledger, stages=stages, checks=checks)


def summarize(rows, draws):
    rng = np.random.default_rng(752741)
    samples = []
    for layout in sorted(set(r["layout"] for r in rows)):
        indices = np.flatnonzero([r["layout"] == layout for r in rows])
        samples.append(rng.choice(indices, size=(draws, len(indices)), replace=True))
    sampling = np.concatenate(samples, axis=-1)
    weak = np.array([r["weak_user"] for r in rows])
    n = len(weak)

    def interval(delta):
        return dict(mean=float(delta.mean()), ci95=np.quantile(delta[sampling].mean(axis=1), [.025, .975]).tolist(),
                    wins=int((delta > 1e-9).sum()), losses=int((delta < -1e-9).sum()))

    overview = {"stages": {}}
    full = {stage: {method: {metric: np.array([r["stages"][stage][method][metric] for r in rows])
                            for metric in ("raw", "dl_effective")}
                    for method in METHODS} for stage in STAGES}
    for stage, methods in full.items():
        means = {}
        pairs = {}
        for name, values in methods.items():
            weak_rates = values["dl_effective"][np.arange(n), weak]
            means[name] = dict(raw=float(values["raw"].mean()), dl_effective=float(values["dl_effective"].mean()),
                               weak_dl_effective=float(weak_rates.mean()), weak_dl_effective_p05=float(np.quantile(weak_rates, .05)))
        for left, right in COMPARISONS:
            name = left + "__minus__" + right
            pairs[name] = {}
            for metric in ("raw", "dl_effective"):
                differences = full[stage][left][metric] - full[stage][right][metric]
                pairs[name][metric] = interval(differences.mean(axis=-1))
                pairs[name][f"weak_{metric}"] = interval(differences[np.arange(n), weak])
        overview["stages"][stage] = dict(means=means, pairs=pairs)
    overview["stage_changes"] = {
        "service_recovery": {method: interval((full[STAGES[1]][method]["dl_effective"] -
                                               full[STAGES[0]][method]["dl_effective"]).mean(axis=-1)) for method in METHODS},
        "receiver_pilot_estimation": {method: interval((full[STAGES[2]][method]["dl_effective"] -
                                                       full[STAGES[1]][method]["dl_effective"]).mean(axis=-1)) for method in METHODS},
    }
    overhead = [row["acquisition"] for row in rows]
    overview["avg_acquisition"] = {
        key: (float(np.mean([sum(row[key]) for row in overhead])) if key.endswith("_per_rb")
              else float(np.mean([row[key] for row in overhead])))
        for key in overhead[0] if key != "basis_rule"
    }
    overview["avg_policy_resources"] = {}
    for method in METHODS:
        resources = [r["stages"][STAGES[2]][method]["resources"] for r in rows]
        overview["avg_policy_resources"][method] = {
            key: float(np.mean([sum(v[key]) if key.endswith("_per_rb_per_slot") else v[key] for v in resources]))
            for key in resources[0]
        }
    overview["scenes"] = n
    overview["mean_recovery_nmse"] = float(np.mean([r["recovery_nmse"] for r in rows]))
    overview["max_recovery_consistency_error"] = max(r["consistency_error"] for r in rows)
    return overview


_STATE = None


def init_worker(path, protocol, weights, threads):
    global _STATE
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    ref = open_reference(path, protocol)
    recoverer = ref.recovery.LongTermConditionedRecoverer.load_checkpoint(weights, "cpu").eval()
    _STATE = (protocol, ref, recoverer)


def job(row):
    seed, layout, integration = row
    return evaluate_case(seed, layout, *_STATE, integration)


def open_progress(path, identity_record, requested):
    """Recover complete per-scene records after an interrupted process."""
    if not path.exists():
        with path.open("xb") as stream:
            stream.write((json.dumps(identity_record) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
    rows = {}
    with path.open("r+b") as stream:
        first = stream.readline()
        if not first.endswith(b"\n") or json.loads(first) != identity_record:
            raise ValueError("The prior run used different evaluation inputs.")
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A killed writer can leave a partial final record.
                stream.truncate(offset)
                break
            row = json.loads(line)
            key = (row["seed"], row["layout"])
            if key not in requested or key in rows:
                raise ValueError("The prior run contains an unexpected or duplicated seed.")
            rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    parser.add_argument("--recovery", type=Path, default=ROOT / "recovery")
    parser.add_argument("--split", choices=("integration", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    protocol = read_protocol(args.protocol)
    if args.output.exists() or min(args.workers, args.threads) < 1:
        parser.error("Use a new output file and positive thread counts.")
    with (args.recovery / "recovery_manifest.json").open(encoding="utf-8") as stream:
        recovery = json.load(stream)
    model_path = args.recovery / "recovery_model.pt"
    if (recovery["upstream_commit"] != protocol["upstream_commit"]
        or recovery["protocol_sha256"] != identity(args.protocol)
        or recovery["sha256"]["recovery_model.pt"] != identity(model_path)):
        raise ValueError("Recovery weights do not match the intended protocol and upstream version.")
    provenance = tuple(ROOT / name for name in ("run_phase_one.py", "rank_execution.py",
                                                "upstream_inputs.py", "phase_one_geometry.py")) + (
        args.protocol, Path(phy.model.__file__), Path(phy.codec.__file__), model_path)
    sources = {p.name: identity(p) for p in provenance}
    start = time.perf_counter()
    runs = [(seed, layout, args.split == "integration") for seed, layout in seeds(protocol, args.split)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal = args.output.with_suffix(".progress.jsonl")
    receipt = dict(split=args.split, sha256=sources, upstream_commit=protocol["upstream_commit"],
                   threads=args.threads, numpy=np.__version__, torch=str(torch.__version__))
    cases = {row[:2] for row in runs}
    saved = open_progress(journal, receipt, cases)
    pending = [case for case in runs if case[:2] not in saved]
    if saved:
        print(f"resumed {len(saved)}/{len(runs)} verified source-matched records", flush=True)
    initializer = (args.upstream, protocol, model_path, args.threads)
    with journal.open("ab") as stream:
        if args.workers == 1 and pending:
            init_worker(*initializer)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=initializer) as pool:
            items = map(job, pending) if args.workers == 1 else pool.map(job, pending, chunksize=1)
            for row in items:
                stream.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                saved[(row["seed"], row["layout"])] = row
                i = len(saved)
                if i == 1 or i % 8 == 0 or i == len(runs):
                    print(f"{args.split}: {i}/{len(runs)} in {time.perf_counter()-start:.1f}s", flush=True)
    rows = [saved[row[:2]] for row in runs]
    draws = protocol["execution"]["bootstrap_draws"]
    result = dict(split=args.split, protocol=protocol, protocol_sha256=identity(args.protocol),
                  upstream_commit=protocol["upstream_commit"], checkpoint_sha256=identity(model_path),
                  recovery_validation=recovery["validation"], source_sha256=sources,
                  summary=summarize(rows, draws),
                  strata={layout: summarize([r for r in rows if r["layout"] == layout], draws)
                          for layout in sorted({r["layout"] for r in rows})},
                  wall_seconds=time.perf_counter() - start, torch=torch.__version__, numpy=np.__version__, rows=rows)
    partial = args.output.with_suffix(".json.tmp")
    with partial.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
    partial.rename(args.output)
    journal.unlink()
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
