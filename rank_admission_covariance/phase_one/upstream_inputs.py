"""Pinned reference setup and observations for the two-timescale pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from phase_one_geometry import circular_noise, ray_scene


def read_protocol(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    all_seeds = [seed for section in config["seeds"] for seed, _ in seeds(config, section)]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("The scenario splits overlap.")
    grid = config["grid"]
    if (grid["users"], grid["trps"], grid["rx"], grid["tx"]) != (4, 4, 2, 32):
        raise ValueError("The executor is configured for 4 TRPs, 4 UEs, 32 Tx and 2 Rx.")
    if grid["rbs"] % grid["subbands"] or grid["rbs"] < 8:
        raise ValueError("Use evenly sized subbands and enough RBs for recovery.")
    if config["observations"]["archive_bits_per_real"] < 2 or config["observations"]["dmrs_repetitions_per_layer"] < 1:
        raise ValueError("Invalid pilot or history-quantization settings.")
    return config


def seeds(protocol, split):
    return [(seed, layout) for layout, (lo, hi) in protocol["seeds"][split].items() for seed in range(lo, hi)]


def identity(path):
    return sha256(path.read_bytes()).hexdigest()


def open_reference(root, protocol):
    root = root.resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
    if commit != protocol["upstream_commit"] or dirty.strip():
        raise ValueError("Use a clean reference checkout at the commit in protocol.json.")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    modules = {part: importlib.import_module("csi_" + part) for part in
               ("common", "pipeline", "io", "stage1", "stage1_profiles", "stage2", "stage3", "training", "recovery")}
    if any(Path(module.__file__).resolve().parent != root for module in modules.values()):
        raise ValueError("A reference module was loaded from another checkout.")
    spec = importlib.util.spec_from_file_location("pinned_reference_demo", root / "run_experiment.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    grid = protocol["grid"]
    data = json.loads((root / "main_config.json").read_text(encoding="utf-8"))
    data["system"].update(num_users=grid["users"], history_snapshots=grid["history_snapshots"],
                          candidate_trps_per_ue=grid["trps"], num_rx_antennas=grid["rx"],
                          num_tx_ports=grid["tx"], num_rbs=grid["rbs"])
    data["stage1"].update(subcarrier_spacing_hz=grid["subcarrier_spacing_hz"],
                          logical_rb_spacing_hz=12 * grid["subcarrier_spacing_hz"])
    data["stage2"]["max_sparse_links_per_user"] = grid["max_service_links_per_user"]
    noise_power = protocol["observations"]["csi_scale"] ** 2
    original_ref = 1e-7
    # Preserve the original beta/noise operating point under the new channel scale.
    for key in ("noise_low", "noise_high"):
        data["stage3"][key] *= noise_power / original_ref
    data["stage3"]["covariance_subbands"] = grid["subbands"]
    method = modules["io"].method_config_from_dict(data)
    pipeline_type = modules.pop("pipeline").HierarchicalCSIPipeline
    return SimpleNamespace(root=root, driver=driver, raw=data, method=method, pipeline=pipeline_type(method),
                           noise_power=noise_power, **modules)


@dataclass(frozen=True)
class TrainingInput:
    rays: object
    history: np.ndarray
    ages_ms: np.ndarray
    plan: object
    pilots: np.ndarray


def closed_archive(scene, seed, protocol, upstream):
    settings = protocol["observations"]
    scale = settings["csi_scale"]
    estimate = scale * scene.archive + circular_noise(
        np.random.default_rng(np.random.SeedSequence([seed, 701])),
        scene.archive.shape,
        scale**2 / settings["archive_pilot_repetitions_per_port"],
    )
    shape = estimate.shape
    mask = np.ones((shape[-3] * shape[-2], shape[-1]), dtype=bool)
    for date, ue, trp in np.ndindex(shape[:3]):
        block = estimate[date, ue, trp].reshape(mask.shape)
        quantized, _ = upstream.common.quantize_complex(block, mask, settings["archive_bits_per_real"],
                                                       upstream.method.stage2.quantization_clip_multiple)
        block[:] = quantized
    return np.ascontiguousarray(estimate)


def make_inputs(seed, layout, protocol, upstream, include_data):
    scene = ray_scene(seed, layout, protocol, include_data)
    history = closed_archive(scene, seed, protocol, upstream)
    grid = protocol["grid"]
    interval_ms = grid["slot_ms"] * grid["slots_per_csi_interval"]
    ages = np.arange(grid["history_snapshots"], 0, -1, dtype=np.float32) * interval_ms
    candidate_mask = np.ones((grid["users"], grid["trps"]), dtype=bool)
    plan = upstream.pipeline.plan_interval(history, candidate_mask, upstream.noise_power, ages)
    scale = protocol["observations"]["csi_scale"]
    target = scale * scene.acquisition.reshape(plan.stage1.pilot_masks.shape)
    noise = circular_noise(np.random.default_rng(np.random.SeedSequence([seed, 702])), target.shape, scale**2)
    pilots = ((target + noise) * plan.stage1.pilot_masks).astype(np.complex64)
    return TrainingInput(scene, history, ages, plan, pilots)


def training_arrays(inputs, protocol, upstream):
    common, plan = upstream.common, inputs.plan
    stage1 = upstream.stage1.run_stage1(plan.stage1, inputs.pilots, upstream.method.stage1)
    target = protocol["observations"]["csi_scale"] * inputs.rays.acquisition.reshape(inputs.pilots.shape)
    arrays = {key: [] for key in upstream.training.REQUIRED_KEYS}
    opts = upstream.method.stage2
    for ue, trp in np.argwhere(plan.stage2.sparse_role):
        mask = plan.stage2.feedback_masks[ue, trp]
        report, _ = common.quantize_complex(stage1.dense_estimates[ue, trp], mask > .5,
                                             opts.quantization_bits_per_real, opts.quantization_clip_multiple)
        context_mask = np.isfinite(plan.stage2.role_scores[ue]).astype(np.float32)
        context_mask[trp] = 0
        arrays["sparse_observation_ri"].append(common.complex_to_ri(report))
        arrays["observation_mask"].append(mask)
        arrays["history_prior_ri"].append(common.complex_to_ri(plan.stage1.history_priors[ue, trp]))
        arrays["target_descriptor"].append(plan.stage2.descriptors[ue, trp])
        arrays["context_descriptors"].append(plan.stage2.descriptors[ue])
        arrays["context_mask"].append(context_mask)
        arrays["target_dense_ri"].append(common.complex_to_ri(target[ue, trp]))
    return {name: np.stack(values).astype(np.float32) for name, values in arrays.items()}


def execute(inputs, upstream, recoverer):
    return upstream.pipeline.execute_interval(
        inputs.plan, inputs.history, inputs.pilots, recoverer,
        history_ages_ms=inputs.ages_ms, cpi_report_age_ms=float(inputs.ages_ms[-1]),
    )
