"""Use one 40-bit report per hidden edge for both precoding and admission.

Fit and tune use separate scenes. Primary evaluation uses new seeds with the
same two layouts. A wider deployment with faster users is evaluated separately.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

import run_experiment as reference


DIRECTION_COUNTS = {"4+0": (4, 0), "2+2": (2, 2)}
FORMATS = ("4+0", "2+2", "joint")
REFERENCE_KEYS = {"4+0": "cpi_4_0", "2+2": "cpi_2_2", "joint": "joint_full_40"}
SCALES = (1.0, 0.75, 1.25, 0.5, 1.5, 0.25, 2.0, 2.5, 0.0, 4.0)
PENALTIES = (0.0, -0.05, 0.05, -0.10, 0.10, -0.20, 0.20)
REGULARIZERS = (1e-4, 1e-3, 1e-2, 1e-1)
SHRINKAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
RANK2_FRACTION = (reference.PATTERNS == 2).mean(axis=-1)
SEED_STARTS = {"fit": 913000, "tune": 915000, "test": 917000, "shifted": 919000}


@dataclass(frozen=True)
class Observation:
    visible: np.ndarray
    roles: np.ndarray
    basis: np.ndarray


@dataclass(frozen=True)
class RankScores:
    own: np.ndarray
    known: np.ndarray
    reported: np.ndarray

    def rates(self, scale=1.0):
        return reference.rates(self.own, self.known + scale * self.reported, "linear_mmse")


@dataclass(frozen=True)
class CalibrationSample:
    features: np.ndarray
    scale_scores: np.ndarray
    true_rates: np.ndarray


def power_encode(powers, config):
    low, high = config.feedback_low_db, config.feedback_high_db
    db = 10 * np.log10(np.maximum(powers, 10 ** (low / 10)))
    return np.where(powers > 0, 1 + np.rint(30 * np.clip((db - low) / (high - low), 0, 1)), 0).astype(int)


def power_decode(code, config):
    low, high = config.feedback_low_db, config.feedback_high_db
    return 10 ** ((low + (code - 1) * (high - low) / 30) / 10) if code else 0.0


def pack_fields(fields, widths):
    if len(fields) != len(widths) or sum(widths) != 40:
        raise ValueError("Each CPI edge must have exactly 40 bits.")
    word = 0
    for field, width in zip(fields, widths):
        if not 0 <= field < 1 << width:
            raise ValueError("A field exceeds its bit width.")
        word = (word << width) | int(field)
    return word.to_bytes(5, byteorder="big")


def unpack_fields(packet, widths):
    if len(packet) != 5 or sum(widths) != 40:
        raise ValueError("Invalid CPI payload length.")
    word = int.from_bytes(packet, byteorder="big")
    result = []
    for width in reversed(widths):
        result.append(word & ((1 << width) - 1))
        word >>= width
    return result[::-1]


def encode_edge(stats, scheme, config):
    power = np.diagonal(stats, axis1=-2, axis2=-1).real
    codes = power_encode(power, config)
    fields = []
    if scheme in DIRECTION_COUNTS:
        for direction, count in enumerate(DIRECTION_COUNTS[scheme]):
            order = np.argsort(-power[:, direction], kind="stable")[:count]
            for index in order:
                fields.extend((index, codes[index, direction]))
        return pack_fields(fields, (5, 5) * 4)
    if scheme != "joint":
        raise ValueError(scheme)
    top_joint = np.argsort(-power.sum(axis=-1), kind="stable")[:2]
    for index in top_joint:
        cross = stats[index, 0, 1]
        denominator = np.sqrt(max(power[index, 0] * power[index, 1], 0))
        magnitude = round(3 * min(1, abs(cross) / denominator)) if denominator else 0
        phase = round(np.angle(cross) * 8 / (2 * np.pi)) % 8
        fields.extend((index, codes[index, 0], codes[index, 1], magnitude, phase))
    return pack_fields(fields, (5, 5, 5, 2, 3) * 2)


def decode_edge(packet, scheme, config):
    covariances = np.zeros((reference.TX, reference.RX, reference.RX), dtype=complex)
    if scheme in DIRECTION_COUNTS:
        fields = iter(unpack_fields(packet, (5, 5) * 4))
        for direction, count in enumerate(DIRECTION_COUNTS[scheme]):
            for _ in range(count):
                index, value = next(fields), next(fields)
                covariances[index, direction, direction] = power_decode(value, config)
        return covariances
    if scheme != "joint":
        raise ValueError(scheme)
    fields = unpack_fields(packet, (5, 5, 5, 2, 3) * 2)
    for index, p0, p1, magnitude, phase in np.asarray(fields).reshape(2, 5):
        d0, d1 = power_decode(p0, config), power_decode(p1, config)
        cross = np.sqrt(d0 * d1) * (magnitude / 3) * np.exp(2j * np.pi * phase / 8)
        covariances[index] = ((d0, cross), (cross.conj(), d1))
    return covariances


def encode_reports(scene, scheme, config):
    return {(int(ue), int(trp)): encode_edge(scene.dft_stats[ue, trp], scheme, config)
            for ue, trp in np.argwhere(~scene.roles)}


def decode_reports(packets, observation, scheme, config):
    hidden = {tuple(edge) for edge in np.argwhere(~observation.roles)}
    if packets.keys() != hidden:
        raise ValueError("Each non-service edge must provide exactly one report.")
    covariance = np.zeros((*observation.roles.shape, reference.TX, reference.RX, reference.RX), dtype=complex)
    for (ue, trp), packet in packets.items():
        covariance[ue, trp] = decode_edge(packet, scheme, config)
    return reference.to_physical_basis(covariance, observation.basis[:, None, None])


def observed_scores(observation, beams, report):
    fields = reference.fields_for(reference.flat_channels(observation.visible), beams)
    own, known = reference.split_covariances(fields)
    _, projected_power = reference.dft_projections(beams)
    reported = reference.covariance_projection(projected_power, report)
    return RankScores(own, known, reported)


def actual_rates(channels, beams, observed_own):
    fields = reference.fields_for(reference.flat_channels(channels), beams)
    own, actual = reference.split_covariances(fields)
    np.testing.assert_allclose(own, observed_own, atol=1e-11)
    result = reference.rates(own, actual, "linear_mmse")
    if not np.isfinite(result).all() or np.min(result) < -1e-8:
        raise AssertionError("Invalid realized rates.")
    return result


def choose(utility):
    return int(np.argmax(np.round(utility, 11)))


def checked_beams(observation, initial, quotas, report, iterations):
    beams, _ = reference.coordinated_beams(observation, initial, quotas, report, iterations)
    np.testing.assert_allclose(np.sum(np.abs(beams)**2, axis=-2), quotas, atol=1e-11)
    return beams


def observed_features(scores, basis):
    """One feature vector per user and rank pattern, without labels or site IDs."""
    features = [reference.PATTERNS - 1, np.broadcast_to(RANK2_FRACTION[:, None], reference.PATTERNS.shape)]
    for covariance in (reference.gram(scores.own), scores.known, scores.reported):
        matrix = reference.adjoint(basis)[None] @ covariance @ basis[None]
        d0, d1 = np.maximum(matrix[..., 0, 0].real, 0), np.maximum(matrix[..., 1, 1].real, 0)
        correlation = matrix[..., 0, 1] / np.sqrt((1 + d0) * (1 + d1))
        features.extend((np.log1p(d0), np.log1p(d1), correlation.real, correlation.imag))
    scale_scores = np.array([scores.rates(factor) for factor in SCALES])
    for factor in (0.0, 0.5, 1.0, 2.0, 4.0):
        features.append(scale_scores[SCALES.index(factor)])
    features.append(scale_scores[SCALES.index(0.5)] - scale_scores[SCALES.index(2.0)])
    return np.stack(features, axis=-1), scale_scores


def make_2_2(scene, config, observation, quotas, initial):
    packets = encode_reports(scene, "2+2", config)
    report = decode_reports(packets, observation, "2+2", config)
    beams = checked_beams(observation, initial, quotas, report, config.iterations)
    observed = observed_scores(observation, beams, report)
    features, scale_scores = observed_features(observed, observation.basis)
    truth = actual_rates(scene.channels, beams, observed.own)
    return CalibrationSample(features, scale_scores, truth), packets


def training_sample(seed, layout, config):
    scene = reference.make_scene(seed, layout, config)
    observation = Observation(scene.visible, scene.roles, scene.basis)
    quotas = reference.beam_power_quotas(observation.roles)
    initial = reference.initial_beams(observation, quotas)
    return make_2_2(scene, config, observation, quotas, initial)[0]


def basis_expansion(inputs, mean, std):
    normalized = np.clip((inputs - mean) / std, -10, 10)
    rank = inputs[..., :1]
    return np.concatenate((normalized, normalized**2, rank * normalized), axis=-1)


def center_on_rank_one(values):
    return values - values[:, :1]


def selected_mean(prediction, truth):
    choice = np.argmax(np.round(prediction, 11), axis=1)
    return float(truth[np.arange(len(truth)), choice].mean())


def train_calibrators(fit, tune):
    fit_features = np.array([case.features for case in fit])
    fit_true = np.array([case.true_rates for case in fit])
    fit_base = np.array([case.scale_scores[0] for case in fit])
    tune_features = np.array([case.features for case in tune])
    tune_pred = np.array([case.scale_scores for case in tune])
    tune_true = np.array([case.true_rates.mean(axis=-1) for case in tune])
    average_scale_score = tune_pred.mean(axis=-1)
    best_physical = max(
        (dict(scale_index=i, penalty=penalty,
              tune_mean=selected_mean(average_scale_score[:, i] - penalty * RANK2_FRACTION, tune_true))
         for i, penalty in product(range(len(SCALES)), PENALTIES)), key=lambda row: row["tune_mean"],
    )
    mean_features = fit_features.mean(axis=(0, 1, 2))
    std_features = np.maximum(fit_features.std(axis=(0, 1, 2)), 1e-7)
    train_phi = center_on_rank_one(basis_expansion(fit_features, mean_features, std_features))
    labels = center_on_rank_one(fit_true - fit_base).ravel()
    x = train_phi.reshape(-1, train_phi.shape[-1])
    gram = x.T @ x / len(x)
    xy = x.T @ labels / len(x)
    tune_phi = center_on_rank_one(basis_expansion(tune_features, mean_features, std_features))
    best_model = None
    for regularizer in REGULARIZERS:
        weights = np.linalg.solve(gram + regularizer * np.eye(len(xy)), xy)
        correction = (tune_phi @ weights).mean(axis=-1)
        for shrinkage in SHRINKAGES:
            score = selected_mean(average_scale_score[:, 0] + shrinkage * correction, tune_true)
            if best_model is None or score > best_model["tune_mean"]:
                best_model = dict(mean=mean_features.tolist(), std=std_features.tolist(), weights=weights.tolist(),
                                  regularizer=regularizer, shrinkage=shrinkage, tune_mean=score)
    return dict(physical=best_physical, residual=best_model,
                tune_baseline_mean=selected_mean(average_scale_score[:, 0], tune_true))


def calibrated_scores(features, scale_scores, models):
    scale = models["physical"]
    physical = scale_scores[scale["scale_index"]].mean(axis=-1) - scale["penalty"] * RANK2_FRACTION
    model = models["residual"]
    phi = basis_expansion(features, np.array(model["mean"]), np.array(model["std"]))
    correction = model["shrinkage"] * ((phi - phi[:1]) @ np.array(model["weights"]))
    return physical, scale_scores[0] + correction


def test_scene(seed, layout, group, config, models):
    scene = reference.make_scene(seed, layout, config)
    observation = Observation(scene.visible, scene.roles, scene.basis)
    user_power = reference.beam_power_quotas(observation.roles)
    if np.max(user_power.sum(axis=-1)) > 1.0 + 1e-12:
        raise AssertionError("Exceeded a per-TRP power budget.")
    initial = reference.initial_beams(observation, user_power)
    sample, packets_2_2 = make_2_2(scene, config, observation, user_power, initial)
    packets = {"2+2": packets_2_2}
    physical, residual = calibrated_scores(sample.features, sample.scale_scores, models)
    error = center_on_rank_one(np.array([sample.scale_scores[0], residual]) - sample.true_rates)
    mse = np.mean(np.square(error), axis=(1, 2))
    out = {}
    all_actual = {}

    def record(name, beam_key, action):
        out[name] = {"action": action, "ue_rates": all_actual[beam_key][action].tolist()}

    all_actual["2+2"] = sample.true_rates
    record("2+2", "2+2", choose(sample.scale_scores[0].mean(axis=-1)))
    record("2+2_calibrated", "2+2", choose(physical))
    record("2+2_residual", "2+2", choose(residual.mean(axis=-1)))
    record("2+2_oracle", "2+2", choose(sample.true_rates.mean(axis=-1)))
    record("2+2_all_rank_1", "2+2", 0)
    record("2+2_all_rank_2", "2+2", len(reference.PATTERNS) - 1)
    # This shared candidate set has no hidden-link CPI dependency.
    zero_report = np.zeros((*observation.roles.shape, reference.TX, reference.RX, reference.RX), complex)
    shared = checked_beams(observation, initial, user_power, zero_report, config.iterations)
    shared_observed = observed_scores(observation, shared, zero_report)
    all_actual["service_only"] = actual_rates(scene.channels, shared, shared_observed.own)
    record("service_only", "service_only", choose(shared_observed.rates().mean(axis=-1)))
    for scheme in FORMATS:
        if scheme not in packets:
            packets[scheme] = encode_reports(scene, scheme, config)
        report = decode_reports(packets[scheme], observation, scheme, config)
        shared_scores = observed_scores(observation, shared, report).rates().mean(axis=-1)
        record(f"service_beams_{scheme}", "service_only", choose(shared_scores))
        if scheme != "2+2":
            beams = checked_beams(observation, initial, user_power, report, config.iterations)
            observed = observed_scores(observation, beams, report)
            score = observed.rates().mean(axis=-1)
            all_actual[scheme] = actual_rates(scene.channels, beams, observed.own)
            record(scheme, scheme, choose(score))
    bits = {scheme: sum(map(len, encoded.values())) * 8 for scheme, encoded in packets.items()}
    expected = int((~observation.roles).sum() * 40)
    if any(count != expected for count in bits.values()):
        raise AssertionError("CPI payload budget mismatch.")
    return dict(seed=seed, group=group, layout=layout, weak_user=scene.weak_user,
                streams=out, source_bits=bits,
                wire={name: {f"{v},{l}": packet.hex() for (v, l), packet in encoded.items()}
                      for name, encoded in packets.items()},
                action_rates={name: value.tolist() for name, value in all_actual.items()}, centered_mse=mse.tolist())


COMPARISONS = (
    ("2+2", "4+0"), ("2+2", "service_only"), ("joint", "2+2"),
    ("service_beams_2+2", "service_beams_4+0"), ("service_beams_2+2", "service_only"),
    ("2+2_calibrated", "2+2"), ("2+2_residual", "2+2"), ("2+2_residual", "2+2_calibrated"),
    ("2+2_oracle", "2+2"), ("2+2", "2+2_all_rank_1"), ("2+2", "2+2_all_rank_2"),
)


def summarize(rows, bootstrap):
    rng = np.random.default_rng(753441)
    by_layout = []
    for layout in sorted({row["layout"] for row in rows}):
        indices = np.flatnonzero([row["layout"] == layout for row in rows])
        by_layout.append(rng.choice(indices, size=(bootstrap, len(indices)), replace=True))
    bootstrap_indices = np.concatenate(by_layout, axis=1)
    keys = rows[0]["streams"].keys()
    weak = np.array([row["weak_user"] for row in rows])
    scores = {key: np.array([row["streams"][key]["ue_rates"] for row in rows]) for key in keys}
    selections = {key: np.array([row["streams"][key]["action"] for row in rows]) for key in keys}
    data = {key: dict(mean=float(score.mean()), weak_mean=float(score[np.arange(len(rows)), weak].mean()),
                      rank_2_fraction=float(RANK2_FRACTION[selections[key]].mean())) for key, score in scores.items()}
    comparisons = {}
    for left, right in COMPARISONS:
        result = reference.paired_summary(scores[left], scores[right], weak,
                                          (selections[left], selections[right]), bootstrap_indices)
        comparisons[left + "__minus__" + right] = result
    mean_scores = {key: score.mean(axis=-1) for key, score in scores.items()}
    format_headroom = np.maximum(mean_scores["4+0"] - mean_scores["2+2"], 0).mean()
    return dict(scenes=len(rows), methods=data, pairs=comparisons,
                score_centered_rmse=np.sqrt(np.mean([row["centered_mse"] for row in rows], axis=0)).tolist(),
                switch_headroom=float(format_headroom))


def preflight(config):
    scene = reference.make_scene(911050, "central", config)
    observation = Observation(scene.visible, scene.roles, scene.basis)
    originals = reference.feedback_covariances(scene, config)
    for scheme in FORMATS:
        encoded = encode_reports(scene, scheme, config)
        if len(encoded) != 8 or any(len(packet) != 5 for packet in encoded.values()):
            raise AssertionError("Expected eight 5-byte CPI payloads in the controlled check.")
        report = decode_reports(encoded, observation, scheme, config)
        np.testing.assert_allclose(report, originals[REFERENCE_KEYS[scheme]], atol=1e-10)
        if np.min(np.linalg.eigvalsh(report)) < -1e-10 or np.any(report[observation.roles] != 0):
            raise AssertionError("Invalid covariance after CPI decoding.")
    training, encoded = make_2_2(scene, config, observation, reference.beam_power_quotas(observation.roles),
                                 reference.initial_beams(observation, reference.beam_power_quotas(observation.roles)))
    scene.channels = np.where(observation.roles[..., None, None], scene.channels, 1j * scene.channels)
    rotated = training_sample_from_observation(scene, config, observation)
    assert encoded == encode_reports(scene, "2+2", config)
    np.testing.assert_array_equal(training.features, rotated.features)
    np.testing.assert_array_equal(training.scale_scores, rotated.scale_scores)
    if np.max(np.abs(training.true_rates - rotated.true_rates)) < 1e-6:
        raise AssertionError("The causality check requires phase-sensitive realized rates.")


def training_sample_from_observation(scene, config, observation):
    quotas = reference.beam_power_quotas(observation.roles)
    initial = reference.initial_beams(observation, quotas)
    return make_2_2(scene, config, observation, quotas, initial)[0]


def make_inputs(seed_start, count):
    return [(seed_start + group * count + index, layout)
            for group, layout in enumerate(("uniform", "central")) for index in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-per-layout", type=int, default=192)
    parser.add_argument("--tune-per-layout", type=int, default=128)
    parser.add_argument("--test-per-layout", type=int, default=384)
    parser.add_argument("--shifted", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=8000)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("single_report_results.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = reference.Config()
    preflight(config)
    print("5-byte codec, role masks, PSD, and hidden-phase invariance verified", flush=True)
    if args.check_only:
        return
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    if min(args.fit_per_layout, args.tune_per_layout, args.test_per_layout, args.shifted, args.bootstrap) < 2:
        parser.error("Use at least two samples per group.")
    seeds = {key: value + args.seed_offset for key, value in SEED_STARTS.items()}
    split = {key: make_inputs(seeds[key], getattr(args, key + "_per_layout")) for key in ("fit", "tune", "test")}
    split["shifted"] = [(seeds["shifted"] + index, "uniform") for index in range(args.shifted)]
    used = [seed for inputs in split.values() for seed, _ in inputs]
    if len(set(used)) != len(used):
        parser.error("Seed ranges of the experiment splits overlap.")
    shifted_config = replace(config, side_m=235.0, min_speed_mps=1.5, max_speed_mps=5.0)
    started = time.perf_counter()
    dev = {}
    for group in ("fit", "tune"):
        dev[group] = []
        for index, (seed, layout) in enumerate(split[group], 1):
            dev[group].append(training_sample(seed, layout, config))
            if index == 1 or index % 64 == 0 or index == len(split[group]):
                print(f"{group} {index}/{len(split[group])}  elapsed={time.perf_counter()-started:.1f}s", flush=True)
    models = train_calibrators(dev["fit"], dev["tune"])
    model_a, model_b = models["physical"], models["residual"]
    print(f"Locked from tuning: scale={SCALES[model_a['scale_index']]} penalty={model_a['penalty']} "
          f"ridge={model_b['regularizer']} shrinkage={model_b['shrinkage']}", flush=True)
    rows = []
    for group, cfg in (("test", config), ("shifted", shifted_config)):
        for index, (seed, layout) in enumerate(split[group], 1):
            rows.append(test_scene(seed, layout, group, cfg, models))
            if index == 1 or index % 32 == 0 or index == len(split[group]):
                print(f"{group} {index}/{len(split[group])}  elapsed={time.perf_counter()-started:.1f}s", flush=True)
    subsets = {key: [row for row in rows if row["group"] == key] for key in ("test", "shifted")}
    for layout in ("uniform", "central"):
        subsets[layout] = [row for row in subsets["test"] if row["layout"] == layout]
    result = dict(
        seeds=split, config=config.__dict__, shifted_config=shifted_config.__dict__, fitted=models, scales=SCALES,
        bootstrap=args.bootstrap, numpy=np.__version__,
        program_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        parent_sha256=sha256(Path(reference.__file__).read_bytes()).hexdigest(),
        results={key: summarize(subset, args.bootstrap) for key, subset in subsets.items()},
        scenes=rows, wall_seconds=time.perf_counter() - started,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".tmp")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    partial.rename(args.output)
    print(f"{len(rows)} evaluation scenes written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
