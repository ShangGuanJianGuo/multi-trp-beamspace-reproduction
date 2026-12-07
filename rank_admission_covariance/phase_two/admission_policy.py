"""Score second-stream actions using causal observations and a locked fit."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from decision_inputs import FEATURE_NAMES, phy


GUARDED = ("nominal_guard", "point_guard", "unpaired_risk", "paired_risk")
ONLINE_METHODS = ("baseline", "ridge_mean", *GUARDED, "paired_zero_penalty", "paired_independent_penalty")


@dataclass(frozen=True)
class Observations:
    nominal: np.ndarray
    features: np.ndarray
    sigma_paired: np.ndarray
    sigma_independent: np.ndarray
    anchor: np.ndarray
    weak: np.ndarray


def index_rows(action):
    return np.arange(action.shape[0])[:, None], np.arange(action.shape[1])[None, :], action


def choose_rates(table, action):
    """Gather one rank outcome per subband without changing its user order."""
    return table[index_rows(action)]


def differ_from_anchor(values, anchor):
    return values - choose_rates(values, anchor)[:, :, None]


def weak_user_values(table, weak_user):
    return table[np.arange(len(table)), ..., weak_user]


def weak_reference(obs):
    return weak_user_values(choose_rates(obs.nominal, obs.anchor).mean(axis=1), obs.weak)


def feature_basis(features, mean, std):
    z = np.clip((features - mean) / std, -10, 10)
    own_rank = features[..., FEATURE_NAMES.index("own_layers") : FEATURE_NAMES.index("own_layers") + 1] - 1
    return np.concatenate((z, z**2, own_rank * z), axis=-1)


def predict_point(obs, model):
    phi = feature_basis(obs.features, np.asarray(model["mean"]), np.asarray(model["std"]))
    correction = differ_from_anchor(phi, obs.anchor) @ np.asarray(model["coefficient"])
    return differ_from_anchor(obs.nominal, obs.anchor) + correction


def train_predictor(train, train_label, valid, val_label, penalties):
    center = train.features.mean(axis=(0, 1, 2, 3))
    scale = np.maximum(train.features.std(axis=(0, 1, 2, 3)), 1e-6)
    train_x = differ_from_anchor(feature_basis(train.features, center, scale), train.anchor)
    train_y = differ_from_anchor(train_label - train.nominal, train.anchor)
    x = train_x.reshape(-1, train_x.shape[-1])
    y = train_y.ravel()
    gram, linear = x.T @ x / len(x), x.T @ y / len(x)
    val_target = differ_from_anchor(val_label, valid.anchor)
    left = differ_from_anchor(valid.nominal, valid.anchor)
    basis = differ_from_anchor(feature_basis(valid.features, center, scale), valid.anchor)
    scores = []
    for alpha in penalties:
        coefficient = np.linalg.solve(gram + alpha * np.eye(len(linear)), linear)
        fitted = left + basis @ coefficient
        scores.append((float(np.sqrt(np.mean((fitted - val_target)**2))), alpha, coefficient))
    rmse, alpha, coefficient = min(scores, key=lambda s: (s[0], s[1]))
    return dict(mean=center.tolist(), std=scale.tolist(), coefficient=coefficient.tolist(), l2=float(alpha),
                validation_rmse=rmse, nominal_validation_rmse=float(np.sqrt(np.mean((left - val_target)**2))))


def argmax_with_anchor(scores, anchor):
    rounded = np.round(scores, 11)
    best = rounded.argmax(axis=-1)
    same = rounded[index_rows(anchor)] >= rounded[index_rows(best)]
    return np.where(same, anchor, best)


def guarded_choice(obs, delta, sigma, cfg, nominal_weak):
    """Apply an observable gain and risk screen, with the unchanged action feasible."""
    if cfg.get("fallback_to_anchor", False):
        return obs.anchor
    base = delta.mean(axis=-1)
    weak = weak_user_values(delta, obs.weak)
    width = weak_user_values(sigma, obs.weak)
    risk_adjusted = weak - cfg["risk_weight"] * width
    affected = np.ones(len(nominal_weak), dtype=bool) if cfg["weak_cutoff"] is None else nominal_weak <= cfg["weak_cutoff"]
    affected = affected[:, None, None]
    guard = (base >= -cfg["mean_allowance"]) & (risk_adjusted >= -cfg["weak_allowance"])
    score = np.where(affected, np.where(guard, base + cfg["weak_weight"] * risk_adjusted, -np.inf), base)
    return argmax_with_anchor(score, obs.anchor)


def tail_mean(values, fraction):
    k = max(1, int(np.ceil(values.shape[-1] * fraction - 1e-12)))
    return np.partition(values, k - 1, axis=-1)[..., :k].mean(axis=-1)


def option_summary(obs, label, ranks, tail_fraction):
    rates = choose_rates(label, ranks).mean(axis=1)
    weak = weak_user_values(rates, obs.weak)
    return dict(mean=float(rates.mean()), weak_tail=float(tail_mean(weak, tail_fraction)),
                weak_p05=float(np.quantile(weak, .05)), scenes_changed=int(np.any(ranks != obs.anchor, axis=1).sum()))


def tune_policies(train, valid, labels, predictor, tuning):
    delta = predict_point(valid, predictor)
    physics = differ_from_anchor(valid.nominal, valid.anchor)
    zeros = np.zeros_like(delta)
    targets = {
        "nominal_guard": (physics, zeros, [0.0]),
        "point_guard": (delta, zeros, [0.0]),
        "unpaired_risk": (delta, valid.sigma_independent, tuning["risk_weights"]),
        "paired_risk": (delta, valid.sigma_paired, tuning["risk_weights"]),
    }
    weak = weak_reference(valid)
    train_reference = weak_reference(train)
    cutoffs = [(fraction, float(np.quantile(train_reference, fraction)) if fraction < 1 else None)
               for fraction in tuning["weak_group_quantiles"]]
    tail = tuning["weak_tail_fraction"]
    baseline = option_summary(valid, labels, valid.anchor, tail)
    minimum = baseline["mean"] - tuning["validation_mean_tolerance"]
    results = {}
    for name, (score, sigma, risks) in targets.items():
        best = (dict(fallback_to_anchor=True), baseline)
        valid_options = 0
        for (q, cutoff), weight, mean_allow, weak_allow, risk in product(
            cutoffs, tuning["weak_weights"], tuning["predicted_mean_loss_per_subband"],
            tuning["predicted_weak_loss_per_subband"], risks
        ):
            cfg = dict(weak_cutoff=cutoff, group_quantile=q,
                       weak_weight=weight, mean_allowance=mean_allow, weak_allowance=weak_allow, risk_weight=risk)
            actions = guarded_choice(valid, score, sigma, cfg, weak)
            stats = option_summary(valid, labels, actions, tail)
            if stats["mean"] < minimum - 1e-12:
                continue
            valid_options += 1
            best_value = (best[1]["weak_tail"], best[1]["mean"], -best[1]["scenes_changed"])
            current = (stats["weak_tail"], stats["mean"], -stats["scenes_changed"])
            if current > best_value:
                best = (cfg, stats)
        results[name] = dict(config=best[0], validation=best[1], configurations_within_mean_tolerance=valid_options)
    return results, baseline


def actions_from_locked_fit(obs, fit):
    # Neither realized CSI nor candidate outcomes enter this function.
    delta = predict_point(obs, fit["predictor"])
    physics = differ_from_anchor(obs.nominal, obs.anchor)
    zero = np.zeros_like(delta)
    weak = weak_reference(obs)
    methods = {"baseline": obs.anchor, "ridge_mean": argmax_with_anchor(delta.mean(axis=-1), obs.anchor)}
    inputs = dict(nominal_guard=(physics, zero), point_guard=(delta, zero),
                  unpaired_risk=(delta, obs.sigma_independent), paired_risk=(delta, obs.sigma_paired))
    for method, (value, width) in inputs.items():
        methods[method] = guarded_choice(obs, value, width, fit["policies"][method]["config"], weak)
    # These two ablations use identical parameters to the paired policy.
    config = fit["policies"]["paired_risk"]["config"]
    methods["paired_zero_penalty"] = guarded_choice(obs, delta, zero, config, weak)
    methods["paired_independent_penalty"] = guarded_choice(obs, delta, obs.sigma_independent, config, weak)
    return methods
