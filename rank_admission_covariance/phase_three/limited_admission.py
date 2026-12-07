"""Physical and calibrated decisions on the same set of feasible rank vectors."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from limited_precoding import (CandidateSolver, PATTERNS, PROBE, forecasts, phy, projected_nominal)
from admission_policy import (argmax_with_anchor, choose_rates, differ_from_anchor,
                              predict_point, weak_user_values)


CROSSES = ("physical_physical", "calibrated_physical", "physical_calibrated", "calibrated_calibrated")
POLICIES = (*CROSSES, "full_physical")
POOLS = ("single_change_or_swap", "single_change_or_swap_plus_two", "two_changes",
         "single_change_or_swap_all_counts", "two_changes_all_counts", "single_change_or_swap_plus_four",
         "two_changes_plus_one", "two_changes_plus_two")
ALL_LAYERS = PATTERNS.sum(axis=-1)


def initial_actions(projected):
    return np.round(projected.mean(axis=-1), 11).argmax(axis=-1)


def candidates(projected, anchor, pool):
    distance = (PATTERNS != PATTERNS[anchor][..., None, :]).sum(axis=-1)
    swap = (distance == 2) & (ALL_LAYERS[anchor][..., None] == ALL_LAYERS)
    mask = distance <= 2 if pool.startswith("two_changes") else (distance <= 1) | swap
    if pool in ("single_change_or_swap", "two_changes"):
        return mask
    if pool in ("single_change_or_swap_all_counts", "two_changes_all_counts"):
        scores = np.round(projected.mean(axis=-1), 11)
        for layers in np.unique(ALL_LAYERS):
            group = ALL_LAYERS == layers
            empty = ~(mask & group).any(axis=-1)
            nominate = np.where(group, scores, -np.inf).argmax(axis=-1)[..., None]
            existing = np.take_along_axis(mask, nominate, axis=-1)
            np.put_along_axis(mask, nominate, existing | empty[..., None], axis=-1)
        return mask
    extra = {"single_change_or_swap_plus_two": 2, "single_change_or_swap_plus_four": 4,
             "two_changes_plus_one": 1, "two_changes_plus_two": 2}[pool]
    # Score the omitted candidates with the fixed beam directions. All
    # iterative refinements are performed only after this set is defined.
    scores = np.where(mask, -np.inf, np.round(projected.mean(axis=-1), 11))
    order = np.argsort(-scores, axis=-1, kind="stable")[..., :extra]
    np.put_along_axis(mask, order, True, axis=-1)
    return mask


def solved_mask(mask):
    solved = mask.copy()
    solved[..., PROBE] = True
    return solved


def weak_reference(nominal, anchor, weak):
    return weak_user_values(choose_rates(nominal, anchor).mean(axis=1), weak)


def prepare_scores(nominal, features, anchor, weak, model):
    observations = SimpleNamespace(nominal=nominal, features=features, anchor=anchor)
    return differ_from_anchor(nominal, anchor), predict_point(observations, model), weak_reference(nominal, anchor, weak)


def weighted_score(delta, weak, reference, setting):
    cutoff = setting["cutoff"]
    priority = np.ones(len(weak), dtype=bool) if cutoff is None else reference <= cutoff
    weak_weight = setting["weight"] * priority[:, None, None]
    return delta.mean(axis=-1) + weak_weight * weak_user_values(delta, weak)


def select_actions(physical, calibrated, anchor, mask, weak, reference, settings):
    """Choose a count by the producer's best action and apply the consumer at that count."""
    found = {}
    for method, setting in settings.items():
        physical_score = weighted_score(physical, weak, reference, setting)
        if method == "full_physical":
            found[method] = argmax_with_anchor(physical_score, anchor)
            continue
        calibrated_score = weighted_score(calibrated, weak, reference, setting)
        count_source, assignment_source = method.split("_")
        scores = {"physical": physical_score, "calibrated": calibrated_score}
        count_pick = argmax_with_anchor(np.where(mask, scores[count_source], -np.inf), anchor)
        feasible = mask & (ALL_LAYERS == ALL_LAYERS[count_pick][..., None])
        choice = argmax_with_anchor(np.where(feasible, scores[assignment_source], -np.inf), anchor)
        if not np.all(np.take_along_axis(feasible, choice[..., None], axis=-1)):
            raise AssertionError("A crossed decision used a rank outside its shared feasible set.")
        found[method] = choice
    return found


def local_online(context, fitted, methods):
    """Run the deployed subset path with causal CSI, returning the actual solves."""
    solver = CandidateSolver(context)
    bands = np.arange(len(context.blocks))
    probe = solver.solve(bands, np.full(len(bands), PROBE))
    projected = projected_nominal(context, probe)
    anchor = initial_actions(projected)
    mask = candidates(projected, anchor, fitted["pool"])
    b, a = np.where(mask)
    probe_pair = a == PROBE
    selected_beams = np.empty((len(a), *probe.shape[1:]), dtype=probe.dtype)
    selected_beams[probe_pair] = probe[b[probe_pair]]
    selected_beams[~probe_pair] = solver.solve(b[~probe_pair], a[~probe_pair])
    sparse_rates, sparse_features = forecasts(context, b, a, selected_beams)
    nominal = np.zeros((*mask.shape, phy.USERS))
    features = np.zeros((*nominal.shape, sparse_features.shape[-1]))
    nominal[b, a], features[b, a] = sparse_rates, sparse_features
    weak = np.array([context.weak])
    anchor = anchor[None]
    inputs = prepare_scores(nominal[None], features[None], anchor, weak, fitted["predictor"])
    physical, calibrated, expected_weak = inputs
    chosen = select_actions(physical, calibrated, anchor, mask[None], weak, expected_weak, methods)
    chosen = {name: value[0] for name, value in chosen.items()}
    beam_map = {(int(band), int(rank)): beam for band, rank, beam in zip(b, a, selected_beams, strict=True)}
    return chosen, beam_map, mask, projected
