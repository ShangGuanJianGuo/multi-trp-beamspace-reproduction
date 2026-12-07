"""Predict reference QoS from the same observations used by the controller."""

from types import SimpleNamespace
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import history_study as history
from retained_history import references

ranked = history.ranked
ladder = history.ladder
earlier = history.earlier


def native_prior(case, archive):
    fields = np.zeros(case.sample_0.shape, dtype=complex)
    silent = np.zeros_like(case.ctx.online.roles)
    return ladder.physical.forecast(archive, fields, silent, case.scale, np.arange(9) / 8)["pencil"]


def virtual_observation(case, prior):
    halves = [message.decode(2, q, case.ctx.blocks, case.sample_0.shape)
              for q, message in zip(case.halves, case.messages)]
    centers = [np.concatenate((early, late), axis=-1) for early, late in zip(*halves)]
    estimate = prior[0].copy()
    for station, mode in enumerate(case.modes):
        if mode.shape[-1]:
            for band, rows in enumerate(case.ctx.blocks):
                q = mode[band]
                predicted = (estimate[rows, :, station] @ q).mean(0)
                correction = (centers[station][band] - predicted) @ q.conj().T
                estimate[rows, :, station] += correction
    return estimate


def complete_fields(case, prior, modal):
    predictions = []
    for projected in modal:
        native = prior[1:].copy()
        for station, mode in enumerate(case.modes):
            span = mode.shape[-1]
            if span:
                for b, rows in enumerate(case.ctx.blocks):
                    q = mode[b]
                    measured = projected[:, rows, :, station, :, :span]
                    frame = native[:, rows, :, station]
                    native[:, rows, :, station] = frame + (measured - frame @ q) @ q.conj().T
        predictions.append(native)
    return predictions


def wide_rate(case, models, wide):
    ctx = case.ctx
    radio = history.read_json(ladder.physical.PROTO)["physical_scope"]
    count = radio["symbols_per_slot"] * radio["re_per_symbol"]
    prefix = np.array([(case.post - 128 / count) / 8, case.post / 8])
    rates = sum(weight * earlier.evaluate_rates(case.ref[None],
                earlier.flatten(models, i, i + 1, ctx), ctx)[:, 0].mean(1)
                for i, weight in enumerate(prefix))
    for (a, b), (beam, _) in zip(((2, 3), (3, 8)), wide):
        field = earlier.flatten(models, a, b, ctx)
        response = earlier.evaluate_rates(beam[None], field, ctx)[:, 0].mean(1)
        rates += (b - a) * case.post / 8 * response
    return rates


def expected_controls(case, old, extended, modal):
    prior4 = native_prior(case, old)
    prior8 = native_prior(case, extended)
    old_feed = SimpleNamespace(**vars(case), sampled=virtual_observation(case, prior4))
    long_feed = SimpleNamespace(**vars(case), sampled=virtual_observation(case, prior8))
    _, old_wide, _ = references(old_feed, old)
    sparse, new_wide, _ = references(long_feed, extended)
    current = SimpleNamespace(**vars(case))
    current.incumbents = [w for w, _ in sparse]
    prefix, new_sparse = ranked.reference_forecasts(current, modal)
    _, old_sparse = ranked.reference_forecasts(case, modal)
    physical = complete_fields(case, prior8, modal)
    wide4 = wide_rate(case, physical, old_wide)
    wide8 = wide_rate(case, physical, new_wide)
    return current, prefix, np.stack((old_sparse, wide4, new_sparse, wide8), axis=1)


def select(table, waves, prefix, controls, weak, cap, share):
    h, actions, bands, users = table.shape
    size = actions * bands
    peers = np.arange(users) != weak
    value = table.transpose(0, 3, 2, 1).reshape(h, users, size) * share / bands
    occupancy = np.kron(np.eye(bands), np.ones((1, actions)))
    power = ladder.energy(waves).transpose(2, 1, 0).reshape(len(cap), size)
    floor = .9 * controls[:, :, peers].max(1) - prefix[:, peers]
    mean = controls.mean(2).max(1) - .02 - prefix.mean(1)
    matrix = np.vstack((occupancy, value[:, peers].reshape(-1, size), value.mean(1), power))
    lower = np.r_[np.ones(bands), floor.ravel(), mean, np.zeros(len(cap))]
    upper = np.r_[np.ones(bands), np.full(h * users, np.inf), cap + 4e-8]
    options = {"time_limit": 2., "mip_rel_gap": .001, "mip_feasibility_tolerance": 1e-8}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*mip_feasibility_tolerance",
                                category=RuntimeWarning)
        response = milp(-value[:, weak].mean(0), integrality=np.ones(size), bounds=Bounds(0, 1),
                        constraints=LinearConstraint(matrix, lower, upper), options=options)
    if response.x is None:
        return None
    choice = np.rint(response.x)
    score = matrix @ choice
    if (score < lower - 7e-8).any() or (score > upper + 7e-8).any():
        return None
    return choice.reshape(bands, actions).argmax(1)
