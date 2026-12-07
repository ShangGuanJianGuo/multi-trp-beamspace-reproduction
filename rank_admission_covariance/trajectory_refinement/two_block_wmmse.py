"""Solve the joint two-block WMMSE update without zero-padded cross-time coordinates."""

from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import spacetime_study as spacetime
from projected_csi import permitted, transmit
from window_mmse import RateBound, caps, expand, fit_modes, power


ladder = spacetime.ladder
BLOCKS = spacetime.BLOCKS
RIDGE = .02
TOL = 2e-7


def pack_inputs(case, basis, initial, ranks, native, exact):
    view = SimpleNamespace(ctx=case.ctx, modes=basis)
    legal = permitted(case.ctx, basis)
    projected = [ladder.projected_truth(h, case.ctx.blocks, basis) for h in native]
    blocks = []
    for interval, wave, rank in zip(BLOCKS, initial, ranks):
        layers = (np.arange(2) < rank[..., None]).reshape(len(rank), -1)
        support = legal & layers[:, None, None, :]
        coordinate = ladder.coordinates(wave, basis)
        models = spacetime.flatten(case, projected, interval, exact)
        blocks.append(fit_modes(view, models, coordinate, support))
    for _, _, _, indices, ownership in blocks[1:]:
        np.testing.assert_array_equal(indices, blocks[0][3])
        np.testing.assert_array_equal(ownership, blocks[0][4])
    beam, allowed, fields = (np.stack(value) for value in zip(*(block[:3] for block in blocks)))
    if np.any(abs(beam[~allowed]) > 1e-12):
        raise ValueError("Warm start uses a forbidden link or stream")
    return np.where(allowed, beam, 0.), allowed, fields, blocks[0][3], blocks[0][4]


def common_support(active):
    groups = []
    for t, b in np.ndindex(active.shape[:2]):
        by_index = {}
        for stream in range(active.shape[-1]):
            use = tuple(np.flatnonzero(active[t, b, :, stream]))
            if use:
                by_index.setdefault(use, []).append(stream)
        groups.extend((t, b, np.asarray(use), np.asarray(streams)) for use, streams in by_index.items())
    return groups


def solve_bounded(bounds, anchor, active, ownership, weak, floor, mean_floor, cap, weights, warm=None):
    """Optimize the common rate dual and the separate per-block power multipliers."""
    h, users = bounds[0].constant.shape
    count, bands, dimensions, _ = anchor.shape
    stations = len(cap)
    peers = np.arange(users) != weak
    n_rates = h * users
    n_peaks = count * bands * stations
    supports = common_support(active)
    start = np.zeros(n_rates + n_peaks + count * stations) if warm is None else warm

    def evaluate_dual(dual):
        rates = dual[:n_rates].reshape(h, users)
        lam = np.broadcast_to(rates[:, -1:] / users, rates.shape).copy()
        lam[:, peers] += rates[:, :-1]
        lam[:, weak] += weights
        peak = dual[n_rates:n_rates + n_peaks].reshape(count, bands, stations)
        total = dual[-count * stations:].reshape(count, stations)
        diag = RIDGE + (peak + total[:, None]) @ ownership.T
        kernel = np.stack([np.einsum("hu,hubij->bij", lam, block.quadratic, optimize=True)
                           for block in bounds])
        kernel[:, :, np.arange(dimensions), np.arange(dimensions)] += diag
        rhs = np.stack([np.einsum("hu,hubij->bij", lam, block.linear, optimize=True)
                        for block in bounds]) + RIDGE * anchor
        wave = np.zeros_like(anchor)
        for t, b, indices, streams in supports:
            local = kernel[t, b][np.ix_(indices, indices)]
            factor = cho_factor(local, lower=True, check_finite=False)
            cols = np.ix_(indices, streams)
            wave[t, b][cols] = cho_solve(factor, rhs[t, b][cols], check_finite=False)
        score = sum(block.evaluate(candidate) for block, candidate in zip(bounds, wave))
        energy = power(wave, ownership)
        slack = np.column_stack((score[:, peers] - floor, score.mean(1) - mean_floor))
        effects = np.r_[slack.ravel(), (1 - energy).ravel(), (cap - energy.sum(1)).ravel()]
        objective = weights @ score[:, weak] + dual @ effects - RIDGE * (abs(wave - anchor)**2).sum()
        return objective, effects, wave

    def objective(dual):
        value, slope, _ = evaluate_dual(dual)
        return value, slope

    solution = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=[(0., None)] * len(start),
                        options=dict(maxiter=80, ftol=1e-10, gtol=2e-6, maxls=30))
    raw = evaluate_dual(solution.x)[2]
    feasible = np.stack([caps(candidate, ownership, cap) for candidate in raw])
    return feasible, solution.x


def refine(case, basis, initial, ranks, channels, anchor_rates, references, max_steps, measure=None):
    ready = measure is not None
    beam, active, model, indices, owners = pack_inputs(case, basis, initial, ranks, channels, ready)
    shares = np.array([(b - a) * case.post / 8 for a, b in BLOCKS])
    sample_weights = [np.full(value.shape[1:3], share) for value, share in zip(model, shares)]
    weak = case.ctx.weak
    peers = np.arange(len(anchor_rates[0])) != weak
    floor = .90 * references[:, :, peers].max(1)
    mean_floor = references.mean(-1).max(1) - .02

    def rates(value):
        return sum(spacetime.model_rate(h, w, v) for h, w, v in zip(model, sample_weights, value))

    def valid(score):
        return (score[:, peers] >= floor - TOL).all() and (score.mean(-1) >= mean_floor - TOL).all()

    def world(value):
        return np.stack([transmit(expand(v, initial[0].shape, indices), basis) for v in value])

    state = anchor_rates.copy()
    if not valid(state):
        raise ValueError("Refinement requires a modeled or measured protected warm start")
    offset = state - rates(beam)
    warm, iterations = None, 0
    for _ in range(max_steps):
        obj = (state[:, weak] < state[:, weak].min() + .03).astype(float)
        obj /= obj.sum()
        local = [RateBound(h, w, share) for h, w, share in zip(model, beam, shares)]
        suggestion, warm = solve_bounded(local, beam, active, owners, weak,
                                         floor - offset[:, peers], mean_floor - offset.mean(1),
                                         case.cap, obj, warm)
        for ratio in (1., .5, .25, .125, .0625):
            trial = beam + ratio * (suggestion - beam)
            predicted_rates = rates(trial)
            result = offset + predicted_rates
            if not valid(result) or result[:, weak].min() <= state[:, weak].min() + 1e-7:
                continue
            if ready:
                result = measure(world(trial))[None]
                if not valid(result) or result[0, weak] <= state[0, weak] + 1e-8:
                    continue
                offset = result - predicted_rates
            beam, state = trial, result
            iterations += 1
            break
        else:
            break
    energy = power(beam, owners)
    np.testing.assert_array_less(energy, 1 + 2e-7)
    np.testing.assert_array_less(energy.sum(1), np.broadcast_to(case.cap + 2e-7, energy.sum(1).shape))
    if np.any(beam[~active]):
        raise AssertionError("Optimizer changed a masked coefficient")
    return world(beam), state, iterations
