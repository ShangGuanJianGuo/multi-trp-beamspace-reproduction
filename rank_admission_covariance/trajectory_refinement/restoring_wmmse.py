"""Restore QoS after changing the active streams of an emitted waveform."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import frequency_rank_study as freq


solver = freq.port.solver


def floors(references, weak):
    peers = np.arange(references.shape[-1]) != weak
    return peers, .90 * references[:, :, peers].max(1), references.mean(-1).max(1) - .02


def margins(rate, constraints):
    peers, individual, network = constraints
    return np.column_stack((rate[:, peers] - individual, rate.mean(1) - network))


def feasible(rate, constraints):
    return bool(np.all(margins(rate, constraints) >= -2e-8))


def soft_step(bounds, anchor, active, ownership, weak, target, cap, weights, config, warm):
    """Box the rate duals, equivalent to penalizing positive QoS slacks."""
    h, users = bounds[0].constant.shape
    count, bands, dimensions, _ = anchor.shape
    stations = len(cap)
    limit = np.tile([config["peer_penalty"]] * (users - 1) + [config["mean_penalty"]], h)
    rate_end = limit.size
    peak_end = rate_end + count * bands * stations
    size = peak_end + count * stations
    start = np.zeros(size) if warm is None else warm
    supports = solver.common_support(active)
    peers, peer_floor, mean_floor = target
    ridge = solver.RIDGE
    diag_i = np.arange(dimensions)

    def primal(dual):
        multipliers = dual[:rate_end].reshape(h, users)
        lam = np.broadcast_to(multipliers[:, -1:] / users, multipliers.shape).copy()
        lam[:, peers] += multipliers[:, :-1]
        lam[:, weak] += weights
        peaks = dual[rate_end:peak_end].reshape(count, bands, stations)
        totals = dual[peak_end:].reshape(count, stations)
        matrix = np.stack([np.einsum("hu,hubij->bij", lam, x.quadratic, optimize=True)
                           for x in bounds])
        matrix[:, :, diag_i, diag_i] += ridge + (peaks + totals[:, None]) @ ownership.T
        rhs = np.stack([np.einsum("hu,hubij->bij", lam, x.linear, optimize=True)
                        for x in bounds]) + ridge * anchor
        w = np.zeros_like(anchor)
        for t, b, indices, streams in supports:
            fact = cho_factor(matrix[t, b][np.ix_(indices, indices)], lower=True, check_finite=False)
            cols = np.ix_(indices, streams)
            w[t, b][cols] = cho_solve(fact, rhs[t, b][cols], check_finite=False)
        score = sum(x.evaluate(v) for x, v in zip(bounds, w))
        energy = solver.power(w, ownership)
        service = np.column_stack((score[:, peers] - peer_floor, score.mean(1) - mean_floor))
        gradient = np.r_[service.ravel(), (1 - energy).ravel(), (cap - energy.sum(1)).ravel()]
        value = weights @ score[:, weak] + dual @ gradient - ridge * (abs(w - anchor)**2).sum()
        return value, gradient, w

    bounds_box = [(0., float(p)) for p in limit] + [(0., None)] * (size - rate_end)

    def objective(x):
        value, gradient, _ = primal(x)
        return value, gradient

    result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds_box,
                      options=dict(maxiter=config["soft_dual_steps"], ftol=1e-10, gtol=2e-6, maxls=30))
    return np.stack([solver.caps(w, ownership, cap) for w in primal(result.x)[2]]), result.x


def optimize(case, initial, rank, channels, forecast, references, config, evaluate=None):
    """A rank pattern may pass through infeasible iterates. Only callers release feasible endpoints."""
    basis = freq.port.canonical_ports(case)
    start = freq.half_round(initial, case.cap)
    beam, active, model, _, owners = solver.pack_inputs(case, basis, start, rank, channels, exact=True)
    shares = [(b - a) * case.post / 8 for a, b in solver.BLOCKS]
    weights = [np.full(block.shape[1:3], share) for block, share in zip(model, shares)]
    weak = case.ctx.weak
    target = floors(references, weak)
    _, peer_floor, mean_floor = target

    def rates(x):
        return sum(solver.spacetime.model_rate(h, w, v) for h, w, v in zip(model, weights, x))

    # All 32 actual ports are the coordinate system in this experiment.
    assert beam.size == start.size
    state = forecast.copy()
    offset = state - rates(beam)
    warm, warm_hard = None, False
    trace = [dict(margins=margins(state, target).tolist(), weak=float(state[:, weak].min()))]
    for _ in range(config["iterations"]):
        hard = feasible(state, target)
        if warm_hard != hard:
            warm, warm_hard = None, hard
        weight = (state[:, weak] <= state[:, weak].min() + .03).astype(float)
        weight /= weight.sum()
        local = [solver.RateBound(h, v, s) for h, v, s in zip(model, beam, shares)]
        need = peer_floor - offset[:, target[0]]
        mean_need = mean_floor - offset.mean(-1)
        if hard:
            update, warm = solver.solve_bounded(local, beam, active, owners, weak, need, mean_need,
                                                case.cap, weight, warm)
        else:
            update, warm = soft_step(local, beam, active, owners, weak, (target[0], need, mean_need),
                                     case.cap, config["repair_weak_weight"] * weight, config, warm)
        deficit = np.maximum(-margins(state, target), 0.)
        old_loss = float(deficit.sum() + deficit[:, -1].sum())
        for factor in (1., .5, .25, .125, .0625):
            trial = freq.half_round((beam + factor * (update - beam)).reshape(start.shape), case.cap)
            coordinate = trial.reshape(beam.shape)
            estimated = rates(coordinate)
            current = offset + estimated if evaluate is None else evaluate(trial)[None]
            new_deficit = np.maximum(-margins(current, target), 0.)
            loss = float(new_deficit.sum() + new_deficit[:, -1].sum())
            if hard:
                improve = feasible(current, target) and current[:, weak].min() > state[:, weak].min() + 1e-7
            else:
                improve = feasible(current, target) or loss < old_loss - 1e-7
            if improve:
                start, beam, state = trial, coordinate, current
                offset = current - estimated
                trace.append(dict(margins=margins(state, target).tolist(), weak=float(state[:, weak].min()),
                                  stage="refine" if hard else "restore", step=factor))
                break
        else:
            break
    assert not np.any(beam[~active])
    return start, state, trace
