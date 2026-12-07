"""Coordinate common-stream power under band and complete-window station caps."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from rate_constrained import rate_jacobian


class PowerModel:
    """A low-dimensional power parameterization with unchanged coherent directions."""

    def __init__(self, anchor, hypotheses, cap, share):
        mass = np.sum(abs(anchor) ** 2, axis=(1, 2))
        self.active = mass > 1e-18
        self.initial = mass[self.active]
        self.unit = np.divide(anchor, np.sqrt(mass)[:, None, None, :], out=np.zeros_like(anchor),
                              where=self.active[:, None, None, :])
        self.models = hypotheses
        self.availability = np.full(hypotheses[0].shape[:2], share)
        loading = np.sum(abs(self.unit) ** 2, axis=2)
        bands, stations, _ = loading.shape
        by_band = (np.eye(bands)[:, None, :, None] * loading.transpose(1, 0, 2)[None])
        self.station = np.vstack((by_band.reshape(bands * stations, -1), loading.transpose(1, 0, 2).reshape(stations, -1)))
        self.station = self.station[:, self.active.ravel()]
        self.budget = np.r_[np.ones(bands * stations), cap]
        self.upper = np.minimum(np.min(np.divide(self.budget[:, None], self.station,
                                                out=np.full_like(self.station, np.inf), where=self.station > 0), axis=0),
                                stations)

    def wave(self, power):
        scale = np.zeros(self.active.shape)
        scale[self.active] = np.sqrt(power)
        return self.unit * scale[:, None, None, :]

    def evaluate(self, power):
        physical = self.wave(power)
        curves = [rate_jacobian(h, self.availability, physical, True) for h in self.models]
        rates = np.stack([r for r, _ in curves])
        gradient = np.stack([j for _, j in curves])
        derivative = np.real((gradient.conj() * self.unit[None, None]).sum(axis=(3, 4)))
        derivative = derivative[:, :, self.active] / np.sqrt(power)
        return rates, derivative


def optimize(anchor, hypotheses, cap, share, weak, actual_anchor=None, controls=None):
    """Seek a feasible power change with a nominal or truth-assisted rate floor."""
    model = PowerModel(anchor, hypotheses, cap, share)
    start = model.initial
    baseline, _ = model.evaluate(start)
    peers = np.arange(baseline.shape[-1]) != weak
    offset = np.zeros_like(baseline)
    target_peer = baseline[:, peers]
    target_mean = baseline.mean(1)
    if controls is not None:
        offset = actual_anchor - baseline
        target_peer = np.broadcast_to(.9 * controls[:, peers].max(0), target_peer.shape)
        target_mean = np.full_like(target_mean, controls.mean(1).max() - .02)

    previous = None
    cached = None

    def sample(power):
        nonlocal previous, cached
        if previous is None or not np.array_equal(power, previous):
            rates, gradient = model.evaluate(power)
            previous = power.copy()
            cached = (rates + offset, gradient)
        return cached

    def value(power):
        rate, jac = sample(power)
        return -rate[:, weak].mean(), -jac[:, weak].mean(0)

    def feasible(power):
        rate, _ = sample(power)
        return np.r_[(rate[:, peers] - target_peer).ravel(), rate.mean(1) - target_mean]

    def jacobian(power):
        _, jac = sample(power)
        return np.vstack((jac[:, peers].reshape(-1, len(power)), jac.mean(1)))

    limit = model.budget + 2e-10
    bounds = Bounds(start * .01, np.maximum(start, model.upper))
    constraints = [LinearConstraint(model.station, 0., limit),
                   {"type": "ineq", "fun": feasible, "jac": jacobian}]
    fit = minimize(value, start, jac=True, method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"maxiter": 60, "ftol": 1e-9})
    candidate = fit.x
    chosen = (np.isfinite(candidate).all() and np.min(candidate) > 0
              and np.all(model.station @ candidate <= limit + 2e-8)
              and np.min(feasible(candidate)) >= -2e-7 and value(candidate)[0] < value(start)[0] - 1e-7)
    if not chosen:
        candidate = start
    return model, candidate, int(fit.status)
