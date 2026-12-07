"""Joint rate-constrained WMMSE step with per-band and station energy limits."""

import numpy as np
from scipy.optimize import minimize

from hybrid_precoding import NOISE


def adjoint(a):
    return a.conj().swapaxes(-2, -1)


class RateBound:
    """Concave quadratic lower bound tangent to the modeled linear-MMSE rates."""

    def __init__(self, channels, wave, share):
        h, bands, samples, endpoints, dimensions = channels.shape
        users = endpoints // 2
        h_rx = channels.reshape(h, bands, samples, users, 2, dimensions)
        fields = h_rx @ wave[None, :, None, None]
        desired = np.stack([fields[..., u, :, 2 * u:2 * u + 2] for u in range(users)], axis=-3)
        fixed = np.linalg.solve(NOISE * np.eye(2) + fields @ adjoint(fields), desired)
        mse = 1 - (fixed.conj() * desired).sum(-2).real
        if (mse <= 0).any():
            raise ArithmeticError("The receive MSE must be positive.")
        alpha = 1 / mse
        effective = adjoint(h_rx) @ fixed
        norm = (abs(fixed) ** 2).sum(-2)
        scale = share / (bands * samples * np.log(2))
        self.constant = scale * (np.log(alpha) + 1 - alpha * (1 + NOISE * norm)).sum((1, 2, 4))
        weighted = effective * alpha[..., None, :]
        self.quadratic = scale * np.einsum("hbsuik,hbsujk->hubij", weighted, effective.conj(), optimize=True)
        self.linear = np.zeros((h, users, bands, dimensions, 2 * users), dtype=complex)
        pulled = scale * weighted.sum(2)
        for u in range(users):
            self.linear[:, u, ..., 2 * u:2 * u + 2] = pulled[:, :, u]

    def evaluate(self, wave):
        quad = self.quadratic @ wave[None, None]
        penalty = (wave.conj()[None, None] * quad).sum((2, 3, 4)).real
        benefit = (self.linear.conj() * wave[None, None]).sum((2, 3, 4)).real
        return self.constant + 2 * benefit - penalty


def power(wave, ownership):
    """Sum across the dimensions and all streams, one result per band and station."""
    return (abs(wave) ** 2).sum(-1) @ ownership


def fit_modes(case, models, wave, allowed):
    counts = [basis.shape[-1] for basis in case.modes]
    indices = np.flatnonzero((np.arange(wave.shape[2]) < np.asarray(counts)[:, None]).ravel())
    ownership = np.repeat(np.eye(len(counts)), counts, axis=0)
    reshape = (len(wave), -1, wave.shape[-1])
    compressed = wave.reshape(reshape)[:, indices]
    support = allowed.reshape(reshape)[:, indices]
    channels = np.asarray([model[..., indices] for model in models])
    return compressed, support, channels, indices, ownership


def expand(wave, shape, indices):
    out = np.zeros((shape[0], shape[1] * shape[2], shape[3]), dtype=complex)
    out[:, indices] = wave
    return out.reshape(shape)


def caps(wave, ownership, cap):
    energy = power(wave, ownership)
    per_band = np.minimum(1., np.sqrt(1 / np.maximum(energy, 1e-30)))
    wave = wave * (per_band @ ownership.T)[..., None]
    total = power(wave, ownership).sum(0)
    per_station = np.minimum(1., np.sqrt(cap / np.maximum(total, 1e-30)))
    return wave * (per_station @ ownership.T)[None, :, None]


def solve_bound(model, anchor, active, ownership, weak, floor, mean_floor, cap, objective, ridge, warm=None):
    h, users = model.constant.shape
    bands, dimensions, streams = anchor.shape
    stations = len(cap)
    peers = np.arange(users) != weak
    rate_count = h * users
    band_count = bands * stations
    supports = []
    for b, s in np.ndindex(bands, streams):
        coordinates = np.flatnonzero(active[b, :, s])
        if len(coordinates):
            supports.append((b, s, coordinates))
    start = np.zeros(rate_count + band_count + stations) if warm is None else warm

    def primal(dual):
        rate = dual[:rate_count].reshape(h, users)
        lam = np.broadcast_to(rate[:, -1:] / users, rate.shape).copy()
        lam[:, peers] += rate[:, :-1]
        lam[:, weak] += objective
        peak = dual[rate_count:rate_count + band_count].reshape(bands, stations)
        station = dual[-stations:]
        diagonal = ridge + (peak + station[None]) @ ownership.T
        matrix = np.einsum("hu,hubij->bij", lam, model.quadratic, optimize=True)
        matrix[:, np.arange(dimensions), np.arange(dimensions)] += diagonal
        rhs = np.einsum("hu,hubij->bij", lam, model.linear, optimize=True) + ridge * anchor
        wave = np.zeros_like(anchor)
        for b, s, idx in supports:
            wave[b, idx, s] = np.linalg.solve(matrix[b][np.ix_(idx, idx)], rhs[b, idx, s])
        return wave

    def objective_dual(dual):
        wave = primal(dual)
        rates = model.evaluate(wave)
        energy = power(wave, ownership)
        balance = np.column_stack((rates[:, peers] - floor, rates.mean(1) - mean_floor))
        constraint = np.r_[balance.ravel(), (1 - energy).ravel(), cap - energy.sum(0)]
        value = objective @ rates[:, weak] + dual @ constraint - ridge * (abs(wave - anchor) ** 2).sum()
        return value, constraint

    answer = minimize(objective_dual, start, jac=True, method="L-BFGS-B",
                      bounds=[(0., None)] * len(start),
                      options=dict(maxiter=80, ftol=1e-10, gtol=2e-6, maxls=30))
    return caps(primal(answer.x), ownership, cap), answer.x


def check():
    rng = np.random.default_rng(491133)
    shape = (3, 8, 8)
    basis = np.repeat(np.eye(2), 4, axis=0)
    channel_shape = (1, 3, 12, 8, 8)
    h = .4 * (rng.normal(size=channel_shape) + 1j * rng.normal(size=channel_shape))
    cap = np.full(2, 3.)
    before = caps(.12 * (rng.normal(size=shape) + 1j * rng.normal(size=shape)), basis, cap)
    share, weak = .72, 0
    model = RateBound(h, before, share)
    from rate_constrained import evaluate
    weights = np.full(h.shape[1:3], share)
    baseline = evaluate(h, weights, before)
    np.testing.assert_allclose(model.evaluate(before), baseline, atol=2e-11, rtol=0)
    candidate, _ = solve_bound(model, before, np.ones(shape, dtype=bool), basis, weak,
                               .98 * baseline[:, 1:], baseline.mean(1) - .01,
                               cap, np.ones(1), .02)
    for w in (candidate, before * 1.05):
        assert (model.evaluate(w) <= evaluate(h, weights, w) + 1e-10).all()
    certified = evaluate(h, weights, candidate)
    assert certified[0, 0] > baseline[0, 0]
    assert (certified[:, 1:] >= .98 * baseline[:, 1:] - 5e-6).all()
    assert (certified.mean(1) >= baseline.mean(1) - .01 - 5e-6).all()
    assert (power(candidate, basis) <= 1 + 1e-10).all()
    print("rate bound tangency, lower bound, service and clipped power verified", flush=True)
