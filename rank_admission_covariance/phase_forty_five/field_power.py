"""Reuse fixed-direction effective channels throughout the power optimization."""

from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from coordination import DET, IDENTITY, INV
from hybrid_precoding import NOISE
from stream_scale import PowerModel


class FieldPower(PowerModel):
    """Evaluate the original log-det rate and its common-stream derivative."""

    def __init__(self, anchor, hypotheses, cap, share):
        super().__init__(anchor, hypotheses, cap, share)
        bands, _, _, streams = anchor.shape
        users = streams // 2
        flat = self.unit.reshape(bands, -1, streams)
        self.scale = share
        self.grams = []
        self.own = []
        for channel in hypotheses:
            g = (channel @ flat[:, None]).reshape(bands, channel.shape[1], users, 2, streams)
            q = g[..., :, None, :] * g[..., None, :, :].conj()
            self.grams.append(q)
            self.own.append([np.stack([q[:, :, u, :, :, 2 * u + layer] for u in range(users)], axis=2)
                             for layer in (0, 1)])

    def evaluate(self, power):
        full = np.zeros(self.active.shape)
        full[self.active] = power
        curves, slopes = [], []
        for gram, own in zip(self.grams, self.own):
            total = np.einsum("bnuijs,bs->bnuij", gram, full) + NOISE * IDENTITY
            inverse = INV(total)
            left = 2 * inverse
            rate = 2 * np.log2(DET(total))
            correction = []
            for layer, terms in enumerate(own):
                other = total - terms * full[:, None, layer::2, None, None]
                down = INV(other)
                left -= down
                rate -= np.log2(DET(other))
                correction.append(np.einsum("bnuij,bnuji->bnu", down, terms).real)
            trend = np.einsum("bnuij,bnujis->bnus", left, gram).real
            for layer, extra in enumerate(correction):
                for u in range(trend.shape[-2]):
                    trend[:, :, u, 2 * u + layer] += extra[:, :, u]
            rate = rate.mean((0, 1)) * self.scale
            derivative = trend.mean(1).transpose(1, 0, 2)[:, self.active] * self.scale / (len(full) * np.log(2))
            curves.append(rate)
            slopes.append(derivative)
        return np.stack(curves), np.stack(slopes)


def improve(anchor, hypotheses, cap, share, weak):
    model = FieldPower(anchor, hypotheses, cap, share)
    initial = model.initial
    target, _ = model.evaluate(initial)
    peers = np.arange(target.shape[-1]) != weak
    previous, cache = None, None

    def sample(power):
        nonlocal previous, cache
        if previous is None or not np.array_equal(power, previous):
            cache = model.evaluate(power)
            previous = power.copy()
        return cache

    def value(power):
        r, j = sample(power)
        return -r[:, weak].mean(), -j[:, weak].mean(0)

    def slack(power):
        r, _ = sample(power)
        return np.r_[(r[:, peers] - target[:, peers]).ravel(), r.mean(1) - target.mean(1)]

    def jacobian(power):
        _, j = sample(power)
        return np.vstack((j[:, peers].reshape(-1, len(power)), j.mean(1)))

    upper = model.budget + 2e-10
    result = minimize(value, initial, jac=True, method="SLSQP",
                      bounds=Bounds(.01 * initial, np.maximum(model.upper, initial)),
                      constraints=[LinearConstraint(model.station, 0., upper),
                                   {"type": "ineq", "fun": slack, "jac": jacobian}],
                      options={"maxiter": 60, "ftol": 1e-9})
    p = result.x
    if (np.isfinite(p).all() and p.min() > 0 and (model.station @ p <= upper + 2e-8).all()
            and slack(p).min() >= -2e-7 and value(p)[0] < value(initial)[0] - 1e-7):
        return model.wave(p)
    return anchor


def check():
    rng = np.random.default_rng(22642)
    for width in (6, 128):
        sites = 2 if width == 6 else 4
        n = width // sites
        shape = (6, sites, n, 8)
        anchor = .03 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        anchor[1, ..., :2] = 0
        dims = (6, 24, 8, width)
        model = [.3 * (rng.normal(size=dims) + 1j * rng.normal(size=dims)) for _ in range(2)]
        args = (anchor, model, np.full(sites, 5.), .75)
        original = PowerModel(*args)
        fast = FieldPower(*args)
        probes = [fast.initial * rng.uniform(.7, 1.3, len(fast.initial)) for _ in range(20)]
        elapsed = []
        values = []
        for impl in (original, fast):
            begin = perf_counter()
            values.append([impl.evaluate(x) for x in probes])
            elapsed.append(perf_counter() - begin)
        for (rate, gradient), (ra, gr) in zip(*values):
            np.testing.assert_allclose(rate, ra, rtol=1e-11, atol=1e-13)
            np.testing.assert_allclose(gradient, gr, rtol=1e-10, atol=1e-13)
        print("rate and gradient parity", width, "target evaluation speed ratio", elapsed[0] / elapsed[1], flush=True)
