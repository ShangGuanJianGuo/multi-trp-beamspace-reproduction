"""Joint updates in the effective channels of already radiated streams."""
import numpy as np

from hybrid_precoding import energy, rates_and_gradient
from rate_constrained import evaluate


def lift(reference, mixing):
    return reference @ mixing[:, None]


def feasible(reference, mixing, cap):
    """Power projection shared by the serving stations of each transmission."""
    band_power = energy(lift(reference, mixing))
    maximum = band_power.max(axis=1)
    scale = np.minimum(1, 1 / np.sqrt(np.maximum(maximum, 1e-30)))
    mixing = mixing * scale[:, None, None]
    used = energy(lift(reference, mixing)).sum(axis=0)
    normalizer = min(1, np.sqrt(np.min((cap + 1e-12) / np.maximum(used, 1e-30))))
    return mixing * normalizer


def optimize(hypotheses, available, reference, weak, mixer, iterations=32):
    """Maximize the weak UE under both forecast QoS and radiated power caps."""
    bands, _, _, streams = reference.shape
    owners = np.arange(streams) // 2
    support = owners[:, None] == owners if mixer else np.eye(streams, dtype=bool)
    mask = lambda x: np.where(support, x if mixer else x.real, 0)
    keep = np.arange(streams // 2) != weak
    cap = energy(reference).sum(axis=0)
    gram = reference.conj().swapaxes(-2, -1) @ reference
    current = np.broadcast_to(np.eye(streams, dtype=complex), (bands, streams, streams)).copy()
    anchor = evaluate(hypotheses, available, current[:, None])
    minimum = .9 * anchor[:, keep]
    mean_floor = anchor.mean(axis=-1) - .02

    def margins(rate):
        return np.column_stack((rate[:, keep] - minimum, rate.mean(axis=-1) - mean_floor))

    best = anchor[:, weak].min()
    step = .7
    for _ in range(iterations):
        rates, grad = evaluate(hypotheses, available, current[:, None], True)
        grad = grad[:, :, :, 0]
        changes = np.concatenate((grad[:, keep], grad.mean(axis=1, keepdims=True)), axis=1)
        service_normals = list(mask(changes[margins(rates) < .055]))
        power_normals = mask(-(gram @ current[:, None])).transpose(1, 0, 2, 3)
        scaled = energy(lift(reference, current))
        close = np.flatnonzero(scaled.sum(axis=0) > cap - .016)
        service_normals.extend(power_normals[close])
        for band, site in np.argwhere(scaled > .985):
            local = np.zeros_like(current)
            local[band] = power_normals[site, band]
            service_normals.append(local)
        normals = np.asarray(service_normals)
        if len(normals):
            normals = mask(normals)
            norms = np.sqrt((abs(normals)**2).sum(axis=(1, 2, 3), keepdims=True))
            normals = normals / np.maximum(norms, 1e-20)
        direction = mask(grad[:, weak].mean(axis=0))
        for _ in range(5):
            for normal in normals:
                inward = min(0, np.vdot(normal, direction).real)
                direction -= inward * normal
        length = np.linalg.norm(direction)
        if length < 1e-12:
            break
        delta = direction / length
        for _ in range(10):
            proposed = mask(current + step * delta)
            if not mixer:
                proposed = np.maximum(proposed.real, 0).astype(complex)
            candidate = feasible(reference, proposed, cap)
            scores = evaluate(hypotheses, available, candidate[:, None])
            value = scores[:, weak].min()
            if margins(scores).min() >= -1e-10 and value > best + 1e-7:
                current, best = candidate, value
                step = min(1.1, 1.35 * step)
                break
            step *= .5
        else:
            break
    return current


def rank_bank(previous, reference, fitted):
    bands, _, _, streams = reference.shape
    initial = np.broadcast_to(np.eye(streams, dtype=complex), fitted.shape)
    keep = (previous.PATTERNS > 0).all(axis=1)
    patterns = previous.PATTERNS[keep]
    active = previous.ACTIVE[keep]
    options = np.concatenate((initial[None], initial[None] * active[:, None, None],
                              fitted[None] * active[:, None, None]))
    all_two = np.full((1, streams // 2), 2, dtype=np.uint8)
    ranks = np.broadcast_to(np.concatenate((all_two, patterns, patterns))[:, None],
                            (len(options), bands, streams // 2))
    waves = np.stack([lift(reference, shape) for shape in options])
    return options, waves, ranks


def modeled_metrics(channel, prelog, options, weak):
    actual = []
    for shape in options:
        values = [rates_and_gradient(model, model, prelog, shape[:, None], weak, 2.)[1] for model in channel]
        actual.append(np.min(values, axis=0))
    return np.stack(actual)
