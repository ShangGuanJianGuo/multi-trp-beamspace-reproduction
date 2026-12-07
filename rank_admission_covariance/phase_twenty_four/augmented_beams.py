"""Additional coherent directions and an energy-limited rectangular coefficient search."""
import numpy as np

from basis_codec import anchors, orthogonal_part
from common_mixing import feasible, lift
from coordination import phy, role_mask
from hybrid_precoding import energy
from rate_constrained import evaluate


def protected_direction(ensemble, prelog, reference, ctx, base):
    _, jacobian = evaluate(ensemble, prelog, reference, True)
    gradients = jacobian.mean(axis=0)
    others = np.arange(phy.USERS) != ctx.weak
    projected = []
    for component in gradients:
        legal = np.where(role_mask(ctx), component, 0)
        for l, space in enumerate(base):
            legal[:, l] -= space @ (space.conj().swapaxes(-2, -1) @ legal[:, l])
        projected.append(legal)
    projected = np.asarray(projected)
    direction = projected[ctx.weak].copy()
    guards = np.concatenate((projected[others], projected.mean(axis=0, keepdims=True)))
    guard_norms = np.linalg.norm(guards.reshape(len(guards), -1), axis=1)
    guards = guards / np.maximum(guard_norms[:, None, None, None, None], 1e-20)
    for _ in range(6):
        for normal in guards:
            direction -= min(0., np.vdot(normal, direction).real) * normal
    return direction


def energy_direction(field, origin, used):
    remaining = field - (field @ used) @ used.conj().T
    _, _, vector = np.linalg.svd(remaining, full_matrices=False)
    q = orthogonal_part(vector[0].conj(), used)
    if q is None:
        return None
    cross = np.vdot(field @ origin, field @ q)
    return q * np.exp(-1j * np.angle(cross))


def directions(reference, ctx, book, past, derivative=None):
    """One transmit-energy-matched extra direction for each permitted beam."""
    q0 = anchors(reference, ctx.online.roles, book)
    beams = np.zeros_like(reference)
    missed = 0
    for b, l in np.ndindex(reference.shape[:2]):
        used = q0[l][b].copy()
        for stream in np.flatnonzero(ctx.online.roles[:, l].repeat(2)):
            u = stream // 2
            old = reference[b, l, :, stream]
            norm = np.linalg.norm(old)
            if norm < 1e-12:
                continue
            field = past[:, ctx.blocks[b], u, l].reshape(-1, phy.TX)
            proposal = None if derivative is None else orthogonal_part(derivative[b, l, :, stream], used)
            if proposal is None:
                missed += int(derivative is not None)
                proposal = energy_direction(field, old, used)
            if proposal is None:
                proposal = next(v for col in book.T if (v := orthogonal_part(col, used)) is not None)
            beams[b, l, :, stream] = norm * proposal
            used = np.column_stack((used, proposal))
    np.testing.assert_allclose((abs(beams) ** 2).sum(axis=-2), (abs(reference) ** 2).sum(axis=-2),
                               rtol=1e-10, atol=5e-13)
    for b, l in np.ndindex(reference.shape[:2]):
        np.testing.assert_allclose(q0[l][b].conj().T @ beams[b, l], 0., rtol=0., atol=2e-10)
    for sign in (-1, 1):
        np.testing.assert_allclose((abs((reference + sign * beams) / np.sqrt(2)) ** 2).sum(axis=-2),
                                   (abs(reference) ** 2).sum(axis=-2), atol=2e-10, rtol=0.)
    return beams, missed


def optimize(ensemble, prelog, basis, reference, weak, seeds, iterations=40):
    """Optimize common coefficients with hard estimated service and physical power checks."""
    b, _, _, streams = reference.shape
    direct = np.tile(np.eye(streams), (b, 1, 1)).astype(complex)
    anchor = np.concatenate((direct, np.zeros_like(direct)), axis=1)
    owners = np.arange(streams) // 2
    role = np.tile(owners[:, None] == owners, (2, 1))
    gram = basis.conj().swapaxes(-2, -1) @ basis
    cap = energy(reference).sum(axis=0)
    baseline = evaluate(ensemble, prelog, anchor[:, None])
    peers = np.arange(streams // 2) != weak

    def margins(rates):
        return np.column_stack((rates[:, peers] - .90 * baseline[:, peers],
                                rates.mean(axis=1) - baseline.mean(axis=1) + .02))

    current = anchor
    best = baseline[:, weak].min()
    for seed in seeds:
        estimated = evaluate(ensemble, prelog, seed[:, None])
        if margins(estimated).min() >= -1e-10 and estimated[:, weak].min() > best:
            current, best = seed, estimated[:, weak].min()
    observations = [current]
    step = 1.
    for i in range(iterations):
        scores, grad = evaluate(ensemble, prelog, current[:, None], True)
        jac = grad[:, :, :, 0] * role
        gates = np.concatenate((jac[:, peers], jac.mean(axis=1, keepdims=True)), axis=1)
        normals = list(gates[margins(scores) < .055])
        p = energy(lift(basis, current))
        inward = (-(gram @ current[:, None]) * role).transpose(1, 0, 2, 3)
        normals.extend(inward[p.sum(axis=0) > cap - .016])
        for band, station in np.argwhere(p > .985):
            active = np.zeros_like(current)
            active[band] = inward[station, band]
            normals.append(active)
        if normals:
            normals = np.stack(normals)
            size = np.linalg.norm(normals.reshape(len(normals), -1), axis=1)
            normals /= np.maximum(size[:, None, None, None], 1e-20)
        direction = jac[:, weak].mean(axis=0)
        for _ in range(6):
            for normal in normals:
                direction -= min(0., np.vdot(normal, direction).real) * normal
        length = np.linalg.norm(direction)
        if length < 1e-12:
            break
        direction /= length
        for _ in range(12):
            candidate = feasible(basis, (current + step * direction) * role, cap)
            score = evaluate(ensemble, prelog, candidate[:, None])
            value = score[:, weak].min()
            if margins(score).min() >= -1e-10 and value > best + 1e-7:
                current, best = candidate, value
                step = min(1.5, 1.35 * step)
                break
            step *= .5
        else:
            break
        if (i + 1) % 12 == 0:
            observations.append(current)
    observations.append(current)
    return observations
