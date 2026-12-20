"""Projection on the local leakage and power constraints before recertification."""
import numpy as np
from phy_world_v10_1 import sq, EPS, M, OWN, K, R


def projector(l):
    ids = np.flatnonzero(l.external)
    other = l.x.h[ids]
    g = other / np.sqrt(sq(other).sum(axis=1, keepdims=True) + EPS)
    return ids, g, sq(g @ l.base).sum(axis=1)


def correct(l, pr, w, v, claims, iters=6):
    ids, g, old = pr
    x = l.x
    own = x.h[OWN[x.b]]
    scale = np.maximum(sq(own).sum(axis=1), EPS)
    own = own / np.sqrt(scale[:, None])
    noise = (1 + x.i_ext) / scale + sq(own @ v)
    inv_metric = np.linalg.inv(np.eye(M) + 36 * own.conj().T @ own)
    rate = l.r
    delta = np.minimum(.017 * rate, np.maximum(rate - (R + .95), 0))
    sinr = 2 ** (rate - delta) - 1
    cap = old * 1.000 - sq(g @ v)  # Zero nominal leakage increase on visible bystanders!
    for k, ratio in claims.items():
        idx = ids == k
        cap[idx] = old[idx] * ratio - sq(g[idx] @ v)
    new = w.copy()
    identity = np.eye(K)
    coeff = sinr[:, None] * (1 - identity) - identity
    weak = rate < R
    for _ in range(iters):
        y = g @ new
        diff = sq(y).sum(axis=1) - cap
        row = diff > 1e-10
        j = (g[row].conj()[:, :, None] * y[row, None, :]).reshape(-1, M * K)
        inner = own @ new
        d = (coeff * sq(inner)).sum(axis=1) + sinr * noise
        ji = (own.conj()[:, :, None] * (inner * coeff)[:, None, :]).reshape(K, -1)
        jp = (identity[:, None, :] * new[None]).reshape(K, -1)
        budget = sq(new).sum() + sq(v).sum() - 1
        mat = np.vstack((j, ji, new.reshape(1, -1), -jp[weak]))
        rhs = .5 * np.r_[diff[row], d, budget, (l.p - sq(new).sum(axis=0))[weak]]
        if rhs.max() < 1e-7:
            break
        dual = (inv_metric @ mat.reshape(-1, M, K)).reshape(-1, M * K)
        gram = (dual @ mat.conj().T).real
        gram[np.diag_indices_from(gram)] += 1e-6
        active = rhs > 0
        for _ in range(5):
            lam = np.linalg.solve(gram[active][:, active], rhs[active])
            change = gram[:, active] @ lam
            keep = rhs > change + 1e-9
            keep[active] = lam > 0
            if np.array_equal(keep, active) or not keep.any():
                break
            active = keep
        lam = np.linalg.solve(gram[active][:, active], rhs[active])
        new -= (lam @ dual[active]).reshape(M, K)
    return new
