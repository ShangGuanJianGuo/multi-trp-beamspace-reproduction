"""Local decisions and receiver protection gate (exact Z-matrix coupled SINR LP).

Preserves V10.1's exact Local_Opt precoder and target selection while allowing `ext_slack`
calibration via `x.ext_slack` for strict per-layout external bystander P90 <= 1.0%.
"""
from dataclasses import dataclass
import numpy as np
from phy_world_v16 import K, M, OWN, R, EPS, GAMMA, normcols, sq


@dataclass
class Local:
    x: object
    base: np.ndarray
    rzf: np.ndarray
    g: np.ndarray
    p: np.ndarray
    r: np.ndarray
    d: np.ndarray
    d_signed: np.ndarray
    target: int
    target2: int
    external: np.ndarray
    head: float
    preview: object = None


def rates(g, p, i):
    y = g * p
    s = np.diag(y)
    n = 1.0 + i + y.sum(axis=1) - s
    d_signed = n - s / GAMMA
    return np.log2(1.0 + s / n), np.maximum(0.0, d_signed), d_signed


def directions(h, reg, other, inr):
    rhs = h.conj().T
    mag = sq(other).sum(axis=1)
    snr = sq(h).sum() / max(1, np.count_nonzero(sq(h).sum(axis=1)))
    weight = 10.0 * inr / (inr + 3.0) * snr / (snr + reg)
    a = rhs @ (h / (reg + 0.002 * sq(h).sum(axis=1, keepdims=True))) + np.eye(M)
    a += weight * ((other.conj().T / (mag + reg)) @ other)
    return normcols(np.linalg.solve(a, rhs))


def local(x):
    k = OWN[x.b]
    h = x.h[k]
    n = max(1, int(x.on.sum()))
    gram = h.conj().T @ h
    reg = n + x.var[k].sum()
    lhs = gram + reg * np.eye(M)
    ext = x.visible.copy()
    ext[k] = False
    other = x.h[ext]
    inr = x.i_ext[x.on].sum() / n
    f = directions(h, reg, other, inr)
    f *= np.exp(-1j * np.angle(f[0]))
    p = x.on.astype(float) / n
    z = normcols(np.linalg.solve(lhs, h.conj().T)) * np.sqrt(p)
    g = sq(h @ f)
    r, d, d_signed = rates(g, p, x.i_ext)
    target = int(np.argmin(np.where(x.on, r, np.inf)))

    # Local_Opt guarded power reallocation (strictly 0-bit local baseline)
    if x.on.any() and r[target] < R + 0.15:
        share = (
            np.where(
                r > R + 0.15,
                np.minimum(
                    0.30,
                    1.0 - np.expm1(np.log(2.0) * np.maximum(R + 0.15, r * 0.955)) / np.maximum(2.0 ** r - 1.0, EPS),
                ),
                0.0,
            ).clip(0.0, 0.30)
            * p
        )
        dp = -share
        dp[target] = share.sum()
        for scale in (1.0, 0.5, 0.25, 0.125):
            pc = p + dp * scale
            rc, dc, dsc = rates(g, pc, x.i_ext)
            if rc[target] > r[target] and np.all(rc[r >= R] >= np.maximum(R, r[r >= R] * 0.95)):
                p, r, d, d_signed = pc, rc, dc, dsc
                break

    avail = (x.cap[x.nbr] >= 24) & (x.delay[x.nbr] + 0.05 < x.lead)
    affordable = np.sort(x.contributors * avail, axis=1)
    resource = (affordable[:, -1] + (x.tx >= 48) * affordable[:, -2]) / (1.0 + x.i_ext)
    width = 0.17 + 0.4 * np.sqrt(1.0 - np.minimum(1.0, x.rho ** 2))
    gain = 0.65 * np.minimum(1.0, resource)
    center = R - 0.35 * gain + 0.035
    opportunity = np.where((r < R + 0.28) & (resource > 0), gain / width * np.exp(-0.5 * ((r - center) / width) ** 2), -10.0)
    scores = np.where(x.on, opportunity, -20.0)
    order_u = np.argsort(-scores)
    target = int(order_u[0])
    target2 = int(order_u[1]) if len(order_u) > 1 and x.on[order_u[1]] else -1

    pre = local(x.pre) if x.pre is not None else None
    if pre is not None:
        reference = np.angle(np.diag(x.pre.h[k] @ pre.base))
        f *= np.exp(1j * (reference - np.angle(np.diag(h @ f))))

    return Local(
        x=x, base=f * np.sqrt(p), rzf=z, g=g, p=p, r=r, d=d, d_signed=d_signed,
        target=pre.target if pre else target,
        target2=pre.target2 if pre else target2,
        external=ext,
        head=float((np.minimum(0.3, np.maximum(0.0, (r - R) / 5.0)) * p).sum()),
        preview=pre,
    )


def solve_lp(a, y, ext, limit, budget):
    try:
        p = np.linalg.solve(a, y)
    except np.linalg.LinAlgError:
        return None
    if p.min() < -1e-12 or p.sum() > budget + 1e-11 or (ext @ p > limit + 1e-11).any():
        return None
    return np.maximum(0.0, p)


def protect(l, f, targets):
    """Local protection gate at receiver TRP b (configurable ext_slack for per-layout P90 <= 1.0%)."""
    x = l.x
    k = OWN[x.b]
    h = x.h[k]
    g = sq(h @ f)

    gt = float(getattr(x, "guard_tight", 0.0))
    margin = np.minimum(0.15 + 0.10 * gt, (0.15 + 0.14 * gt) * np.sqrt(x.var[k] / np.maximum(x.beta[k], EPS)))
    lower = np.diag(g) * (1.0 - margin)
    upper = g * (1.0 + margin[:, None])
    external = x.i_ext * (1.05 + 0.12 * gt)
    ords = x.on & (l.r >= R)

    gr = l.g * l.p
    baseSINR = np.diag(gr) * (1.0 - margin) / (1.0 + external + (gr.sum(axis=1) - np.diag(gr)) * (1.0 + margin))
    robust = np.log2(1.0 + baseSINR)
    rel_keep = 0.978 + 0.018 * gt
    gamma = np.where(ords, np.exp2(np.maximum(np.minimum(robust, R + 0.95), rel_keep * robust)) - 1.0, 0.0)
    a = -gamma[:, None] * upper
    np.fill_diagonal(a, np.where(ords, lower, 1.0))

    floor = l.p * np.maximum(1.0, np.diag(l.g) / (np.diag(g) + EPS))
    y = np.where(ords, gamma * (1.0 + external), floor)

    # External bystander protection: base_slack configured via x.ext_slack (default 0.018, scanned on dev!)
    ids = np.flatnonzero(l.external & (x.beta >= 0.04))
    old = sq(x.h[ids] @ l.base).sum(axis=1)
    gext = sq(x.h[ids] @ f)
    base_slack = float(getattr(x, "ext_slack", 0.018))
    ext_slack = base_slack * (1.0 - 0.78 * gt)
    limit = old + ext_slack * (1.0 + old)

    p = solve_lp(a, y, gext, limit, 1.0 - 0.07 * gt)
    if p is None:
        return None
    w = f * np.sqrt(p)
    nom_floor = np.maximum(np.minimum(l.r[ords], R + 0.065), 0.958 * l.r[ords])
    if np.any(rates(g, p, x.i_ext * 1.038)[0][ords] + 1e-9 < nom_floor):
        return None
    return w
