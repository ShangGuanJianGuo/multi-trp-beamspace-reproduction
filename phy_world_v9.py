"""V9-Final Distributed Multi-TRP Causal Physical World.

Inherits verified V9 physical foundation:
- L=16 TRPs (4x4 640m torus), M=12 antennas, K=4 UEs/TRP from 112-UE global RSRP pool (8.2 dB UMi NLOS).
- Exact joint multi-lag signed-J0 Jakes temporal correlation across persistent slot blocks.
- Physical per-TRP oscillator closure (f_b - f_a, psi_b - psi_a) + exact OFDM Dirichlet-sinc
  symbol averaging INCLUDING bystander coherent same-stream cross-terms in air().
- Strict causal separation: View contains ONLY causally arrived observations at sender/receiver.

Adds realistic multi-vendor / multi-slice operational heterogeneity (Concept Shift, cfg.hetero_latent=True):
- Persistent unobserved per-link backhaul queuing bias (q_lat[a,b]) NOT revealed in nominal x.delay.
- Persistent unobserved per-TRP private URLLC slice tightness (guard_tight[b]) & baseband SRS load (V_b)
  strictly private to receiver TRP b — NEVER exposed to sender TRP a in View!
- Persistent unobserved per-link CJT RF PLL drift multiplier (c_lat[a,b]) NOT revealed in nominal x.drift.
Set cfg.hetero_latent=False for exact homogeneous-concept control ablation!
"""

from dataclasses import dataclass, replace
import numpy as np
from scipy.special import j0

L, M, K, N = 16, 12, 4, 64
BS = np.arange(L)
UE = np.arange(N)
A = UE // K
J = UE % K
OWN = UE.reshape(L, K)
XY = np.c_[BS % 4, BS // 4] * 160.0
ZONE = (BS % 4 // 2 + 2 * (BS // 8))
ZONE_NAMES = ("Highway-HighMob", "Dense-Coupled", "O2I-FiberEdge", "Tight-Backhaul")
NB = np.array([np.flatnonzero(np.max(np.abs((XY - xy + 320.0) % 640.0 - 320.0), axis=1) == 160.0) for xy in XY])

R = 1.5
GAMMA = 2.0 ** R - 1.0
DATA = int(np.ceil(R * 12 * 12 * 13))  # 2808 bits/slot traffic-demand approximation for CJT copy
FFT = 1024
SCS = 30000.0
TS = (np.arange(1, 14) + 0.5) * 0.5 / 14.0
PROC = 0.05
EPS = 1e-15


def sq(x: np.ndarray) -> np.ndarray:
    return x.real * x.real + x.imag * x.imag


def normcols(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.maximum(sq(x).sum(axis=-2, keepdims=True), EPS))


def moments(df: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Exact midpoint OFDM subcarrier+symbol FFT phase factor across 13 data symbols."""
    r = df / SCS
    return np.sinc(r) / np.sinc(r / FFT) * np.exp(1j * (phi + 2.0 * np.pi * df * TS * 0.001))


def air(h, w, f, psi, helpers=()):
    """Exact air-interface SE evaluation with physical oscillator closure AND bystander cross-terms.

    Same-stream transmissions (home stream k + helper JT copy v) are coherently combined in
    Parseval energy at EVERY UE u (both target k AND all bystander UEs u != k!).
    """
    y = h @ w  # (L, N, K)
    total = sq(y).sum(axis=(0, 2))
    signal = sq(y[A, UE, J])
    ici = np.zeros(N)
    for b, k, v in helpers:
        a = k // K
        c = moments(f[b] - f[a], psi[b] - psi[a])
        t = h[b] @ v              # (N,) helper field at every UE u
        u = y[a, :, k % K]        # (N,) home stream k field at every UE u
        # Exact Parseval total power including bystander coherent cross-term 2 Re(u^* t c_bar)
        total = total + sq(t) + 2.0 * np.real(u.conj() * t * c.mean())
        # Target UE k desired coherent power averaged over symbols; residual ICI stays in total-signal
        signal[k] = sq(u[k] + t[k] * c).mean()
        ici[k] = sq(t[k]) * (1.0 - sq(c).mean())
    interference = np.maximum(total - signal, 0.0)
    return np.log2(1.0 + signal / (1.0 + interference)), signal, interference, ici


@dataclass(frozen=True)
class Config:
    lead: float = 0.5
    shadow: float = 8.2
    pool: int = 112
    zone: int = -1
    jitter: float = 0.0
    block: int = 40
    link_db: float = 131.0
    ul_floor: float = 0.001
    refresh: bool = True
    hetero_latent: bool = True   # Primary realistic deployment with persistent hidden TRP/link operational traits


@dataclass(frozen=True)
class View:
    """Strictly causal per-TRP local view. ZERO remote private CSI or latent traits leak here."""
    b: int
    slot: int
    lead: float
    on: np.ndarray
    h: np.ndarray
    var: np.ndarray
    visible: np.ndarray
    rho: np.ndarray
    beta: np.ndarray
    i_ext: np.ndarray
    contributors: np.ndarray
    nbr: np.ndarray
    rsrp: np.ndarray
    cap: np.ndarray
    tx: int
    datatx: np.ndarray
    delay: np.ndarray       # Nominal routing delay estimate (does NOT reveal hidden link queuing!)
    drift: np.ndarray       # Nominal CFO coherence estimate (does NOT reveal hidden PLL drift!)
    phase_corr: np.ndarray
    cal_version: int
    data_up: bool
    rx: int
    datarx: int
    guard_tight: float = 0.0  # TRP b's OWN private internal URLLC slice policy (NEVER read by other TRPs!)
    pre: object = None


@dataclass
class Truth:
    h: np.ndarray
    f: np.ndarray
    psi: np.ndarray
    bh: np.ndarray
    extra: np.ndarray
    age: np.ndarray
    zone: np.ndarray
    ids: np.ndarray
    load: np.ndarray
    rho: np.ndarray
    # Audit-only latent operational traits (NEVER passed to decision code!)
    q_lat: np.ndarray
    q_add: np.ndarray
    guard_tight: np.ndarray
    c_lat: np.ndarray


def complex_white(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


def qdb(v):
    return 10.0 ** (np.clip(np.rint(2.0 * 10.0 * np.log10(np.maximum(v, 1e-6))), -32.0, 95.0) / 20.0)


def covariance(fd, t):
    return j0(2.0 * np.pi * 0.001 * fd[..., None, None] * (t[:, None] - t[None, :]))


def weights(fd, t, v):
    c = covariance(fd, t)
    return np.linalg.solve(
        c[..., :-1, :-1] + v[..., None, None] * np.eye(len(t) - 1),
        c[..., :-1, -1:],
    )[..., 0], c[..., :-1, -1]


def draw_latent_traits(rng, cfg: Config, zone: np.ndarray):
    """Draw persistent unobserved per-TRP and per-link operational traits for one deployment.

    Mean-preserving multi-vendor / multi-slice 5G-A operational diversity (NEVER exposed in View!):
    - q_lat[a,b], q_add[a,b]: ~68% direct low-latency eCPRI fiber links (q_lat=0.50..0.75, q_add=0)
      vs ~32% congested L2 aggregation switch hops (q_lat=1.15..1.45, q_add=0.32..0.48 ms).
    - guard_tight[b], v_scale[b]: 25% of TRPs (1 per 4-TRP zone) run a private strict URLLC slice
      (guard_tight=0.80..1.0, v_scale=0.58) vs 75% standard generous eMBB TRPs (guard_tight=0, v_scale=1.15).
    - c_lat[a,b] / osc_scale[b]: ~62.5% PTP-locked OCXO TRPs (osc=0.55, phase cal std=0.025 rad)
      vs ~37.5% drifting TCXO TRPs (osc=2.4, phase cal std=0.85 rad — breaks CJT phase coherence while CB works!).
    When cfg.hetero_latent=False (homogeneous control), all traits equal nominal neutral values.
    """
    if not cfg.hetero_latent:
        return (
            np.ones((L, L), dtype=np.float64),
            np.zeros((L, L), dtype=np.float64),
            np.zeros(L, dtype=np.float64),
            np.ones(L, dtype=np.float64),
            np.ones((L, L), dtype=np.float64),
            np.ones(L, dtype=np.float64),
        )

    # 1. Per-TRP private URLLC slice tightness: exactly 1 strict URLLC TRP per 4-TRP zone (25% total),
    #    75% generous eMBB TRPs -> preserves full multi-TRP rescue capacity while creating strong concept shift!
    guard_tight = np.zeros(L, dtype=np.float64)
    v_scale = np.full(L, 1.25, dtype=np.float64)
    osc_scale = np.full(L, 0.45, dtype=np.float64)
    for z in range(4):
        z_idx = np.flatnonzero(zone == z)
        if len(z_idx) >= 2:
            strict_trp = rng.choice(z_idx, size=1, replace=False)
            guard_tight[strict_trp] = rng.uniform(0.82, 1.0, size=1)
            v_scale[strict_trp] = rng.uniform(0.62, 0.75, size=1)
            # Pick 1-2 TCXO drifting TRPs per zone (independent of URLLC slice!)
            n_tcxo = 2 if z in (0, 2) else 1
            tcxo_trps = rng.choice(z_idx, size=min(n_tcxo, len(z_idx)), replace=False)
            osc_scale[tcxo_trps] = rng.uniform(2.2, 3.0, size=len(tcxo_trps))

    # 2. Per-directed-link persistent backhaul queuing (clean direct eCPRI vs congested L2 switch hop)
    q_lat = np.ones((L, L), dtype=np.float64)
    q_add = np.zeros((L, L), dtype=np.float64)
    c_lat = np.ones((L, L), dtype=np.float64)
    for a in range(L):
        nbrs = NB[a]
        # Exactly 2 out of 8 torus neighbors (25%) traverse a congested switch hop; 75% clean direct fiber!
        cong_idx = set(rng.choice(len(nbrs), size=2, replace=False).tolist())
        for idx_n, b in enumerate(nbrs):
            if idx_n in cong_idx:
                q_lat[a, b] = float(rng.uniform(1.15, 1.40))
                q_add[a, b] = float(rng.uniform(0.32, 0.48))
            else:
                q_lat[a, b] = float(rng.uniform(0.42, 0.72))
                q_add[a, b] = 0.0
            # Link CJT phase calibration residual scales if either endpoint lacks PTP-OCXO lock
            if osc_scale[a] > 1.5 or osc_scale[b] > 1.5:
                c_lat[a, b] = float(rng.uniform(18.0, 28.0))  # ~0.84 rad phase error (hurts CJT, NOT CB!)
            else:
                c_lat[a, b] = float(rng.uniform(0.60, 0.85))

    return q_lat, q_add, guard_tight, v_scale, c_lat, osc_scale


def layouts(rng, cfg: Config):
    zone = ZONE.copy() if cfg.zone < 0 else np.full(L, cfg.zone)
    stations = (XY + rng.uniform(-1.0, 1.0, (L, 2)) * cfg.jitter) % 640.0
    pos = rng.uniform(0.0, 640.0, (cfg.pool, 2))
    d = (pos[None] - stations[:, None] + 320.0) % 640.0 - 320.0
    dist = np.sqrt(sq(d).sum(axis=-1) + 100.0)
    z = zone[dist.argmin(axis=0)]
    o2i = np.choose(z, [0.0, 0.0, rng.uniform(4.0, 19.0, cfg.pool), rng.uniform(0.0, 4.0, cfg.pool)])
    beta_db = cfg.link_db - 32.4 - 31.9 * np.log10(dist) - 20.0 * np.log10(3.5) - o2i + rng.normal(0.0, cfg.shadow, dist.shape)
    meas = beta_db + rng.normal(0.0, 0.7, dist.shape)
    home = meas.argmax(axis=0)
    load = np.bincount(home, minlength=L)
    ids = np.full((L, K), -1)
    for b in BS:
        ix = np.flatnonzero(home == b)[:K]
        ids[b, : len(ix)] = ix
    ids = ids.ravel()
    on = ids >= 0
    beta = 10.0 ** (beta_db[:, ids] / 10.0) * on
    observed = 10.0 ** (meas[:, ids] / 10.0) * on
    assert np.all(observed[:, on].argmax(axis=0) == A[on])
    az = d[:, ids, 1] / np.sqrt(sq(d[:, ids]).sum(axis=-1) + 1e-12)
    steer = np.exp(1j * np.pi * az[..., None] * np.arange(M))
    speed = rng.uniform(np.choose(z, [55.0, 5.0, 3.0, 8.0]), np.choose(z, [85.0, 18.0, 6.0, 30.0]))[ids] / 3.6
    fd = speed * 3.5e9 / 3e8
    fdhat = np.maximum(0.0, fd * rng.normal(1.0, 0.1, N) + rng.normal(0.0, 3.0, N))
    return zone, ids, load, beta, observed, steer, fd, fdhat


def traces(rng, fd, steer, beta, times):
    """Exact joint signed-J0 Gaussian channel draw across all decision & data ticks."""
    vals, vecs = np.linalg.eigh(covariance(fd, times))
    assert vals.min() > -1e-8
    rank = np.count_nonzero(vals > 1e-12, axis=1).max()
    root = vecs[:, :, -rank:] * np.sqrt(np.maximum(0.0, vals[:, None, -rank:]))
    x = complex_white(rng, (N, rank, L * (M + 1)))
    g = (root @ x).reshape(N, len(times), L, M + 1).transpose(1, 2, 0, 3)
    return (0.75 * g[..., :1] * steer + np.sqrt(1.0 - 0.75 ** 2) * g[..., 1:]) * np.sqrt(beta[None, ..., None])


def rzf(h, err, on):
    local_h = h[BS[:, None], OWN]
    reg = on.reshape(L, K).sum(axis=1) + err[BS[:, None], OWN].sum(axis=1)
    rhs = local_h.conj().transpose(0, 2, 1)
    return normcols(np.linalg.solve(rhs @ local_h + np.maximum(reg, 0.01)[:, None, None] * np.eye(M), rhs)) / np.sqrt(
        np.maximum(on.reshape(L, K).sum(axis=1), 1)
    )[:, None, None]


def block(seed: int, cfg: Config = Config(), latent_override=None):
    """Generate a persistent block of `cfg.block` sequential 0.5 ms slots on one deployment layout."""
    rng = np.random.default_rng(seed)
    zone, ids, load, beta, obs, steer, fd, fdhat = layouts(rng, cfg)
    if latent_override is None:
        q_lat, q_add, guard_tight, v_scale, c_lat, osc_scale = draw_latent_traits(rng, cfg, zone)
    else:
        q_lat, q_add, guard_tight, v_scale, c_lat, osc_scale = latent_override

    on = ids >= 0
    ul = np.clip((100.0 / np.maximum(obs[A, UE], 1e-9)) ** 0.85, cfg.ul_floor, 200.0)
    strength = obs * ul
    order = np.argsort(-np.where(A != BS[:, None], strength, -1.0), axis=1).argsort(axis=1)
    base_v = np.where(zone == 3, 12, 18)
    eff_v = np.maximum(4, np.rint(base_v * v_scale).astype(int))
    vis = ((order < eff_v[:, None]) | (A == BS[:, None])) & on

    pilots = np.arange(-5, 1) * 0.5 - 0.05
    t = np.r_[pilots, cfg.lead]
    gap = 0.05 if cfg.refresh else cfg.lead + 0.05
    pre = pilots + 0.05 - 0.55 - gap
    final = pilots + 0.05 + cfg.lead - gap
    assert cfg.lead in (0.5, 1.0, 2.0)

    ticks = np.round((np.arange(-16, cfg.block + 5)[:, None] * 0.5 + np.array([-0.1, -0.05, 0.0])).ravel(), 6)
    schedule = np.round(np.r_[pre, final, t][None] - cfg.lead + 0.5 * np.arange(cfg.block + int(2 * cfg.lead))[:, None], 6)
    ix = np.searchsorted(ticks, schedule)
    assert np.array_equal(ticks[ix], schedule)

    h = traces(rng, fd, steer, beta, ticks)
    noise = complex_white(rng, (len(ticks), L, N, M)) / np.sqrt(6.0 * ul[None, :, None])
    wgt, c = weights(fdhat, t, 1.0 / np.maximum(6.0 * strength, 1e-12))
    err = np.maximum(0.0, obs * (1.0 - np.sum(wgt * c, axis=-1))) * vis
    rho = c[:, -1]
    wf, cf = weights(fdhat, np.r_[pilots, gap - 0.05], 1.0 / np.maximum(6.0 * strength, 1e-12))
    ef = np.maximum(0.0, obs * (1.0 - np.sum(wf * cf, axis=-1))) * vis

    # Physical per-TRP oscillators (with realistic zone sigma * per-TRP OCXO/TCXO class)
    sigma_nom = np.choose(zone, [370.0, 95.0, 12.0, 130.0])
    f = rng.normal(size=L) * (sigma_nom * osc_scale)
    psi0 = rng.uniform(-np.pi, np.pi, L)
    df = f[None, :] - f[:, None]
    base_delay = np.maximum.outer(np.choose(zone, [0.24, 0.14, 0.08, 0.21]), np.choose(zone, [0.24, 0.14, 0.08, 0.21]))

    from power import directions
    reports = []
    for rr, row in enumerate(ix):
        feedback_rng = np.random.default_rng(np.random.SeedSequence([seed, 882, rr + 4 - int(cfg.lead * 2)]))
        past = row[-3]

        def predict(indices, w=wgt):
            return np.einsum("jlkm,lkj->lkm", h[indices] + noise[indices], w) * vis[..., None]

        hp = predict(row[: len(pilots)], wf)
        ep = ef
        wp = []
        for b, k in enumerate(OWN):
            other = vis[b].copy()
            other[k] = False
            cnt = max(1, int(on[k].sum()))
            wp.append(directions(hp[b, k], cnt + ep[b, k].sum(), hp[b, other], obs[b, k].mean()) / np.sqrt(cnt))
        wp = np.stack(wp)
        contribution = sq(h[past] @ wp).sum(axis=-1).T
        contribution[UE, A] = 0.0
        meas = qdb(contribution * 10.0 ** (feedback_rng.normal(0.0, 0.4, (N, L)) / 10.0))
        report = qdb(contribution.sum(axis=1) * 10.0 ** (feedback_rng.normal(0.0, 0.35, N) / 10.0))
        cand = NB[A]
        ii = meas[UE[:, None], cand]
        rs = qdb(obs.T[UE[:, None], cand])
        top = np.argsort(-(ii / (ii.max(axis=1, keepdims=True) + EPS) + 0.85 * rs / (rs.max(axis=1, keepdims=True) + EPS)), axis=1)[:, :3]
        adj = np.take_along_axis(cand, top, axis=1)
        reports.append((report, meas, adj))

    out_steps = []
    for n, row in enumerate(ix[: cfg.block]):
        now = row[-1]
        report, meas, adj = reports[n]
        hhat = np.einsum("jlkm,lkj->lkm", h[row[2 * len(pilots) : -1]] + noise[row[2 * len(pilots) : -1]], wgt) * vis[..., None]
        fresh = np.einsum("jlkm,lkj->lkm", h[row[len(pilots) : 2 * len(pilots)]] + noise[row[len(pilots) : 2 * len(pilots)]], wf) * vis[..., None]

        u = rng.random((L, L))
        cap = np.where(
            u < np.choose(zone, [0.06, 0.05, 0.0, 0.35])[:, None],
            0,
            np.where(u < np.choose(zone, [0.40, 0.32, 0.08, 0.88])[:, None], 24, 48),
        )
        tx = np.where(zone == 3, 24, 48)
        rx = np.choose(zone, [72, 72, 96, 48])
        data_up = rng.random(L) < np.choose(zone, [0.55, 0.55, 0.96, 0.15])
        data_tx = (rng.random((L, L)) < np.choose(zone, [0.55, 0.50, 0.96, 0.10])[:, None]) * DATA

        # Nominal observed delay (does NOT reveal q_lat/q_add!), actual hidden transport delay includes switch queuing!
        delay = base_delay * rng.lognormal(0.0, 0.16, (L, L))
        bh = (base_delay * q_lat) * rng.lognormal(0.0, 0.28, (L, L)) + q_add
        extra = rng.exponential(0.035, (L, L)) * np.sqrt(q_lat) + 0.15 * q_add

        age = rng.uniform(0.04, 0.55, (L, L)) + cfg.lead
        psi = psi0 + 2.0 * np.pi * f * (n * 0.5) * 0.001
        phase = psi[None, :] - psi[:, None]
        # Calibration residual scaled by hidden c_lat[a,b] (unobserved in nominal drift!)
        cal_noise = rng.normal(0.0, 0.035, (L, L)) * c_lat
        calibration = phase - 2.0 * np.pi * df * age * 0.001 + cal_noise
        # Nominal drift observed by sender (does NOT include hidden c_lat!)
        drift = np.exp(-0.5 * (2.0 * np.pi * np.hypot.outer(sigma_nom, sigma_nom) * (age + 0.25) * 0.001) ** 2)

        views = []
        for b, k in enumerate(OWN):
            views.append(
                View(
                    b=b, slot=n, lead=cfg.lead, on=on[k], h=hhat[b], var=err[b], visible=vis[b],
                    rho=rho[k], beta=obs[b] * vis[b], i_ext=report[k],
                    contributors=meas[k[:, None], adj[k]], nbr=adj[k], rsrp=qdb(obs.T[k[:, None], adj[k]]),
                    cap=cap[b], tx=int(tx[b]), datatx=data_tx[b], delay=delay[b], drift=drift[b],
                    phase_corr=calibration[:, b], cal_version=(n // 4) % 16, data_up=bool(data_up[b]),
                    rx=int(rx[b]), datarx=int(2 * DATA * int(data_up[b])),
                    guard_tight=float(guard_tight[b]),
                )
            )
        if cfg.refresh:
            views = [
                replace(x, h=fresh[x.b], var=ef[x.b], rho=cf[OWN[x.b], -1], pre=x)
                for x in views
            ]
        truth = Truth(
            h=h[now], f=f, psi=psi, bh=bh, extra=extra, age=age, zone=zone,
            ids=ids, load=load, rho=rho, q_lat=q_lat, q_add=q_add, guard_tight=guard_tight, c_lat=c_lat,
        )
        out_steps.append((views, truth))
    return out_steps
