"""V11-WCL Distributed Multi-TRP Causal Physical World (BLAS-Thread-Deterministic, CB-Focused).

Preserves the exact V10.1 16-TRP (4x4 wraparound, M=12, K=4, N=64, 3.5 GHz, 0.5 ms slot)
wireless physics while adding:
1. Configurable `ext_slack` in Config/View for principled dev-set calibration of per-layout
   worst-slot external bystander P90 <= 1.0%.
2. Optional `burst_load` flag for short-term traffic/interference burst stress testing under
   Regime II per-TRP token-bucket control policing.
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
PROC = 0.05
EPS = 1e-15


def sq(x: np.ndarray) -> np.ndarray:
    return x.real * x.real + x.imag * x.imag


def normcols(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.maximum(sq(x).sum(axis=-2, keepdims=True), EPS))


def air_cb(h: np.ndarray, w: np.ndarray):
    """Exact air-interface SE evaluation for Coordinated Beamforming (no CJT data duplication)."""
    y = h @ w  # (L, N, K)
    total = sq(y).sum(axis=(0, 2))
    signal = sq(y[A, UE, J])
    interference = np.maximum(total - signal, 0.0)
    return np.log2(1.0 + signal / (1.0 + interference)), signal, interference


@dataclass(frozen=True)
class Config:
    lead: float = 0.5
    shadow: float = 8.2
    pool: int = 112
    zone: int = -1
    jitter: float = 0.0
    block: int = 160
    link_db: float = 131.0
    ul_floor: float = 0.001
    refresh: bool = True
    hetero_latent: bool = True
    het_cong: bool = True
    het_guard: bool = True
    het_sync: bool = True
    switch_slot: int = -1
    guard_switch_slot: int = -1
    ext_slack: float = 0.018
    burst_load: bool = False  # If True, inject 20-slot burst windows with intensified link/interference pressure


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
    delay: np.ndarray
    rx: int
    guard_tight: float = 0.0
    ext_slack: float = 0.018
    pre: object = None


@dataclass
class Truth:
    h: np.ndarray
    bh: np.ndarray
    age: np.ndarray
    zone: np.ndarray
    ids: np.ndarray
    load: np.ndarray
    rho: np.ndarray
    q_lat: np.ndarray
    q_add: np.ndarray
    guard_tight: np.ndarray
    visible_by_trp: np.ndarray  # (L, N) bool for post-hoc visible vs invisible bystander audit ONLY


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
    """Draw persistent unobserved per-TRP & per-link operational traits + disjoint rotated states."""
    use_cong = cfg.hetero_latent and cfg.het_cong
    use_guard = cfg.hetero_latent and cfg.het_guard
    use_sync = cfg.hetero_latent and cfg.het_sync

    guard_tight = np.zeros(L, dtype=np.float64)
    guard_tight_sw = np.zeros(L, dtype=np.float64)
    v_scale = np.ones(L, dtype=np.float64)
    osc_scale = np.ones(L, dtype=np.float64)

    if use_guard:
        v_scale[:] = 1.25
        for z in range(4):
            z_idx = np.flatnonzero(zone == z)
            if len(z_idx) >= 2:
                pick = rng.choice(z_idx, size=2, replace=False)
                guard_tight[pick[0]] = rng.uniform(0.82, 1.0)
                v_scale[pick[0]] = rng.uniform(0.62, 0.75)
                guard_tight_sw[pick[1]] = rng.uniform(0.82, 1.0)

    if use_sync:
        osc_scale[:] = 0.45
        for z in range(4):
            z_idx = np.flatnonzero(zone == z)
            if len(z_idx) >= 2:
                n_tcxo = 2 if z in (0, 2) else 1
                tcxo_trps = rng.choice(z_idx, size=min(n_tcxo, len(z_idx)), replace=False)
                osc_scale[tcxo_trps] = rng.uniform(2.2, 3.0, size=len(tcxo_trps))

    q_lat = np.ones((L, L), dtype=np.float64)
    q_add = np.zeros((L, L), dtype=np.float64)
    q_lat_sw = np.ones((L, L), dtype=np.float64)
    q_add_sw = np.zeros((L, L), dtype=np.float64)
    c_lat = np.ones((L, L), dtype=np.float64)

    for a in range(L):
        nbrs = NB[a]
        if use_cong:
            perm_n = rng.permutation(len(nbrs))
            cong_idx = set(perm_n[:2].tolist())
            cong_sw_idx = set(perm_n[2:4].tolist())
            for idx_n, b in enumerate(nbrs):
                if idx_n in cong_idx:
                    q_lat[a, b] = float(rng.uniform(1.15, 1.40))
                    q_add[a, b] = float(rng.uniform(0.32, 0.48))
                else:
                    q_lat[a, b] = float(rng.uniform(0.42, 0.72))
                    q_add[a, b] = 0.0
                if idx_n in cong_sw_idx:
                    q_lat_sw[a, b] = float(rng.uniform(1.15, 1.40))
                    q_add_sw[a, b] = float(rng.uniform(0.32, 0.48))
                else:
                    q_lat_sw[a, b] = float(rng.uniform(0.42, 0.72))
                    q_add_sw[a, b] = 0.0
        if use_sync:
            for b in nbrs:
                if osc_scale[a] > 1.5 or osc_scale[b] > 1.5:
                    c_lat[a, b] = float(rng.uniform(18.0, 28.0))
                else:
                    c_lat[a, b] = float(rng.uniform(0.60, 0.85))

    return q_lat, q_add, guard_tight, guard_tight_sw, v_scale, c_lat, osc_scale, q_lat_sw, q_add_sw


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
    """Exact joint signed-J0 Gaussian channel draw via UNIQUE Cholesky factor (BLAS-thread-invariant!)."""
    cov = covariance(fd, times) + 1e-7 * np.eye(len(times), dtype=np.float64)[None, :, :]
    chol = np.linalg.cholesky(cov)
    x = complex_white(rng, (N, len(times), L * (M + 1)))
    g = (chol @ x).reshape(N, len(times), L, M + 1).transpose(1, 2, 0, 3)
    return (0.75 * g[..., :1] * steer + np.sqrt(1.0 - 0.75 ** 2) * g[..., 1:]) * np.sqrt(beta[None, ..., None])


def block(seed: int, cfg: Config = Config(), latent_override=None):
    """Generate a persistent block of `cfg.block` sequential 0.5 ms slots on one deployment layout.
    Draws identical RNG stream to V10.1 when `burst_load=False` so physical channels match bit-for-bit!
    """
    rng = np.random.default_rng(seed)
    zone, ids, load, beta, obs, steer, fd, fdhat = layouts(rng, cfg)
    if latent_override is None:
        q_lat, q_add, guard_tight, guard_tight_sw, v_scale, c_lat, osc_scale, q_lat_sw, q_add_sw = draw_latent_traits(rng, cfg, zone)
    else:
        q_lat, q_add, guard_tight, v_scale, c_lat, osc_scale = latent_override
        q_lat_sw, q_add_sw, guard_tight_sw = q_lat, q_add, guard_tight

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

    # Consume identical RNG draws as V10.1 so channels/delays remain 100% reproducible
    sigma_nom = np.choose(zone, [370.0, 95.0, 12.0, 130.0])
    _f = rng.normal(size=L) * (sigma_nom * osc_scale)
    _psi0 = rng.uniform(-np.pi, np.pi, L)
    base_delay = np.maximum.outer(np.choose(zone, [0.24, 0.14, 0.08, 0.21]), np.choose(zone, [0.24, 0.14, 0.08, 0.21]))

    from power_v11 import directions
    reports = []
    for rr, row in enumerate(ix):
        feedback_rng = np.random.default_rng(np.random.SeedSequence([seed, 882, rr + 4 - int(cfg.lead * 2)]))
        past = row[-3]
        hp = np.einsum("jlkm,lkj->lkm", h[row[: len(pilots)]] + noise[row[: len(pilots)]], wf) * vis[..., None]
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

    # Optional bursty traffic schedule (independent RNG stream so baseline slots never shift)
    burst_mask = np.zeros((cfg.block, L), dtype=bool)
    if cfg.burst_load:
        brng = np.random.default_rng(np.random.SeedSequence([seed, 9911]))
        for b in range(L):
            # Two non-overlapping 18-slot high-pressure bursts during steady [40, 160)
            s1 = int(brng.integers(45, 85))
            s2 = int(brng.integers(105, 138))
            burst_mask[s1 : min(cfg.block, s1 + 18), b] = True
            burst_mask[s2 : min(cfg.block, s2 + 18), b] = True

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
        _data_up = rng.random(L) < np.choose(zone, [0.55, 0.55, 0.96, 0.15])
        _data_tx = rng.random((L, L)) < np.choose(zone, [0.55, 0.50, 0.96, 0.10])[:, None]

        ql_now = q_lat_sw if (cfg.switch_slot >= 0 and n >= cfg.switch_slot) else q_lat
        qa_now = q_add_sw if (cfg.switch_slot >= 0 and n >= cfg.switch_slot) else q_add
        gt_now = guard_tight_sw if (cfg.guard_switch_slot >= 0 and n >= cfg.guard_switch_slot) else guard_tight

        delay = base_delay * rng.lognormal(0.0, 0.16, (L, L))
        bh = (base_delay * ql_now) * rng.lognormal(0.0, 0.28, (L, L)) + qa_now
        _extra = rng.exponential(0.035, (L, L)) * np.sqrt(ql_now) + 0.15 * qa_now

        age = rng.uniform(0.04, 0.55, (L, L)) + cfg.lead
        _cal_noise = rng.normal(0.0, 0.035, (L, L)) * c_lat

        # Apply burst-load interference pressure cleanly when enabled
        h_now = h[now]
        if cfg.burst_load and burst_mask[n].any():
            # Temporarily deepen interference pressure on bursting TRPs' own UEs (2.5 dB shadowing fade)
            scale_u = np.ones(N, dtype=np.float64)
            for b in range(L):
                if burst_mask[n, b]:
                    scale_u[OWN[b]] = 0.78  # ~2.2 dB temporary link drop -> burst of weak-UE coordination demand
            hhat = hhat * scale_u[None, :, None]
            fresh = fresh * scale_u[None, :, None]
            h_now = h_now * scale_u[None, :, None]

        views = []
        for b, k in enumerate(OWN):
            views.append(
                View(
                    b=b, slot=n, lead=cfg.lead, on=on[k], h=hhat[b], var=err[b], visible=vis[b],
                    rho=rho[k], beta=obs[b] * vis[b], i_ext=report[k],
                    contributors=meas[k[:, None], adj[k]], nbr=adj[k], rsrp=qdb(obs.T[k[:, None], adj[k]]),
                    cap=cap[b], tx=int(tx[b]), delay=delay[b], rx=int(rx[b]),
                    guard_tight=float(gt_now[b]), ext_slack=float(cfg.ext_slack),
                )
            )
        if cfg.refresh:
            views = [
                replace(x, h=fresh[x.b], var=ef[x.b], rho=cf[OWN[x.b], -1], pre=x)
                for x in views
            ]
        truth = Truth(
            h=h_now, bh=bh, age=age, zone=zone,
            ids=ids, load=load, rho=rho, q_lat=ql_now, q_add=qa_now, guard_tight=gt_now,
            visible_by_trp=vis.copy(),
        )
        out_steps.append((views, truth))
    return out_steps
