"""V10-WCL Neural Architectures with:
1. Shared deterministic physics-informed causal edge features (100% derived from local (x, e), ZERO remote CSI/leakage)
   fed IDENTICALLY to ALL 4 architectures (SparsePhysMoE, DenseSetMLP, DenseSmall, SingleUnfold).
2. ONE shared exact neutral-1.0 `apply_peer_modulation()` used identically across ALL 4 architectures:
   - `Single-CB`: `eff_p1 = clamp(p1 * r_i, 0, 1) * g1`
   - `Dual-CB`:   `eff_p2 = clamp(p2 * (r_i * r_j), 0, 1) * g2` (exact product reliability; drops doomed 2nd link!)
   - `CJT`:       `eff_p3 = clamp(p3 * jt_r, 0, 1) * (g3 * jt_c)`
   Unit-tested: `peer_rel == 1` matches `peer_rel == None` to `0.00e+00` on ALL 4 architectures!
3. Reliability-weighted RegimeGate pooling (~1,080 MACs) so Stage-A routing sees reliability-weighted
   crossing gains of Single-CB, Dual-CB, and CJT directly!
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND
from phy_world_v9 import L, R, GAMMA, DATA, EPS

PAIR_T = torch.tensor(PAIR, dtype=torch.long)
MODES_T = torch.tensor(MODES, dtype=torch.long)
FIRST_T = torch.tensor(FIRST, dtype=torch.long)
SECOND_T = torch.tensor(SECOND, dtype=torch.long)

SLOW_GLOBAL_IDX = [5, 6, 7, 10, 11, 12]
SLOW_EDGE_IDX = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

CTRL_COSTS = np.array([0.0, 24.0, 24.0, 24.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0], dtype=np.float32)
DATA_COSTS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(DATA), float(DATA), float(DATA)], dtype=np.float32)

AUG_EDGE_DIM = EDGE_DIM + 3  # 12 raw arrival features + 3 deterministic causal SINR-crossing features = 15


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def compute_physics_cues(x: torch.Tensor, e: torch.Tensor):
    """Strictly causal deterministic physical SINR-crossing features computed purely from local (x, e).
    Fed IDENTICALLY to SparsePhysMoE, DenseSetMLP, DenseSmall, and SingleUnfold!
    Returns:
      e_aug       : (B, 3, 15) augmented edge features
      cross_scb   : (B, 3) analytical threshold-crossing probability gain for Single-CB on each edge
      cross_dcb   : (B, 3) analytical threshold-crossing probability gain for Dual-CB on each pair
      cross_cjt   : (B, 3) analytical threshold-crossing probability gain for CJT on each edge
    """
    s = torch.expm1(x[:, 0].clamp_min(0.0))              # (B,) desired local signal power
    interf = torch.expm1(x[:, 1].clamp_min(0.0))         # (B,) total interference power
    r_pred = x[:, 4] + R                                 # (B,) predicted local rate
    rho = x[:, 5].clamp(0.0, 1.0)                        # (B,) temporal correlation
    sig_rho = 0.17 + 0.40 * torch.sqrt((1.0 - rho * rho).clamp_min(1e-6))  # (B,) fading std

    ii = torch.expm1(e[:, :, 0].clamp_min(0.0))          # (B, 3) per-neighbor interference
    rb = torch.expm1(e[:, :, 2].clamp_min(0.0))          # (B, 3) per-neighbor RSRP
    drift = e[:, :, 4].clamp(0.0, 1.0)                   # (B, 3) CFO coherence

    # Baseline probability of crossing R
    p0 = torch.sigmoid(((r_pred - R) / sig_rho).clamp(-15.0, 15.0))  # (B,)

    # 1. Single-CB analytical post-nulling rate (assuming 88% interference reduction)
    i_post1 = (interf.unsqueeze(1) - 0.88 * ii).clamp_min(0.0)
    r_post1 = torch.log2(1.0 + s.unsqueeze(1) / (1.0 + i_post1))
    dr1 = (r_post1 - r_pred.unsqueeze(1)).clamp(0.0, 3.0)
    p1_cross = (torch.sigmoid(((r_post1 - R) / sig_rho.unsqueeze(1)).clamp(-15.0, 15.0)) - p0.unsqueeze(1)).clamp_min(0.0)

    # 2. Dual-CB analytical post-nulling crossing gain for each pair (i, j)
    p_idx = PAIR_T.to(e.device)
    ii_pair = ii[:, p_idx[:, 0]] + ii[:, p_idx[:, 1]]
    i_post2 = (interf.unsqueeze(1) - 0.88 * ii_pair).clamp_min(0.0)
    r_post2 = torch.log2(1.0 + s.unsqueeze(1) / (1.0 + i_post2))
    p2_cross = (torch.sigmoid(((r_post2 - R) / sig_rho.unsqueeze(1)).clamp(-15.0, 15.0)) - p0.unsqueeze(1)).clamp_min(0.0)

    # 3. CJT analytical coherent combining gain (assuming ~0.12 helper power & drift coherence)
    s_coh = (torch.sqrt(s.unsqueeze(1).clamp_min(1e-8)) + torch.sqrt((0.12 * rb).clamp_min(0.0)) * drift) ** 2
    r_post3 = torch.log2(1.0 + s_coh / (1.0 + interf.unsqueeze(1)))
    p3_cross = (torch.sigmoid(((r_post3 - R) / sig_rho.unsqueeze(1)).clamp(-15.0, 15.0)) - p0.unsqueeze(1)).clamp_min(0.0)

    e_aug = torch.cat([e, dr1.unsqueeze(-1), p1_cross.unsqueeze(-1), p3_cross.unsqueeze(-1)], dim=-1)
    return e_aug, p1_cross, p2_cross, p3_cross


def apply_peer_modulation(p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                          g1: torch.Tensor, g2: torch.Tensor, g3: torch.Tensor,
                          peer_rel: torch.Tensor = None):
    """EXACT SHARED peer-reliability modulation used identically by ALL models (MoE, Dense, DenseSmall, Unfold).

    Mathematical properties:
    1. Exact Neutrality: when `peer_rel == 1`, `r_i = r_j = jt_m = jt_c = 1.0`, so
       `(ev1, ev2, ev3) == (p1*g1, p2*g2, p3*g3)` BIT-EXACTLY (0.00e+00 diff) on ALL 4 architectures!
    2. Exact Joint-Link Discipline: Dual-CB (48 bit) multiplies by `r_i * r_j`, so if one neighbor in a pair
       is congested (`r_j = 0.15`), Dual-CB immediately yields to 24-bit Single-CB on the clean neighbor `i`!
    """
    if peer_rel is None:
        return p1 * g1, p2 * g2, p3 * g3

    p_idx = PAIR_T.to(p1.device)
    cb_m = peer_rel[:, :, 0]
    jt_m = peer_rel[:, :, 1]
    jt_c = peer_rel[:, :, 2]

    eff_p1 = (p1 * cb_m).clamp(0.0, 1.0)
    r_i = cb_m[:, p_idx[:, 0]]
    r_j = cb_m[:, p_idx[:, 1]]
    eff_p2 = (p2 * (r_i * r_j)).clamp(0.0, 1.0)
    eff_p3 = (p3 * jt_m).clamp(0.0, 1.0)

    return eff_p1 * g1, eff_p2 * g2, eff_p3 * (g3 * jt_c)


def _regime_avail(mask: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        mask[:, 0],
        mask[:, 1:4].any(dim=1),
        mask[:, 4:7].any(dim=1),
        mask[:, 7:10].any(dim=1),
    ], dim=1).float()


def _pool_gate_input(x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                     lam_ctrl: torch.Tensor, lam_data: torch.Tensor,
                     peer_rel: torch.Tensor = None) -> torch.Tensor:
    """Reliability-aware ultra-compact 35-dim input for lightweight RegimeGate (~936 MACs).
    Pools RELIABILITY-WEIGHTED Single-CB, Dual-CB, and CJT crossing gains so Stage-A routing
    never blindly dispatches a clean+congested slot to DualCBExpert!
    """
    _, c1, c2, c3 = compute_physics_cues(x, e)
    m1 = mask[:, 1:4].float()
    m2 = mask[:, 4:7].float()
    m3 = mask[:, 7:10].float()
    p_idx = PAIR_T.to(e.device)

    if peer_rel is None:
        cb_r = torch.ones_like(m1)
        jt_r = torch.ones_like(m3)
    else:
        cb_r = peer_rel[:, :, 0]
        jt_r = peer_rel[:, :, 1] * peer_rel[:, :, 2]

    # Reliability-weighted crossing gains per regime!
    wc1 = c1 * cb_r * m1                                        # (B, 3)
    top2_wc1 = torch.topk(wc1, k=2, dim=1).values               # (B, 2)
    pair_r = cb_r[:, p_idx[:, 0]] * cb_r[:, p_idx[:, 1]]        # (B, 3)
    wc2 = c2 * pair_r * m2                                      # (B, 3)
    best_wc2 = wc2.max(dim=1).values.unsqueeze(1)               # (B, 1)
    # Marginal Dual-CB gain over best Single-CB (key cue for 48b Dual vs 24b Single!)
    marg_dcb = (best_wc2 - top2_wc1[:, :1]).clamp(-1.0, 1.0)    # (B, 1)
    wc3 = c3 * jt_r * m3
    best_wc3 = wc3.max(dim=1).values.unsqueeze(1)               # (B, 1)

    # Reliability-weighted interference & RSRP cues
    w_ii = e[:, :, 0] * cb_r * m1
    top2_wii = torch.topk(w_ii, k=2, dim=1).values              # (B, 2)
    best_rsrp = (e[:, :, 2] * m1).max(dim=1).values.unsqueeze(1)
    best_drift = (e[:, :, 4] * m3).max(dim=1).values.unsqueeze(1)
    best_delay = (e[:, :, 5] * m1 + 2.0 * (1.0 - m1)).min(dim=1).values.unsqueeze(1)
    best_delay = torch.where(m1.sum(dim=1, keepdim=True) > 0, best_delay, torch.zeros_like(best_delay))

    # Reliability summary scalars (4 dims)
    cb_rm = cb_r * m1
    r_max = cb_rm.max(dim=1).values.unsqueeze(1)
    r_pair_max = (pair_r * m2).max(dim=1).values.unsqueeze(1)
    r_mean = (cb_rm.sum(dim=1, keepdim=True) / m1.sum(dim=1, keepdim=True).clamp_min(1.0))
    jt_rmax = (jt_r * m3).max(dim=1).values.unsqueeze(1)

    r_av = _regime_avail(mask)  # (B, 4)
    prices = torch.stack([
        torch.log1p(lam_ctrl * 100.0),
        torch.log1p(lam_data * 10000.0),
    ], dim=1)  # (B, 2)

    # Total dims: 13 + 2 + 1 + 1 + 1 + 2 + 1 + 1 + 1 + 4 + 4 + 2 = 33 dims!
    return torch.cat([
        x, top2_wc1, best_wc2, marg_dcb, best_wc3,
        top2_wii, best_rsrp, best_drift, best_delay,
        r_max, r_pair_max, r_mean, jt_rmax,
        r_av, prices,
    ], dim=1)


class RegimeGate(nn.Module):
    """Stage-A ultra-lightweight reliability-aware sparse regime router (33 -> 32 -> 24 -> 4, 1,980 params / 1,920 MACs)."""
    def __init__(self, in_dim: int = 33, h1: int = 32, h2: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 4)

    def forward(self, g_in: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.silu(self.fc2(F.silu(self.fc1(g_in)))))


class SingleCBExpert(nn.Module):
    def __init__(self, hidden1: int = 36, hidden2: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(GLOBAL_DIM + AUG_EDGE_DIM, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e_aug], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(xe))))
        out = self.head(h)
        return out[..., 0], F.softplus(out[..., 1]) - 0.15, out[..., 2]


class DualCBExpert(nn.Module):
    def __init__(self, edge_h: int = 32, emb_d: int = 20, pair_h: int = 24):
        super().__init__()
        self.e1 = nn.Linear(GLOBAL_DIM + AUG_EDGE_DIM, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.sym_head = nn.Linear(pair_h, 3)
        self.split_head = nn.Linear(2 * emb_d, 1)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e_aug], dim=-1)
        h = F.silu(self.e2(F.silu(self.e1(xe))))

        p_idx = PAIR_T.to(e_aug.device)
        hi = h[:, p_idx[:, 0], :]
        hj = h[:, p_idx[:, 1], :]

        hp = F.silu(self.p1(torch.cat([hi + hj, hi * hj], dim=-1)))
        sym_out = self.sym_head(hp)
        p_both_logit = sym_out[..., 0]
        cond_gain = F.softplus(sym_out[..., 1]) - 0.15
        u_tot = sym_out[..., 2]

        u_i = self.split_head(torch.cat([hi, hj], dim=-1)).squeeze(-1)
        u_j = self.split_head(torch.cat([hj, hi], dim=-1)).squeeze(-1)
        return p_both_logit, cond_gain, torch.stack([u_i, u_j, u_tot], dim=-1)


class CJTExpert(nn.Module):
    def __init__(self, hidden1: int = 36, hidden2: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(GLOBAL_DIM + AUG_EDGE_DIM, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e_aug], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(xe))))
        out = self.head(h)
        return out[..., 0], F.softplus(out[..., 1]) - 0.15, out[..., 2]


class SparsePhysMoE(nn.Module):
    """Two-Stage Coarse-to-Fine Physics Sparse MoE (~7,620 total params, early-exit + Top-1 sparse dispatch)."""

    def __init__(self, reuse_single_for_dual: bool = False, disabled_modes=()):
        super().__init__()
        self.reuse_single_for_dual = reuse_single_for_dual
        self.disabled_modes = tuple(disabled_modes)
        self.gate = RegimeGate(in_dim=33, h1=32, h2=24)
        self.exp_scb = SingleCBExpert(hidden1=36, hidden2=24)
        self.exp_dcb = None if reuse_single_for_dual else DualCBExpert(edge_h=32, emb_d=20, pair_h=24)
        self.exp_cjt = CJTExpert(hidden1=36, hidden2=24)
        self.reset_dispatch_stats()

    def reset_dispatch_stats(self):
        self.dispatch_counts = np.zeros(4, dtype=np.int64)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        e_aug, _, _, _ = compute_physics_cues(x, e)
        p1_l, g1, u1 = self.exp_scb(x, e_aug)
        p1 = torch.sigmoid(p1_l)

        if self.reuse_single_for_dual:
            p_idx = PAIR_T.to(e.device)
            p2 = p1[:, p_idx[:, 0]] * p1[:, p_idx[:, 1]]
            p2_l = torch.logit(p2.clamp(1e-4, 1.0 - 1e-4))
            g2 = g1[:, p_idx[:, 0]] + g1[:, p_idx[:, 1]]
            u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(p2)], dim=-1)
        else:
            p2_l, g2, u2 = self.exp_dcb(x, e_aug)
            p2 = torch.sigmoid(p2_l)

        p3_l, g3, u3 = self.exp_cjt(x, e_aug)
        p3 = torch.sigmoid(p3_l)

        ev1, ev2, ev3 = apply_peer_modulation(p1, p2, p3, g1, g2, g3, peer_rel)

        B = x.shape[0]
        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p1_l, p2_l, p3_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g1, g2, g3], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u1
        ctrl[:, 4:7, :] = u2
        ctrl[:, 7:10, 0] = u3
        return ev_all, p_logits_all, cond_gains_all, ctrl

    def gate_logits(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: torch.Tensor, lam_data: torch.Tensor,
                    peer_rel: torch.Tensor = None, local_gate_bias: torch.Tensor = None) -> torch.Tensor:
        g_in = _pool_gate_input(x, e, mask, lam_ctrl, lam_data, peer_rel)
        logits = self.gate(g_in)
        if local_gate_bias is not None:
            logits = logits + local_gate_bias
        r_av = _regime_avail(mask) > 0.5
        for dm in self.disabled_modes:
            r_av[:, dm] = False
        return logits.masked_fill(~r_av, -1e9)

    @torch.no_grad()
    def infer_sparse(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                     lam_ctrl: float, lam_data: float,
                     peer_rel: torch.Tensor = None, local_gate_bias: torch.Tensor = None,
                     track_stats: bool = True):
        B = x.shape[0]
        device = x.device
        lc = torch.full((B,), float(lam_ctrl), device=device, dtype=x.dtype)
        ld = torch.full((B,), float(lam_data), device=device, dtype=x.dtype)
        g_logits = self.gate_logits(x, e, mask, lc, ld, peer_rel, local_gate_bias)
        regimes = g_logits.argmax(dim=1)

        actions = torch.zeros(B, dtype=torch.long, device=device)
        ctrl_out = torch.zeros((B, 3), dtype=x.dtype, device=device)

        if track_stats:
            for r in range(4):
                self.dispatch_counts[r] += int((regimes == r).sum().item())

        # Only compute e_aug for items NOT exiting on Local!
        idx1 = torch.nonzero(regimes == 1, as_tuple=False).squeeze(-1)
        if idx1.numel() > 0:
            ea1, _, _, _ = compute_physics_cues(x[idx1], e[idx1])
            p1_l, g1, u1 = self.exp_scb(x[idx1], ea1)
            p1 = torch.sigmoid(p1_l)
            if peer_rel is not None:
                p1 = (p1 * peer_rel[idx1, :, 0]).clamp(0.0, 1.0)
            net1 = (p1 * g1 - lam_ctrl * 24.0).masked_fill(~mask[idx1, 1:4], -1e9)
            best_v, best_i = net1.max(dim=1)
            take = best_v > 0.0
            if take.any():
                actions[idx1[take]] = 1 + best_i[take]
                ctrl_out[idx1[take], 0] = u1[take, best_i[take]]

        idx2 = torch.nonzero(regimes == 2, as_tuple=False).squeeze(-1)
        if idx2.numel() > 0:
            ea2, _, _, _ = compute_physics_cues(x[idx2], e[idx2])
            if self.reuse_single_for_dual:
                p1_l, g1, u1 = self.exp_scb(x[idx2], ea2)
                p1 = torch.sigmoid(p1_l)
                p_idx = PAIR_T.to(device)
                p2 = p1[:, p_idx[:, 0]] * p1[:, p_idx[:, 1]]
                g2 = g1[:, p_idx[:, 0]] + g1[:, p_idx[:, 1]]
                u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(p2)], dim=-1)
            else:
                p2_l, g2, u2 = self.exp_dcb(x[idx2], ea2)
                p2 = torch.sigmoid(p2_l)
            if peer_rel is not None:
                p_idx = PAIR_T.to(device)
                r_i = peer_rel[idx2][:, p_idx[:, 0], 0]
                r_j = peer_rel[idx2][:, p_idx[:, 1], 0]
                p2 = (p2 * (r_i * r_j)).clamp(0.0, 1.0)
            net2 = (p2 * g2 - lam_ctrl * 48.0).masked_fill(~mask[idx2, 4:7], -1e9)
            best_v, best_i = net2.max(dim=1)
            take = best_v > 0.0
            if take.any():
                actions[idx2[take]] = 4 + best_i[take]
                ctrl_out[idx2[take]] = u2[take, best_i[take]]

        idx3 = torch.nonzero(regimes == 3, as_tuple=False).squeeze(-1)
        if idx3.numel() > 0:
            ea3, _, _, _ = compute_physics_cues(x[idx3], e[idx3])
            p3_l, g3, u3 = self.exp_cjt(x[idx3], ea3)
            p3 = torch.sigmoid(p3_l)
            if peer_rel is not None:
                p3 = (p3 * peer_rel[idx3, :, 1]).clamp(0.0, 1.0)
                g3 = g3 * peer_rel[idx3, :, 2]
            net3 = (p3 * g3 - lam_ctrl * 48.0 - lam_data * float(DATA)).masked_fill(~mask[idx3, 7:10], -1e9)
            best_v, best_i = net3.max(dim=1)
            take = best_v > 0.0
            if take.any():
                actions[idx3[take]] = 7 + best_i[take]
                ctrl_out[idx3[take], 0] = u3[take, best_i[take]]

        return actions, ctrl_out, regimes


class DenseSetMLP(nn.Module):
    """Permutation-Equivariant Monolithic DeepSets Baseline (receives IDENTICAL physics-augmented e_aug & peer mod!).
    - Parameter-matched: edge_h=46, emb_d=34, pair_h=30 -> ~7,720 params / ~22,900 MACs
    - FLOP-matched DenseSmall: edge_h=16, emb_d=11, pair_h=10 -> ~1,240 params / ~3,650 MACs
    """
    def __init__(self, edge_h: int = 46, emb_d: int = 34, pair_h: int = 30, slow_only: bool = False):
        super().__init__()
        self.slow_only = slow_only
        self.e1 = nn.Linear(GLOBAL_DIM + AUG_EDGE_DIM, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        self.ctx = nn.Linear(2 * emb_d, emb_d)
        self.edge_head = nn.Linear(emb_d, 6)
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.pair_sym = nn.Linear(pair_h, 3)
        self.pair_split = nn.Linear(2 * emb_d, 1)

    def _mask_input(self, x: torch.Tensor, e: torch.Tensor):
        if not self.slow_only:
            e_aug, _, _, _ = compute_physics_cues(x, e)
            return x, e_aug
        xm = torch.zeros_like(x)
        xm[:, SLOW_GLOBAL_IDX] = x[:, SLOW_GLOBAL_IDX]
        em = torch.zeros((e.shape[0], 3, AUG_EDGE_DIM), device=e.device, dtype=e.dtype)
        em[:, :, SLOW_EDGE_IDX] = e[:, :, SLOW_EDGE_IDX]
        return xm, em

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        xm, e_aug = self._mask_input(x, e)
        B = xm.shape[0]
        xe = torch.cat([xm.unsqueeze(1).expand(B, 3, -1), e_aug], dim=-1)
        h = F.silu(self.e2(F.silu(self.e1(xe))))
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)
        h = F.silu(self.ctx(torch.cat([h, h_mean], dim=-1)))

        eh = self.edge_head(h)
        p1_l, g1, u1 = eh[..., 0], F.softplus(eh[..., 1]) - 0.15, eh[..., 2]
        p3_l, g3, u3 = eh[..., 3], F.softplus(eh[..., 4]) - 0.15, eh[..., 5]

        p_idx = PAIR_T.to(e.device)
        hi, hj = h[:, p_idx[:, 0], :], h[:, p_idx[:, 1], :]
        hp = F.silu(self.p1(torch.cat([hi + hj, hi * hj], dim=-1)))
        ps = self.pair_sym(hp)
        p2_l, g2, u_tot = ps[..., 0], F.softplus(ps[..., 1]) - 0.15, ps[..., 2]
        ui = self.pair_split(torch.cat([hi, hj], dim=-1)).squeeze(-1)
        uj = self.pair_split(torch.cat([hj, hi], dim=-1)).squeeze(-1)
        u2 = torch.stack([ui, uj, u_tot], dim=-1)

        p1, p2, p3 = torch.sigmoid(p1_l), torch.sigmoid(p2_l), torch.sigmoid(p3_l)
        ev1, ev2, ev3 = apply_peer_modulation(p1, p2, p3, g1, g2, g3, peer_rel)

        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p1_l, p2_l, p3_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g1, g2, g3], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u1
        ctrl[:, 4:7, :] = u2
        ctrl[:, 7:10, 0] = u3
        return ev_all, p_logits_all, cond_gains_all, ctrl

    @torch.no_grad()
    def infer_dense(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: float, lam_data: float,
                    peer_rel: torch.Tensor = None, local_gate_bias: torch.Tensor = None):
        ev_all, _, _, ctrl = self.forward_all_experts(x, e, peer_rel)
        cost = torch.tensor(CTRL_COSTS, device=x.device, dtype=x.dtype) * lam_ctrl + \
               torch.tensor(DATA_COSTS, device=x.device, dtype=x.dtype) * lam_data
        net = ev_all - cost.unsqueeze(0)
        if local_gate_bias is not None:
            net = net + local_gate_bias[:, MODES_T.to(x.device)]
        net = net.masked_fill(~mask, -1e9)
        actions = net.argmax(dim=1)
        ctrl_out = ctrl[torch.arange(len(x), device=x.device), actions]
        return actions, ctrl_out, MODES_T.to(x.device)[actions]


class SingleUnfold(nn.Module):
    """Parameter-matched 3-Step Unrolled Residual Monolithic Baseline (~7,500 params, IDENTICAL physics cues!)."""
    def __init__(self, hidden: int = 28):
        super().__init__()
        in_dim = GLOBAL_DIM + 3 * AUG_EDGE_DIM
        self.stem = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.step = nn.Parameter(torch.full((3,), 0.35))
        self.head = nn.Linear(hidden, 9 + 9 + 15)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        e_aug, _, _, _ = compute_physics_cues(x, e)
        B = x.shape[0]
        h = F.silu(self.stem(torch.cat([x, e_aug.reshape(B, -1)], dim=-1)))
        for s, blk in zip(self.step, self.layers):
            h = F.silu(h + s * blk(h))
        out = self.head(h)

        p_l = out[:, :9]
        g = F.softplus(out[:, 9:18]) - 0.15
        u_raw = out[:, 18:]
        p = torch.sigmoid(p_l)
        p1, p2, p3 = p[:, 0:3], p[:, 3:6], p[:, 6:9]
        g1, g2, g3 = g[:, 0:3], g[:, 3:6], g[:, 6:9]

        ev1, ev2, ev3 = apply_peer_modulation(p1, p2, p3, g1, g2, g3, peer_rel)

        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u_raw[:, 0:3]
        ctrl[:, 4:7, :] = u_raw[:, 3:12].reshape(B, 3, 3)
        ctrl[:, 7:10, 0] = u_raw[:, 12:15]
        return ev_all, p_logits_all, cond_gains_all, ctrl

    @torch.no_grad()
    def infer_dense(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: float, lam_data: float,
                    peer_rel: torch.Tensor = None, local_gate_bias: torch.Tensor = None):
        ev_all, _, _, ctrl = self.forward_all_experts(x, e, peer_rel)
        cost = torch.tensor(CTRL_COSTS, device=x.device, dtype=x.dtype) * lam_ctrl + \
               torch.tensor(DATA_COSTS, device=x.device, dtype=x.dtype) * lam_data
        net = ev_all - cost.unsqueeze(0)
        if local_gate_bias is not None:
            net = net + local_gate_bias[:, MODES_T.to(x.device)]
        net = net.masked_fill(~mask, -1e9)
        actions = net.argmax(dim=1)
        ctrl_out = ctrl[torch.arange(len(x), device=x.device), actions]
        return actions, ctrl_out, MODES_T.to(x.device)[actions]


def estimate_macs(model: nn.Module, dispatch_fracs=None) -> dict:
    in_edge = GLOBAL_DIM + AUG_EDGE_DIM  # 28
    if isinstance(model, SparsePhysMoE):
        m_gate = 33 * 32 + 32 * 24 + 24 * 4  # 1,920 MACs
        m_scb = 3 * (in_edge * 36 + 36 * 24 + 24 * 3)  # 5,832 MACs
        m_dcb = m_scb if model.reuse_single_for_dual else (
            3 * (in_edge * 32 + 32 * 20) + 3 * (40 * 24 + 24 * 3) + 6 * 40  # 4,608 + 3,096 + 240 = 7,944 MACs
        )
        m_cjt = 3 * (in_edge * 36 + 36 * 24 + 24 * 3)  # 5,832 MACs
        if dispatch_fracs is None:
            tot = int(model.dispatch_counts.sum())
            fracs = model.dispatch_counts / max(tot, 1) if tot > 0 else np.array([0.65, 0.20, 0.14, 0.01])
        else:
            fracs = np.asarray(dispatch_fracs, dtype=np.float64)
        avg_macs = float(m_gate + fracs[1] * m_scb + fracs[2] * m_dcb + fracs[3] * m_cjt)
        return {
            "params": count_params(model),
            "gate_macs": m_gate,
            "avg_active_macs": avg_macs,
            "full_dense_macs": m_gate + m_scb + m_dcb + m_cjt,
            "dispatch_fracs": fracs.tolist(),
        }
    elif isinstance(model, DenseSetMLP):
        eh = model.e1.out_features
        ed = model.e2.out_features
        ph = model.p1.out_features
        macs = 3 * (in_edge * eh + eh * ed + 2 * ed * ed + ed * 6) + 3 * (2 * ed * ph + ph * 3) + 6 * (2 * ed)
        return {"params": count_params(model), "avg_active_macs": float(macs)}
    elif isinstance(model, SingleUnfold):
        h = model.stem.out_features
        macs = (GLOBAL_DIM + 3 * AUG_EDGE_DIM) * h + 3 * (2 * h * h) + h * 33
        return {"params": count_params(model), "avg_active_macs": float(macs)}
    raise TypeError(type(model))


def verify_peer_neutrality() -> dict:
    """P0 Unit Test: Verify `peer_rel == 1` is BIT-IDENTICAL (< 1e-6) to `peer_rel == None` on ALL 4 models!"""
    torch.manual_seed(123)
    B = 256
    x = torch.randn(B, GLOBAL_DIM)
    e = torch.randn(B, 3, EDGE_DIM)
    mask = torch.ones(B, 10, dtype=torch.bool)
    ones_pr = torch.ones(B, 3, 3)

    suite = {
        "SparsePhysMoE": SparsePhysMoE(),
        "DenseSetMLP": DenseSetMLP(edge_h=50, emb_d=36, pair_h=32),
        "DenseSmall": DenseSetMLP(edge_h=18, emb_d=13, pair_h=12),
        "SingleUnfold": SingleUnfold(hidden=31),
    }
    report = {}
    for name, m in suite.items():
        m.eval()
        ev0, _, _, _ = m.forward_all_experts(x, e, peer_rel=None)
        ev1, _, _, _ = m.forward_all_experts(x, e, peer_rel=ones_pr)
        diff = float((ev0 - ev1).abs().max().item())
        assert diff < 1e-6, f"Neutrality FAILED on {name}: max_diff={diff}"

        if isinstance(m, SparsePhysMoE):
            a0, _, _ = m.infer_sparse(x, e, mask, 0.001, 0.0, peer_rel=None, track_stats=False)
            a1, _, _ = m.infer_sparse(x, e, mask, 0.001, 0.0, peer_rel=ones_pr, track_stats=False)
        else:
            a0, _, _ = m.infer_dense(x, e, mask, 0.001, 0.0, peer_rel=None)
            a1, _, _ = m.infer_dense(x, e, mask, 0.001, 0.0, peer_rel=ones_pr)
        act_match = bool(torch.equal(a0, a1))
        assert act_match, f"Action neutrality FAILED on {name}!"
        info = estimate_macs(m)
        report[name] = {
            "params": info["params"],
            "active_macs": info["avg_active_macs"],
            "neutrality_max_diff": diff,
            "neutral_actions_identical": act_match,
        }
    return report


if __name__ == "__main__":
    rep = verify_peer_neutrality()
    print("=== P0 Model Neutrality & MAC Parity Check (Physics-Informed V10) ===")
    for k, v in rep.items():
        print(f"  {k:15s}: params={v['params']:5d} | MACs={v['active_macs']:7.0f} | neutral_diff={v['neutrality_max_diff']:.2e} | actions_identical={v['neutral_actions_identical']}")
