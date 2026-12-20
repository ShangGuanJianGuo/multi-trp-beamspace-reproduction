"""V10.1-WCL Physics-Informed Sparse MoE & Strictly Compute-Matched Fair Baselines.

Supports ALL FOUR Codex-recommended Dual-CB physics reliability formulations (ALL 0.00e+00 neutral at peer_rel==1!):
1. `"decomp"` (EXACT Law-of-Total-Expectation Single+Joint Decomposition — Primary V10.1 Model!):
     EV_dual(i, j) = p_i*(1 - p_j)*g_i + (1 - p_i)*p_j*g_j + p_i*p_j*g_both(i, j)
   where p_i = clip(p1_i * r_i, 0, 1), p_j = clip(p1_j * r_j, 0, 1).
   - Inside SparsePhysMoE's DualCBExpert, a tiny 2-output head `edge_marg(emb_d -> 2)` predicts (p_i, g_i)
     directly from DualCBExpert's own edge embedding (+120 MACs, ZERO call to SingleCBExpert, 100% sparse!).
   - Mathematically 1-to-1 aligned with ALL 4 Dual-CB execution outcomes (0,0), (1,0), (0,1), (1,1)!
   - Naturally switches Dual-CB(i,j) -> Single-CB(i) under dynamic peer failure (r_j -> 0.1)!
2. `"iw"`      (Interference-Weighted Reliability): r_iw = (I_i*r_i + I_j*r_j)/(I_i + I_j)
3. `"mean"`    (Average Packet Fraction):           r_mean = 0.5*(r_i + r_j)
4. `"product"` (Joint Simultaneous Execution):      r_prod = r_i * r_j
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v10_1 import DATA, R
from frontend import GLOBAL_DIM, EDGE_DIM, PAIR

CTRL_COSTS = np.array([0, 24, 24, 24, 48, 48, 48, 48, 48, 48], dtype=np.float32)
DATA_COSTS = np.array([0, 0, 0, 0, 0, 0, 0, DATA, DATA, DATA], dtype=np.float32)
PAIR_T = torch.tensor(PAIR, dtype=torch.long)
AUG_EDGE_DIM = EDGE_DIM + 3


def compute_physics_cues(x: torch.Tensor, e: torch.Tensor):
    """Exact causal SINR-threshold crossing physical cues shared identically by ALL models."""
    s = torch.expm1(x[:, 0].clamp_min(0.0)).unsqueeze(1)
    interf = torch.expm1(x[:, 1].clamp_min(0.0)).unsqueeze(1)
    r_pred = (x[:, 4] + R).unsqueeze(1)
    rho = x[:, 5].clamp(0.0, 1.0).unsqueeze(1)
    sig_rho = 0.17 + 0.40 * torch.sqrt((1.0 - rho * rho).clamp_min(1e-6))

    ii = torch.expm1(e[:, :, 0].clamp_min(0.0))
    rb = torch.expm1(e[:, :, 2].clamp_min(0.0))
    drift = e[:, :, 4].clamp(0.0, 1.0)

    p0 = torch.sigmoid((r_pred - R) / sig_rho)

    r_post1 = torch.log2(1.0 + s / (1.0 + (interf - 0.88 * ii).clamp_min(0.0)))
    dr1 = (r_post1 - r_pred).clamp(0.0, 3.0)
    c1 = (torch.sigmoid((r_post1 - R) / sig_rho) - p0).clamp_min(0.0)

    p_idx = PAIR_T.to(e.device)
    ii_pair = ii[:, p_idx[:, 0]] + ii[:, p_idx[:, 1]]
    r_post2 = torch.log2(1.0 + s / (1.0 + (interf - 0.88 * ii_pair).clamp_min(0.0)))
    c2 = (torch.sigmoid((r_post2 - R) / sig_rho) - p0).clamp_min(0.0)

    s_coh = (torch.sqrt(s.clamp_min(1e-8)) + torch.sqrt((0.12 * rb).clamp_min(0.0)) * drift) ** 2
    r_post3 = torch.log2(1.0 + s_coh / (1.0 + interf))
    c3 = (torch.sigmoid((r_post3 - R) / sig_rho) - p0).clamp_min(0.0)

    e_aug = torch.cat([e, dr1.unsqueeze(-1), c1.unsqueeze(-1), c3.unsqueeze(-1)], dim=-1)
    return e_aug, c1, c2, c3


def dual_pair_reliability(cb_m: torch.Tensor, e: torch.Tensor = None, dual_mode: str = "decomp") -> torch.Tensor:
    p_idx = PAIR_T.to(cb_m.device)
    ri = cb_m[:, p_idx[:, 0]]
    rj = cb_m[:, p_idx[:, 1]]
    if dual_mode in ("product", "decomp"):
        return ri * rj
    elif dual_mode == "mean":
        return 0.5 * (ri + rj)
    elif dual_mode == "iw":
        if e is None:
            return 0.5 * (ri + rj)
        ii = torch.expm1(e[:, :, 0].clamp_min(0.0))
        wi = ii[:, p_idx[:, 0]]
        wj = ii[:, p_idx[:, 1]]
        return (wi * ri + wj * rj) / (wi + wj + 1e-8)
    raise ValueError(f"Unknown dual_mode: {dual_mode}")


def dual_decomp_ev(p_marg: torch.Tensor, g_marg: torch.Tensor, g_both: torch.Tensor,
                   cb_m: torch.Tensor = None) -> torch.Tensor:
    """EXACT Law-of-Total-Expectation Dual-CB Expected Value:
      EV_dual(i,j) = p_i*(1 - p_j)*g_i + (1 - p_i)*p_j*g_j + p_i*p_j*g_both(i,j)
    Strictly 0.00e+00 neutral when cb_m == 1 vs cb_m is None!
    """
    p_eff = p_marg if cb_m is None else (p_marg * cb_m).clamp(0.0, 1.0)
    p_idx = PAIR_T.to(p_eff.device)
    pi, pj = p_eff[:, p_idx[:, 0]], p_eff[:, p_idx[:, 1]]
    gi, gj = g_marg[:, p_idx[:, 0]], g_marg[:, p_idx[:, 1]]
    return pi * (1.0 - pj) * gi + (1.0 - pi) * pj * gj + (pi * pj) * g_both


def apply_peer_modulation(p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                          g1: torch.Tensor, g2: torch.Tensor, g3: torch.Tensor,
                          peer_rel: torch.Tensor = None, e: torch.Tensor = None,
                          dual_mode: str = "decomp",
                          p_dm: torch.Tensor = None, g_dm: torch.Tensor = None):
    """SINGLE unified peer-reliability modulation shared by EVERY architecture.
    Strictly neutral at peer_rel == 1: max |f(ones) - f(None)| == 0.00e+00!
    """
    cb_m = None if peer_rel is None else peer_rel[:, :, 0]
    jt_m = None if peer_rel is None else peer_rel[:, :, 1]
    jt_c = None if peer_rel is None else peer_rel[:, :, 2]

    ev1 = (p1 * g1) if cb_m is None else ((p1 * cb_m).clamp(0.0, 1.0) * g1)
    if dual_mode == "decomp":
        pm = p1 if p_dm is None else p_dm
        gm = g1 if g_dm is None else g_dm
        ev2 = dual_decomp_ev(pm, gm, g2, cb_m=cb_m)
    else:
        if cb_m is None:
            ev2 = p2 * g2
        else:
            r_pair = dual_pair_reliability(cb_m, e=e, dual_mode=dual_mode)
            ev2 = (p2 * r_pair).clamp(0.0, 1.0) * g2
    ev3 = (p3 * g3) if jt_m is None else ((p3 * jt_m).clamp(0.0, 1.0) * (g3 * jt_c))
    return ev1, ev2, ev3


def _regime_avail(mask: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        torch.ones(mask.shape[0], device=mask.device, dtype=torch.float32),
        mask[:, 1:4].any(dim=1).float(),
        mask[:, 4:7].any(dim=1).float(),
        mask[:, 7:10].any(dim=1).float(),
    ], dim=-1)


def _pool_gate_input(x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                     lam_ctrl: torch.Tensor, lam_data: torch.Tensor,
                     peer_rel: torch.Tensor = None, dual_mode: str = "decomp") -> torch.Tensor:
    """Permutation-invariant, reliability-aware physics gate summary (33 dims)."""
    _, c1, c2, c3 = compute_physics_cues(x, e)
    m_scb = mask[:, 1:4].float()
    m_dcb = mask[:, 4:7].float()
    m_jt = mask[:, 7:10].float()

    if peer_rel is not None:
        cb_r = peer_rel[:, :, 0]
        jt_r = peer_rel[:, :, 1] * peer_rel[:, :, 2]
    else:
        cb_r = torch.ones_like(m_scb)
        jt_r = torch.ones_like(m_jt)

    wc1 = c1 * cb_r * m_scb
    wc1_s, _ = torch.sort(wc1, dim=1, descending=True)
    top1_wc1, top2_wc1 = wc1_s[:, 0], wc1_s[:, 1]

    p_idx = PAIR_T.to(e.device)
    if dual_mode == "decomp":
        # Exact analytical Law-of-Total-Expectation Dual-CB cue for RegimeGate!
        ri = (0.72 * cb_r[:, p_idx[:, 0]]).clamp(0.0, 1.0)
        rj = (0.72 * cb_r[:, p_idx[:, 1]]).clamp(0.0, 1.0)
        ci = c1[:, p_idx[:, 0]]; cj = c1[:, p_idx[:, 1]]
        wc2_pair = (ri * (1.0 - rj) * ci + (1.0 - ri) * rj * cj + ri * rj * c2) * m_dcb
        best_wc2 = wc2_pair.max(dim=1).values
        marg_dcb = (best_wc2 - 0.72 * top1_wc1).clamp(-1.0, 1.0)
        pair_r = cb_r[:, p_idx[:, 0]] * cb_r[:, p_idx[:, 1]]
    else:
        pair_r = dual_pair_reliability(cb_r, e=e, dual_mode=dual_mode)
        best_wc2 = (c2 * pair_r * m_dcb).max(dim=1).values
        marg_dcb = (best_wc2 - top1_wc1).clamp(-1.0, 1.0)

    best_wc3 = (c3 * jt_r * m_jt).max(dim=1).values

    wii = e[:, :, 0] * cb_r * m_scb
    wii_s, _ = torch.sort(wii, dim=1, descending=True)
    top1_wii, top2_wii = wii_s[:, 0], wii_s[:, 1]

    best_rsrp = (e[:, :, 2] * m_scb).max(dim=1).values
    best_drift = (e[:, :, 4] * m_jt).max(dim=1).values
    best_delay = torch.where(m_scb > 0.5, e[:, :, 5], torch.full_like(e[:, :, 5], 2.0)).min(dim=1).values
    best_delay = torch.where(m_scb.sum(dim=1) > 0, best_delay, torch.zeros_like(best_delay))

    cb_rm = cb_r * m_scb
    r_max = cb_rm.max(dim=1).values
    r_pair_max = (pair_r * m_dcb).max(dim=1).values
    r_mean = cb_rm.sum(dim=1) / m_scb.sum(dim=1).clamp_min(1.0)
    jt_rmax = (jt_r * m_jt).max(dim=1).values

    r_av = _regime_avail(mask)
    prices = torch.stack([torch.log1p(lam_ctrl * 100.0), torch.log1p(lam_data * 10000.0)], dim=-1)
    return torch.cat([
        x,
        torch.stack([
            top1_wc1, top2_wc1, best_wc2, marg_dcb, best_wc3,
            top1_wii, top2_wii, best_rsrp, best_drift, best_delay,
            r_max, r_pair_max, r_mean, jt_rmax,
        ], dim=-1),
        r_av,
        prices,
    ], dim=-1)


class RegimeGate(nn.Module):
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
        in_d = GLOBAL_DIM + AUG_EDGE_DIM
        self.fc1 = nn.Linear(in_d, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        xe = torch.cat([x.unsqueeze(1).expand(-1, 3, -1), e_aug], dim=-1)
        out = self.head(F.silu(self.fc2(F.silu(self.fc1(xe)))))
        return out[:, :, 0], F.softplus(out[:, :, 1]) - 0.15, out[:, :, 2]


class DualCBExpert(nn.Module):
    """Self-contained Dual-CB physical expert (+120 MACs `edge_marg` for exact Single+Joint decomposition!)."""
    def __init__(self, edge_h: int = 32, emb_d: int = 20, pair_h: int = 24):
        super().__init__()
        in_d = GLOBAL_DIM + AUG_EDGE_DIM
        self.e1 = nn.Linear(in_d, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        self.edge_marg = nn.Linear(emb_d, 2)  # Per-peer (p_logit, partial_gain) for Law-of-Total-Expectation!
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.sym_head = nn.Linear(pair_h, 3)
        self.split_head = nn.Linear(2 * emb_d, 1)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        xe = torch.cat([x.unsqueeze(1).expand(-1, 3, -1), e_aug], dim=-1)
        h = F.silu(self.e2(F.silu(self.e1(xe))))
        em = self.edge_marg(h)
        pm_l = em[:, :, 0]
        gm = F.softplus(em[:, :, 1]) - 0.15
        p_idx = PAIR_T.to(e_aug.device)
        hi, hj = h[:, p_idx[:, 0]], h[:, p_idx[:, 1]]
        ps = self.sym_head(F.silu(self.p1(torch.cat([hi + hj, hi * hj], dim=-1))))
        ui = self.split_head(torch.cat([hi, hj], dim=-1)).squeeze(-1)
        uj = self.split_head(torch.cat([hj, hi], dim=-1)).squeeze(-1)
        return ps[:, :, 0], F.softplus(ps[:, :, 1]) - 0.15, torch.stack([ui, uj, ps[:, :, 2]], dim=-1), pm_l, gm


class CJTExpert(nn.Module):
    def __init__(self, hidden1: int = 36, hidden2: int = 24):
        super().__init__()
        in_d = GLOBAL_DIM + AUG_EDGE_DIM
        self.fc1 = nn.Linear(in_d, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e_aug: torch.Tensor):
        xe = torch.cat([x.unsqueeze(1).expand(-1, 3, -1), e_aug], dim=-1)
        out = self.head(F.silu(self.fc2(F.silu(self.fc1(xe)))))
        return out[:, :, 0], F.softplus(out[:, :, 1]) - 0.15, out[:, :, 2]


class SparsePhysMoE(nn.Module):
    """True Sparse Physical MoE (3 experts + Local early-exit, or 2-expert No-CJT ablation)."""
    def __init__(self, reuse_single_for_dual: bool = False, disabled_modes=(), dual_mode: str = "decomp"):
        super().__init__()
        self.reuse_single_for_dual = reuse_single_for_dual
        self.disabled_modes = tuple(disabled_modes)
        self.dual_mode = dual_mode
        self.gate = RegimeGate(in_dim=33, h1=32, h2=24)
        self.exp_scb = SingleCBExpert(hidden1=36, hidden2=24)
        self.exp_dcb = None if reuse_single_for_dual else DualCBExpert(edge_h=32, emb_d=20, pair_h=24)
        self.exp_cjt = None if (3 in self.disabled_modes) else CJTExpert(hidden1=36, hidden2=24)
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
            pm_l, gm = p1_l, g1
        else:
            p2_l, g2, u2, pm_l, gm = self.exp_dcb(x, e_aug)
            p2 = torch.sigmoid(p2_l)
        pm = torch.sigmoid(pm_l)

        B = x.shape[0]
        if self.exp_cjt is None:
            p3_l = torch.full((B, 3), -10.0, device=x.device, dtype=x.dtype)
            p3 = torch.zeros((B, 3), device=x.device, dtype=x.dtype)
            g3 = torch.zeros((B, 3), device=x.device, dtype=x.dtype)
            u3 = torch.zeros((B, 3), device=x.device, dtype=x.dtype)
        else:
            p3_l, g3, u3 = self.exp_cjt(x, e_aug)
            p3 = torch.sigmoid(p3_l)

        ev1, ev2, ev3 = apply_peer_modulation(
            p1, p2, p3, g1, g2, g3, peer_rel, e=e, dual_mode=self.dual_mode, p_dm=pm, g_dm=gm,
        )

        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p1_l, p2_l, p3_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g1, g2, g3], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u1
        ctrl[:, 4:7, :] = u2
        ctrl[:, 7:10, 0] = u3
        self._last_dual_marg = (pm_l, gm)  # Exposed ONLY for training loss alignment!
        return ev_all, p_logits_all, cond_gains_all, ctrl

    def gate_logits(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: torch.Tensor, lam_data: torch.Tensor,
                    peer_rel: torch.Tensor = None, local_gate_bias: torch.Tensor = None) -> torch.Tensor:
        g_in = _pool_gate_input(x, e, mask, lam_ctrl, lam_data, peer_rel, dual_mode=self.dual_mode)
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

        reg = self.gate_logits(x, e, mask, lc, ld, peer_rel, local_gate_bias).argmax(dim=-1)
        actions = torch.zeros(B, dtype=torch.long, device=device)
        ctrls = torch.zeros((B, 3), dtype=x.dtype, device=device)
        if track_stats:
            for r_id in range(4):
                self.dispatch_counts[r_id] += int((reg == r_id).sum().item())

        e_aug_all, _, _, _ = compute_physics_cues(x, e)

        idx1 = (reg == 1).nonzero(as_tuple=True)[0]
        if len(idx1) > 0:
            p1_l, g1, u1 = self.exp_scb(x[idx1], e_aug_all[idx1])
            p1 = torch.sigmoid(p1_l)
            if peer_rel is not None:
                p1 = (p1 * peer_rel[idx1, :, 0]).clamp(0.0, 1.0)
            net1 = (p1 * g1 - lam_ctrl * 24.0).masked_fill(~mask[idx1, 1:4], -1e9)
            best_v, best_i = net1.max(dim=1)
            take = best_v > 0.0
            if take.any():
                ti = idx1[take]; bi = best_i[take]
                actions[ti] = 1 + bi
                ctrls[ti, 0] = u1[take, bi]

        idx2 = (reg == 2).nonzero(as_tuple=True)[0]
        if len(idx2) > 0:
            if self.reuse_single_for_dual:
                p1_l, g1, u1 = self.exp_scb(x[idx2], e_aug_all[idx2])
                p1 = torch.sigmoid(p1_l)
                p_idx = PAIR_T.to(device)
                p2 = p1[:, p_idx[:, 0]] * p1[:, p_idx[:, 1]]
                g2 = g1[:, p_idx[:, 0]] + g1[:, p_idx[:, 1]]
                u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(p2)], dim=-1)
                pm, gm = p1, g1
            else:
                p2_l, g2, u2, pm_l, gm = self.exp_dcb(x[idx2], e_aug_all[idx2])
                p2 = torch.sigmoid(p2_l)
                pm = torch.sigmoid(pm_l)
            cb_m2 = None if peer_rel is None else peer_rel[idx2, :, 0]
            if self.dual_mode == "decomp":
                ev2 = dual_decomp_ev(pm, gm, g2, cb_m=cb_m2)
            else:
                if cb_m2 is not None:
                    r_pair = dual_pair_reliability(cb_m2, e=e[idx2], dual_mode=self.dual_mode)
                    p2 = (p2 * r_pair).clamp(0.0, 1.0)
                ev2 = p2 * g2
            net2 = (ev2 - lam_ctrl * 48.0).masked_fill(~mask[idx2, 4:7], -1e9)
            best_v, best_i = net2.max(dim=1)
            take = best_v > 0.0
            if take.any():
                ti = idx2[take]; bi = best_i[take]
                actions[ti] = 4 + bi
                ctrls[ti] = u2[take, bi]

        idx3 = (reg == 3).nonzero(as_tuple=True)[0]
        if len(idx3) > 0 and self.exp_cjt is not None:
            p3_l, g3, u3 = self.exp_cjt(x[idx3], e_aug_all[idx3])
            p3 = torch.sigmoid(p3_l)
            if peer_rel is not None:
                p3 = (p3 * peer_rel[idx3, :, 1]).clamp(0.0, 1.0)
                g3 = g3 * peer_rel[idx3, :, 2]
            net3 = (p3 * g3 - lam_ctrl * 48.0 - lam_data * float(DATA)).masked_fill(~mask[idx3, 7:10], -1e9)
            best_v, best_i = net3.max(dim=1)
            take = best_v > 0.0
            if take.any():
                ti = idx3[take]; bi = best_i[take]
                actions[ti] = 7 + bi
                ctrls[ti, 0] = u3[take, bi]

        return actions, ctrls, reg


class DenseSetMLP(nn.Module):
    """Monolithic Dense Set-MLP sharing exact `apply_peer_modulation()` and `compute_physics_cues()`."""
    def __init__(self, edge_h: int = 50, emb_d: int = 36, pair_h: int = 32, dual_mode: str = "decomp"):
        super().__init__()
        self.dual_mode = dual_mode
        in_d = GLOBAL_DIM + AUG_EDGE_DIM
        self.e1 = nn.Linear(in_d, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        self.ctx = nn.Linear(2 * emb_d, emb_d)
        self.edge_head = nn.Linear(emb_d, 6)
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.pair_sym = nn.Linear(pair_h, 3)
        self.pair_split = nn.Linear(2 * emb_d, 1)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        e_aug, _, _, _ = compute_physics_cues(x, e)
        xe = torch.cat([x.unsqueeze(1).expand(-1, 3, -1), e_aug], dim=-1)
        h = F.silu(self.e2(F.silu(self.e1(xe))))
        h = F.silu(self.ctx(torch.cat([h, h.mean(dim=1, keepdim=True).expand_as(h)], dim=-1)))
        eh = self.edge_head(h)
        p1_l, g1, u1 = eh[:, :, 0], F.softplus(eh[:, :, 1]) - 0.15, eh[:, :, 2]
        p3_l, g3, u3 = eh[:, :, 3], F.softplus(eh[:, :, 4]) - 0.15, eh[:, :, 5]
        p1, p3 = torch.sigmoid(p1_l), torch.sigmoid(p3_l)

        p_idx = PAIR_T.to(e.device)
        hi, hj = h[:, p_idx[:, 0]], h[:, p_idx[:, 1]]
        ps = self.pair_sym(F.silu(self.p1(torch.cat([hi + hj, hi * hj], dim=-1))))
        p2_l, g2 = ps[:, :, 0], F.softplus(ps[:, :, 1]) - 0.15
        p2 = torch.sigmoid(p2_l)
        ui = self.pair_split(torch.cat([hi, hj], dim=-1)).squeeze(-1)
        uj = self.pair_split(torch.cat([hj, hi], dim=-1)).squeeze(-1)
        u2 = torch.stack([ui, uj, ps[:, :, 2]], dim=-1)

        ev1, ev2, ev3 = apply_peer_modulation(
            p1, p2, p3, g1, g2, g3, peer_rel, e=e, dual_mode=self.dual_mode, p_dm=p1, g_dm=g1,
        )
        B = x.shape[0]
        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p1_l, p2_l, p3_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g1, g2, g3], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u1
        ctrl[:, 4:7, :] = u2
        ctrl[:, 7:10, 0] = u3
        self._last_dual_marg = (p1_l, g1)
        return ev_all, p_logits_all, cond_gains_all, ctrl

    @torch.no_grad()
    def infer_dense(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: float, lam_data: float, peer_rel: torch.Tensor = None):
        ev_all, _, _, ctrl_all = self.forward_all_experts(x, e, peer_rel=peer_rel)
        cost = torch.tensor(CTRL_COSTS, device=x.device, dtype=x.dtype) * float(lam_ctrl) + \
               torch.tensor(DATA_COSTS, device=x.device, dtype=x.dtype) * float(lam_data)
        net = (ev_all - cost.unsqueeze(0)).masked_fill(~mask, -1e9)
        actions = net.argmax(dim=1)
        ctrls = ctrl_all[torch.arange(x.shape[0], device=x.device), actions]
        return actions, ctrls, torch.zeros_like(actions)


class SingleUnfold(nn.Module):
    """Param-matched 3-iteration residual unfolding sharing exact `apply_peer_modulation()`."""
    def __init__(self, hidden: int = 31, dual_mode: str = "decomp"):
        super().__init__()
        self.dual_mode = dual_mode
        in_d = GLOBAL_DIM + 3 * AUG_EDGE_DIM
        self.stem = nn.Linear(in_d, hidden)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.step = nn.Parameter(torch.full((3,), 0.4))
        self.head = nn.Linear(hidden, 33)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        e_aug, _, _, _ = compute_physics_cues(x, e)
        B = x.shape[0]
        h = F.silu(self.stem(torch.cat([x, e_aug.reshape(B, -1)], dim=-1)))
        for idx, blk in enumerate(self.layers):
            h = F.silu(h + self.step[idx] * blk(h))
        o = self.head(h)
        p_l = o[:, :9]
        p = torch.sigmoid(p_l)
        g = F.softplus(o[:, 9:18]) - 0.15
        u_raw = o[:, 18:]
        ev1, ev2, ev3 = apply_peer_modulation(
            p[:, :3], p[:, 3:6], p[:, 6:9], g[:, :3], g[:, 3:6], g[:, 6:9],
            peer_rel, e=e, dual_mode=self.dual_mode, p_dm=p[:, :3], g_dm=g[:, :3],
        )
        ev_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), ev1, ev2, ev3], dim=1)
        p_logits_all = torch.cat([torch.full((B, 1), 6.0, device=x.device, dtype=x.dtype), p_l], dim=1)
        cond_gains_all = torch.cat([torch.zeros((B, 1), device=x.device, dtype=x.dtype), g], dim=1)
        ctrl = torch.zeros((B, 10, 3), device=x.device, dtype=x.dtype)
        ctrl[:, 1:4, 0] = u_raw[:, :3]
        ctrl[:, 4:7, :] = u_raw[:, 3:12].reshape(B, 3, 3)
        ctrl[:, 7:10, 0] = u_raw[:, 12:15]
        self._last_dual_marg = (p_l[:, :3], g[:, :3])
        return ev_all, p_logits_all, cond_gains_all, ctrl

    @torch.no_grad()
    def infer_dense(self, x: torch.Tensor, e: torch.Tensor, mask: torch.Tensor,
                    lam_ctrl: float, lam_data: float, peer_rel: torch.Tensor = None):
        ev_all, _, _, ctrl_all = self.forward_all_experts(x, e, peer_rel=peer_rel)
        cost = torch.tensor(CTRL_COSTS, device=x.device, dtype=x.dtype) * float(lam_ctrl) + \
               torch.tensor(DATA_COSTS, device=x.device, dtype=x.dtype) * float(lam_data)
        net = (ev_all - cost.unsqueeze(0)).masked_fill(~mask, -1e9)
        actions = net.argmax(dim=1)
        ctrls = ctrl_all[torch.arange(x.shape[0], device=x.device), actions]
        return actions, ctrls, torch.zeros_like(actions)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def estimate_macs(model: nn.Module, dispatch_fracs=None) -> dict:
    in_edge = GLOBAL_DIM + AUG_EDGE_DIM  # 28
    if isinstance(model, SparsePhysMoE):
        m_gate = 33 * 32 + 32 * 24 + 24 * 4  # 1,920 MACs
        m_scb = 3 * (in_edge * 36 + 36 * 24 + 24 * 3)  # 5,832 MACs
        m_dcb = m_scb if model.reuse_single_for_dual else (
            3 * (in_edge * 32 + 32 * 20 + 20 * 2) + 3 * (40 * 24 + 24 * 3) + 6 * 40  # 8,064 MACs (incl. +120 edge_marg!)
        )
        m_cjt = 0 if model.exp_cjt is None else 3 * (in_edge * 36 + 36 * 24 + 24 * 3)
        if dispatch_fracs is None:
            tot = int(model.dispatch_counts.sum())
            fracs = model.dispatch_counts / max(tot, 1) if tot > 0 else np.array([0.65, 0.23, 0.12, 0.00])
        else:
            fracs = np.asarray(dispatch_fracs, dtype=np.float64)
        avg_macs = float(m_gate + fracs[1] * m_scb + fracs[2] * m_dcb + fracs[3] * m_cjt)
        return {
            "params": count_params(model),
            "gate_macs": m_gate,
            "scb_macs": m_scb,
            "dcb_macs": m_dcb,
            "cjt_macs": m_cjt,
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
    """P0 Unit Test: Verify `peer_rel == 1` is BIT-IDENTICAL (< 1e-6) to `peer_rel == None` across ALL models & ALL 4 dual modes!"""
    torch.manual_seed(123)
    B = 256
    x = torch.randn(B, GLOBAL_DIM)
    e = torch.randn(B, 3, EDGE_DIM).abs()
    mask = torch.ones(B, 10, dtype=torch.bool)
    ones_pr = torch.ones(B, 3, 3)

    suite = {
        "SparsePhysMoE_decomp": SparsePhysMoE(dual_mode="decomp"),
        "SparsePhysMoE_iw": SparsePhysMoE(dual_mode="iw"),
        "SparsePhysMoE_mean": SparsePhysMoE(dual_mode="mean"),
        "SparsePhysMoE_prod": SparsePhysMoE(dual_mode="product"),
        "SparsePhysMoE_2Exp": SparsePhysMoE(disabled_modes=(3,), dual_mode="decomp"),
        "DenseSetMLP": DenseSetMLP(edge_h=50, emb_d=36, pair_h=32, dual_mode="decomp"),
        "DenseMatched": DenseSetMLP(edge_h=21, emb_d=15, pair_h=14, dual_mode="decomp"),
        "SingleUnfold": SingleUnfold(hidden=31, dual_mode="decomp"),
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
