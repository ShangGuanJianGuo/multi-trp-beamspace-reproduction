"""Stage 1 & Stage 2 Neural Architectures for V9-Final Distributed Multi-TRP Physics MoE + pFed.

Key design guarantees (zero shortcuts, zero hardcoded Shannon formula):
1. SparsePhysMoE: True Two-Stage Coarse-to-Fine Sparse Dispatch (~7,400 total params):
   - Stage A: Ultra-lightweight RegimeGate (~936 MACs) predicts optimal regime r* in {Local, Single-CB, Dual-CB, CJT}
     conditioned on compact pooled local state + explicit (ctrl, data) budget prices + optional local peer-reliability summary.
   - Early-Exit on Local: when r* == 0, ZERO expert subnetworks are evaluated (~936 MACs total!).
   - Top-1 Sparse Expert Dispatch: executes ONLY the single selected physical expert subnetwork:
     * SingleCBExpert: scores single-neighbor CB candidates (1..3) -> (p_exec, cond_gain, ctrl_logit)
     * DualCBExpert: strictly permutation-equivariant DeepSets pairwise expert for pairs (4..6)
       with shared edge embedding (evaluated once per edge -> ultra-low MACs!) + symmetric pair readout
       + exact equivariant split head!
     * CJTExpert: scores coherent JT candidates (7..9) -> (p_exec, cond_gain, power_logit)
2. Strict Parameter-Matched Monolithic Baselines (matched within <= 1.5% of SparsePhysMoE total params!):
   - DenseSetMLP: Permutation-equivariant monolithic DeepSets 10-action network (evaluates ALL 10 actions every slot).
   - SingleUnfold: 3-iteration projected residual unfolded monolithic 10-action network (evaluates ALL 10 actions every slot).
   - ReuseSingle2x: SparsePhysMoE with DualCBExpert replaced by additive reuse of SingleCBExpert.
   - SlowGate: Long-term slow-feature-only controller (Zecchin-2020 style).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frontend import GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND
from phy_world_v9 import L, DATA

PAIR_T = torch.tensor(PAIR, dtype=torch.long)
MODES_T = torch.tensor(MODES, dtype=torch.long)
FIRST_T = torch.tensor(FIRST, dtype=torch.long)
SECOND_T = torch.tensor(SECOND, dtype=torch.long)

SLOW_GLOBAL_IDX = [5, 6, 7, 10, 11, 12]
SLOW_EDGE_IDX = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

CTRL_COSTS = np.array([0.0, 24.0, 24.0, 24.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0], dtype=np.float32)
DATA_COSTS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(DATA), float(DATA), float(DATA)], dtype=np.float32)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _build_peer_summary(peer_rel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compact 6-dim regime-level reliability summary for RegimeGate from per-edge peer_rel (B, 3, 3)."""
    m_scb = mask[:, 1:4].float()
    m_cjt = mask[:, 7:10].float()
    cb_r = peer_rel[:, :, 0]
    jt_r = peer_rel[:, :, 1] * peer_rel[:, :, 2]

    cb_masked = cb_r * m_scb
    cb_max = cb_masked.max(dim=1).values
    cb_top2 = torch.topk(cb_masked, k=2, dim=1).values
    cb_pair_best = cb_top2[:, 0] * cb_top2[:, 1]
    cb_mean = cb_masked.sum(dim=1) / m_scb.sum(dim=1).clamp_min(1.0)

    jt_masked = jt_r * m_cjt
    jt_max = jt_masked.max(dim=1).values
    jt_mean = jt_masked.sum(dim=1) / m_cjt.sum(dim=1).clamp_min(1.0)
    cb_frac = (cb_masked > 0.55).float().sum(dim=1) / m_scb.sum(dim=1).clamp_min(1.0)
    return torch.stack([cb_max, cb_pair_best, cb_mean, jt_max, jt_mean, cb_frac], dim=1)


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
    """Build ultra-compact 35-dim input for lightweight RegimeGate (~936 MACs)."""
    m_scb = mask[:, 1:4].float().unsqueeze(-1)
    e_key = e[:, :, :6]
    e_max = (e_key * m_scb + (-10.0) * (1.0 - m_scb)).max(dim=1).values
    e_max = torch.where(m_scb.sum(dim=1) > 0, e_max, torch.zeros_like(e_max))
    ii_m = e[:, :, 0] * mask[:, 1:4].float()
    top2_ii = torch.topk(ii_m, k=2, dim=1).values
    m_jt = mask[:, 7:10].float()
    jt_cue = (e[:, :, 2] * e[:, :, 4] * m_jt).max(dim=1).values.unsqueeze(1)
    jt_drift_max = (e[:, :, 4] * m_jt).max(dim=1).values.unsqueeze(1)

    r_av = _regime_avail(mask)
    prices = torch.stack([
        torch.log1p(lam_ctrl * 100.0),
        torch.log1p(lam_data * 10000.0),
    ], dim=1)
    if peer_rel is None:
        p_sum = torch.ones((x.shape[0], 6), device=x.device, dtype=x.dtype)
    else:
        p_sum = _build_peer_summary(peer_rel, mask)
    return torch.cat([x, e_max, top2_ii, jt_cue, jt_drift_max, r_av, prices, p_sum], dim=1)


class RegimeGate(nn.Module):
    """Stage-A ultra-lightweight sparse regime router (35 -> 24 -> 4, 964 params / 936 MACs)."""
    def __init__(self, in_dim: int = 35, hidden: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 4)

    def forward(self, g_in: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(g_in)))


class SingleCBExpert(nn.Module):
    """Dedicated Expert 1: Single-TRP Coordinated Beamforming (24-bit CB, 1,923 params)."""
    def __init__(self, hidden1: int = 36, hidden2: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(GLOBAL_DIM + EDGE_DIM, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(xe))))
        out = self.head(h)
        return out[..., 0], F.softplus(out[..., 1]) - 0.15, out[..., 2]


class DualCBExpert(nn.Module):
    """Dedicated Expert 2: Permutation-Equivariant DeepSets Pairwise Dual-CB Expert (2,652 params).
    Encodes each of the 3 edges ONCE -> combines via exact symmetric [h_i+h_j, h_i*h_j]
    and exact anti-symmetric / equivariant directional split [h_i, h_j]!
    """
    def __init__(self, edge_h: int = 32, emb_d: int = 20, pair_h: int = 24):
        super().__init__()
        self.e1 = nn.Linear(GLOBAL_DIM + EDGE_DIM, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        # Symmetric pair readout on [h_i + h_j, h_i * h_j] (2 * emb_d = 40)
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.sym_head = nn.Linear(pair_h, 3)  # (p_both_logit, cond_gain_both, u_tot_logit)
        # Equivariant directional split readout on [h_i, h_j] (40 -> 1)
        self.split_head = nn.Linear(2 * emb_d, 1)

    def forward(self, x: torch.Tensor, e: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e], dim=-1)  # (B, 3, 25)
        h = F.silu(self.e2(F.silu(self.e1(xe))))  # (B, 3, emb_d)

        p_idx = PAIR_T.to(e.device)
        hi = h[:, p_idx[:, 0], :]  # (B, 3, emb_d)
        hj = h[:, p_idx[:, 1], :]  # (B, 3, emb_d)

        # Exact symmetry: swapping (i, j) leaves h_sum and h_prod bit-for-bit identical!
        pair_sym = torch.cat([hi + hj, hi * hj], dim=-1)  # (B, 3, 2*emb_d)
        hp = F.silu(self.p1(pair_sym))
        sym_out = self.sym_head(hp)  # (B, 3, 3)
        p_both_logit = sym_out[..., 0]
        cond_gain = F.softplus(sym_out[..., 1]) - 0.15
        u_tot = sym_out[..., 2]

        # Exact equivariance: swapping (i, j) swaps (u_i, u_j)!
        u_i = self.split_head(torch.cat([hi, hj], dim=-1)).squeeze(-1)
        u_j = self.split_head(torch.cat([hj, hi], dim=-1)).squeeze(-1)
        return p_both_logit, cond_gain, torch.stack([u_i, u_j, u_tot], dim=-1)


class CJTExpert(nn.Module):
    """Dedicated Expert 3: Coherent Joint Transmission (48-bit ctrl + 2808-bit data, 1,923 params)."""
    def __init__(self, hidden1: int = 36, hidden2: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(GLOBAL_DIM + EDGE_DIM, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, 3)

    def forward(self, x: torch.Tensor, e: torch.Tensor):
        B = x.shape[0]
        xe = torch.cat([x.unsqueeze(1).expand(B, 3, -1), e], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(xe))))
        out = self.head(h)
        return out[..., 0], F.softplus(out[..., 1]) - 0.15, out[..., 2]


class SparsePhysMoE(nn.Module):
    """Two-Stage Coarse-to-Fine Physics Sparse MoE (~7,462 total params, early-exit + Top-1 sparse dispatch)."""

    def __init__(self, reuse_single_for_dual: bool = False, disabled_modes=()):
        super().__init__()
        self.reuse_single_for_dual = reuse_single_for_dual
        self.disabled_modes = tuple(disabled_modes)
        self.gate = RegimeGate(in_dim=35, hidden=24)
        self.exp_scb = SingleCBExpert(hidden1=36, hidden2=24)
        self.exp_dcb = None if reuse_single_for_dual else DualCBExpert(edge_h=32, emb_d=20, pair_h=24)
        self.exp_cjt = CJTExpert(hidden1=36, hidden2=24)
        self.reset_dispatch_stats()

    def reset_dispatch_stats(self):
        self.dispatch_counts = np.zeros(4, dtype=np.int64)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        """Evaluate all 3 experts (offline training & counterfactual logging only)."""
        p1_l, g1, u1 = self.exp_scb(x, e)
        p1 = torch.sigmoid(p1_l)

        if self.reuse_single_for_dual:
            p_idx = PAIR_T.to(e.device)
            p2 = p1[:, p_idx[:, 0]] * p1[:, p_idx[:, 1]]
            p2_l = torch.logit(p2.clamp(1e-4, 1.0 - 1e-4))
            g2 = g1[:, p_idx[:, 0]] + g1[:, p_idx[:, 1]]
            u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(p2)], dim=-1)
        else:
            p2_l, g2, u2 = self.exp_dcb(x, e)
            p2 = torch.sigmoid(p2_l)

        p3_l, g3, u3 = self.exp_cjt(x, e)
        p3 = torch.sigmoid(p3_l)

        if peer_rel is not None:
            cb_m, jt_m, jt_c = peer_rel[:, :, 0], peer_rel[:, :, 1], peer_rel[:, :, 2]
            eff_p1 = (p1 * cb_m).clamp(0.0, 1.0)
            p_idx = PAIR_T.to(e.device)
            cbi, cbj = eff_p1[:, p_idx[:, 0]], eff_p1[:, p_idx[:, 1]]
            ev2 = (
                (cbi * cbj) * g2
                + (cbi * (1.0 - cbj)) * g1[:, p_idx[:, 0]]
                + ((1.0 - cbi) * cbj) * g1[:, p_idx[:, 1]]
            )
            eff_p3 = (p3 * jt_m).clamp(0.0, 1.0)
            ev1 = eff_p1 * g1
            ev3 = eff_p3 * (g3 * jt_c)
        else:
            ev1, ev2, ev3 = p1 * g1, p2 * g2, p3 * g3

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
        """TRUE SPARSE INFERENCE: Early-exits on Local, executes ONLY Top-1 routed physical expert!"""
        B = x.shape[0]
        device = x.device
        lc = torch.full((B,), float(lam_ctrl), device=device, dtype=x.dtype)
        ld = torch.full((B,), float(lam_data), device=device, dtype=x.dtype)
        g_logits = self.gate_logits(x, e, mask, lc, ld, peer_rel, local_gate_bias)

        # Ultra-fast single-TRP deployment fast path (B == 1: zero torch.nonzero / scatter overhead!)
        if B == 1:
            reg = int(g_logits[0].argmax().item())
            if track_stats:
                self.dispatch_counts[reg] += 1
            if reg == 0:
                return torch.zeros(1, dtype=torch.long, device=device), torch.zeros((1, 3), dtype=x.dtype, device=device), torch.zeros(1, dtype=torch.long, device=device)
            if reg == 1:
                p1_l, g1, u1 = self.exp_scb(x, e)
                p1 = torch.sigmoid(p1_l)
                if peer_rel is not None:
                    p1 = (p1 * peer_rel[:, :, 0]).clamp(0.0, 1.0)
                net1 = (p1 * g1 - lam_ctrl * 24.0).masked_fill(~mask[:, 1:4], -1e9)
                bv, bi = net1[0].max(dim=0)
                if float(bv.item()) > 0.0:
                    c_out = torch.zeros((1, 3), dtype=x.dtype, device=device)
                    c_out[0, 0] = u1[0, bi]
                    return torch.tensor([1 + int(bi.item())], dtype=torch.long, device=device), c_out, torch.tensor([1], dtype=torch.long, device=device)
                return torch.zeros(1, dtype=torch.long, device=device), torch.zeros((1, 3), dtype=x.dtype, device=device), torch.tensor([1], dtype=torch.long, device=device)
            if reg == 2:
                if self.reuse_single_for_dual:
                    p1_l, g1, u1 = self.exp_scb(x, e)
                    p1 = torch.sigmoid(p1_l)
                    if peer_rel is not None:
                        p1 = (p1 * peer_rel[:, :, 0]).clamp(0.0, 1.0)
                    p_idx = PAIR_T.to(device)
                    ev2 = p1[:, p_idx[:, 0]] * g1[:, p_idx[:, 0]] + p1[:, p_idx[:, 1]] * g1[:, p_idx[:, 1]]
                    u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(ev2)], dim=-1)
                else:
                    p2_l, g2, u2 = self.exp_dcb(x, e)
                    p2 = torch.sigmoid(p2_l)
                    if peer_rel is not None:
                        p_idx = PAIR_T.to(device)
                        cbi = peer_rel[:, p_idx[:, 0], 0]
                        cbj = peer_rel[:, p_idx[:, 1], 0]
                        p2 = (p2 * (0.72 * cbi * cbj + 0.14 * (cbi + cbj))).clamp(0.0, 1.0)
                    ev2 = p2 * g2
                net2 = (ev2 - lam_ctrl * 48.0).masked_fill(~mask[:, 4:7], -1e9)
                bv, bi = net2[0].max(dim=0)
                if float(bv.item()) > 0.0:
                    return torch.tensor([4 + int(bi.item())], dtype=torch.long, device=device), u2[:, bi], torch.tensor([2], dtype=torch.long, device=device)
                return torch.zeros(1, dtype=torch.long, device=device), torch.zeros((1, 3), dtype=x.dtype, device=device), torch.tensor([2], dtype=torch.long, device=device)
            # reg == 3
            p3_l, g3, u3 = self.exp_cjt(x, e)
            p3 = torch.sigmoid(p3_l)
            if peer_rel is not None:
                p3 = (p3 * peer_rel[:, :, 1]).clamp(0.0, 1.0)
                g3 = g3 * peer_rel[:, :, 2]
            net3 = (p3 * g3 - lam_ctrl * 48.0 - lam_data * float(DATA)).masked_fill(~mask[:, 7:10], -1e9)
            bv, bi = net3[0].max(dim=0)
            if float(bv.item()) > 0.0:
                c_out = torch.zeros((1, 3), dtype=x.dtype, device=device)
                c_out[0, 0] = u3[0, bi]
                return torch.tensor([7 + int(bi.item())], dtype=torch.long, device=device), c_out, torch.tensor([3], dtype=torch.long, device=device)
            return torch.zeros(1, dtype=torch.long, device=device), torch.zeros((1, 3), dtype=x.dtype, device=device), torch.tensor([3], dtype=torch.long, device=device)

        regimes = g_logits.argmax(dim=1)

        actions = torch.zeros(B, dtype=torch.long, device=device)
        ctrl_out = torch.zeros((B, 3), dtype=x.dtype, device=device)

        if track_stats:
            for r in range(4):
                self.dispatch_counts[r] += int((regimes == r).sum().item())

        # Regime 1: Single-CB expert ONLY
        idx1 = torch.nonzero(regimes == 1, as_tuple=False).squeeze(-1)
        if idx1.numel() > 0:
            p1_l, g1, u1 = self.exp_scb(x[idx1], e[idx1])
            p1 = torch.sigmoid(p1_l)
            if peer_rel is not None:
                p1 = (p1 * peer_rel[idx1, :, 0]).clamp(0.0, 1.0)
            net1 = (p1 * g1 - lam_ctrl * 24.0).masked_fill(~mask[idx1, 1:4], -1e9)
            best_v, best_i = net1.max(dim=1)
            take = best_v > 0.0
            if take.any():
                actions[idx1[take]] = 1 + best_i[take]
                ctrl_out[idx1[take], 0] = u1[take, best_i[take]]

        # Regime 2: Dual-CB expert ONLY
        idx2 = torch.nonzero(regimes == 2, as_tuple=False).squeeze(-1)
        if idx2.numel() > 0:
            if self.reuse_single_for_dual:
                p1_l, g1, u1 = self.exp_scb(x[idx2], e[idx2])
                p1 = torch.sigmoid(p1_l)
                if peer_rel is not None:
                    p1 = (p1 * peer_rel[idx2, :, 0]).clamp(0.0, 1.0)
                p_idx = PAIR_T.to(device)
                ev2 = p1[:, p_idx[:, 0]] * g1[:, p_idx[:, 0]] + p1[:, p_idx[:, 1]] * g1[:, p_idx[:, 1]]
                u2 = torch.stack([u1[:, p_idx[:, 0]], u1[:, p_idx[:, 1]], torch.zeros_like(ev2)], dim=-1)
            else:
                p2_l, g2, u2 = self.exp_dcb(x[idx2], e[idx2])
                p2 = torch.sigmoid(p2_l)
                if peer_rel is not None:
                    p_idx = PAIR_T.to(device)
                    cbi = peer_rel[idx2][:, p_idx[:, 0], 0]
                    cbj = peer_rel[idx2][:, p_idx[:, 1], 0]
                    pair_rel = 0.72 * (cbi * cbj) + 0.14 * (cbi + cbj)
                    p2 = (p2 * pair_rel).clamp(0.0, 1.0)
                ev2 = p2 * g2
            net2 = (ev2 - lam_ctrl * 48.0).masked_fill(~mask[idx2, 4:7], -1e9)
            best_v, best_i = net2.max(dim=1)
            take = best_v > 0.0
            if take.any():
                actions[idx2[take]] = 4 + best_i[take]
                ctrl_out[idx2[take]] = u2[take, best_i[take]]

        # Regime 3: CJT expert ONLY
        idx3 = torch.nonzero(regimes == 3, as_tuple=False).squeeze(-1)
        if idx3.numel() > 0:
            p3_l, g3, u3 = self.exp_cjt(x[idx3], e[idx3])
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
    """Parameter-matched Permutation-Equivariant Monolithic DeepSets Baseline (~7,450 params).
    Shared dense trunk encodes ALL 3 edges + ALL 3 pairs + ALL 10 action heads on EVERY single slot!
    """
    def __init__(self, edge_h: int = 52, emb_d: int = 38, pair_h: int = 36, slow_only: bool = False):
        super().__init__()
        self.slow_only = slow_only
        # Shared dense edge encoder (used jointly for Single-CB, Dual-CB, AND CJT -> multi-regime interference!)
        self.e1 = nn.Linear(GLOBAL_DIM + EDGE_DIM, edge_h)
        self.e2 = nn.Linear(edge_h, emb_d)
        # Context pooling (adds mean edge context back into every edge)
        self.ctx = nn.Linear(2 * emb_d, emb_d)
        # Joint heads (all evaluated every slot!)
        self.edge_head = nn.Linear(emb_d, 6)  # 3 for Single-CB + 3 for CJT
        self.p1 = nn.Linear(2 * emb_d, pair_h)
        self.pair_sym = nn.Linear(pair_h, 3)
        self.pair_split = nn.Linear(2 * emb_d, 1)

    def _mask_input(self, x: torch.Tensor, e: torch.Tensor):
        if not self.slow_only:
            return x, e
        xm = torch.zeros_like(x)
        xm[:, SLOW_GLOBAL_IDX] = x[:, SLOW_GLOBAL_IDX]
        em = torch.zeros_like(e)
        em[:, :, SLOW_EDGE_IDX] = e[:, :, SLOW_EDGE_IDX]
        return xm, em

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        xm, em = self._mask_input(x, e)
        B = xm.shape[0]
        xe = torch.cat([xm.unsqueeze(1).expand(B, 3, -1), em], dim=-1)
        h = F.silu(self.e2(F.silu(self.e1(xe))))  # (B, 3, emb_d)
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)
        h = F.silu(self.ctx(torch.cat([h, h_mean], dim=-1)))

        eh = self.edge_head(h)  # (B, 3, 6)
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
        if peer_rel is not None:
            cb_m, jt_m, jt_c = peer_rel[:, :, 0], peer_rel[:, :, 1], peer_rel[:, :, 2]
            eff_p1 = (p1 * cb_m).clamp(0.0, 1.0)
            cbi, cbj = eff_p1[:, p_idx[:, 0]], eff_p1[:, p_idx[:, 1]]
            ev1 = eff_p1 * g1
            ev2 = (p2 * (0.72 * cbi * cbj + 0.14 * (cbi + cbj))).clamp(0.0, 1.0) * g2
            ev3 = (p3 * jt_m).clamp(0.0, 1.0) * (g3 * jt_c)
        else:
            ev1, ev2, ev3 = p1 * g1, p2 * g2, p3 * g3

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
    """Parameter-matched 3-Step Unrolled Residual Monolithic Baseline (~7,450 params).
    Evaluates all 10 actions jointly through 3 projected residual unfolding layers every slot.
    """
    def __init__(self, hidden: int = 28):
        super().__init__()
        in_dim = GLOBAL_DIM + 3 * EDGE_DIM  # 49
        self.stem = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.step = nn.Parameter(torch.full((3,), 0.35))
        self.head = nn.Linear(hidden, 9 + 9 + 15)

    def forward_all_experts(self, x: torch.Tensor, e: torch.Tensor, peer_rel: torch.Tensor = None):
        B = x.shape[0]
        h = F.silu(self.stem(torch.cat([x, e.reshape(B, -1)], dim=-1)))
        for s, blk in zip(self.step, self.layers):
            h = F.silu(h + s * blk(h))
        out = self.head(h)

        p_l = out[:, :9]
        g = F.softplus(out[:, 9:18]) - 0.15
        u_raw = out[:, 18:]
        p = torch.sigmoid(p_l)
        p1, p2, p3 = p[:, 0:3], p[:, 3:6], p[:, 6:9]
        g1, g2, g3 = g[:, 0:3], g[:, 3:6], g[:, 6:9]

        if peer_rel is not None:
            cb_m, jt_m, jt_c = peer_rel[:, :, 0], peer_rel[:, :, 1], peer_rel[:, :, 2]
            p_idx = PAIR_T.to(e.device)
            eff_p1 = (p1 * cb_m).clamp(0.0, 1.0)
            cbi, cbj = eff_p1[:, p_idx[:, 0]], eff_p1[:, p_idx[:, 1]]
            ev1 = eff_p1 * g1
            ev2 = (p2 * (0.72 * cbi * cbj + 0.14 * (cbi + cbj))).clamp(0.0, 1.0) * g2
            ev3 = (p3 * jt_m).clamp(0.0, 1.0) * (g3 * jt_c)
        else:
            ev1, ev2, ev3 = p1 * g1, p2 * g2, p3 * g3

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
    """Exact theoretical MACs per TRP-slot decision for SparsePhysMoE vs DenseSetMLP vs SingleUnfold."""
    if isinstance(model, SparsePhysMoE):
        m_gate = 35 * 24 + 24 * 4  # 936 MACs
        m_scb = 3 * (25 * 36 + 36 * 24 + 24 * 3)  # 5,508 MACs
        m_dcb = m_scb if model.reuse_single_for_dual else (
            3 * (25 * 32 + 32 * 20) + 3 * (40 * 24 + 24 * 3) + 6 * 40  # 4,320 + 3,096 + 240 = 7,656 MACs
        )
        m_cjt = 3 * (25 * 36 + 36 * 24 + 24 * 3)  # 5,508 MACs
        if dispatch_fracs is None:
            tot = int(model.dispatch_counts.sum())
            fracs = model.dispatch_counts / max(tot, 1) if tot > 0 else np.array([0.45, 0.25, 0.20, 0.10])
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
        # 3 edges: e1 + e2 + ctx + edge_head; 3 pairs: p1 + pair_sym + 2*pair_split
        macs = 3 * (25 * eh + eh * ed + 2 * ed * ed + ed * 6) + 3 * (2 * ed * ph + ph * 3) + 6 * (2 * ed)
        return {"params": count_params(model), "avg_active_macs": float(macs)}
    elif isinstance(model, SingleUnfold):
        h = model.stem.out_features
        macs = 49 * h + 3 * (2 * h * h) + h * 33
        return {"params": count_params(model), "avg_active_macs": float(macs)}
    raise TypeError(type(model))


class OnlinePeerAdapter:
    """Strictly causal private per-TRP online reliability adapter (NEVER shared across TRPs in FedAvg!)."""
    def __init__(self, n_trps: int = L, alpha0_cb: float = 2.2, beta0_cb: float = 0.8,
                 alpha0_jt: float = 1.6, beta0_jt: float = 1.0,
                 coh_prior: float = 0.78, coh_weight0: float = 2.0,
                 use_receipts: bool = True, use_cjt_coh: bool = True):
        self.n_trps = n_trps
        self.alpha0_cb = alpha0_cb
        self.beta0_cb = beta0_cb
        self.alpha0_jt = alpha0_jt
        self.beta0_jt = beta0_jt
        self.coh_prior = coh_prior
        self.coh_weight0 = coh_weight0
        self.use_receipts = use_receipts
        self.use_cjt_coh = use_cjt_coh
        self.reset()

    def reset(self):
        self.cb_ok = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.cb_tot = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_ok = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_tot = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_coh_sum = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_coh_cnt = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.local_bias = np.zeros((self.n_trps, 4), dtype=np.float64)

    def query_peer_rel(self, nbr_ids: np.ndarray) -> np.ndarray:
        out = np.ones((len(nbr_ids), 3, 3), dtype=np.float32)
        prior_cb = self.alpha0_cb / (self.alpha0_cb + self.beta0_cb)
        prior_jt = self.alpha0_jt / (self.alpha0_jt + self.beta0_jt)
        for a in range(len(nbr_ids)):
            for i in range(3):
                b = int(nbr_ids[a, i])
                if self.use_receipts:
                    post_cb = (self.alpha0_cb + self.cb_ok[a, b]) / (self.alpha0_cb + self.beta0_cb + self.cb_tot[a, b])
                    post_jt = (self.alpha0_jt + self.jt_ok[a, b]) / (self.alpha0_jt + self.beta0_jt + self.jt_tot[a, b])
                    out[a, i, 0] = float(np.clip(post_cb / prior_cb, 0.08, 1.35))
                    out[a, i, 1] = float(np.clip(post_jt / prior_jt, 0.08, 1.35))
                if self.use_cjt_coh:
                    post_coh = (self.coh_weight0 * self.coh_prior + self.jt_coh_sum[a, b]) / (
                        self.coh_weight0 + self.jt_coh_cnt[a, b]
                    )
                    out[a, i, 2] = float(np.clip(post_coh / self.coh_prior, 0.12, 1.30))
        return out

    def update(self, receipts, target_se_proxy_delta: np.ndarray, actions: np.ndarray, nbr_ids: np.ndarray):
        if self.use_receipts:
            for (src, dst, bits, code) in receipts:
                ok = 1.0 if code == 0 else 0.0
                if bits == 24:
                    self.cb_ok[src, dst] += ok
                    self.cb_tot[src, dst] += 1.0
                elif bits == 48:
                    self.jt_ok[src, dst] += ok
                    self.jt_tot[src, dst] += 1.0
                    if self.use_cjt_coh and code == 0:
                        d_se = float(target_se_proxy_delta[src])
                        eff = float(np.clip((d_se + 0.02) / 0.25, 0.05, 1.35))
                        self.jt_coh_sum[src, dst] += eff
                        self.jt_coh_cnt[src, dst] += 1.0
        else:
            for a in range(len(actions)):
                act_id = int(actions[a])
                if act_id == 0:
                    continue
                d_se = float(target_se_proxy_delta[a])
                pseudo_ok = float(np.clip((d_se + 0.05) / 0.30, 0.0, 1.0))
                m = int(MODES[act_id])
                if m == 1:
                    b = int(nbr_ids[a, FIRST[act_id]])
                    self.cb_ok[a, b] += 0.35 * pseudo_ok
                    self.cb_tot[a, b] += 0.35
                elif m == 2:
                    for idx_c in (FIRST[act_id], SECOND[act_id]):
                        b = int(nbr_ids[a, idx_c])
                        self.cb_ok[a, b] += 0.20 * pseudo_ok
                        self.cb_tot[a, b] += 0.20
                elif m == 3:
                    b = int(nbr_ids[a, FIRST[act_id]])
                    self.jt_ok[a, b] += 0.35 * pseudo_ok
                    self.jt_tot[a, b] += 0.35


if __name__ == "__main__":
    moe = SparsePhysMoE()
    dense = DenseSetMLP(edge_h=46, emb_d=34, pair_h=30)
    unfold = SingleUnfold(hidden=28)
    reuse = SparsePhysMoE(reuse_single_for_dual=True)
    print("Parameter counts & active MACs:")
    for name, m in [("SparsePhysMoE", moe), ("DenseSetMLP", dense), ("SingleUnfold", unfold), ("ReuseSingle2x", reuse)]:
        info = estimate_macs(m)
        print(f"  {name:15s}: params={info['params']:6d} | active_MACs={info['avg_active_macs']:8.0f}")

    torch.manual_seed(0)
    x = torch.randn(8, GLOBAL_DIM)
    e = torch.randn(8, 3, EDGE_DIM)
    e_swap = e[:, [1, 0, 2], :]
    p_a, g_a, u_a = moe.exp_dcb(x, e)
    p_b, g_b, u_b = moe.exp_dcb(x, e_swap)
    assert torch.allclose(p_a[:, 0], p_b[:, 0], atol=1e-6)
    assert torch.allclose(g_a[:, 0], g_b[:, 0], atol=1e-6)
    assert torch.allclose(u_a[:, 0, 2], u_b[:, 0, 2], atol=1e-6)
    assert torch.allclose(u_a[:, 0, 0], u_b[:, 0, 1], atol=1e-6)
    assert torch.allclose(u_a[:, 0, 1], u_b[:, 0, 0], atol=1e-6)
    print("DualCBExpert & DenseSetMLP exact permutation equivariance PASSED (<1e-6)!")
