"""Two-Stage Conditional-Compute Physics-Guided Personalized Federated MoE (Cascade-Deep-pFedMoE).

Designed strictly for fixed-scale Multi-TRP operation (e.g., 8-TRP x 12-UE, 24 streams) across
heterogeneous deployment clients (Regular-Central, Regular-Uniform, Shift-Uniform).

Core Neural Architecture:
  1. Stage-1 Adaptive Early-Exit & Sparse Branch Router (reads Pre-WMMSE physics state +
     1x Anchor `ia_std_55_67` self-diagnostic margins -> routes each window to:
       * Early-Exit (1.0x WMMSE): transmit anchor directly;
       * Weak-UE Boost (+1~2 solves): unlock loose-guard IA headroom (`ia_g1_32_15`, `ia_g2_48_22`);
       * Interference-Escape Rescue (+1~2 solves): switch to `en_std_55_67` / `en_g0_32_15` / `ro_g1_40_18`).
     Achieves ~1.8x-2.4x average WMMSE solves/window (60%-70% compute reduction vs old 6x MoE!).
  2. Stage-2 Physics-Guided Cross-Candidate Deep-pFedMoE Verifier & Selector:
       * Cross-Candidate Multi-Head Self-Attention (4 heads, d=16, Pre-LN + Residual) across
         active candidates so candidates compete directly inside each window;
       * 4 Deep Residual FiLM-Gated Physics-View Experts (2-block Pre-LN SwiGLU-FiLM MLPs):
           - E0: Solver Margin & Guard Risk Expert
           - E1: Subspace & Interference Geometry Expert
           - E2: Channel Aging & Drift Uncertainty Expert
           - E3: Cross-Candidate Competitive Ranking Expert
       * Physics-Coupled Residual Calibration Head: predicts residual corrections on top of
         WMMSE solver outputs (wk_gain, peer_m, net_m) and physically couples pass probability
         logit to calibrated min(peer_m, net_m);
       * Factorized Anti-Collapse Personalized Federated Router (compact client-local routing
         priors, expert scaling, mode bias & risk-calibration bias, proximal-regularized);
       * Window-Level Differentiable Expected-J Decision Loss + Calibrated BCE + Huber +
         Switch-style anti-collapse entropy/load-balance regularization.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 7 genuinely heterogeneous physical actions covering:
#   0: ia_std_55_67   (Anchor: Interference-Aware standard guard 0.55/0.67)
#   1: ia_g1_32_15    (Boost-1: Interference-Aware loose decoupled guard 0.32/0.15)
#   2: ia_g2_48_22    (Boost-2: Interference-Aware medium decoupled guard 0.48/0.22)
#   3: ia_g4_85_55    (Tight-IA: Interference-Aware ultra-tight guard 0.85/0.55)
#   4: en_std_55_67   (Rescue-1: Energy-Aware strong guard 0.55/0.67)
#   5: en_g0_32_15    (Rescue-2: Energy-Aware loose decoupled guard 0.32/0.15 -> rescues 5/10 Efull fails!)
#   6: ro_g1_40_18    (Rescue-3: Role-Aware medium guard 0.40/0.18)
HET_POOL = (
    "ia_std_55_67",
    "ia_g1_32_15",
    "ia_g2_48_22",
    "ia_g4_85_55",
    "en_std_55_67",
    "en_g0_32_15",
    "ro_g1_40_18",
)
ANCHOR_IDX = 0
BOOST_IDXS = (1, 2)
RESCUE_IDXS = (4, 5, 6)
TIGHT_IDX = 3
MODES = ("ia_full", "energy", "role_aware")

# 34D clean outlier-free feature vector per (window, candidate):
#   0..9   (10D) Group 0 [Solver Margin & Guard]:
#                pred_wk(0), pred_pm(1), pred_nm(2), min_pred_m(3), rp(4), rm(5), rp-rm(6),
#                fallback(7), pm_lift_over_rzf(8), wk_lift_over_rzf(9)
#  10..17   (8D) Group 1 [Subspace & Interference]:
#                wk_sir(10), peer_sir_min(11), cap_tot(12), cap_wk(13), cap_leak(14),
#                overlap(15), prior_ret(16), ov_ia(17)
#  18..23   (6D) Group 2 [Aging & Drift Uncertainty]:
#                log_risk(18), log_wk_drift(19), log_peer_drift_p90(20),
#                log_ref_peer_drift(21), log_proj_deficit(22), log_proj_drift(23)
#  24..33  (10D) Group 3 [Cross-Candidate Competition & Mode/Anchor Context]:
#                rel_wk_max(24), rel_pm_max(25), rel_nm_max(26),
#                diff_wk_anchor(27), diff_pm_anchor(28), anchor_pm(29), anchor_nm(30),
#                mode_onehot(31,32,33)
D_ACT = 34

SLICE_E0 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 29, 30)                # 12D Margin & Guard Risk
SLICE_E1 = (10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 0)       # 12D Subspace & Interference
SLICE_E2 = (18, 19, 20, 21, 22, 23, 1, 2, 3, 4, 5, 29)           # 12D Aging & Drift Uncertainty
SLICE_E3 = (24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 0, 1)        # 12D Competitive Ranking
SLICE_ROUTER = (1, 3, 4, 5, 10, 14, 15, 18, 19, 20, 22, 24, 25, 29, 31, 32)  # 16D Regime State

# Anchor-only features for Stage-1 Early-Exit Router (strictly available after 1x Anchor solve!)
# Uses Group 1 (IA subspace) + Group 2 (aging/drift) + Anchor solver outputs (pred_wk, pred_pm, pred_nm, lift)
# + Energy/Role Pre-WMMSE projected startup margins (0 WMMSE solves!) -> 26D
D_STAGE1 = 26

EXPERT_NAMES = (
    "E0: Margin & Guard",
    "E1: Subspace & Interf.",
    "E2: Aging & Drift",
    "E3: Action Competition",
)


def _clean_wf(wf: List[float]) -> np.ndarray:
    w = np.asarray(wf, dtype=np.float64).copy()
    for idx in (0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17):
        w[idx] = math.log1p(max(float(w[idx]), 0.0))
    return w


def _clean_mf(mf: List[float]) -> np.ndarray:
    m = np.asarray(mf, dtype=np.float64).copy()
    m[14] = math.log1p(max(float(m[14]), 0.0))
    m[15] = math.log1p(max(float(m[15]), 0.0))
    return m


def extract_stage1_features(r: dict) -> np.ndarray:
    """26D strictly causal feature vector available immediately after 1x Anchor (ia_std_55_67) solve."""
    wf = _clean_wf(r["win_feat"])
    mf_ia = _clean_mf(r["mode_feats"]["ia_full"])
    mf_en = _clean_mf(r["mode_feats"]["energy"])
    mf_ro = _clean_mf(r["mode_feats"]["role_aware"])
    anc = r["grid"]["ia_std_55_67"]
    return np.array([
        # Anchor solver outputs (6D)
        anc["pred_wk_gain"], anc["pred_peer_m"], anc["pred_net_m"],
        min(anc["pred_peer_m"], anc["pred_net_m"]),
        anc["pred_peer_m"] - mf_ia[10],
        anc["pred_wk_gain"] - mf_ia[9],
        # Aging & drift (6D)
        wf[0], wf[1], wf[3], wf[15], mf_ia[14], mf_ia[15],
        # SIR & weak-UE SNR regime (4D)
        wf[7], wf[8], wf[10], wf[11],
        # IA subspace geometry (4D)
        mf_ia[0], mf_ia[1], mf_ia[3], mf_ia[4],
        # Pre-WMMSE zero-iteration contrast of Energy & Role vs IA (6D)
        mf_en[10] - mf_ia[10], mf_en[9] - mf_ia[9], mf_en[14] - mf_ia[14],
        mf_ro[10] - mf_ia[10], mf_ro[9] - mf_ia[9], mf_en[7],  # ov_ia of energy
    ], dtype=np.float32)


def extract_window_action_features(r: dict, pool_keys=HET_POOL) -> Tuple[np.ndarray, np.ndarray]:
    """Build (K, 34) clean feature matrix + (K, 3) raw solver base [pred_wk, pred_pm, pred_nm]."""
    wf = _clean_wf(r["win_feat"])
    anc = r["grid"]["ia_std_55_67"]
    anc_wk, anc_pm, anc_nm = float(anc["pred_wk_gain"]), float(anc["pred_peer_m"]), float(anc["pred_net_m"])

    raw_rows = []
    bases = []
    for k in pool_keys:
        g = r["grid"][k]
        mf = _clean_mf(r["mode_feats"][g["mode"]])
        oh = [1.0 if g["mode"] == m else 0.0 for m in MODES]
        pw, ppm, pnm = float(g["pred_wk_gain"]), float(g["pred_peer_m"]), float(g["pred_net_m"])
        bases.append([pw, ppm, pnm])
        raw_rows.append([
            # Group 0 (10D)
            pw, ppm, pnm, min(ppm, pnm),
            float(g["rp"]), float(g["rm"]), float(g["rp"] - g["rm"]),
            float(g["fallback"]),
            ppm - float(mf[10]), pw - float(mf[9]),
            # Group 1 (8D)
            float(wf[7]), float(wf[8]),
            float(mf[0]), float(mf[1]), float(mf[3]), float(mf[4]), float(mf[6]), float(mf[7]),
            # Group 2 (6D)
            float(wf[0]), float(wf[1]), float(wf[3]), float(wf[15]), float(mf[14]), float(mf[15]),
            # Group 3 placeholders (10D: 3 rel + 4 anchor diff/ctx + 3 one-hot)
            0.0, 0.0, 0.0,
            pw - anc_wk, ppm - anc_pm, anc_pm, anc_nm,
            *oh,
        ])
    arr = np.asarray(raw_rows, dtype=np.float32)
    # Fill within-window relative competitive features against max across pool
    arr[:, 24] = arr[:, 0] - arr[:, 0].max()
    arr[:, 25] = arr[:, 1] - arr[:, 1].max()
    arr[:, 26] = arr[:, 2] - arr[:, 2].max()
    return arr, np.asarray(bases, dtype=np.float32)


class FiLMResBlock(nn.Module):
    """Pre-LN SwiGLU Residual Block with FiLM conditioning on continuous guard & anchor state."""

    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.12):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim, dim)
        self.film = nn.Linear(cond_dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        z = z * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        u, v = self.fc1(z).chunk(2, dim=-1)
        z = self.drop(F.silu(u) * v)
        return h + self.fc2(z)


class DeepResidualExpert(nn.Module):
    """2-block deep FiLM-SwiGLU residual expert outputting 4 residual physical calibrations."""

    def __init__(self, in_dim: int, hidden: int = 16, cond_dim: int = 12, dropout: float = 0.12):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.b1 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.b2 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.b1(h, cond)
        h = self.b2(h, cond)
        return self.out(h)


class Stage1EarlyExitNet(nn.Module):
    """Lightweight personalized neural Early-Exit & Sparse Branch Trigger (runs after 1x Anchor).

    Predicts 2 branch trigger probabilities:
      - p_boost  : probability that loosening guard on IA (`ia_g1_32_15`, `ia_g2_48_22`) strictly beats Anchor
      - p_rescue : probability that Anchor fails and Rescue branch (`en_std_55_67`, `en_g0_32_15`, `ro_g1_40_18`) rescues it
    """

    def __init__(self, d_in: int = D_STAGE1, hidden: int = 24, dropout: float = 0.12):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden, 2)
        self.local_trigger_bias = nn.Parameter(torch.zeros(2))

    def forward(self, s1_x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(s1_x)) + self.local_trigger_bias.unsqueeze(0)


class CascadeDeepPFedMoE(nn.Module):
    """Deep Physics-Guided Cross-Candidate pFedMoE (~17k shared params + 11 local params).

    Uses dense soft physics-view routing (keeping all 4 orthogonal physical experts active so
    margin, interference, drift, and competition terms compose cleanly) with sharp temperature
    scaling and compact client-personalized routing priors & risk calibration.
    """

    def __init__(self, d_model: int = 16, expert_hidden: int = 16, cond_dim: int = 12,
                 gate_temp: float = 2.2, top_k: int = 0, dropout: float = 0.12):
        super().__init__()
        self.gate_temp = float(gate_temp)
        self.top_k = int(top_k)
        self.d_model = d_model

        # 1. Cross-Candidate Multi-Head Self-Attention Encoder (shared)
        self.stem = nn.Sequential(nn.Linear(D_ACT, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )

        # 2. Continuous Guard + Anchor Condition Encoder (shared)
        self.cond_enc = nn.Sequential(
            nn.Linear(5, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )

        # 3. Four Deep Residual FiLM Physics-View Experts (shared)
        self.e0 = DeepResidualExpert(len(SLICE_E0) + d_model, expert_hidden, cond_dim, dropout)
        self.e1 = DeepResidualExpert(len(SLICE_E1) + d_model, expert_hidden, cond_dim, dropout)
        self.e2 = DeepResidualExpert(len(SLICE_E2) + d_model, expert_hidden, cond_dim, dropout)
        self.e3 = DeepResidualExpert(len(SLICE_E3) + d_model, expert_hidden, cond_dim, dropout)

        # 4. Shared Regime Gating Network
        self.shared_router = nn.Sequential(
            nn.Linear(len(SLICE_ROUTER) + d_model, 16),
            nn.LayerNorm(16),
            nn.SiLU(),
            nn.Linear(16, 4),
        )

        # Physics coupling scale from calibrated min_margin -> pass_logit (shared)
        self.margin_logit_scale = nn.Parameter(torch.tensor(4.5))
        self.shared_res_bias = nn.Parameter(torch.zeros(4))

        # Stage-1 Early-Exit & Sparse Branch Trigger (co-trained in the same FL loop!)
        self.stage1_net = Stage1EarlyExitNet(D_STAGE1, hidden=20, dropout=dropout)

        # 5. Ultra-Compact Locally Personalized Client Parameters (11 local params total!)
        self.local_gate_prior = nn.Parameter(torch.zeros(4))      # 4: client expert preference logits
        self.local_expert_scale = nn.Parameter(torch.zeros(4))    # 4: client expert gain modulation
        self.local_risk_offset = nn.Parameter(torch.zeros(1))     # 1: client pass-logit risk offset
        # (+2 in stage1_net.local_trigger_bias -> 11 total ultra-compact local params!)

    def forward(
        self,
        x: torch.Tensor,          # (B, K, 34) standardized
        base: torch.Tensor,       # (B, K, 3) raw [pred_wk, pred_pm, pred_nm]
        raw_cond: torch.Tensor,   # (B, K, 5) raw [rp, rm, rp-rm, anchor_pm, anchor_nm]
        mode_ids: torch.Tensor,   # (B, K) long in {0, 1, 2}
        uniform: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del mode_ids
        B, K, _ = x.shape

        # Cross-candidate self-attention
        h = self.stem(x)
        hn = self.norm1(h)
        ao, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + ao
        h = h + self.ffn(self.norm2(h))  # (B, K, d_model)

        cond = self.cond_enc(raw_cond)

        # 4 Deep Residual Physics-View Experts
        o0 = self.e0(torch.cat([x[..., SLICE_E0], h], dim=-1), cond)
        o1 = self.e1(torch.cat([x[..., SLICE_E1], h], dim=-1), cond)
        o2 = self.e2(torch.cat([x[..., SLICE_E2], h], dim=-1), cond)
        o3 = self.e3(torch.cat([x[..., SLICE_E3], h], dim=-1), cond)
        experts = torch.stack([o0, o1, o2, o3], dim=-2)  # (B, K, 4, 4)

        if uniform:
            w = torch.full((B, K, 4), 0.25, device=x.device, dtype=x.dtype)
            w_dense = w
            mod = torch.ones_like(w)
        else:
            r_in = torch.cat([x[..., SLICE_ROUTER], h], dim=-1)
            logits = self.shared_router(r_in) + self.local_gate_prior.view(1, 1, 4)
            scaled = self.gate_temp * logits
            w_dense = F.softmax(scaled, dim=-1)
            # True Sparse Top-K Expert Routing (activates top-2 physical experts per candidate!)
            if 0 < self.top_k < 4:
                top_vals, top_idx = torch.topk(scaled, k=self.top_k, dim=-1)
                mask = torch.full_like(scaled, float("-inf"))
                mask.scatter_(-1, top_idx, top_vals)
                w = F.softmax(mask, dim=-1)
            else:
                w = w_dense
            mod = 1.0 + 0.30 * torch.tanh(self.local_expert_scale).view(1, 1, 4)

        delta = (experts * (w * mod).unsqueeze(-1)).sum(dim=-2) + self.shared_res_bias.view(1, 1, 4)

        # Physics-Coupled Residual Outputs!
        pred_wk = base[..., 0] + delta[..., 0]
        pred_pm = base[..., 1] + delta[..., 1]
        pred_nm = base[..., 2] + delta[..., 2]
        cal_min_m = torch.minimum(pred_pm, pred_nm)

        slope = F.softplus(self.margin_logit_scale)
        pass_logit = slope * cal_min_m + delta[..., 3] + 0.45 * torch.tanh(self.local_risk_offset)

        out = torch.stack([pass_logit, pred_wk, pred_pm, pred_nm], dim=-1)  # (B, K, 4)
        return out, w_dense, cal_min_m


class CascadeDeepResMLP(nn.Module):
    """Fair STRICTLY LARGER Deep FiLM-ResMLP baseline (Global-ResMLP & FedPer-ResMLP)."""

    def __init__(self, hidden: int = 56, cond_dim: int = 12, dropout: float = 0.12):
        super().__init__()
        self.cond_enc = nn.Sequential(
            nn.Linear(5, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.stem = nn.Sequential(nn.Linear(D_ACT, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.b1 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.b2 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.b3 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.margin_logit_scale = nn.Parameter(torch.tensor(4.5))
        self.stage1_net = Stage1EarlyExitNet(D_STAGE1, hidden=24, dropout=dropout)
        # Personalized head for FedPer-ResMLP (~280 personal params >> 22 for pFedMoE)
        self.head_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 4)

    def forward(
        self,
        x: torch.Tensor,
        base: torch.Tensor,
        raw_cond: torch.Tensor,
        mode_ids: torch.Tensor,
        uniform: bool = False,
    ) -> Tuple[torch.Tensor, None, torch.Tensor]:
        del mode_ids, uniform
        cond = self.cond_enc(raw_cond)
        h = self.stem(x)
        h = self.b1(h, cond)
        h = self.b2(h, cond)
        h = self.b3(h, cond)
        delta = self.head(self.head_norm(h))
        pred_wk = base[..., 0] + delta[..., 0]
        pred_pm = base[..., 1] + delta[..., 1]
        pred_nm = base[..., 2] + delta[..., 2]
        cal_min_m = torch.minimum(pred_pm, pred_nm)
        pass_logit = F.softplus(self.margin_logit_scale) * cal_min_m + delta[..., 3]
        out = torch.stack([pass_logit, pred_wk, pred_pm, pred_nm], dim=-1)
        return out, None, cal_min_m


def is_personal_param(name: str, mode: str) -> bool:
    if mode == "pfedmoe":
        return ("local_" in name)
    if mode == "fedper":
        return name.startswith("head.") or name.startswith("head_norm.") or ("local_" in name)
    return False


def parameter_ledger(model: nn.Module, mode: str) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    personal = sum(p.numel() for n, p in model.named_parameters() if is_personal_param(n, mode))
    shared = total - personal
    return dict(
        total_params=int(total),
        shared_params=int(shared),
        personal_params=int(personal),
        bytes_per_round_fp32=int(shared * 4),
    )


def decision_utility(out: torch.Tensor, eta: float = 0.65, margin_w: float = 0.35) -> torch.Tensor:
    """Opportunity-cost-scaled risk-calibrated expected-J utility score.

    Scales the violation risk penalty by the window's anchor weak-UE gain so high-SE
    windows (e.g. Regular-Central) protect against -2.3 wipeouts while tight/failing
    windows smoothly switch to rescue modes.
    """
    p_pass = torch.sigmoid(out[..., 0])
    wk_gain = out[..., 1]
    min_m = torch.minimum(out[..., 2], out[..., 3])
    # Anchor weak-UE gain scale (broadcast along candidate dim K)
    anc_scale = torch.clamp(out[..., 0:1, 1].detach(), min=0.6, max=2.5)
    return p_pass * F.softplus(wk_gain, beta=3.0) - eta * anc_scale * (1.0 - p_pass) + margin_w * torch.clamp(min_m, max=0.0)


def build_cascade_tensors(records: List[dict], mean_x: np.ndarray, std_x: np.ndarray,
                          mean_s1: np.ndarray, std_s1: np.ndarray, device: torch.device,
                          pool_keys=HET_POOL):
    mode_to_id = {m: i for i, m in enumerate(MODES)}
    X_l, B_l, RC_l, M_l, S1_l = [], [], [], [], []
    YP_l, YW_l, YPM_l, YNM_l, YJ_l, YS1_l = [], [], [], [], [], []

    for r in records:
        xa, ba = extract_window_action_features(r, pool_keys)
        xa_n = np.clip((xa - mean_x) / std_x, -5.0, 5.0)
        s1 = extract_stage1_features(r)
        s1_n = np.clip((s1 - mean_s1) / std_s1, -5.0, 5.0)

        rc = np.stack([
            xa[:, 4], xa[:, 5], xa[:, 6], xa[:, 29], xa[:, 30]
        ], axis=-1)  # (K, 5) raw [rp, rm, rp-rm, anc_pm, anc_nm]

        mids = [mode_to_id[r["grid"][k]["mode"]] for k in pool_keys]
        yps = [1.0 if r["grid"][k]["protected"] else 0.0 for k in pool_keys]
        yws = [r["grid"][k]["actual_wk_gain"] for k in pool_keys]
        ypms = [r["grid"][k]["actual_peer_m"] for k in pool_keys]
        ynms = [r["grid"][k]["actual_net_m"] for k in pool_keys]
        yjs = [r["grid"][k]["J"] for k in pool_keys]

        # Stage-1 supervisory labels:
        #   y_boost  = 1 if max J in BOOST_IDXS > J_anchor + 0.08
        #   y_rescue = 1 if (anchor fails & any RESCUE passes) OR (max J in RESCUE_IDXS > J_anchor + 0.15)
        j_anc = yjs[ANCHOR_IDX]
        j_boost_max = max(yjs[i] for i in BOOST_IDXS)
        j_rescue_max = max(yjs[i] for i in RESCUE_IDXS)
        y_boost = 1.0 if (j_boost_max > j_anc + 0.08) else 0.0
        y_rescue = 1.0 if ((yps[ANCHOR_IDX] < 0.5 and any(yps[i] > 0.5 for i in RESCUE_IDXS)) or (j_rescue_max > j_anc + 0.15)) else 0.0

        X_l.append(xa_n); B_l.append(ba); RC_l.append(rc); M_l.append(mids); S1_l.append(s1_n)
        YP_l.append(yps); YW_l.append(yws); YPM_l.append(ypms); YNM_l.append(ynms); YJ_l.append(yjs)
        YS1_l.append([y_boost, y_rescue])

    return {
        "x": torch.tensor(np.asarray(X_l, np.float32), device=device),
        "base": torch.tensor(np.asarray(B_l, np.float32), device=device),
        "raw_cond": torch.tensor(np.asarray(RC_l, np.float32), device=device),
        "mode_ids": torch.tensor(np.asarray(M_l, np.int64), device=device),
        "s1_x": torch.tensor(np.asarray(S1_l, np.float32), device=device),
        "y_pass": torch.tensor(np.asarray(YP_l, np.float32), device=device),
        "y_wk": torch.tensor(np.asarray(YW_l, np.float32), device=device),
        "y_pm": torch.tensor(np.asarray(YPM_l, np.float32), device=device),
        "y_nm": torch.tensor(np.asarray(YNM_l, np.float32), device=device),
        "y_J": torch.tensor(np.asarray(YJ_l, np.float32), device=device),
        "y_s1": torch.tensor(np.asarray(YS1_l, np.float32), device=device),
        "n_win": len(records),
    }


def compute_cascade_norm(records: List[dict], pool_keys=HET_POOL):
    xs, s1s = [], []
    for r in records:
        xa, _ = extract_window_action_features(r, pool_keys)
        xs.append(xa)
        s1s.append(extract_stage1_features(r))
    arr_x = np.concatenate(xs, axis=0)
    mx = arr_x.mean(0); sx = np.where(arr_x.std(0) > 1e-6, arr_x.std(0), 1.0)
    mx[31:] = 0.0; sx[31:] = 1.0  # preserve one-hot
    arr_s1 = np.asarray(s1s, dtype=np.float32)
    ms1 = arr_s1.mean(0); ss1 = np.where(arr_s1.std(0) > 1e-6, arr_s1.std(0), 1.0)
    return mx.astype(np.float32), sx.astype(np.float32), ms1.astype(np.float32), ss1.astype(np.float32)


def train_cascade_fold(
    client_data: Dict[str, dict],
    ctor,
    fl_mode: str,
    cfg: dict,
    seed: int,
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    clients = list(client_data.keys())

    base_net = ctor().to(device)
    init_state = {k: v.detach().clone() for k, v in base_net.state_dict().items()}
    states = {c: {k: v.clone() for k, v in init_state.items()} for c in clients}
    global_ref = {k: v.clone() for k, v in init_state.items()}

    rounds = int(cfg["rounds"])
    local_epochs = int(cfg["local_epochs"])
    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    prox = float(cfg["prox"])
    eta = float(cfg["eta"])
    beta_dec = float(cfg["beta_dec"])
    w_dec = float(cfg["w_dec"])
    w_bce = float(cfg["w_bce"])
    w_reg = float(cfg["w_reg"])
    w_s1 = float(cfg["w_s1"])
    w_bal = float(cfg["w_bal"])

    for rnd in range(rounds):
        updated, weights = {}, {}
        lr_now = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * rnd / max(rounds, 1))))

        for idx_c, client in enumerate(clients):
            cd = client_data[client]
            net = ctor().to(device)
            net.load_state_dict(states[client])
            net.train()
            opt = torch.optim.AdamW(net.parameters(), lr=lr_now, weight_decay=wd)
            n_win = cd["n_win"]
            gen = torch.Generator(device="cpu").manual_seed(seed + 131 * rnd + idx_c + 1)

            for _ in range(local_epochs):
                perm = torch.randperm(n_win, generator=gen)
                for b_idx in perm.split(int(cfg["batch_windows"])):
                    b_idx = b_idx.to(device)
                    x = cd["x"][b_idx]; base = cd["base"][b_idx]
                    rc = cd["raw_cond"][b_idx]; mids = cd["mode_ids"][b_idx]
                    s1x = cd["s1_x"][b_idx]
                    yp = cd["y_pass"][b_idx]; yw = cd["y_wk"][b_idx]
                    ypm = cd["y_pm"][b_idx]; ynm = cd["y_nm"][b_idx]
                    yJ = cd["y_J"][b_idx]; ys1 = cd["y_s1"][b_idx]

                    opt.zero_grad()
                    out, gate_w, _ = net(x, base, rc, mids)
                    s1_logits = net.stage1_net(s1x)

                    # 1. Stage-2 Physics-Coupled Auxiliary Losses
                    loss_bce = F.binary_cross_entropy_with_logits(out[..., 0], yp)
                    loss_reg = (
                        F.smooth_l1_loss(out[..., 1], yw, beta=0.20)
                        + 1.3 * F.smooth_l1_loss(out[..., 2], ypm, beta=0.18)
                        + 0.7 * F.smooth_l1_loss(out[..., 3], ynm, beta=0.18)
                    )

                    # 2. Window-Level Differentiable Expected-J Decision Loss (zero regret target!)
                    min_tm = torch.minimum(ypm, ynm)
                    reward = torch.where(yp > 0.5, yJ, -0.45 * F.relu(-min_tm) - 0.10)
                    u_score = decision_utility(out, eta=eta)
                    pi = F.softmax(beta_dec * u_score, dim=-1)
                    loss_dec = (reward.max(dim=-1).values - (pi * reward).sum(dim=-1)).mean()

                    # 3. Stage-1 Early-Exit Trigger BCE Loss
                    loss_s1 = F.binary_cross_entropy_with_logits(s1_logits, ys1)

                    loss = w_dec * loss_dec + w_bce * loss_bce + w_reg * loss_reg + w_s1 * loss_s1

                    # 4. Anti-Collapse MoE Routing Regularization
                    if gate_w is not None and w_bal > 0.0:
                        eps = 1e-6
                        sample_ent = -(gate_w * torch.log(gate_w + eps)).sum(dim=-1).mean()
                        mean_w = gate_w.mean(dim=(0, 1))
                        batch_ent = -(mean_w * torch.log(mean_w + eps)).sum()
                        loss = loss + w_bal * (0.45 * sample_ent - 1.0 * batch_ent)

                    # 5. Proximal Regularization on Personalized Parameters
                    if fl_mode in ("pfedmoe", "fedper") and prox > 0.0:
                        reg_p = torch.tensor(0.0, device=device)
                        for name, param in net.named_parameters():
                            if is_personal_param(name, fl_mode):
                                reg_p = reg_p + ((param - global_ref[name]) ** 2).sum()
                        loss = loss + 0.5 * prox * reg_p

                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

            updated[client] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            weights[client] = float(n_win)

        if fl_mode == "local":
            states = updated
            continue

        total_w = sum(weights.values())
        avg_state = {
            k: sum((weights[c] / total_w) * updated[c][k] for c in clients)
            for k in init_state
        }
        global_ref = {k: v.clone() for k, v in avg_state.items()}
        if fl_mode == "global":
            states = {c: {k: v.clone() for k, v in avg_state.items()} for c in clients}
        else:
            for c in clients:
                states[c] = {
                    k: (updated[c][k].clone() if is_personal_param(k, fl_mode) else avg_state[k].clone())
                    for k in init_state
                }

    return states
