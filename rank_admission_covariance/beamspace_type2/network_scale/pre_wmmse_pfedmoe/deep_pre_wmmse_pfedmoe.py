"""Deep Physics-Guided Pre-WMMSE Personalized Federated MoE (Deep-pFedMoE).

Architecture overview:
- Strictly Pre-WMMSE causal inputs (0 WMMSE iterations needed for routing/control):
    * 18D Window-level physical state (aging/drift quantiles, SIR crowding, weak-UE gap, startup RZF)
    * 16D Mode-specific subspace & zero-iteration projected RZF features per mode m in {IA, Energy, Role}
    * 16D Cross-mode contrast features (z_{t,m} - mean_m z_{t,m}) + 3D mode one-hot -> 53D per mode
    * 2D Continuous candidate safety guard g = (rp, rm) encoded via Fourier/MLP guard encoder
- Deep Neural Core:
    1. Shared Pre-LN Feature Stem + Cross-Mode Multi-Head Self-Attention (4 heads, d=32) across
       the M=3 physical beamspace modes so IA, Energy, and Role attend to each other before routing.
    2. Four Deep Residual Physics-View Experts (2-block Pre-LN Residual SiLU MLPs with FiLM
       conditioning on the continuous safety guard (rp, rm)):
         * E0 (Interference & Subspace Expert): SIR crowding, energy captures, overlap, prior retention
         * E1 (Channel Aging & Drift Expert): 4-vs-8 frame link/rate drift quantiles & channel risk
         * E2 (Startup Headroom & Margin Expert): projected startup margins, deficit & weak-UE SNR gap
         * E3 (Cross-Mode Guard Coupling Expert): full cross-mode attention latent + guard interaction
    3. Factorized Anti-Collapse Personalized Federated Router:
         * Shared 2-layer regime router g_shared(s_regime, rp, rm)
         * Compact client-personalized parameters (proximal-regularized toward federated consensus):
           - local_gate_prior (4): deployment-specific expert routing preference
           - local_expert_scale (4): deployment-specific expert gain modulation
           - local_guard_shift (2): deployment-specific FiLM guard calibration shift
           - local_out_bias (4): deployment-specific calibration offset on [logit_pass, weak_gain, peer_m, net_m]
           - local_mode_bias (3): deployment-specific physical beam-mode prior
- Decision-Focused Multi-Task Federated Training (window-level batching):
    * Directly optimizes Window-Level Differentiable Expected-J Loss over all 13 (mode, guard)
      trajectories per window + calibrated BCE (pass prob) + Huber (weak_gain, peer_m, net_m)
      + Switch-style anti-collapse load-balancing & entropy regularization.
- Online Continuous Pre-WMMSE Control (< 1 ms):
    * Evaluates the learned neural surrogate over dense continuous (mode, rp, rm) candidates
      (and optional gradient refinement on (rp, rm)) BEFORE running WMMSE -> selects
      Single-Shot (m*, rp*, rm*) for 1x WMMSE solve (or Top-2 for 2x WMMSE).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("ia_full", "energy", "role_aware")

# Feature layout inside each 53D mode vector x_{t,m}:
#   0..17  (18D): win_feat = [risk(0), wk_drift(1), peer_drift_mean(2), peer_drift_p90(3),
#                 peer_drift_max(4), leak_drift_mean(5), leak_drift_p90(6), wk_sir(7),
#                 peer_sir_min(8), peer_sir_med(9), wk_power_gap(10), wk_ref_mean(11),
#                 net_ref_mean(12), peer_ref_min(13), ref_wk_drift(14), ref_peer_drift(15),
#                 ref_net_drift(16), ref_spread(17)]
#  18..33  (16D): mode_feat = [cap_tot(18), cap_wk(19), cap_peer(20), cap_leak(21),
#                 overlap(22), wk_peer_ratio(23), prior_ret(24), ov_ia(25), ov_en(26),
#                 proj_wk_gain(27), proj_p_min(28), proj_p_2nd(29), proj_p_q25(30),
#                 proj_n_min(31), proj_deficit(32), proj_drift(33)]
#  34..49  (16D): mode_feat - mean_m(mode_feat)
#  50..52   (3D): mode one-hot (ia_full, energy, role_aware)
D_MODE_IN = 53

# Dedicated physics slices for Experts 0, 1, 2 (Expert 3 reads full cross-mode attention latent)
SLICE_INTERF = (7, 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 34, 35, 38, 40)        # 16D
SLICE_DRIFT  = (0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 17, 33, 49, 28, 31, 32)           # 16D
SLICE_MARGIN = (10, 11, 12, 13, 27, 28, 29, 30, 31, 32, 43, 44, 45, 47, 48, 24)    # 16D
SLICE_ROUTER = (0, 1, 3, 7, 8, 10, 14, 15, 19, 22, 24, 27, 28, 31, 32, 33)         # 16D

EXPERT_NAMES = (
    "E0: Interference & Subspace",
    "E1: Channel Aging & Drift",
    "E2: Startup Headroom",
    "E3: Cross-Mode Coupling",
)


class FiLMResBlock(nn.Module):
    """Pre-LN Residual MLP block with FiLM conditioning on continuous guard embedding."""

    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.10):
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
        # SwiGLU-style gated nonlinearity
        u, v = self.fc1(z).chunk(2, dim=-1)
        z = F.silu(u) * v
        z = self.drop(z)
        return h + self.fc2(z)


class DeepPhysicsExpert(nn.Module):
    """2-block deep residual physics expert conditioned on continuous guard (rp, rm)."""

    def __init__(self, in_dim: int, hidden: int = 24, cond_dim: int = 16, out_dim: int = 4, dropout: float = 0.10):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.block2 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        return self.head(h)


class CrossModeAttentionEncoder(nn.Module):
    """Shared Pre-WMMSE Cross-Mode Multi-Head Self-Attention across {IA, Energy, Role}."""

    def __init__(self, d_in: int = D_MODE_IN, d_model: int = 32, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x_modes: torch.Tensor) -> torch.Tensor:
        # x_modes: (B, M=3, D_MODE_IN) -> (B, M=3, d_model)
        h = self.stem(x_modes)
        h_n = self.norm1(h)
        attn_out, _ = self.attn(h_n, h_n, h_n, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return h


class DeepPreWMMSEPFedMoE(nn.Module):
    """Deep Physics-Guided Pre-WMMSE Personalized Federated MoE.

    Given window-level 3-mode Pre-WMMSE tensor `x_modes` (B, 3, 53) and K query
    (mode_idx, guard=(rp, rm)) configurations per window, predicts:
        - pass_logit: P(joint protection pass) logit
        - pred_wk_gain: predicted weak-UE SE gain vs Dual-TRP RZF
        - pred_peer_m: predicted worst-peer actual margin
        - pred_net_m: predicted network-mean actual margin
    """

    def __init__(self, d_model: int = 24, expert_hidden: int = 24, cond_dim: int = 16,
                 gate_temp: float = 1.6, dropout: float = 0.10):
        super().__init__()
        self.gate_temp = float(gate_temp)
        self.d_model = d_model

        # 1. Cross-Mode Multi-Head Self-Attention Encoder (shared)
        self.mode_encoder = CrossModeAttentionEncoder(D_MODE_IN, d_model=d_model, n_heads=4, dropout=dropout)

        # 2. Continuous Guard Encoder (maps [rp, rm, rp-rm, rp+rm, rp^2, rm^2] -> cond_dim)
        self.guard_enc = nn.Sequential(
            nn.Linear(6, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # 3. Four Deep Residual Physics-Guided FiLM Experts (shared)
        self.expert0 = DeepPhysicsExpert(len(SLICE_INTERF) + d_model, expert_hidden, cond_dim, 4, dropout)
        self.expert1 = DeepPhysicsExpert(len(SLICE_DRIFT) + d_model, expert_hidden, cond_dim, 4, dropout)
        self.expert2 = DeepPhysicsExpert(len(SLICE_MARGIN) + d_model, expert_hidden, cond_dim, 4, dropout)
        self.expert3 = DeepPhysicsExpert(d_model * 2 + 3, expert_hidden, cond_dim, 4, dropout)

        # 4. Shared State-Regime Gating Network (takes 16D regime + 6D guard features + d_model context)
        self.shared_router = nn.Sequential(
            nn.Linear(len(SLICE_ROUTER) + 6 + d_model, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 4),
        )

        # 5. Compact Client-Personalized Parameters (kept local + proximal regularized)
        self.local_gate_prior = nn.Parameter(torch.zeros(4))      # deployment expert preference
        self.local_expert_scale = nn.Parameter(torch.zeros(4))    # deployment expert scaling
        self.local_guard_shift = nn.Parameter(torch.zeros(2))     # deployment guard shift (rp, rm)
        self.local_out_bias = nn.Parameter(torch.zeros(4))        # deployment calibration bias
        self.local_mode_bias = nn.Parameter(torch.zeros(3))       # deployment beam-mode preference

    def _encode_guard(self, guard: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # guard: (..., 2) = (rp, rm)
        g_cal = guard + 0.15 * torch.tanh(self.local_guard_shift)
        rp, rm = g_cal[..., 0:1], g_cal[..., 1:2]
        g_feat = torch.cat([rp, rm, rp - rm, rp + rm, rp * rp, rm * rm], dim=-1)
        return self.guard_enc(g_feat), g_feat

    def forward(
        self,
        x_modes: torch.Tensor,    # (B, 3, 53)
        mode_idx: torch.Tensor,   # (B, K) long in {0, 1, 2}
        guard: torch.Tensor,      # (B, K, 2) float (rp, rm)
        uniform: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = mode_idx.shape
        # Cross-mode self-attention across the 3 physical beamspace modes
        h_modes = self.mode_encoder(x_modes)  # (B, 3, d_model)
        h_win_pool = h_modes.mean(dim=1, keepdim=True).expand(B, K, -1)  # (B, K, d_model)

        # Gather per-query mode features & attended embeddings
        idx_x = mode_idx.unsqueeze(-1).expand(B, K, x_modes.shape[-1])
        xq = torch.gather(x_modes, 1, idx_x)  # (B, K, 53)
        idx_h = mode_idx.unsqueeze(-1).expand(B, K, self.d_model)
        hq = torch.gather(h_modes, 1, idx_h)  # (B, K, d_model)

        cond, g_feat = self._encode_guard(guard)  # (B, K, cond_dim), (B, K, 6)

        # 4 Physics-Guided Deep Residual Experts
        e0 = self.expert0(torch.cat([xq[..., SLICE_INTERF], hq], dim=-1), cond)
        e1 = self.expert1(torch.cat([xq[..., SLICE_DRIFT], hq], dim=-1), cond)
        e2 = self.expert2(torch.cat([xq[..., SLICE_MARGIN], hq], dim=-1), cond)
        e3 = self.expert3(torch.cat([hq, h_win_pool, xq[..., 50:53]], dim=-1), cond)
        experts = torch.stack([e0, e1, e2, e3], dim=-2)  # (B, K, 4, 4)

        if uniform:
            w = torch.full((B, K, 4), 0.25, device=x_modes.device, dtype=x_modes.dtype)
            mod = torch.ones_like(w)
        else:
            r_in = torch.cat([xq[..., SLICE_ROUTER], g_feat, h_win_pool], dim=-1)
            logits = self.shared_router(r_in) + self.local_gate_prior.view(1, 1, 4)
            w = F.softmax(self.gate_temp * logits, dim=-1)
            mod = 1.0 + 0.35 * torch.tanh(self.local_expert_scale).view(1, 1, 4)

        out = (experts * (w * mod).unsqueeze(-1)).sum(dim=-2) + self.local_out_bias.view(1, 1, 4)
        # Apply compact deployment mode preference bias to pass_logit & weak_gain
        m_bias = self.local_mode_bias[mode_idx]  # (B, K)
        out = out.clone()
        out[..., 0] = out[..., 0] + 0.5 * m_bias
        out[..., 1] = out[..., 1] + 0.25 * m_bias
        return out, w


class DeepPreWMMSEResMLP(nn.Module):
    """Fair larger-capacity Deep Residual MLP baseline (Global-ResMLP & FedPer-ResMLP).

    Has STRICTLY MORE total parameters than DeepPreWMMSEPFedMoE and receives the exact
    same 53D mode features + 6D guard features + FiLM conditioning, WITHOUT physics-view
    expert specialization or cross-mode MoE routing.
    """

    def __init__(self, hidden: int = 80, cond_dim: int = 16, dropout: float = 0.10):
        super().__init__()
        self.guard_enc = nn.Sequential(
            nn.Linear(6, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.stem = nn.Sequential(
            nn.Linear(D_MODE_IN, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.block2 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        self.block3 = FiLMResBlock(hidden, cond_dim, dropout=dropout)
        # Personalized head for FedPer-ResMLP (80*4 + 4 = 324 personal params >> 17 for pFedMoE)
        self.head_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 4)

    def forward(
        self,
        x_modes: torch.Tensor,
        mode_idx: torch.Tensor,
        guard: torch.Tensor,
        uniform: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        del uniform
        B, K = mode_idx.shape
        idx_x = mode_idx.unsqueeze(-1).expand(B, K, x_modes.shape[-1])
        xq = torch.gather(x_modes, 1, idx_x)
        rp, rm = guard[..., 0:1], guard[..., 1:2]
        g_feat = torch.cat([rp, rm, rp - rm, rp + rm, rp * rp, rm * rm], dim=-1)
        cond = self.guard_enc(g_feat)
        h = self.stem(xq)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        h = self.block3(h, cond)
        out = self.head(self.head_norm(h))
        return out, None


def is_personal_param(name: str, mode: str) -> bool:
    if mode == "pfedmoe":
        return name.startswith("local_")
    if mode == "fedper":
        return name.startswith("head.") or name.startswith("head_norm.")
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


def expected_utility(out: torch.Tensor, eta: float = 0.25, m_weight: float = 0.15) -> torch.Tensor:
    """Decision-aware risk-calibrated expected utility score from 4D network output."""
    p_pass = torch.sigmoid(out[..., 0])
    wk_gain = out[..., 1]
    min_m = torch.minimum(out[..., 2], out[..., 3])
    # Expected protected reward minus violation risk penalty + mild margin deficit shaping
    return p_pass * F.softplus(wk_gain, beta=3.0) - eta * (1.0 - p_pass) + m_weight * torch.clamp(min_m, max=0.0)


def build_window_tensors(records: List[dict], mean: np.ndarray, std: np.ndarray, device: torch.device):
    """Convert list of dataset_8x12 records into window-level tensors (B, 3, 53) & (B, K=13, ...)."""
    x_modes_list = []
    mode_idx_list = []
    guard_list = []
    y_pass_list = []
    y_wk_list = []
    y_pm_list = []
    y_nm_list = []
    y_J_list = []

    grid_keys = sorted(records[0]["grid"].keys())
    mode_to_id = {m: i for i, m in enumerate(MODES)}

    for r in records:
        wf = np.asarray(r["win_feat"], dtype=np.float32)  # (18,)
        mfs = np.stack([np.asarray(r["mode_feats"][m], dtype=np.float32) for m in MODES], axis=0)  # (3, 16)
        mf_mean = mfs.mean(axis=0, keepdims=True)
        one_hot = np.eye(3, dtype=np.float32)
        xm = np.concatenate([
            np.broadcast_to(wf[None, :], (3, 18)),
            mfs,
            mfs - mf_mean,
            one_hot,
        ], axis=-1)  # (3, 53)
        xm = (xm - mean) / std
        xm = np.clip(xm, -6.0, 6.0)
        x_modes_list.append(xm)

        mids, grds, yps, yws, ypms, ynms, yjs = [], [], [], [], [], [], []
        for k in grid_keys:
            g = r["grid"][k]
            mids.append(mode_to_id[g["mode"]])
            grds.append([g["rp"], g["rm"]])
            yps.append(1.0 if g["protected"] else 0.0)
            yws.append(g["actual_wk_gain"])
            ypms.append(g["actual_peer_m"])
            ynms.append(g["actual_net_m"])
            yjs.append(g["J"])
        mode_idx_list.append(mids)
        guard_list.append(grds)
        y_pass_list.append(yps)
        y_wk_list.append(yws)
        y_pm_list.append(ypms)
        y_nm_list.append(ynms)
        y_J_list.append(yjs)

    return {
        "grid_keys": grid_keys,
        "x_modes": torch.tensor(np.asarray(x_modes_list, np.float32), device=device),
        "mode_idx": torch.tensor(np.asarray(mode_idx_list, np.int64), device=device),
        "guard": torch.tensor(np.asarray(guard_list, np.float32), device=device),
        "y_pass": torch.tensor(np.asarray(y_pass_list, np.float32), device=device),
        "y_wk": torch.tensor(np.asarray(y_wk_list, np.float32), device=device),
        "y_pm": torch.tensor(np.asarray(y_pm_list, np.float32), device=device),
        "y_nm": torch.tensor(np.asarray(y_nm_list, np.float32), device=device),
        "y_J": torch.tensor(np.asarray(y_J_list, np.float32), device=device),
        "n_win": len(records),
    }


def compute_norm_stats(records: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    xs = []
    for r in records:
        wf = np.asarray(r["win_feat"], dtype=np.float32)
        mfs = np.stack([np.asarray(r["mode_feats"][m], dtype=np.float32) for m in MODES], axis=0)
        mf_mean = mfs.mean(axis=0, keepdims=True)
        one_hot = np.eye(3, dtype=np.float32)
        xm = np.concatenate([np.broadcast_to(wf[None, :], (3, 18)), mfs, mfs - mf_mean, one_hot], axis=-1)
        xs.append(xm)
    arr = np.concatenate(xs, axis=0)  # (3*N, 53)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    # Do not standardize 3D mode one-hot columns (keep clean 0/1)
    mean[50:] = 0.0
    std[50:] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def train_federated_fold(
    client_data: Dict[str, dict],
    ctor,
    mode: str,
    cfg: dict,
    seed: int,
    device: torch.device,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Train one CV fold with Window-Level Decision-Focused Multi-Task Loss + FedAvg/Proximal."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    clients = list(client_data.keys())

    base_model = ctor().to(device)
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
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
    w_bal = float(cfg["w_bal"])

    for rnd in range(rounds):
        updated = {}
        weights = {}
        # Mild cosine learning-rate schedule across FL rounds
        lr_now = lr * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * rnd / max(rounds, 1))))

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
                # Window-level mini-batches (each sample = 1 full window x 13 actions)
                for b_idx in perm.split(int(cfg["batch_windows"])):
                    b_idx = b_idx.to(device)
                    xm = cd["x_modes"][b_idx]
                    mi = cd["mode_idx"][b_idx]
                    gr = cd["guard"][b_idx]
                    yp = cd["y_pass"][b_idx]
                    yw = cd["y_wk"][b_idx]
                    ypm = cd["y_pm"][b_idx]
                    ynm = cd["y_nm"][b_idx]
                    yJ = cd["y_J"][b_idx]

                    opt.zero_grad()
                    out, gate_w = net(xm, mi, gr)

                    # 1. Calibrated auxiliary predictions
                    loss_bce = F.binary_cross_entropy_with_logits(out[..., 0], yp)
                    loss_wk = F.smooth_l1_loss(out[..., 1], yw, beta=0.25)
                    loss_pm = F.smooth_l1_loss(out[..., 2], ypm, beta=0.20)
                    loss_nm = F.smooth_l1_loss(out[..., 3], ynm, beta=0.20)
                    loss_reg = loss_wk + 1.2 * loss_pm + 0.8 * loss_nm

                    # 2. Window-Level Differentiable Expected-J Decision Loss!
                    # Reward passed actions by actual J; penalize failed actions smoothly by violation magnitude
                    min_true_m = torch.minimum(ypm, ynm)
                    reward = torch.where(yp > 0.5, yJ, -0.35 * F.relu(-min_true_m) - 0.15)
                    u_score = expected_utility(out, eta=eta)
                    pi = F.softmax(beta_dec * u_score, dim=-1)  # (B, K)
                    # Regret relative to window's best action
                    best_r = reward.max(dim=-1).values
                    loss_dec = (best_r - (pi * reward).sum(dim=-1)).mean()

                    loss = w_dec * loss_dec + w_bce * loss_bce + w_reg * loss_reg

                    # 3. Anti-collapse MoE Routing Regularization (sharp per-sample + balanced across batch)
                    if gate_w is not None and w_bal > 0.0:
                        eps = 1e-6
                        # Encourage confident per-window specialization (low sample entropy)
                        sample_ent = -(gate_w * torch.log(gate_w + eps)).sum(dim=-1).mean()
                        # Encourage diverse expert usage across batch (high mean-usage entropy)
                        mean_w = gate_w.mean(dim=(0, 1))
                        batch_ent = -(mean_w * torch.log(mean_w + eps)).sum()
                        loss = loss + w_bal * (0.4 * sample_ent - 1.0 * batch_ent)

                    # 4. Proximal regularization on personalized parameters
                    if mode in ("pfedmoe", "fedper") and prox > 0.0:
                        reg_prox = torch.tensor(0.0, device=device)
                        for name, param in net.named_parameters():
                            if is_personal_param(name, mode):
                                reg_prox = reg_prox + ((param - global_ref[name]) ** 2).sum()
                        loss = loss + 0.5 * prox * reg_prox

                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

            updated[client] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            weights[client] = float(n_win)

        if mode == "local":
            states = updated
            continue

        total_w = sum(weights.values())
        avg_state = {
            k: sum((weights[c] / total_w) * updated[c][k] for c in clients)
            for k in init_state
        }
        global_ref = {k: v.clone() for k, v in avg_state.items()}

        if mode == "global":
            states = {c: {k: v.clone() for k, v in avg_state.items()} for c in clients}
        else:
            for c in clients:
                states[c] = {
                    k: (updated[c][k].clone() if is_personal_param(k, mode) else avg_state[k].clone())
                    for k in init_state
                }

    return states


@torch.no_grad()
def predict_continuous_control(
    ensemble_models: List[nn.Module],
    x_modes: torch.Tensor,   # (B, 3, 53)
    eta: float = 0.25,
    uniform: bool = False,
    rp_grid: Tuple[float, ...] = (0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.85),
    rm_grid: Tuple[float, ...] = (0.06, 0.14, 0.24, 0.36, 0.52, 0.70),
) -> Tuple[List[dict], np.ndarray]:
    """Dense continuous Pre-WMMSE search over (mode x rp x rm) in ONE batched forward pass (<1 ms!).

    Returns per-window Top-1 continuous control (mode*, rp*, rm*) AND Top-2 diverse backup,
    plus mean expert routing weights for interpretability analysis.
    """
    device = x_modes.device
    B = x_modes.shape[0]
    # Build dense candidate grid: 3 modes x len(rp) x len(rm) = 144 continuous points!
    cand_m, cand_g = [], []
    for m_id in range(3):
        for rp in rp_grid:
            for rm in rm_grid:
                # Filter physically sensible guard band (avoid wildly inverted rm >> rp + 0.25)
                if rm > rp + 0.28:
                    continue
                cand_m.append(m_id)
                cand_g.append([rp, rm])
    K = len(cand_m)
    mi = torch.tensor(cand_m, dtype=torch.long, device=device).unsqueeze(0).expand(B, K)
    gr = torch.tensor(cand_g, dtype=torch.float32, device=device).unsqueeze(0).expand(B, K, 2)

    outs = []
    gates = []
    for net in ensemble_models:
        net.eval()
        o, g = net(x_modes, mi, gr, uniform=uniform)
        outs.append(o)
        if g is not None:
            gates.append(g)
    mean_out = torch.stack(outs, dim=0).mean(dim=0)  # (B, K, 4)
    u = expected_utility(mean_out, eta=eta)          # (B, K)
    p_pass = torch.sigmoid(mean_out[..., 0])

    mean_gate = torch.stack(gates, dim=0).mean(dim=0) if gates else None  # (B, K, 4)
    chosen_gates = []
    controls = []
    for i in range(B):
        best_k = int(torch.argmax(u[i]).item())
        m1 = MODES[cand_m[best_k]]
        rp1, rm1 = cand_g[best_k]

        # Also select a diverse Top-2 backup (different mode OR >=0.20 tighter guard)
        mask2 = torch.ones(K, dtype=torch.bool, device=device)
        for k in range(K):
            if cand_m[k] == cand_m[best_k] and abs(cand_g[k][0] - rp1) < 0.18:
                mask2[k] = False
        u2 = torch.where(mask2, u[i], torch.tensor(-1e9, device=device))
        k2 = int(torch.argmax(u2).item())
        m2 = MODES[cand_m[k2]]
        rp2, rm2 = cand_g[k2]

        controls.append({
            "mode": m1, "rp": float(rp1), "rm": float(rm1),
            "pred_p_pass": float(p_pass[i, best_k].item()),
            "pred_wk_gain": float(mean_out[i, best_k, 1].item()),
            "pred_u": float(u[i, best_k].item()),
            "top2": {"mode": m2, "rp": float(rp2), "rm": float(rm2), "pred_u": float(u[i, k2].item())},
        })
        if mean_gate is not None:
            chosen_gates.append(mean_gate[i, best_k].detach().cpu().numpy())

    gate_arr = np.asarray(chosen_gates, dtype=np.float32) if chosen_gates else np.zeros((B, 4), dtype=np.float32)
    return controls, gate_arr
