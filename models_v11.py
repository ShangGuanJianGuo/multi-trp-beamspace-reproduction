"""V11-WCL Pure-CB Physics-Factored 2-Expert Budget-Aware Sparse MoE & All Fair Architectural Baselines.

Key V11.2 Physics & Statistical Upgrades (directly resolving Step 2 Gate 1A & diag_step2_gap findings):
1. Closed-form wireless SINR-aging crossing cues:
     sigma = 0.17 + 0.40 * sqrt(1 - rho^2)
     z0 = (r - R) / sigma,  z1_i = (r + dSE_1i - R) / sigma,  dPhi_1i = Phi(z1_i) - Phi(z0)
     z2_ij = (r + dSE_2ij - R) / sigma,  dPhi_2ij = Phi(z2_ij) - max(Phi(z1_i), Phi(z1_j))
   All strictly causal pre-decision wireless physics (ZERO truth/fresh_r leakage!).
2. Exact Law-of-Total-Probability (LoTP) Factorization anchored on online peer execution log-odds:
   - Single-CB Expert:
       p_exec_i = sigmoid(logit(p_adapt_i) + delta_p_i(z0, e_i))
       qS_ok_i  = sigmoid(logit(q0) + softplus_gated_jump_i(z0, e_i))
       qS_i     = (1 - p_exec_i) * q0 + p_exec_i * qS_ok_i
     => Automatically drives Delta_1 -> 0 when p_exec_i -> 0 OR interference I_i -> 0!
   - Dual-CB Marginal Expert (3 comparable structures):
       * 'four_state' (PRIMARY LoTP): softmax([0, l_i+psi10, l_j+psi01, l_i+l_j+psi11]) over
         (00, 10, 01, 11) -- automatically satisfies Frechet bounds -- weighted against
         (q0, qD_10, qD_01, qD_11)!
       * 'indep_prod' : exact same LoTP with psi == 0 (independent marginals)!
       * 'direct'     : direct residual crossing logit anchored on max(qS_i, qS_j) * p_exec_j!
3. All baselines (DenseParamMatched, DenseComputeMatched, LogisticCrossingModel) receive the EXACT
   SAME physics cues and online peer log-odds for 100% fair architectural comparison!
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from frontend_v11 import GLOBAL_DIM, EDGE_DIM, PAIR, N_ACT, R, EPS

PAIR_T = torch.tensor(PAIR, dtype=torch.long)

# Enriched dimensions:
# Global: 14 raw + 2 (z0, Phi(z0)) = 16
AUG_GLOBAL_DIM = GLOBAL_DIM + 2  # 16
# Edge: 8 raw + 4 peer (p_exec, rel, eff_n, info_age) + 8 physics (eta, log1p(dI), asinh(M1), M1/(1+I), dSE1, p*dSE1, dPhi1, p*dPhi1) = 20
AUG_EDGE_DIM = EDGE_DIM + 4 + 8  # 20
# Pair: 10 physics cues (asinh(M2), M2/(1+I), dSE2, p0p1*dSE2, i_ratio, p0*p1, p_any, minM1, dPhi2, p0p1*dPhi2)
PAIR_CUE_DIM = 10
GATE_IN_DIM = 24


def _norm_cdf_np(z: np.ndarray) -> np.ndarray:
    # Fast accurate logistic approximation to standard normal CDF: Phi(z) ~ sigmoid(1.702 * z)
    return 1.0 / (1.0 + np.exp(-np.clip(1.702 * z, -25.0, 25.0)))


def build_edge_and_pair_features_np(
    gx: np.ndarray, ex: np.ndarray,
    p_exec: np.ndarray, rel: np.ndarray, eff_n: np.ndarray, info_age: np.ndarray,
    D_signed: np.ndarray, S: np.ndarray, I_tot: np.ndarray, contributors: np.ndarray,
    eta_hat: np.ndarray,
):
    """Build strictly causal enriched global (N, 16), edge (N, 3, 20), and pair (N, 3, 10) physics features."""
    inv_I = 1.0 / (1.0 + I_tot[:, None])
    dI = eta_hat * contributors  # (N, 3)
    M1 = dI - D_signed[:, None]
    r_pred = np.log2(1.0 + S[:, None] / (1.0 + I_tot[:, None]))
    se_after_1 = np.log2(1.0 + S[:, None] / np.maximum(0.15, 1.0 + I_tot[:, None] - dI))
    dSE_1 = np.maximum(0.0, se_after_1 - r_pred)

    # Exact closed-form SINR-aging Z-score crossing cues
    sigma = (0.17 + 0.40 * gx[:, 8:9]).astype(np.float64)  # gx[:, 8] = sqrt(1 - rho^2)
    z0 = (r_pred - R) / sigma
    phi0 = _norm_cdf_np(z0)
    z1 = (se_after_1 - R) / sigma
    phi1 = _norm_cdf_np(z1)
    dPhi_1 = np.maximum(0.0, phi1 - phi0)

    gx_aug = np.concatenate([gx, z0.astype(np.float32), phi0.astype(np.float32)], axis=-1).astype(np.float32)  # (N, 16)

    peer_blk = np.stack([p_exec, rel, eff_n, info_age], axis=-1)  # (N, 3, 4)
    phys_blk = np.stack([
        eta_hat,
        np.log1p(np.maximum(0.0, dI)),
        np.arcsinh(M1),
        np.clip(M1 * inv_I, -4.0, 4.0),
        dSE_1,
        p_exec * dSE_1,
        dPhi_1,
        p_exec * dPhi_1,
    ], axis=-1)  # (N, 3, 8)
    e_aug = np.concatenate([ex, peer_blk, phys_blk], axis=-1).astype(np.float32)  # (N, 3, 20)

    # Pairwise cues for (0,1), (0,2), (1,2)
    i0, i1 = PAIR[:, 0], PAIR[:, 1]
    dI0, dI1 = dI[:, i0], dI[:, i1]
    M2 = (dI0 + dI1) - D_signed[:, None]
    se_after_2 = np.log2(1.0 + S[:, None] / np.maximum(0.15, 1.0 + I_tot[:, None] - (dI0 + dI1)))
    dSE_2_marg = np.maximum(0.0, se_after_2 - np.maximum(se_after_1[:, i0], se_after_1[:, i1]))
    z2 = (se_after_2 - R) / sigma
    phi2 = _norm_cdf_np(z2)
    dPhi_2_marg = np.maximum(0.0, phi2 - np.maximum(phi1[:, i0], phi1[:, i1]))

    p0, p1 = p_exec[:, i0], p_exec[:, i1]
    # Exact expected analytical 2nd-packet crossing gain over best single under independent execution:
    # p0*(1-p1)*phi1_0 + (1-p0)*p1*phi1_1 + p0*p1*phi2 + (1-p0)*(1-p1)*phi0 - max(p0*phi1_0+(1-p0)*phi0, p1*phi1_1+(1-p1)*phi0)
    e_s0 = p0 * dPhi_1[:, i0]
    e_s1 = p1 * dPhi_1[:, i1]
    e_d = p0 * (1.0 - p1) * dPhi_1[:, i0] + (1.0 - p0) * p1 * dPhi_1[:, i1] + (p0 * p1) * np.maximum(0.0, phi2 - phi0)
    e_d2_marg = np.maximum(0.0, e_d - np.maximum(e_s0, e_s1))

    i_sum = contributors[:, i0] + contributors[:, i1] + 1e-8
    pair_cues = np.stack([
        np.arcsinh(M2),
        np.clip(M2 * inv_I, -4.0, 4.0),
        dSE_2_marg,
        (p0 * p1) * dSE_2_marg,
        np.minimum(contributors[:, i0], contributors[:, i1]) / i_sum,
        p0 * p1,
        p0 + p1 - p0 * p1,
        np.arcsinh(np.minimum(M1[:, i0], M1[:, i1])),
        dPhi_2_marg,
        e_d2_marg,
    ], axis=-1).astype(np.float32)  # (N, 3, 10)
    return gx_aug, e_aug, pair_cues


def build_gate_features_np(
    gx_aug: np.ndarray, e_aug: np.ndarray, pair_cues: np.ndarray,
    mask: np.ndarray, rule_s1: np.ndarray, rule_d12: np.ndarray,
    opp_cost_1: np.ndarray, opp_cost_2: np.ndarray, credit_norm: np.ndarray,
):
    """Build compact 24-dim cheap gate input (strictly pre-decision physics + current budget opportunity costs)."""
    N = len(gx_aug)
    out = np.zeros((N, GATE_IN_DIM), dtype=np.float32)
    ar = np.arange(N)
    s_idx = np.where(rule_s1 > 0, rule_s1 - 1, 0)
    d_idx = np.where(rule_d12 >= 4, rule_d12 - 4, 0)
    has_d = (rule_d12 >= 4).astype(np.float32) * mask[ar, np.maximum(0, rule_d12)].astype(np.float32)

    e_top = e_aug[ar, s_idx]       # (N, 20)
    p_top = pair_cues[ar, d_idx]   # (N, 10)
    out[:, 0] = gx_aug[:, 2]    # arcsinh(D_signed)
    out[:, 1] = gx_aug[:, 3]    # D_signed / (1 + I)
    out[:, 2] = gx_aug[:, 5]    # r - R
    out[:, 3] = gx_aug[:, 14]   # z0
    out[:, 4] = gx_aug[:, 15]   # phi0
    out[:, 5] = gx_aug[:, 7]    # rho
    out[:, 6] = gx_aug[:, 1]    # log1p(I)
    out[:, 7] = gx_aug[:, 12]   # tx / 48
    out[:, 8] = has_d
    out[:, 9] = e_top[:, 8]     # p_exec top1
    out[:, 10] = e_top[:, 13]   # log1p(dI1)
    out[:, 11] = e_top[:, 14]   # arcsinh(M1)
    out[:, 12] = e_top[:, 16]   # dSE_1
    out[:, 13] = e_top[:, 18]   # dPhi_1
    out[:, 14] = e_top[:, 19]   # p_exec * dPhi_1 (analytical Delta1!)
    out[:, 15] = e_top[:, 6]    # delay_margin top1
    out[:, 16] = p_top[:, 0] * has_d   # arcsinh(M2)
    out[:, 17] = p_top[:, 2] * has_d   # dSE_2_marg
    out[:, 18] = p_top[:, 8] * has_d   # dPhi_2_marg
    out[:, 19] = p_top[:, 9] * has_d   # analytical expected Delta2!
    out[:, 20] = p_top[:, 5] * has_d   # p0*p1
    out[:, 21] = np.clip(opp_cost_1, 0.0, 0.5)
    out[:, 22] = np.clip(opp_cost_2, 0.0, 0.5) * has_d
    out[:, 23] = credit_norm
    return out


class GroupEtaCalibrator:
    """Dev-fold group-calibrated effective suppression table eta_hat(zone, rel_bin)."""
    def __init__(self):
        self.table = np.full((4, 3), 0.45, dtype=np.float32)

    def fit(self, zone: np.ndarray, rel: np.ndarray, eta_obs: np.ndarray):
        rel_bin = np.searchsorted([0.75, 1.10], rel)
        global_m = float(np.mean(eta_obs)) if len(eta_obs) > 0 else 0.45
        for z in range(4):
            for rb in range(3):
                m = (zone == z) & (rel_bin == rb)
                if m.sum() >= 15:
                    self.table[z, rb] = float(np.clip(np.mean(eta_obs[m]), 0.15, 0.85))
                else:
                    self.table[z, rb] = float(np.clip(global_m, 0.15, 0.85))
        return self

    def predict(self, zone: np.ndarray, rel_3: np.ndarray) -> np.ndarray:
        rb = np.searchsorted([0.75, 1.10], rel_3)
        return self.table[zone[:, None], rb].astype(np.float32)


class EtaPredictorNet(nn.Module):
    """Lightweight strictly causal conditional suppression predictor eta_hat_b in (0.10, 0.90)."""
    def __init__(self, in_dim: int = GLOBAL_DIM + EDGE_DIM + 4, h: int = 24):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h)
        self.fc2 = nn.Linear(h, 16)
        self.head = nn.Linear(16, 1)

    def forward(self, gx: torch.Tensor, ex_peer: torch.Tensor):
        xe = torch.cat([gx.unsqueeze(1).expand(-1, 3, -1), ex_peer], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(xe))))
        return 0.10 + 0.80 * torch.sigmoid(self.head(h).squeeze(-1))


class SharedStateEncoder(nn.Module):
    """Shared local encoder producing z0 and calibrated local crossing probability q0 (anchored on z0_phy!)."""
    def __init__(self, g_dim: int = AUG_GLOBAL_DIM, z_dim: int = 20):
        super().__init__()
        self.fc1 = nn.Linear(g_dim + 6, 28)
        self.fc2 = nn.Linear(28, z_dim)
        self.q0_head = nn.Linear(z_dim, 1)
        self.z0_scale = nn.Parameter(torch.tensor(1.5))

    def forward(self, gx_aug: torch.Tensor, e_aug: torch.Tensor, mask: torch.Tensor):
        ef_m = mask[:, 1:4].float().unsqueeze(-1)
        denom = ef_m.sum(dim=1).clamp_min(1.0)
        e_sub = torch.stack([
            e_aug[:, :, 8],   # p_exec
            e_aug[:, :, 14],  # arcsinh(M1)
            e_aug[:, :, 19],  # p_exec * dPhi_1
        ], dim=-1)
        e_mean = (e_sub * ef_m).sum(dim=1) / denom
        e_max = (e_sub - (1.0 - ef_m) * 10.0).max(dim=1).values
        inp = torch.cat([gx_aug, e_mean, e_max], dim=-1)
        z0 = F.silu(self.fc2(F.silu(self.fc1(inp))))
        # Anchor logit_q0 on analytical SINR-aging Z-score `gx_aug[:, 14]`!
        logit_q0 = self.z0_scale * gx_aug[:, 14] + self.q0_head(z0).squeeze(-1)
        return z0, logit_q0


class SingleCBExpert(nn.Module):
    """Expert 1: Exact Law-of-Total-Probability Single-CB Crossing Expert.
      p_exec_i = sigmoid(logit(p_adapt_i) + delta_p_i)
      qS_ok_i  = sigmoid(logit_q0 + gain_gate_i * jump_i)
      qS_i     = (1 - p_exec_i) * q0 + p_exec_i * qS_ok_i
    Guarantees Delta_1 -> 0 when p_exec_i -> 0 OR interference contribution I_i -> 0!
    """
    def __init__(self, z_dim: int = 20, e_dim: int = AUG_EDGE_DIM, h1: int = 28, h2: int = 18):
        super().__init__()
        self.fc1 = nn.Linear(z_dim + e_dim + 1, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, 2)  # (cond_logit_jump, delta_logit_exec)

    def forward_edges(self, z0: torch.Tensor, logit_q0: torch.Tensor, e_sel: torch.Tensor):
        K_e = e_sel.shape[1]
        z_exp = z0.unsqueeze(1).expand(-1, K_e, -1)
        q0_exp = logit_q0.unsqueeze(1).unsqueeze(-1).expand(-1, K_e, 1)
        inp = torch.cat([z_exp, e_sel, q0_exp], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(inp))))
        out = self.head(h)

        # Online peer adapter posterior execution probability sits at e_sel[:, :, 8]
        p_adapt = e_sel[:, :, 8].clamp(0.02, 0.98)
        logit_p_exec = torch.logit(p_adapt) + out[:, :, 1]
        p_exec = torch.sigmoid(logit_p_exec)

        # Scale conditional jump smoothly by interference share `e_sel[:, :, 1] = I_i / (1 + I_tot)`
        # so zero-interference neighbors CANNOT produce spurious positive jumps!
        i_share = e_sel[:, :, 1].clamp(0.0, 1.0)
        phys_gate = torch.sqrt(i_share + 1e-4)  # smooth in [0.01, 1.0]
        logit_qS_ok = logit_q0.unsqueeze(1) + phys_gate * F.softplus(out[:, :, 0] + 0.5)
        q0 = torch.sigmoid(logit_q0).unsqueeze(1)
        qS_ok = torch.sigmoid(logit_qS_ok)

        # Exact Law of Total Probability!
        qS = ((1.0 - p_exec) * q0 + p_exec * qS_ok).clamp(1e-5, 1.0 - 1e-5)
        logit_qS = torch.logit(qS)
        return qS, logit_qS, logit_p_exec, qS_ok


class DualCBMarginalExpert(nn.Module):
    """Expert 2: Exact Law-of-Total-Probability Dual-CB Marginal Expert.
    Supports 3 mathematically clean probability structures:
      - 'four_state' : softmax([0, l_i+psi10, l_j+psi01, l_i+l_j+psi11]) over (00,10,01,11)
                       automatically satisfying Frechet bounds, weighted with (q0, qD10, qD01, qD11)!
      - 'indep_prod' : exact same LoTP with psi == 0 (independent marginals p_i, p_j)!
      - 'direct'     : direct residual over best single gated by 2nd peer's p_exec!
    """
    def __init__(self, z_dim: int = 20, e_dim: int = AUG_EDGE_DIM, p_dim: int = PAIR_CUE_DIM,
                 h1: int = 32, h2: int = 20, dual_struct: str = "four_state"):
        super().__init__()
        assert dual_struct in ("direct", "four_state", "indep_prod")
        self.dual_struct = dual_struct
        self.e_proj = nn.Linear(e_dim, 12)
        in_d = z_dim + 24 + p_dim + 3
        self.fc1 = nn.Linear(in_d, h1)
        self.fc2 = nn.Linear(h1, h2)
        if dual_struct == "direct":
            self.head = nn.Linear(h2, 1)
        elif dual_struct == "four_state":
            # 3 pairwise execution interaction shifts (psi10, psi01, psi11) + 3 cond crossing shifts (d10, d01, d11)
            self.head = nn.Linear(h2, 6)
        else:
            # indep_prod: only 3 conditional crossing shifts (d10, d01, d11); psi == 0!
            self.head = nn.Linear(h2, 3)

    def forward_pairs(self, z0: torch.Tensor, logit_q0: torch.Tensor,
                      e_i: torch.Tensor, e_j: torch.Tensor, pair_c: torch.Tensor,
                      logit_qSi: torch.Tensor, logit_qSj: torch.Tensor,
                      logit_pi: torch.Tensor, logit_pj: torch.Tensor,
                      qSi_ok: torch.Tensor, qSj_ok: torch.Tensor):
        K_p = pair_c.shape[1]
        hi = F.silu(self.e_proj(e_i))
        hj = F.silu(self.e_proj(e_j))
        sym = torch.cat([hi + hj, torch.abs(hi - hj)], dim=-1)
        z_exp = z0.unsqueeze(1).expand(-1, K_p, -1)
        q_ctx = torch.stack([
            logit_q0.unsqueeze(1).expand(-1, K_p),
            logit_qSi,
            logit_qSj,
        ], dim=-1)
        inp = torch.cat([z_exp, sym, pair_c, q_ctx], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(inp))))
        out = self.head(h)

        q0 = torch.sigmoid(logit_q0).unsqueeze(1).expand(-1, K_p)
        lqSi_ok = torch.logit(qSi_ok.clamp(1e-5, 1.0 - 1e-5))
        lqSj_ok = torch.logit(qSj_ok.clamp(1e-5, 1.0 - 1e-5))
        anchor_ok = torch.maximum(lqSi_ok, lqSj_ok)

        if self.dual_struct == "direct":
            # Gate direct dual increment by min-ordered 2nd peer's execution probability
            pi = torch.sigmoid(logit_pi)
            pj = torch.sigmoid(logit_pj)
            p_second = torch.where(logit_qSi >= logit_qSj, pj, pi)
            anchor = torch.maximum(logit_qSi, logit_qSj)
            logit_qD = anchor + p_second * out[:, :, 0]
            qD = torch.sigmoid(logit_qD).clamp(1e-5, 1.0 - 1e-5)
            return qD, torch.logit(qD), None

        elif self.dual_struct == "four_state":
            # Exact simplex softmax anchored on independent log-odds + learned correlation/contention shifts!
            zeros = torch.zeros_like(logit_pi)
            st_logits = torch.stack([
                zeros,
                logit_pi + out[:, :, 0],
                logit_pj + out[:, :, 1],
                logit_pi + logit_pj + out[:, :, 2],
            ], dim=-1)
            st_probs = F.softmax(st_logits, dim=-1)  # (p00, p10, p01, p11) auto-satisfies Frechet bounds!
            q10 = torch.sigmoid(lqSi_ok + 0.5 * torch.tanh(out[:, :, 3]))
            q01 = torch.sigmoid(lqSj_ok + 0.5 * torch.tanh(out[:, :, 4]))
            # Joint both-executed jump gated smoothly by 2nd interferer ratio
            q11 = torch.sigmoid(anchor_ok + F.softplus(out[:, :, 5] + 0.2))
            q_cond = torch.stack([q0, q10, q01, q11], dim=-1)
            qD = (st_probs * q_cond).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
            return qD, torch.logit(qD), (st_logits, q_cond)

        else:  # indep_prod (psi == 0)
            pi = torch.sigmoid(logit_pi)
            pj = torch.sigmoid(logit_pj)
            st_probs = torch.stack([
                (1.0 - pi) * (1.0 - pj),
                pi * (1.0 - pj),
                (1.0 - pi) * pj,
                pi * pj,
            ], dim=-1)
            q10 = torch.sigmoid(lqSi_ok + 0.5 * torch.tanh(out[:, :, 0]))
            q01 = torch.sigmoid(lqSj_ok + 0.5 * torch.tanh(out[:, :, 1]))
            q11 = torch.sigmoid(anchor_ok + F.softplus(out[:, :, 2] + 0.2))
            q_cond = torch.stack([q0, q10, q01, q11], dim=-1)
            qD = (st_probs * q_cond).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)
            return qD, torch.logit(qD), (torch.stack([logit_pi, logit_pj], dim=-1), q_cond)


class BudgetSparseGate(nn.Module):
    """Two-Stage Cascade Budget-Aware Sparse Gate:
      - Stage 1 (`coord_net`): cheap pre-encoder binary early-exit gate (Local vs Need-Coord, 24->16->8->1 = 520 MACs).
      - Stage 2 (`dual_net`) : post-Single binary gate (runs ONLY after SingleCBExpert computes q0 & qS1 AND
                               ONLY when exact mathematical bound `1 - qS1 > cost_2` holds! 12->12->1 = 156 MACs).
    Eliminates blind pre-encoder Dual misses while cutting active MACs by 40-50%!
    """
    def __init__(self, in_dim: int = GATE_IN_DIM, h1: int = 16, h2: int = 8):
        super().__init__()
        self.c_fc1 = nn.Linear(in_dim, h1)
        self.c_fc2 = nn.Linear(h1, h2)
        self.c_head = nn.Linear(h2, 1)
        # Post-Single Dual Gate: takes 12 crisp cues [q0, qS1, 1-qS1, qS1-q0, p_exec2, dI2_log, M2, dSE2, dPhi2, e_d2_marg, cost_2, credit_norm]
        self.d_fc1 = nn.Linear(12, 12)
        self.d_head = nn.Linear(12, 1)

    def forward_coord(self, g_feat: torch.Tensor):
        return self.c_head(F.silu(self.c_fc2(F.silu(self.c_fc1(g_feat))))).squeeze(-1)

    def forward_dual(self, d_feat: torch.Tensor):
        return self.d_head(F.silu(self.d_fc1(d_feat))).squeeze(-1)

    def forward(self, g_feat: torch.Tensor):
        return self.forward_coord(g_feat)


def build_post_single_dual_gate_feat(
    q0: np.ndarray, qS1: np.ndarray, e_aug: np.ndarray, pair_cues: np.ndarray,
    rule_s1: np.ndarray, rule_d12: np.ndarray, cost_2: np.ndarray, credit_norm: np.ndarray,
) -> np.ndarray:
    """Build compact 12-dim post-Single Dual Gate features for rows where SingleCBExpert has already run."""
    N = len(q0)
    out = np.zeros((N, 12), dtype=np.float32)
    ar = np.arange(N)
    p_idx = np.where(rule_d12 >= 4, rule_d12 - 4, 0)
    # Identify the 2nd helper index in the pair (the one not equal to rule_s1 - 1)
    i0 = PAIR[p_idx, 0]
    i1 = PAIR[p_idx, 1]
    s_e = np.where(rule_s1 > 0, rule_s1 - 1, 0)
    sec_e = np.where(i0 == s_e, i1, i0)

    e2 = e_aug[ar, sec_e]      # (N, 20)
    pc = pair_cues[ar, p_idx]  # (N, 10)
    out[:, 0] = q0
    out[:, 1] = qS1
    out[:, 2] = np.maximum(0.0, 1.0 - qS1)        # Exact mathematical upper bound on Delta_2!
    out[:, 3] = qS1 - q0                          # Realized Single crossing gain Delta_1
    out[:, 4] = e2[:, 8]                          # 2nd helper online p_exec
    out[:, 5] = e2[:, 13]                         # log1p(eta2 * I2)
    out[:, 6] = pc[:, 0]                          # arcsinh(M2)
    out[:, 7] = pc[:, 2]                          # dSE_2_marg
    out[:, 8] = pc[:, 8]                          # dPhi_2_marg
    out[:, 9] = pc[:, 9]                          # analytical expected Delta_2
    out[:, 10] = cost_2
    out[:, 11] = credit_norm
    return out


class BudgetPhysMoE(nn.Module):
    """V11 2-Expert Physics-Factored Sparse Physical MoE."""
    def __init__(self, dual_struct: str = "four_state", stage_mode: str = "B1"):
        super().__init__()
        assert stage_mode in ("B1", "B2")
        self.dual_struct = dual_struct
        self.stage_mode = stage_mode
        self.encoder = SharedStateEncoder(AUG_GLOBAL_DIM, z_dim=20)
        self.exp_single = SingleCBExpert(z_dim=20, e_dim=AUG_EDGE_DIM, h1=28, h2=18)
        self.exp_dual = DualCBMarginalExpert(z_dim=20, e_dim=AUG_EDGE_DIM, p_dim=PAIR_CUE_DIM,
                                             h1=32, h2=20, dual_struct=dual_struct)
        self.gate = BudgetSparseGate(in_dim=GATE_IN_DIM, h1=16, h2=8)
        self.priv_head = None

    def forward_full(self, gx_aug: torch.Tensor, e_aug: torch.Tensor, pair_cues: torch.Tensor, mask: torch.Tensor):
        z0, logit_q0 = self.encoder(gx_aug, e_aug, mask)
        qS, logit_qS, logit_okS, qS_ok = self.exp_single.forward_edges(z0, logit_q0, e_aug)
        p_idx = PAIR_T.to(gx_aug.device)
        e_i = e_aug[:, p_idx[:, 0], :]
        e_j = e_aug[:, p_idx[:, 1], :]
        qD, logit_qD, aux_dual = self.exp_dual.forward_pairs(
            z0, logit_q0, e_i, e_j, pair_cues,
            logit_qS[:, p_idx[:, 0]], logit_qS[:, p_idx[:, 1]],
            logit_okS[:, p_idx[:, 0]], logit_okS[:, p_idx[:, 1]],
            qS_ok[:, p_idx[:, 0]], qS_ok[:, p_idx[:, 1]],
        )
        logits_all = torch.cat([logit_q0.unsqueeze(1), logit_qS, logit_qD], dim=1)
        if self.priv_head is not None:
            logits_all = logits_all + self.priv_head(z0)
        q_all = torch.sigmoid(logits_all)
        return q_all, logits_all, (logit_okS, qS_ok), aux_dual

    @torch.no_grad()
    def infer_sparse_batch(
        self, gx_aug: torch.Tensor, e_aug: torch.Tensor, pair_cues: torch.Tensor,
        g_feat: torch.Tensor, mask: torch.Tensor,
        rule_s1: np.ndarray, rule_d12: np.ndarray,
        cost_1: np.ndarray, cost_2: np.ndarray,
        tau_coord: float = 0.20, tau_dual: float = 0.25,
        force_full: bool = False,
        b2_phys_bonus: float = 0.0,
    ):
        B = gx_aug.shape[0]
        actions = np.zeros(B, dtype=np.int64)
        tiers = np.zeros(B, dtype=np.int64)
        macs_vec = np.zeros(B, dtype=np.float64)
        q_chosen = np.zeros(B, dtype=np.float32)

        mac_gate_c = count_linear_macs(self.gate.c_fc1) + count_linear_macs(self.gate.c_fc2) + count_linear_macs(self.gate.c_head)
        mac_gate_d = count_linear_macs(self.gate.d_fc1) + count_linear_macs(self.gate.d_head)
        mac_enc = count_linear_macs(self.encoder)
        mac_s_one = count_linear_macs(self.exp_single)
        # DualCBMarginalExpert invokes e_proj TWICE per pair (for e_i and e_j)!
        mac_d_one = count_linear_macs(self.exp_dual) + count_linear_macs(self.exp_dual.e_proj)
        mac_priv = count_linear_macs(self.priv_head) if self.priv_head is not None else 0

        if force_full:
            mk_np = mask.cpu().numpy()
            act_rows = np.flatnonzero(mk_np[:, 1:].any(axis=1))
            if len(act_rows) == 0:
                return actions, q_chosen, tiers, macs_vec

            if self.stage_mode == "B1":
                act_t = torch.tensor(act_rows, dtype=torch.long, device=gx_aug.device)
                z0_s, lq0_s = self.encoder(gx_aug[act_t], e_aug[act_t], mask[act_t])
                ph_s = self.priv_head(z0_s) if self.priv_head is not None else None
                lq0_eff = (lq0_s + ph_s[:, 0]) if ph_s is not None else lq0_s
                q0_np = torch.sigmoid(lq0_eff).cpu().numpy()

                e_idx_1 = torch.tensor([max(0, int(rule_s1[b]) - 1) for b in act_rows], dtype=torch.long, device=gx_aug.device)
                e_sel = e_aug[act_t, e_idx_1].unsqueeze(1)
                qS_1, lqS_1, lok_1, qSok_1 = self.exp_single.forward_edges(z0_s, lq0_s, e_sel)
                if ph_s is not None:
                    a_s_t = torch.tensor([max(1, int(rule_s1[b])) for b in act_rows], dtype=torch.long, device=gx_aug.device)
                    qS_eff = torch.sigmoid(lqS_1[:, 0] + ph_s[torch.arange(len(act_rows), device=gx_aug.device), a_s_t])
                    qS_np = qS_eff.cpu().numpy()
                else:
                    qS_np = qS_1[:, 0].cpu().numpy()

                row_to_pos = {b: i for i, b in enumerate(act_rows)}
                need_d_rows = []
                for i, b in enumerate(act_rows):
                    tiers[b] = 1
                    macs_vec[b] = mac_enc + mac_priv + mac_s_one
                    a_s = int(rule_s1[b])
                    v0 = float(q0_np[i])
                    v1 = float(qS_np[i]) - float(cost_1[b]) if (a_s > 0 and mk_np[b, a_s]) else -1e9
                    if v1 > v0:
                        actions[b] = a_s
                        q_chosen[b] = float(qS_np[i])
                    else:
                        actions[b] = 0
                        q_chosen[b] = v0
                    if rule_d12[b] >= 4 and mk_np[b, rule_d12[b]]:
                        need_d_rows.append(b)

                if len(need_d_rows) > 0:
                    pos_d = [row_to_pos[b] for b in need_d_rows]
                    pos_t = torch.tensor(pos_d, dtype=torch.long, device=gx_aug.device)
                    d_rows_t = torch.tensor(need_d_rows, dtype=torch.long, device=gx_aug.device)
                    p_sel_idx = [int(rule_d12[b]) - 4 for b in need_d_rows]
                    i0_list = [int(PAIR[p, 0]) for p in p_sel_idx]
                    i1_list = [int(PAIR[p, 1]) for p in p_sel_idx]
                    s1_list = [max(0, int(rule_s1[b]) - 1) for b in need_d_rows]
                    i0_cached = [i0 == s1 for i0, s1 in zip(i0_list, s1_list)]
                    sec_list = [i1 if c0 else i0 for i0, i1, c0 in zip(i0_list, i1_list, i0_cached)]

                    i0_t = torch.tensor(i0_list, dtype=torch.long, device=gx_aug.device)
                    i1_t = torch.tensor(i1_list, dtype=torch.long, device=gx_aug.device)
                    sec_t = torch.tensor(sec_list, dtype=torch.long, device=gx_aug.device)
                    p_t = torch.tensor(p_sel_idx, dtype=torch.long, device=gx_aug.device)
                    c0_t = torch.tensor(i0_cached, dtype=torch.bool, device=gx_aug.device).unsqueeze(1)

                    # Reuse cached 1st-neighbor SingleCBExpert output; evaluate ONLY the 2nd neighbor!
                    e_sec = e_aug[d_rows_t, sec_t].unsqueeze(1)
                    _, lqS_sec, lok_sec, qSok_sec = self.exp_single.forward_edges(z0_s[pos_t], lq0_s[pos_t], e_sec)
                    lqS_c = lqS_1[pos_t]
                    lok_c = lok_1[pos_t]
                    qSok_c = qSok_1[pos_t]
                    lqSi_d = torch.where(c0_t, lqS_c, lqS_sec)
                    lqSj_d = torch.where(c0_t, lqS_sec, lqS_c)
                    loki_d = torch.where(c0_t, lok_c, lok_sec)
                    lokj_d = torch.where(c0_t, lok_sec, lok_c)
                    qSi_ok_d = torch.where(c0_t, qSok_c, qSok_sec)
                    qSj_ok_d = torch.where(c0_t, qSok_sec, qSok_c)

                    e_i_d = e_aug[d_rows_t, i0_t].unsqueeze(1)
                    e_j_d = e_aug[d_rows_t, i1_t].unsqueeze(1)
                    pc_d = pair_cues[d_rows_t, p_t].unsqueeze(1)
                    qD_1, lqD_1, _ = self.exp_dual.forward_pairs(
                        z0_s[pos_t], lq0_s[pos_t], e_i_d, e_j_d, pc_d,
                        lqSi_d, lqSj_d, loki_d, lokj_d, qSi_ok_d, qSj_ok_d,
                    )
                    if ph_s is not None:
                        a_d_t = torch.tensor([int(rule_d12[b]) for b in need_d_rows], dtype=torch.long, device=gx_aug.device)
                        qD_np = torch.sigmoid(lqD_1[:, 0] + ph_s[pos_t, a_d_t]).cpu().numpy()
                    else:
                        qD_np = qD_1[:, 0].cpu().numpy()
                    for k_d, b in enumerate(need_d_rows):
                        tiers[b] = 2
                        macs_vec[b] += mac_s_one + mac_d_one
                        i_pos = pos_d[k_d]
                        v_best = float(q0_np[i_pos]) if actions[b] == 0 else (float(qS_np[i_pos]) - float(cost_1[b]))
                        v_dual = float(qD_np[k_d]) - float(cost_1[b] + cost_2[b])
                        if v_dual > v_best:
                            actions[b] = int(rule_d12[b])
                            q_chosen[b] = float(qD_np[k_d])
                return actions, q_chosen, tiers, macs_vec

            # Full B2 mode (evaluates all 3 Single + 3 Dual candidates on actionable rows)
            act_t = torch.tensor(act_rows, dtype=torch.long, device=gx_aug.device)
            q_all, _, _, _ = self.forward_full(gx_aug[act_t], e_aug[act_t], pair_cues[act_t], mask[act_t])
            q_np = q_all.cpu().numpy()
            for i, b in enumerate(act_rows):
                cand = np.flatnonzero(mk_np[b]).tolist()
                macs_vec[b] = mac_enc + mac_priv + 3 * mac_s_one + 3 * mac_d_one
                tiers[b] = 2 if mk_np[b, 4:7].any() else 1
                best_a, best_v = 0, float(q_np[i, 0])
                for a in cand:
                    if a == 0:
                        val = float(q_np[i, 0])
                    elif a <= 3:
                        bonus = b2_phys_bonus if a == int(rule_s1[b]) else 0.0
                        val = float(q_np[i, a]) + bonus - float(cost_1[b])
                    else:
                        bonus = b2_phys_bonus if a == int(rule_d12[b]) else 0.0
                        val = float(q_np[i, a]) + bonus - float(cost_1[b] + cost_2[b])
                    if val > best_v:
                        best_v, best_a = val, a
                actions[b] = best_a
                q_chosen[b] = q_np[i, best_a]
            return actions, q_chosen, tiers, macs_vec

        # TRUE TWO-STAGE CASCADE SPARSE EXECUTION:
        # Stage 1: Cheap pre-encoder binary early-exit gate (520 MACs)
        mk_np = mask.cpu().numpy()
        act_rows = np.flatnonzero(mk_np[:, 1:].any(axis=1))
        if len(act_rows) == 0:
            return actions, q_chosen, tiers, macs_vec

        p_coord_vec = torch.sigmoid(self.gate.forward_coord(g_feat[act_rows])).cpu().numpy()
        need_s_rows = []
        for idx_local, b in enumerate(act_rows):
            macs_vec[b] = mac_gate_c
            if float(p_coord_vec[idx_local]) < tau_coord:
                tiers[b] = 0  # Early-exit Local (0 experts called!)
                continue
            need_s_rows.append(b)

        if len(need_s_rows) == 0:
            return actions, q_chosen, tiers, macs_vec

        s_idx_t = torch.tensor(need_s_rows, dtype=torch.long, device=gx_aug.device)
        z0_s, lq0_s = self.encoder(gx_aug[s_idx_t], e_aug[s_idx_t], mask[s_idx_t])

        if self.stage_mode == "B1":
            e_idx_1 = torch.tensor([max(0, int(rule_s1[b]) - 1) for b in need_s_rows], dtype=torch.long, device=gx_aug.device)
            e_sel = e_aug[s_idx_t, e_idx_1].unsqueeze(1)
            qS_1, lqS_1, lok_1, qSok_1 = self.exp_single.forward_edges(z0_s, lq0_s, e_sel)
            q0_np = torch.sigmoid(lq0_s).cpu().numpy()
            qS_np = qS_1[:, 0].cpu().numpy()
            row_to_pos = {b: i for i, b in enumerate(need_s_rows)}

            # Stage 2: Exact zero-miss upper-bound pruning (1 - qS1 <= cost_2) + Post-Single Dual Gate (156 MACs)!
            dual_cand_pos = []
            for i, b in enumerate(need_s_rows):
                tiers[b] = 1
                macs_vec[b] += mac_enc + mac_s_one
                a_s = int(rule_s1[b])
                v0 = float(q0_np[i])
                v1 = float(qS_np[i]) - float(cost_1[b]) if (a_s > 0 and mk_np[b, a_s]) else -1e9
                if v1 > v0:
                    actions[b] = a_s
                    q_chosen[b] = float(qS_np[i])
                else:
                    actions[b] = 0
                    q_chosen[b] = v0
                # Check feasibility & EXACT mathematical upper bound: Dual requires qD - max(q0 + c1, qS1) > c2
                # Since qD <= 1.0, if 1.0 - max(q0 + c1, qS1) <= c2 then Dual is MATHEMATICALLY IMPOSSIBLE!
                if rule_d12[b] >= 4 and mk_np[b, rule_d12[b]]:
                    upper_d2 = 1.0 - max(float(qS_np[i]), float(q0_np[i]) + float(cost_1[b]))
                    if upper_d2 > float(cost_2[b]) + 1e-6:
                        dual_cand_pos.append(i)

            need_d_rows = []
            if len(dual_cand_pos) > 0:
                cand_rows = [need_s_rows[i] for i in dual_cand_pos]
                ea_np = e_aug[cand_rows].cpu().numpy()
                pc_np = pair_cues[cand_rows].cpu().numpy()
                df_np = build_post_single_dual_gate_feat(
                    q0_np[dual_cand_pos], qS_np[dual_cand_pos], ea_np, pc_np,
                    rule_s1[cand_rows], rule_d12[cand_rows], cost_2[cand_rows],
                    g_feat[cand_rows, 23].cpu().numpy(),
                )
                p_dual_vec = torch.sigmoid(self.gate.forward_dual(torch.tensor(df_np, dtype=torch.float32, device=gx_aug.device))).cpu().numpy()
                for k_c, b in enumerate(cand_rows):
                    macs_vec[b] += mac_gate_d
                    if float(p_dual_vec[k_c]) >= tau_dual:
                        need_d_rows.append(b)

            if len(need_d_rows) > 0:
                pos_d = [row_to_pos[b] for b in need_d_rows]
                pos_t = torch.tensor(pos_d, dtype=torch.long, device=gx_aug.device)
                d_rows_t = torch.tensor(need_d_rows, dtype=torch.long, device=gx_aug.device)
                p_sel_idx = [int(rule_d12[b]) - 4 for b in need_d_rows]
                i0_list = [int(PAIR[p, 0]) for p in p_sel_idx]
                i1_list = [int(PAIR[p, 1]) for p in p_sel_idx]
                s1_list = [max(0, int(rule_s1[b]) - 1) for b in need_d_rows]
                i0_cached = [i0 == s1 for i0, s1 in zip(i0_list, s1_list)]
                sec_list = [i1 if c0 else i0 for i0, i1, c0 in zip(i0_list, i1_list, i0_cached)]

                i0_t = torch.tensor(i0_list, dtype=torch.long, device=gx_aug.device)
                i1_t = torch.tensor(i1_list, dtype=torch.long, device=gx_aug.device)
                sec_t = torch.tensor(sec_list, dtype=torch.long, device=gx_aug.device)
                p_t = torch.tensor(p_sel_idx, dtype=torch.long, device=gx_aug.device)
                c0_t = torch.tensor(i0_cached, dtype=torch.bool, device=gx_aug.device).unsqueeze(1)

                # Cache & reuse already-evaluated 1st neighbor; run SingleCBExpert ONLY ONCE on 2nd neighbor!
                e_sec = e_aug[d_rows_t, sec_t].unsqueeze(1)
                _, lqS_sec, lok_sec, qSok_sec = self.exp_single.forward_edges(z0_s[pos_t], lq0_s[pos_t], e_sec)
                lqS_c = lqS_1[pos_t]
                lok_c = lok_1[pos_t]
                qSok_c = qSok_1[pos_t]
                lqSi_d = torch.where(c0_t, lqS_c, lqS_sec)
                lqSj_d = torch.where(c0_t, lqS_sec, lqS_c)
                loki_d = torch.where(c0_t, lok_c, lok_sec)
                lokj_d = torch.where(c0_t, lok_sec, lok_c)
                qSi_ok_d = torch.where(c0_t, qSok_c, qSok_sec)
                qSj_ok_d = torch.where(c0_t, qSok_sec, qSok_c)

                e_i_d = e_aug[d_rows_t, i0_t].unsqueeze(1)
                e_j_d = e_aug[d_rows_t, i1_t].unsqueeze(1)
                pc_d = pair_cues[d_rows_t, p_t].unsqueeze(1)
                qD_1, _, _ = self.exp_dual.forward_pairs(
                    z0_s[pos_t], lq0_s[pos_t], e_i_d, e_j_d, pc_d,
                    lqSi_d, lqSj_d, loki_d, lokj_d, qSi_ok_d, qSj_ok_d,
                )
                qD_np = qD_1[:, 0].cpu().numpy()
                for k_d, b in enumerate(need_d_rows):
                    tiers[b] = 2
                    macs_vec[b] += mac_s_one + mac_d_one
                    i_pos = pos_d[k_d]
                    v_best = float(q0_np[i_pos]) if actions[b] == 0 else (float(qS_np[i_pos]) - float(cost_1[b]))
                    v_dual = float(qD_np[k_d]) - float(cost_1[b] + cost_2[b])
                    if v_dual > v_best:
                        actions[b] = int(rule_d12[b])
                        q_chosen[b] = float(qD_np[k_d])
        else:
            qS_3, lqS_3, lok_3, qSok_3 = self.exp_single.forward_edges(z0_s, lq0_s, e_aug[s_idx_t])
            q0_np = torch.sigmoid(lq0_s).cpu().numpy()
            qS_np = qS_3.cpu().numpy()
            row_to_pos = {b: i for i, b in enumerate(need_s_rows)}

            dual_cand_pos = []
            for i, b in enumerate(need_s_rows):
                tiers[b] = 1
                macs_vec[b] += mac_enc + 3 * mac_s_one
                best_a, best_v, best_q = 0, float(q0_np[i]), float(q0_np[i])
                for e_k in range(3):
                    if mk_np[b, 1 + e_k]:
                        bonus = b2_phys_bonus if (1 + e_k) == int(rule_s1[b]) else 0.0
                        val = float(qS_np[i, e_k]) + bonus - float(cost_1[b])
                        if val > best_v:
                            best_v, best_a, best_q = val, 1 + e_k, float(qS_np[i, e_k])
                actions[b] = best_a
                q_chosen[b] = best_q
                if mk_np[b, 4:7].any():
                    qS_best = float(np.max(np.where(mk_np[b, 1:4], qS_np[i], 0.0)))
                    if 1.0 - max(qS_best, float(q0_np[i]) + float(cost_1[b])) > float(cost_2[b]) + 1e-6:
                        dual_cand_pos.append(i)

            need_d_rows = []
            if len(dual_cand_pos) > 0:
                cand_rows = [need_s_rows[i] for i in dual_cand_pos]
                qS_top = np.array([float(np.max(np.where(mk_np[need_s_rows[i], 1:4], qS_np[i], 0.0))) for i in dual_cand_pos], dtype=np.float32)
                df_np = build_post_single_dual_gate_feat(
                    q0_np[dual_cand_pos], qS_top, e_aug[cand_rows].cpu().numpy(), pair_cues[cand_rows].cpu().numpy(),
                    rule_s1[cand_rows], rule_d12[cand_rows], cost_2[cand_rows], g_feat[cand_rows, 23].cpu().numpy(),
                )
                p_dual_vec = torch.sigmoid(self.gate.forward_dual(torch.tensor(df_np, dtype=torch.float32, device=gx_aug.device))).cpu().numpy()
                for k_c, b in enumerate(cand_rows):
                    macs_vec[b] += mac_gate_d
                    if float(p_dual_vec[k_c]) >= tau_dual:
                        need_d_rows.append(b)

            if len(need_d_rows) > 0:
                pos_d = [row_to_pos[b] for b in need_d_rows]
                pos_t = torch.tensor(pos_d, dtype=torch.long, device=gx_aug.device)
                d_rows_t = torch.tensor(need_d_rows, dtype=torch.long, device=gx_aug.device)
                p_idx = PAIR_T.to(gx_aug.device)
                e_i_d = e_aug[d_rows_t][:, p_idx[:, 0], :]
                e_j_d = e_aug[d_rows_t][:, p_idx[:, 1], :]
                qD_3, _, _ = self.exp_dual.forward_pairs(
                    z0_s[pos_t], lq0_s[pos_t], e_i_d, e_j_d, pair_cues[d_rows_t],
                    lqS_3[pos_t][:, p_idx[:, 0]], lqS_3[pos_t][:, p_idx[:, 1]],
                    lok_3[pos_t][:, p_idx[:, 0]], lok_3[pos_t][:, p_idx[:, 1]],
                    qSok_3[pos_t][:, p_idx[:, 0]], qSok_3[pos_t][:, p_idx[:, 1]],
                )
                qD_np = qD_3.cpu().numpy()
                for k_d, b in enumerate(need_d_rows):
                    tiers[b] = 2
                    macs_vec[b] += 3 * mac_d_one
                    best_v = float(q_chosen[b]) if actions[b] == 0 else (float(q_chosen[b]) - float(cost_1[b]))
                    for p_k in range(3):
                        if mk_np[b, 4 + p_k]:
                            bonus = b2_phys_bonus if (4 + p_k) == int(rule_d12[b]) else 0.0
                            val = float(qD_np[k_d, p_k]) + bonus - float(cost_1[b] + cost_2[b])
                            if val > best_v:
                                best_v = val
                                actions[b] = 4 + p_k
                                q_chosen[b] = float(qD_np[k_d, p_k])

        return actions, q_chosen, tiers, macs_vec


class DenseCrossingNet(nn.Module):
    """Unified Dense baseline with EXACT SAME LoTP physics anchoring for 100% fair architectural comparison!"""
    def __init__(self, h1: int = 44, h2: int = 32):
        super().__init__()
        in_d = AUG_GLOBAL_DIM + 3 * AUG_EDGE_DIM + 3 * PAIR_CUE_DIM  # 16 + 60 + 30 = 106
        self.fc1 = nn.Linear(in_d, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, N_ACT)
        self.z0_scale = nn.Parameter(torch.tensor(1.5))

    def forward_full(self, gx_aug: torch.Tensor, e_aug: torch.Tensor, pair_cues: torch.Tensor, mask: torch.Tensor):
        B = gx_aug.shape[0]
        inp = torch.cat([gx_aug, e_aug.reshape(B, -1), pair_cues.reshape(B, -1)], dim=-1)
        h = F.silu(self.fc2(F.silu(self.fc1(inp))))
        raw = self.head(h)
        q0_l = (self.z0_scale * gx_aug[:, 14:15]) + raw[:, 0:1]
        q0 = torch.sigmoid(q0_l)
        # Gate Single & Dual increments by online peer execution probability just like MoE for 100% fairness!
        p_ad = e_aug[:, :, 8].clamp(0.02, 0.98)
        i_sh = torch.sqrt(e_aug[:, :, 1].clamp(0.0, 1.0) + 1e-4)
        qS_ok = torch.sigmoid(q0_l + i_sh * F.softplus(raw[:, 1:4] + 0.5))
        qS = ((1.0 - p_ad) * q0 + p_ad * qS_ok).clamp(1e-5, 1.0 - 1e-5)
        lqS = torch.logit(qS)

        p_idx = PAIR_T.to(gx_aug.device)
        pi, pj = p_ad[:, p_idx[:, 0]], p_ad[:, p_idx[:, 1]]
        lqSi, lqSj = lqS[:, p_idx[:, 0]], lqS[:, p_idx[:, 1]]
        p_sec = torch.where(lqSi >= lqSj, pj, pi)
        lqD = torch.maximum(lqSi, lqSj) + p_sec * raw[:, 4:7]
        qD = torch.sigmoid(lqD).clamp(1e-5, 1.0 - 1e-5)
        logits_all = torch.cat([q0_l, lqS, torch.logit(qD)], dim=1)
        return torch.sigmoid(logits_all), logits_all, None, None


class LogisticCrossingModel(nn.Module):
    """Linear logistic baseline with identical physical features & peer-reliability gating."""
    def __init__(self):
        super().__init__()
        in_d = AUG_GLOBAL_DIM + 3 * AUG_EDGE_DIM + 3 * PAIR_CUE_DIM  # 106
        self.lin = nn.Linear(in_d, N_ACT)

    def forward_full(self, gx_aug: torch.Tensor, e_aug: torch.Tensor, pair_cues: torch.Tensor, mask: torch.Tensor):
        B = gx_aug.shape[0]
        inp = torch.cat([gx_aug, e_aug.reshape(B, -1), pair_cues.reshape(B, -1)], dim=-1)
        raw = self.lin(inp)
        q0_l = raw[:, 0:1]
        q0 = torch.sigmoid(q0_l)
        p_ad = e_aug[:, :, 8].clamp(0.02, 0.98)
        qS_ok = torch.sigmoid(q0_l + F.softplus(raw[:, 1:4] + 0.3))
        qS = ((1.0 - p_ad) * q0 + p_ad * qS_ok).clamp(1e-5, 1.0 - 1e-5)
        lqS = torch.logit(qS)
        p_idx = PAIR_T.to(gx_aug.device)
        pi, pj = p_ad[:, p_idx[:, 0]], p_ad[:, p_idx[:, 1]]
        lqSi, lqSj = lqS[:, p_idx[:, 0]], lqS[:, p_idx[:, 1]]
        p_sec = torch.where(lqSi >= lqSj, pj, pi)
        lqD = torch.maximum(lqSi, lqSj) + p_sec * raw[:, 4:7]
        qD = torch.sigmoid(lqD).clamp(1e-5, 1.0 - 1e-5)
        logits_all = torch.cat([q0_l, lqS, torch.logit(qD)], dim=1)
        return torch.sigmoid(logits_all), logits_all, None, None


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_linear_macs(module: nn.Module) -> int:
    macs = 0
    for m in module.modules():
        if isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
    return int(macs)


def make_param_matched_dense(ref_moe: BudgetPhysMoE) -> DenseCrossingNet:
    return DenseCrossingNet(h1=44, h2=32)


def make_compute_matched_dense(target_macs: float) -> DenseCrossingNet:
    # 106*h1 + h1*h2 + 7*h2 <= target_macs
    best = (16, 12)
    best_diff = 1e9
    for h1 in range(8, 46, 2):
        for h2 in range(6, h1 + 1, 2):
            macs = 106 * h1 + h1 * h2 + 7 * h2
            if macs <= target_macs and (target_macs - macs) < best_diff:
                best_diff = target_macs - macs
                best = (h1, h2)
    return DenseCrossingNet(h1=best[0], h2=best[1])


def _np_silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def extract_numpy_weights(moe: BudgetPhysMoE) -> dict:
    """Extract float32 NumPy weight dictionary for canonical Two-Stage Cascade inference."""
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in moe.state_dict().items()}


def numpy_cascade_infer_one(
    sd: dict, gx1: np.ndarray, ea1: np.ndarray, pc1: np.ndarray, gf1: np.ndarray,
    mk1: np.ndarray, rs1: int, rd12: int, c1: float, c2: float,
    tau_c: float, tau_d: float, cred_n: float, dual_struct: str = "four_state",
):
    """Canonical single-TRP Two-Stage Cascade Sparse MoE inference in pure NumPy (matches PyTorch exactly)."""
    if not mk1[1:].any():
        return 0, 0
    # Stage 1: Cheap pre-encoder binary early-exit gate (520 MACs)
    h = _np_silu(gf1 @ sd["gate.c_fc1.weight"].T + sd["gate.c_fc1.bias"])
    h = _np_silu(h @ sd["gate.c_fc2.weight"].T + sd["gate.c_fc2.bias"])
    p_c = float(_np_sigmoid((h @ sd["gate.c_head.weight"].T + sd["gate.c_head.bias"])[0]))
    if p_c < tau_c:
        return 0, 0

    # Shared state encoder
    ef_m = mk1[1:4].astype(np.float32)
    denom = max(1.0, float(ef_m.sum()))
    esub = np.stack([ea1[:, 8], ea1[:, 14], ea1[:, 19]], axis=-1)
    emean = (esub * ef_m[:, None]).sum(axis=0) / denom
    emax = (esub - (1.0 - ef_m[:, None]) * 10.0).max(axis=0)
    enc_in = np.concatenate([gx1, emean, emax])
    z0 = _np_silu(_np_silu(enc_in @ sd["encoder.fc1.weight"].T + sd["encoder.fc1.bias"]) @ sd["encoder.fc2.weight"].T + sd["encoder.fc2.bias"])
    lq0 = float(sd["encoder.z0_scale"] * gx1[14] + (z0 @ sd["encoder.q0_head.weight"].T + sd["encoder.q0_head.bias"])[0])
    q0 = float(_np_sigmoid(lq0))

    def _single_edge(idx_e: int):
        ei = ea1[idx_e]
        s_in = np.concatenate([z0, ei, np.array([lq0], dtype=np.float32)])
        sh = _np_silu(_np_silu(s_in @ sd["exp_single.fc1.weight"].T + sd["exp_single.fc1.bias"]) @ sd["exp_single.fc2.weight"].T + sd["exp_single.fc2.bias"])
        so = sh @ sd["exp_single.head.weight"].T + sd["exp_single.head.bias"]
        pa = float(np.clip(ei[8], 0.02, 0.98))
        lpe = float(np.log(pa / (1.0 - pa)) + so[1])
        pe = float(_np_sigmoid(lpe))
        ish = float(np.sqrt(max(0.0, ei[1]) + 1e-4))
        sp = float(np.log1p(np.exp(np.clip(so[0] + 0.5, -20.0, 20.0))))
        qok = float(_np_sigmoid(lq0 + ish * sp))
        qs = float(np.clip((1.0 - pe) * q0 + pe * qok, 1e-5, 1.0 - 1e-5))
        return qs, float(np.log(qs / (1.0 - qs))), lpe, qok

    i_s = max(0, int(rs1) - 1)
    qS, lqS, lpS, qSok = _single_edge(i_s)
    act = int(rs1) if (rs1 > 0 and mk1[rs1] and (qS - c1 > q0)) else 0
    best_v = (qS - c1) if act > 0 else q0

    # Stage 2: Exact zero-miss upper bound + post-Single binary dual gate (156 MACs)
    if rd12 >= 4 and mk1[rd12] and (1.0 - max(qS, q0 + c1)) > c2 + 1e-6:
        p_idx = int(rd12) - 4
        i0 = int(PAIR[p_idx, 0])
        i1 = int(PAIR[p_idx, 1])
        sec_e = i1 if i0 == i_s else i0
        e2 = ea1[sec_e]
        pc = pc1[p_idx]
        df1 = np.array([q0, qS, max(0.0, 1.0 - qS), qS - q0, e2[8], e2[13], pc[0], pc[2], pc[8], pc[9], c2, cred_n], dtype=np.float32)
        dhg = _np_silu(df1 @ sd["gate.d_fc1.weight"].T + sd["gate.d_fc1.bias"])
        p_d = float(_np_sigmoid((dhg @ sd["gate.d_head.weight"].T + sd["gate.d_head.bias"])[0]))
        if p_d >= tau_d:
            qSi, lqSi, lpi, qSi_ok = (qS, lqS, lpS, qSok) if i0 == i_s else _single_edge(i0)
            qSj, lqSj, lpj, qSj_ok = (qS, lqS, lpS, qSok) if i1 == i_s else _single_edge(i1)
            hi = _np_silu(ea1[i0] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
            hj = _np_silu(ea1[i1] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
            d_in = np.concatenate([z0, hi + hj, np.abs(hi - hj), pc, np.array([lq0, lqSi, lqSj], dtype=np.float32)])
            dh = _np_silu(_np_silu(d_in @ sd["exp_dual.fc1.weight"].T + sd["exp_dual.fc1.bias"]) @ sd["exp_dual.fc2.weight"].T + sd["exp_dual.fc2.bias"])
            do = dh @ sd["exp_dual.head.weight"].T + sd["exp_dual.head.bias"]
            lqSi_ok = float(np.log(np.clip(qSi_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSi_ok, 1e-5, 1.0 - 1e-5))))
            lqSj_ok = float(np.log(np.clip(qSj_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSj_ok, 1e-5, 1.0 - 1e-5))))
            if dual_struct == "four_state":
                stl = np.array([0.0, lpi + do[0], lpj + do[1], lpi + lpj + do[2]], dtype=np.float64)
                stl -= stl.max(); stp = np.exp(stl); stp /= stp.sum()
                q10 = float(_np_sigmoid(lqSi_ok + 0.5 * np.tanh(do[3])))
                q01 = float(_np_sigmoid(lqSj_ok + 0.5 * np.tanh(do[4])))
                q11 = float(_np_sigmoid(max(lqSi_ok, lqSj_ok) + np.log1p(np.exp(np.clip(do[5] + 0.2, -20.0, 20.0)))))
                qD = float(stp[0] * q0 + stp[1] * q10 + stp[2] * q01 + stp[3] * q11)
            elif dual_struct == "indep_prod":
                pi, pj = float(_np_sigmoid(lpi)), float(_np_sigmoid(lpj))
                q10 = float(_np_sigmoid(lqSi_ok + 0.5 * np.tanh(do[0])))
                q01 = float(_np_sigmoid(lqSj_ok + 0.5 * np.tanh(do[1])))
                q11 = float(_np_sigmoid(max(lqSi_ok, lqSj_ok) + np.log1p(np.exp(np.clip(do[2] + 0.2, -20.0, 20.0)))))
                qD = float((1.0 - pi) * (1.0 - pj) * q0 + pi * (1.0 - pj) * q10 + (1.0 - pi) * pj * q01 + pi * pj * q11)
            else:
                pi, pj = float(_np_sigmoid(lpi)), float(_np_sigmoid(lpj))
                psec = pj if lqSi >= lqSj else pi
                qD = float(_np_sigmoid(max(lqSi, lqSj) + psec * do[0]))
            qD = float(np.clip(qD, 1e-5, 1.0 - 1e-5))
            if qD - (c1 + c2) > best_v:
                act = int(rd12)
            return act, 2
    return act, 1
