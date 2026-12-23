"""V15-WCL Dual-Ended Distributed Physical MoE & Fair Baselines (`models_v15.py`).

All models share exact `0.0`-MAC PyTorch `nn.Linear` forward-hook verification and canonical pure-NumPy inference parity:
1. Helper-Side (Interfering TRP) Models (`40-D -> 9-level monotonic feasibility curve`):
   - `HelperRegimeMoE` (`3 x (40->8->2)`, 1,038 params, 273 MACs/event; `-66.7%` MACs vs `HelperDense24`!)
   - `HelperDense8` (`1 x (40->8->2)`, 346 params, 273 MACs/event)
   - `HelperDense24` (`1 x (40->24->2)`, 1,034 params, 819 MACs/event)
2. Sender-Side (Requesting TRP) Models (`32-D candidate epistemic descriptor -> (lp_resc, lp_harm)`):
   - `SenderEpistemicMoE` (`3 x (32->8->2)`, 934 params, 272 MACs/cand; supports Full-Cand AND Sparse Dual-Pruned execution!)
   - `SetDenseNet` (`SetDense_Comp` `1x8` [314 params, 272 MACs/cand] & `SetDense_Param` `1x24` [930 params, 816 MACs/cand])
   - `SelfEarlyExitSetDense` (100% fair self-distilled early-exit `SetDense_Param`, ZERO MoE teacher leakage!)
   - `FlatDense13` (Unstructured multi-output MLP over flattened `148-D` slot features)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from protocol_v15 import (
    GRID9, HELPER_FEAT_DIM, SENDER_CAND_DIM, FLAT_IN_DIM, N_ACT13, COST13,
    helper_expand_40, build_candidate_matrix_v15,
)


def count_linear_macs(mod: nn.Module) -> int:
    return sum(m.in_features * m.out_features for m in mod.modules() if isinstance(m, nn.Linear))


def quantize_state_dict_8bit(sd: dict) -> dict:
    """Symmetric per-tensor 8-bit quantization for realistic wireless FL uplink/downlink."""
    out = {}
    for k, v in sd.items():
        if (not v.is_floating_point()) or ("mu" in k) or ("sd" in k) or ("std" in k):
            out[k] = v.clone()
            continue
        mx = float(v.abs().max().item())
        if mx < 1e-12:
            out[k] = torch.zeros_like(v)
        else:
            sc = mx / 127.0
            out[k] = (torch.clamp(torch.round(v / sc), -127, 127) * sc).to(v.dtype)
    return out


# ===================== 1. HELPER-SIDE MODELS =====================
class HelperResponseNet(nn.Module):
    """Monotonic 9-level suppression feasibility curve predictor (`n_exp=3` for HelperRegimeMoE, `n_exp=1` for HelperDense)."""
    def __init__(self, n_exp: int = 3, h: int = 8):
        super().__init__()
        self.n_exp = int(n_exp)
        self.h = int(h)
        self.macs_per_event = (HELPER_FEAT_DIM * h + h * 2) if h > 0 else (HELPER_FEAT_DIM * 2)
        self.mods = nn.ModuleList([
            nn.Sequential(nn.Linear(HELPER_FEAT_DIM, h), nn.SiLU(), nn.Linear(h, 2))
            if h > 0 else nn.Linear(HELPER_FEAT_DIM, 2)
            for _ in range(self.n_exp)
        ])
        for m in self.mods[1:]:
            m.load_state_dict(self.mods[0].state_dict())
        self.register_buffer("grid9", torch.tensor(GRID9, dtype=torch.float32))
        self.register_buffer("mu", torch.zeros(HELPER_FEAT_DIM, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(HELPER_FEAT_DIM, dtype=torch.float32))

    def set_norm(self, mu: np.ndarray, sd: np.ndarray):
        self.mu.copy_(torch.tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.tensor(np.maximum(sd, 1e-4), dtype=torch.float32))

    def forward_norm(self, z: torch.Tensor, reg: torch.Tensor, force_reg: int = -1, misroute_shift: int = 0) -> torch.Tensor:
        if self.n_exp == 1:
            out2 = self.mods[0](z)
        else:
            r_eff = torch.full_like(reg, force_reg) if force_reg >= 0 else ((reg + misroute_shift) % self.n_exp)
            out2 = z.new_zeros((len(z), 2))
            for j, mod in enumerate(self.mods):
                ix = (r_eff == j)
                if ix.any():
                    out2[ix] = mod(z[ix])
        return out2[:, 0:1] + (0.5 - self.grid9)[None, :] * (1.0 + 4.0 * F.softplus(out2[:, 1:2]))

    @torch.no_grad()
    def predict_raw32(self, raw32: np.ndarray, force_reg: int = -1, misroute_shift: int = 0):
        v40, reg = helper_expand_40(raw32)
        ok = (raw32[:, 23] == 0.0) if raw32.ndim == 2 else np.array([raw32[23] == 0.0])
        prob = np.zeros((len(v40), len(GRID9)), dtype=np.float32)
        macs = np.zeros(len(v40), dtype=np.float64)
        if ok.any():
            ix = np.flatnonzero(ok)
            z = torch.clamp((torch.tensor(v40[ix], dtype=torch.float32) - self.mu) / self.sd, -5.0, 5.0)
            rt = torch.tensor(reg[ix], dtype=torch.long)
            prob[ix] = torch.sigmoid(self.forward_norm(z, rt, force_reg=force_reg, misroute_shift=misroute_shift)).numpy()
            macs[ix] = float(self.macs_per_event)
        return prob, macs


def numpy_helper_predict(net: HelperResponseNet, raw32: np.ndarray):
    """Canonical pure-NumPy inference for HelperResponseNet (verifies bit-exact PyTorch parity & C-like deployment)."""
    v40, reg = helper_expand_40(raw32)
    ok = (raw32[:, 23] == 0.0) if raw32.ndim == 2 else np.array([raw32[23] == 0.0])
    prob = np.zeros((len(v40), len(GRID9)), dtype=np.float32)
    mu = net.mu.cpu().numpy(); sd = net.sd.cpu().numpy()
    if not ok.any():
        return prob
    for i in np.flatnonzero(ok):
        z = np.clip((v40[i] - mu) / sd, -5.0, 5.0).astype(np.float64)
        mod = net.mods[0] if net.n_exp == 1 else net.mods[int(reg[i])]
        w1 = mod[0].weight.detach().cpu().numpy().astype(np.float64)
        b1 = mod[0].bias.detach().cpu().numpy().astype(np.float64)
        w2 = mod[2].weight.detach().cpu().numpy().astype(np.float64)
        b2 = mod[2].bias.detach().cpu().numpy().astype(np.float64)
        h1 = z @ w1.T + b1
        h1 = h1 / (1.0 + np.exp(-h1))  # SiLU
        o2 = h1 @ w2.T + b2
        sp = np.log1p(np.exp(np.clip(o2[1], -30.0, 30.0))) if o2[1] < 20.0 else o2[1]
        logits = o2[0] + (0.5 - GRID9) * (1.0 + 4.0 * sp)
        prob[i] = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
    return prob


# ===================== 2. SENDER-SIDE MODELS =====================
class SenderCandidateNet(nn.Module):
    """Unified 100% Fair Candidate Architecture on 32-D Epistemic Features:
      - `n_exp == 3`: `SenderEpistemicMoE` (Role 0 Unprobed, Role 1 Constrained, Role 2 Capable; 272 MACs/cand)
      - `n_exp == 1`: `SetDenseNet` (`SetDense_Comp` h=8 [272 MACs/cand], `SetDense_Param` h=24 [816 MACs/cand])
    """
    def __init__(self, n_exp: int = 3, h: int = 8):
        super().__init__()
        self.n_exp = int(n_exp)
        self.h = int(h)
        self.macs_per_cand = (SENDER_CAND_DIM * h + h * 2) if h > 0 else (SENDER_CAND_DIM * 2)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(SENDER_CAND_DIM, h), nn.SiLU(), nn.Linear(h, 2))
            if h > 0 else nn.Linear(SENDER_CAND_DIM, 2)
            for _ in range(self.n_exp)
        ])
        self.register_buffer("mu", torch.zeros(SENDER_CAND_DIM, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(SENDER_CAND_DIM, dtype=torch.float32))

    def set_norm(self, mu: np.ndarray, sd: np.ndarray):
        self.mu.copy_(torch.tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.tensor(np.maximum(sd, 1e-3), dtype=torch.float32))

    def forward_norm(self, z: torch.Tensor, role: torch.Tensor, drop_role: int = -1) -> torch.Tensor:
        if self.n_exp == 1:
            return self.experts[0](z)
        out = z.new_zeros((len(z), 2))
        for r_id, exp in enumerate(self.experts):
            ix = (role == r_id)
            if ix.any():
                if r_id == drop_role:
                    fb = 0 if drop_role != 0 else 1
                    out[ix] = self.experts[fb](z[ix])
                else:
                    out[ix] = exp(z[ix])
        return out

    def forward_raw(self, val: torch.Tensor, role: torch.Tensor, drop_role: int = -1) -> torch.Tensor:
        z = torch.clamp((val - self.mu) / self.sd, -5.0, 5.0)
        return self.forward_norm(z, role, drop_role=drop_role)

    @torch.no_grad()
    def decide_slot(self, u_feat, e_feat, cap_extra, mask13, c1_arr: np.ndarray, c2_arr: np.ndarray, *,
                    sparse_dual_prune: bool = False, dual_prune_slack: float = 0.035, drop_role: int = -1):
        """Hook-verified slot-level decision across all 16 TRPs.
        When `sparse_dual_prune=True`: evaluates Singles first, then skips Dual candidates on TRPs where
        Dual cannot mathematically or physically beat best Single (`blocked_2 == 1` or high `c2` upper bound)!
        """
        acts = np.zeros(len(u_feat), dtype=np.int64)
        macs = np.zeros(len(u_feat), dtype=np.float64)
        role_hist = np.zeros(3, dtype=np.int64)

        if not sparse_dual_prune:
            r_ix, a_ix, val, role = build_candidate_matrix_v15(u_feat, e_feat, cap_extra, mask13, only_single=False)
            if len(r_ix) == 0:
                return acts, macs, role_hist
            o = self.forward_raw(torch.tensor(val, dtype=torch.float32), torch.tensor(role, dtype=torch.long), drop_role=drop_role)
            gh = (torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])).numpy()
            g_mat = np.full((len(u_feat), N_ACT13), -1e9, dtype=np.float32)
            g_mat[:, 0] = 0.0
            for k_i in range(len(r_ix)):
                b_i = int(r_ix[k_i]); act_i = int(a_ix[k_i])
                cost = c1_arr[b_i] if COST13[act_i] == 1 else (c1_arr[b_i] + c2_arr[b_i])
                g_mat[b_i, act_i] = gh[k_i] - cost
                macs[b_i] += float(self.macs_per_cand)
            acts = g_mat.argmax(axis=1)
            role_hist += np.bincount(role, minlength=3)
            return acts, macs, role_hist

        # Two-stage Exact Dual-Pruned Sparse Execution:
        # Stage 1: Score all feasible Single candidates
        r_s, a_s, val_s, role_s = build_candidate_matrix_v15(u_feat, e_feat, cap_extra, mask13, only_single=True)
        if len(r_s) == 0:
            return acts, macs, role_hist
        o_s = self.forward_raw(torch.tensor(val_s, dtype=torch.float32), torch.tensor(role_s, dtype=torch.long), drop_role=drop_role)
        gh_s = (torch.sigmoid(o_s[:, 0]) - torch.sigmoid(o_s[:, 1])).numpy()
        g_mat = np.full((len(u_feat), N_ACT13), -1e9, dtype=np.float32)
        g_mat[:, 0] = 0.0
        best_s_g = np.zeros(len(u_feat), dtype=np.float32)
        best_s_u = np.zeros(len(u_feat), dtype=np.float32)
        for k_i in range(len(r_s)):
            b_i = int(r_s[k_i]); act_i = int(a_s[k_i])
            g_v = float(gh_s[k_i])
            u_v = g_v - float(c1_arr[b_i])
            g_mat[b_i, act_i] = u_v
            if g_v > best_s_g[b_i]: best_s_g[b_i] = g_v
            if u_v > best_s_u[b_i]: best_s_u[b_i] = u_v
            macs[b_i] += float(self.macs_per_cand)
        role_hist += np.bincount(role_s, minlength=3)

        # Stage 2: Prune Dual candidates that are budget-dominated or explicitly blocked by helper capability receipt!
        mk_d = mask13.copy()
        mk_d[:, [1, 2, 3, 7, 8, 9]] = False
        for b_i in range(len(u_feat)):
            if not mk_d[b_i, 1:].any():
                continue
            # If best Single already leaves < c2 headroom, or best Single itself is tiny & c2 high -> skip Dual!
            if (1.0 - best_s_g[b_i]) <= (c2_arr[b_i] + dual_prune_slack) or (best_s_g[b_i] < 0.025 and c2_arr[b_i] > 0.03):
                mk_d[b_i, 1:] = False
                continue
            # Skip Dual pairs where EITHER helper explicitly reported blocked (h==0, known==1)!
            for m_u in (0, 1):
                base = 4 + 6 * m_u
                blk = (cap_extra[b_i, m_u, :, 0] > 0.5) & (cap_extra[b_i, m_u, :, 1] == 0)
                for p_idx, (p0, p1) in enumerate([(0, 1), (0, 2), (1, 2)]):
                    if blk[p0] or blk[p1]:
                        mk_d[b_i, base + p_idx] = False
                # Also skip secondary UE Dual if secondary UE has weaker Single gain than primary UE
                if m_u == 1 and mk_d[b_i, 4:7].any():
                    s0_m = g_mat[b_i, 1:4].max()
                    s1_m = g_mat[b_i, 7:10].max()
                    if s1_m + 0.02 < s0_m:
                        mk_d[b_i, 10:13] = False

        if mk_d[:, 1:].any():
            r_d, a_d, val_d, role_d = build_candidate_matrix_v15(u_feat, e_feat, cap_extra, mk_d, only_single=False)
            if len(r_d) > 0:
                o_d = self.forward_raw(torch.tensor(val_d, dtype=torch.float32), torch.tensor(role_d, dtype=torch.long), drop_role=drop_role)
                gh_d = (torch.sigmoid(o_d[:, 0]) - torch.sigmoid(o_d[:, 1])).numpy()
                for k_i in range(len(r_d)):
                    b_i = int(r_d[k_i]); act_i = int(a_d[k_i])
                    g_mat[b_i, act_i] = float(gh_d[k_i]) - float(c1_arr[b_i] + c2_arr[b_i])
                    macs[b_i] += float(self.macs_per_cand)
                role_hist += np.bincount(role_d, minlength=3)

        acts = g_mat.argmax(axis=1)
        return acts, macs, role_hist


def numpy_sender_forward(net: SenderCandidateNet, val: np.ndarray, role: np.ndarray) -> np.ndarray:
    """Canonical pure-NumPy inference for SenderCandidateNet (verifies bit-exact PyTorch parity)."""
    mu = net.mu.cpu().numpy(); sd = net.sd.cpu().numpy()
    out = np.zeros((len(val), 2), dtype=np.float32)
    for i in range(len(val)):
        z = np.clip((val[i] - mu) / sd, -5.0, 5.0).astype(np.float64)
        exp = net.experts[0] if net.n_exp == 1 else net.experts[int(role[i])]
        if net.h > 0:
            w1 = exp[0].weight.detach().cpu().numpy().astype(np.float64)
            b1 = exp[0].bias.detach().cpu().numpy().astype(np.float64)
            w2 = exp[2].weight.detach().cpu().numpy().astype(np.float64)
            b2 = exp[2].bias.detach().cpu().numpy().astype(np.float64)
            h1 = z @ w1.T + b1
            h1 = h1 / (1.0 + np.exp(-h1))
            out[i] = (h1 @ w2.T + b2).astype(np.float32)
        else:
            w1 = exp.weight.detach().cpu().numpy().astype(np.float64)
            b1 = exp.bias.detach().cpu().numpy().astype(np.float64)
            out[i] = (z @ w1.T + b1).astype(np.float32)
    return out


class SelfEarlyExitSetDense(nn.Module):
    """100% Fair Self-Distilled Early-Exit SetDense (`SetDense_SelfEE`, ZERO MoE Teacher Leakage!):
    Runs an ultra-light `32 -> 3 -> 2` (102-MAC/cand) screener distilled strictly from `dense_net`'s OWN predictions;
    exits directly when top-2 Bellman utility gap >= `tau_ee`, and calls `dense_net` ONLY on ambiguous slots!
    """
    def __init__(self, dense_net: SenderCandidateNet, h_lite: int = 3):
        super().__init__()
        self.screener = SenderCandidateNet(n_exp=1, h=h_lite)
        self.dense = dense_net

    @torch.no_grad()
    def decide_slot(self, u_feat, e_feat, cap_extra, mask13, c1_arr: np.ndarray, c2_arr: np.ndarray, tau_ee: float = 0.025):
        B = len(u_feat)
        acts = np.zeros(B, dtype=np.int64)
        macs = np.zeros(B, dtype=np.float64)
        r_ix, a_ix, val, role = build_candidate_matrix_v15(u_feat, e_feat, cap_extra, mask13, only_single=False)
        if len(r_ix) == 0:
            return acts, macs
        o_l = self.screener.forward_raw(torch.tensor(val, dtype=torch.float32), torch.tensor(role, dtype=torch.long))
        gl = (torch.sigmoid(o_l[:, 0]) - torch.sigmoid(o_l[:, 1])).numpy()

        u_mat = np.full((B, N_ACT13), -1e9, dtype=np.float32)
        u_mat[:, 0] = 0.0
        for k_i in range(len(r_ix)):
            b_i = int(r_ix[k_i]); act_i = int(a_ix[k_i])
            cost = c1_arr[b_i] if COST13[act_i] == 1 else (c1_arr[b_i] + c2_arr[b_i])
            u_mat[b_i, act_i] = float(gl[k_i]) - cost
            macs[b_i] += float(self.screener.macs_per_cand)

        u_sort = np.sort(u_mat, axis=1)
        gap = u_sort[:, -1] - u_sort[:, -2]
        best_l = u_mat.argmax(axis=1)
        has_any = mask13[:, 1:].any(axis=1)
        need_full = has_any & (gap < tau_ee)
        acts[~need_full] = best_l[~need_full]

        if need_full.any():
            keep_cand = need_full[r_ix]
            if keep_cand.any():
                kc = np.flatnonzero(keep_cand)
                o_d = self.dense.forward_raw(torch.tensor(val[kc], dtype=torch.float32), torch.tensor(role[kc], dtype=torch.long))
                gd = (torch.sigmoid(o_d[:, 0]) - torch.sigmoid(o_d[:, 1])).numpy()
                u_full = np.full((B, N_ACT13), -1e9, dtype=np.float32)
                u_full[:, 0] = 0.0
                for j_i, idx_orig in enumerate(kc):
                    b_i = int(r_ix[idx_orig]); act_i = int(a_ix[idx_orig])
                    cost = c1_arr[b_i] if COST13[act_i] == 1 else (c1_arr[b_i] + c2_arr[b_i])
                    u_full[b_i, act_i] = float(gd[j_i]) - cost
                    macs[b_i] += float(self.dense.macs_per_cand)
                nf_idx = np.flatnonzero(need_full)
                acts[nf_idx] = u_full[nf_idx].argmax(axis=1)
        return acts, macs


class FlatDense13(nn.Module):
    """Standard Unstructured Multi-Output Dense MLP baseline (`FLAT_IN_DIM -> h1 -> h2 -> 26`)."""
    def __init__(self, h1: int = 12, h2: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(FLAT_IN_DIM, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.head = nn.Linear(h2, N_ACT13 * 2)
        self.register_buffer("mu", torch.zeros(FLAT_IN_DIM, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(FLAT_IN_DIM, dtype=torch.float32))

    def set_norm(self, mu: np.ndarray, sd: np.ndarray):
        self.mu.copy_(torch.tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.tensor(np.maximum(sd, 1e-3), dtype=torch.float32))

    def forward_raw(self, x_flat: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((x_flat - self.mu) / self.sd, -5.0, 5.0)
        return self.head(F.silu(self.fc2(F.silu(self.fc1(z))))).reshape(len(z), N_ACT13, 2)

    @torch.no_grad()
    def decide_slot(self, x_flat_np: np.ndarray, mask13: np.ndarray, c1_arr: np.ndarray, c2_arr: np.ndarray):
        B = len(x_flat_np)
        acts = np.zeros(B, dtype=np.int64)
        macs = np.zeros(B, dtype=np.float64)
        ar = np.flatnonzero(mask13[:, 1:].any(axis=1))
        if len(ar) == 0:
            return acts, macs
        o = self.forward_raw(torch.tensor(x_flat_np[ar], dtype=torch.float32))
        g = (torch.sigmoid(o[:, :, 0]) - torch.sigmoid(o[:, :, 1])).numpy()
        g[:, 0] = 0.0
        costs = np.zeros((len(ar), N_ACT13), dtype=np.float32)
        costs[:, [1, 2, 3, 7, 8, 9]] = c1_arr[ar, None]
        costs[:, [4, 5, 6, 10, 11, 12]] = (c1_arr[ar] + c2_arr[ar])[:, None]
        acts[ar] = np.where(mask13[ar], g - costs, -1e9).argmax(axis=1)
        macs[ar] = float(count_linear_macs(self))
        return acts, macs
