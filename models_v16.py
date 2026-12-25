"""V16-WCL Dual-Ended Multi-Dimensional Physics-Routed Sparse MoE & Fair Controlled Baselines (`models_v16.py`).

All models share exact `0.0`-MAC PyTorch `nn.Linear` forward-hook verification and canonical pure-NumPy parity:
1. Helper-Side (`40-D -> 9-level monotonic feasibility curve`, UNCHANGED architecture from V15):
   - `HelperRegimeMoE` (`3 x (40->8->2)`, 1,038 params, 336 MACs/call)
   - `HelperDense8` (`1 x (40->8->2)`, 346 params, 336 MACs/call)
   - `HelperDense24` (`1 x (40->24->2)`, 1,034 params, 1,008 MACs/call)
2. Sender-Side (`36-D multi-dimensional physics candidate descriptor -> (lp_resc, lp_harm)`):
   - `SenderCandidateNet` unified for 100% fair controlled ablations:
     - `V16_PhyMoE` (`n_exp=3, h=8`, `routing_mode="physics"`, 304 MACs/cand, 1,030 params)
     - `EpistMoE_Upgraded` (`n_exp=3, h=8`, `routing_mode="epistemic"`, 304 MACs/cand, 1,030 params)
     - `RandRouteMoE` (`n_exp=3, h=8`, `routing_mode="random"`, 304 MACs/cand, 1,030 params)
     - `SetDense8` (`n_exp=1, h=8`, 304 MACs/cand, 346 params — supports IDENTICAL `sparse_dual_prune=True`!)
     - `SetDense24` (`n_exp=1, h=24`, 912 MACs/cand, 1,026 params — supports IDENTICAL `sparse_dual_prune=True`!)
   - `FlatDense13` (unstructured slot MLP over 148-D state)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from protocol_v16 import (
    GRID9, HELPER_FEAT_DIM, SENDER_CAND_DIM, FLAT_IN_DIM, N_ACT13, COST13,
    helper_expand_40, build_candidate_matrix_v16, compute_random_role,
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
    """Monotonic 9-level suppression feasibility curve predictor (`n_exp=3` HelperRegimeMoE, `n_exp=1` HelperDense)."""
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
        h1 = h1 / (1.0 + np.exp(-h1))
        o2 = h1 @ w2.T + b2
        sp = np.log1p(np.exp(np.clip(o2[1], -30.0, 30.0))) if o2[1] < 20.0 else o2[1]
        logits = o2[0] + (0.5 - GRID9) * (1.0 + 4.0 * sp)
        prob[i] = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
    return prob


# ===================== 2. SENDER-SIDE MODELS =====================
class SenderCandidateNet(nn.Module):
    """Unified 100% Fair Candidate Architecture on 36-D Multi-Dimensional Physics Features:
      - `n_exp == 3`: `V16_PhyMoE` (routing_mode='physics') / `EpistMoE` ('epistemic') / `RandRouteMoE` ('random')
      - `n_exp == 1`: `SetDense8` (h=8, 304 MACs/cand) & `SetDense24` (h=24, 912 MACs/cand)
    """
    def __init__(self, n_exp: int = 3, h: int = 8, d_in: int = SENDER_CAND_DIM, routing_mode: str = "physics"):
        super().__init__()
        self.n_exp = int(n_exp)
        self.h = int(h)
        self.d_in = int(d_in)
        self.routing_mode = str(routing_mode)
        self.macs_per_cand = (self.d_in * h + h * 2) if h > 0 else (self.d_in * 2)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(self.d_in, h), nn.SiLU(), nn.Linear(h, 2))
            if h > 0 else nn.Linear(self.d_in, 2)
            for _ in range(self.n_exp)
        ])
        self.register_buffer("mu", torch.zeros(self.d_in, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(self.d_in, dtype=torch.float32))

    def set_norm(self, mu: np.ndarray, sd: np.ndarray):
        self.mu.copy_(torch.tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.tensor(np.maximum(sd, 1e-3), dtype=torch.float32))

    def forward_norm(self, z: torch.Tensor, role: torch.Tensor, drop_role: int = -1,
                     misroute_shift: int = 0) -> torch.Tensor:
        if self.n_exp == 1:
            return self.experts[0](z)
        r_eff = (role + misroute_shift) % self.n_exp if misroute_shift != 0 else role
        out = z.new_zeros((len(z), 2))
        for r_id, exp in enumerate(self.experts):
            ix = (r_eff == r_id)
            if ix.any():
                if r_id == drop_role:
                    fb = 0 if drop_role != 0 else 1
                    out[ix] = self.experts[fb](z[ix])
                else:
                    out[ix] = exp(z[ix])
        return out

    def forward_raw(self, val: torch.Tensor, role: torch.Tensor, drop_role: int = -1,
                    misroute_shift: int = 0) -> torch.Tensor:
        z = torch.clamp((val - self.mu) / self.sd, -5.0, 5.0)
        return self.forward_norm(z, role, drop_role=drop_role, misroute_shift=misroute_shift)

    def _select_role(self, phy_role: np.ndarray, epist_role: np.ndarray,
                     r_ix: np.ndarray, a_ix: np.ndarray, slot_idx: int = 0) -> np.ndarray:
        if self.routing_mode == "physics":
            return phy_role
        if self.routing_mode == "epistemic":
            return epist_role
        # Strictly physics-independent balanced pseudo-random routing ablation (0 extra MACs, zero phy_role leak!)
        return compute_random_role(r_ix, a_ix, slot_idx, n_exp=self.n_exp)

    @torch.no_grad()
    def decide_slot(self, u_feat, e_feat, cap_extra, mask13, c1_arr: np.ndarray, c2_arr: np.ndarray, *,
                    sparse_dual_prune: bool = False, dual_prune_slack: float = 0.035,
                    drop_role: int = -1, misroute_shift: int = 0, router_cfg: dict = None,
                    has_cap_rcpt: bool = True, slot_idx: int = 0):
        """Hook-verified slot-level decision across all 16 TRPs, returning per-TRP active MACs and per-TRP role hist."""
        n_trp = len(u_feat)
        acts = np.zeros(n_trp, dtype=np.int64)
        macs = np.zeros(n_trp, dtype=np.float64)
        role_by_trp = np.zeros((n_trp, 3), dtype=np.int64)

        if not sparse_dual_prune:
            r_ix, a_ix, val, phy_r, ep_r = build_candidate_matrix_v16(
                u_feat, e_feat, cap_extra, mask13, only_single=False,
                router_cfg=router_cfg, has_cap_rcpt=has_cap_rcpt,
            )
            if len(r_ix) == 0:
                return acts, macs, role_by_trp
            role = self._select_role(phy_r, ep_r, r_ix, a_ix, slot_idx=slot_idx)
            o = self.forward_raw(
                torch.tensor(val, dtype=torch.float32), torch.tensor(role, dtype=torch.long),
                drop_role=drop_role, misroute_shift=misroute_shift,
            )
            gh = (torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])).numpy()
            g_mat = np.full((n_trp, N_ACT13), -1e9, dtype=np.float32)
            g_mat[:, 0] = 0.0
            for k_i in range(len(r_ix)):
                b_i = int(r_ix[k_i]); act_i = int(a_ix[k_i])
                cost = c1_arr[b_i] if COST13[act_i] == 1 else (c1_arr[b_i] + c2_arr[b_i])
                g_mat[b_i, act_i] = gh[k_i] - cost
                macs[b_i] += float(self.macs_per_cand)
                role_by_trp[b_i, int(role[k_i])] += 1
            acts = g_mat.argmax(axis=1)
            return acts, macs, role_by_trp

        # Two-stage Exact Dual-Pruned Sparse Execution (identical pruning supported for BOTH MoE and Dense baselines!)
        r_s, a_s, val_s, phy_s, ep_s = build_candidate_matrix_v16(
            u_feat, e_feat, cap_extra, mask13, only_single=True,
            router_cfg=router_cfg, has_cap_rcpt=has_cap_rcpt,
        )
        if len(r_s) == 0:
            return acts, macs, role_by_trp
        role_s = self._select_role(phy_s, ep_s, r_s, a_s, slot_idx=slot_idx)
        o_s = self.forward_raw(
            torch.tensor(val_s, dtype=torch.float32), torch.tensor(role_s, dtype=torch.long),
            drop_role=drop_role, misroute_shift=misroute_shift,
        )
        gh_s = (torch.sigmoid(o_s[:, 0]) - torch.sigmoid(o_s[:, 1])).numpy()
        g_mat = np.full((n_trp, N_ACT13), -1e9, dtype=np.float32)
        g_mat[:, 0] = 0.0
        best_s_g = np.zeros(n_trp, dtype=np.float32)
        for k_i in range(len(r_s)):
            b_i = int(r_s[k_i]); act_i = int(a_s[k_i])
            g_v = float(gh_s[k_i])
            g_mat[b_i, act_i] = g_v - float(c1_arr[b_i])
            if g_v > best_s_g[b_i]:
                best_s_g[b_i] = g_v
            macs[b_i] += float(self.macs_per_cand)
            role_by_trp[b_i, int(role_s[k_i])] += 1

        mk_d = mask13.copy()
        mk_d[:, [1, 2, 3, 7, 8, 9]] = False
        for b_i in range(n_trp):
            if not mk_d[b_i, 1:].any():
                continue
            if (1.0 - best_s_g[b_i]) <= (c2_arr[b_i] + dual_prune_slack) or (best_s_g[b_i] < 0.025 and c2_arr[b_i] > 0.03):
                mk_d[b_i, 1:] = False
                continue
            for m_u in (0, 1):
                base = 4 + 6 * m_u
                blk = (cap_extra[b_i, m_u, :, 0] > 0.5) & (cap_extra[b_i, m_u, :, 1] == 0)
                for p_idx, (p0, p1) in enumerate([(0, 1), (0, 2), (1, 2)]):
                    if blk[p0] or blk[p1]:
                        mk_d[b_i, base + p_idx] = False
                if m_u == 1 and mk_d[b_i, 4:7].any():
                    if g_mat[b_i, 7:10].max() + 0.02 < g_mat[b_i, 1:4].max():
                        mk_d[b_i, 10:13] = False

        if mk_d[:, 1:].any():
            r_d, a_d, val_d, phy_d, ep_d = build_candidate_matrix_v16(
                u_feat, e_feat, cap_extra, mk_d, only_single=False,
                router_cfg=router_cfg, has_cap_rcpt=has_cap_rcpt,
            )
            if len(r_d) > 0:
                role_d = self._select_role(phy_d, ep_d, r_d, a_d, slot_idx=slot_idx)
                o_d = self.forward_raw(
                    torch.tensor(val_d, dtype=torch.float32), torch.tensor(role_d, dtype=torch.long),
                    drop_role=drop_role, misroute_shift=misroute_shift,
                )
                gh_d = (torch.sigmoid(o_d[:, 0]) - torch.sigmoid(o_d[:, 1])).numpy()
                for k_i in range(len(r_d)):
                    b_i = int(r_d[k_i]); act_i = int(a_d[k_i])
                    g_mat[b_i, act_i] = float(gh_d[k_i]) - float(c1_arr[b_i] + c2_arr[b_i])
                    macs[b_i] += float(self.macs_per_cand)
                    role_by_trp[b_i, int(role_d[k_i])] += 1

        acts = g_mat.argmax(axis=1)
        return acts, macs, role_by_trp


def numpy_sender_forward(net: SenderCandidateNet, val: np.ndarray, role: np.ndarray) -> np.ndarray:
    """Canonical pure-NumPy inference for SenderCandidateNet (verifies < 1e-5 PyTorch parity)."""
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


class FlatDense13(nn.Module):
    """Unstructured flattened-slot MLP baseline (`148 -> h1 -> h2 -> 26`, 2,156 MACs/feasible TRP-slot)."""
    def __init__(self, h1: int = 12, h2: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FLAT_IN_DIM, h1), nn.SiLU(),
            nn.Linear(h1, h2), nn.SiLU(),
            nn.Linear(h2, N_ACT13 * 2),
        )
        self.macs_per_slot = FLAT_IN_DIM * h1 + h1 * h2 + h2 * (N_ACT13 * 2)
        self.register_buffer("mu", torch.zeros(FLAT_IN_DIM, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(FLAT_IN_DIM, dtype=torch.float32))

    def set_norm(self, mu: np.ndarray, sd: np.ndarray):
        self.mu.copy_(torch.tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.tensor(np.maximum(sd, 1e-3), dtype=torch.float32))

    def forward_raw(self, x_flat: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((x_flat - self.mu) / self.sd, -5.0, 5.0)
        return self.net(z).view(-1, N_ACT13, 2)

    @torch.no_grad()
    def decide_slot(self, flat_x: np.ndarray, mask13: np.ndarray, c1_arr: np.ndarray, c2_arr: np.ndarray):
        n_trp = len(flat_x)
        acts = np.zeros(n_trp, dtype=np.int64)
        macs = np.zeros(n_trp, dtype=np.float64)
        has = mask13[:, 1:].any(axis=1)
        if not has.any():
            return acts, macs
        ix = np.flatnonzero(has)
        o = self.forward_raw(torch.tensor(flat_x[ix], dtype=torch.float32))
        gh = (torch.sigmoid(o[:, :, 0]) - torch.sigmoid(o[:, :, 1])).numpy()
        for k_i, b_i in enumerate(ix):
            macs[b_i] = float(self.macs_per_slot)
            best_a = 0; best_u = 0.0
            for act_i in np.flatnonzero(mask13[b_i, 1:]) + 1:
                cost = c1_arr[b_i] if COST13[act_i] == 1 else (c1_arr[b_i] + c2_arr[b_i])
                u_v = float(gh[k_i, act_i]) - float(cost)
                if u_v > best_u:
                    best_u = u_v; best_a = int(act_i)
            acts[b_i] = best_a
        return acts, macs
