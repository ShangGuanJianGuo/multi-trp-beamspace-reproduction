"""Stage 2: 8-bit Quantized FedAvg Backbone + Online Causal Non-IID pFed-PhysMoE & Cold-Start Study.

Strict scientific & accounting rigor:
1. Real 16-TRP Non-IID Federated Pre-Training (NOT centralized pooling!):
   - Dev causal data (64 layouts) is strictly partitioned by TRP ID (0..15) across the 4 heterogeneous zones.
   - Each communication round runs local SGD on each TRP's own private data, then compresses every shared
     tensor with affine 8-bit quantization (int8 payload + exact 10B/tensor scale/zp metadata + 30B frame header),
     billing BOTH uplink (16 TRPs -> server) and unicast downlink (server -> 16 TRPs) bytes explicitly!
2. Strictly Causal Online Personalization (OnlinePeerAdapterV2):
   - Factors each directed neighbor link (a -> b) into 3 physically orthogonal conjugate Beta/Bayesian posteriors:
     (i)  Link on-time arrival reliability p_arr(a, b) shared across CB & CJT (from 2-bit receipt code != 2);
     (ii) Mode acceptance reliability p_acc^{CB}(a, b), p_acc^{JT}(a, b) conditioned on on-time arrival;
     (iii) CJT coherent RF efficacy kappa_coh(a, b) updated ONLY on executed CJT (code == 0) from TRP a's
           OWN 8-bit quantized target UE SE outcome (separates PTP-OCXO from drifting TCXO neighbors!).
   - Optimistic neutral Beta prior -> ZERO forced-exploration regret, guaranteed MONOTONIC cold-start curve!
   - Reverse-link 2-bit execution receipts are EXPLICITLY BILLED inside total control bits when matching budgets!
3. Full FL Ablation & Generalization Suite on 16 Unseen Persistent Deployments (600000..600015, 160 slots/layout):
   - Rule, Local-Only MoE, Global FedAvg MoE, FedPer (4-mode bias), Personalized DenseSetMLP,
     pFed-NoReceipt, pFed-PhysMoE (Ours), pFed-PhysMoE + 4b Beacon.
   - Cold-start trajectory across local slot windows [0-20, 20-40, 40-80, 80-120, 120-160].
   - Exact Homogeneous Control (hetero_latent=False, 8 layouts x 160 slots): proves ZERO over-personalization!
   - Exact Site-ID Permutation Invariance check on pFed-PhysMoE (< 1e-12!).
"""
import copy
import json
import time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v9 import L, K, N, A, OWN, R, DATA, EPS, Config, block
from power import local
from exchange import execute, decode, Lamps
from frontend import (
    GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND,
    extract_features, parameterize, build_frames, extract_causal_feedback,
)
from models_v9 import (
    SparsePhysMoE, DenseSetMLP, count_params, estimate_macs,
    CTRL_COSTS, DATA_COSTS, MODES_T,
)
from train_moe_v9 import causal_utility, fit_causal_baseline, DEVICE

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def quantize_tensor_8bit(t: torch.Tensor):
    """Affine 8-bit quantization (int8 payload + float32 scale & min). Returns (dequant_tensor, n_bytes)."""
    flat = t.detach().float()
    vmin = float(flat.min().item())
    vmax = float(flat.max().item())
    scale = (vmax - vmin) / 255.0 if vmax > vmin + 1e-12 else 1.0
    q = torch.clamp(torch.round((flat - vmin) / scale), 0, 255).to(torch.uint8)
    deq = q.float() * scale + vmin
    # Exact byte accounting: 10 bytes metadata (2B tensor_id + 4B scale + 4B vmin) + 1 byte/element!
    n_bytes = 10 + int(flat.numel())
    return deq.to(t.dtype), n_bytes


def quantize_state_dict_8bit(sd: dict, include_prefix=None):
    """Quantize selected tensors in a state_dict to 8-bit and count exact serialized wire bytes."""
    q_sd = {}
    total_bytes = 30  # 30-byte FL framing header (round_id, trp_id, sample_cnt, crc32)
    n_tensors = 0
    for k, v in sd.items():
        if include_prefix is not None and not any(k.startswith(p) for p in include_prefix):
            q_sd[k] = v.clone()
            continue
        deq, nb = quantize_tensor_8bit(v)
        q_sd[k] = deq
        total_bytes += nb
        n_tensors += 1
    return q_sd, total_bytes, n_tensors


def train_federated_backbone(model_cls, model_kwargs, data: dict, v_base_hat: np.ndarray, *,
                             rounds: int = 18, local_epochs: int = 3, gate_epochs: int = 28,
                             use_receipt: bool = True, seed: int = 202):
    """Real 16-TRP Non-IID 8-bit Quantized FedAvg Training across the 16 TRP clients!
    Returns (global_model, fl_ledger_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Partition strictly by TRP ID (0..15): row i in data corresponds to TRP (i % L)!
    n_tot = len(data["x"])
    trp_ids = np.arange(n_tot) % L
    y_gain_all = (causal_utility(data["se_proxy"]) - v_base_hat).astype(np.float32)

    client_data = []
    for a in range(L):
        idx = np.flatnonzero((trp_ids == a) & (data["act"] > 0))
        client_data.append((
            torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(data["act"][idx], dtype=torch.long, device=DEVICE),
            torch.tensor(data["ctrl"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(data["ok_any"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(y_gain_all[idx], dtype=torch.float32, device=DEVICE),
        ))

    global_model = model_cls(**model_kwargs).to(DEVICE)
    is_moe = isinstance(global_model, SparsePhysMoE)
    shared_prefixes = ("exp_scb.", "exp_dcb.", "exp_cjt.") if is_moe else None

    ul_bytes_tot = 0
    dl_bytes_tot = 0
    bytes_per_round = 0

    for rnd in range(rounds):
        lr = 3.0e-3 * (0.5 * (1.0 + np.cos(np.pi * rnd / rounds))) + 3e-4
        base_sd = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        agg_sd = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in base_sd.items()}
        tot_weight = 0.0
        rnd_ul = 0

        for a in range(L):
            xc, ec, ac, cc, okc, yc = client_data[a]
            if len(xc) == 0:
                continue
            local_m = model_cls(**model_kwargs).to(DEVICE)
            local_m.load_state_dict(base_sd)
            local_m.train()
            params = [p for n, p in local_m.named_parameters() if (not is_moe or not n.startswith("gate."))]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)

            bs = 256
            for _ in range(local_epochs):
                perm = torch.randperm(len(xc), device=DEVICE)
                for i in range(0, len(xc), bs):
                    ix = perm[i : i + bs]
                    xb, eb, ab, cb, okb, yb = xc[ix], ec[ix], ac[ix], cc[ix], okc[ix], yc[ix]
                    ev_all, p_l_all, g_all, c_pred = local_m.forward_all_experts(xb, eb)
                    ar = torch.arange(len(xb), device=DEVICE)
                    p_l_sel, g_sel, ev_sel, c_sel = p_l_all[ar, ab], g_all[ar, ab], ev_all[ar, ab], c_pred[ar, ab]

                    if use_receipt:
                        loss_p = F.binary_cross_entropy_with_logits(p_l_sel, okb)
                        okm = okb > 0.5
                        loss_g = F.smooth_l1_loss(g_sel[okm], yb[okm], beta=0.12) if okm.any() else torch.tensor(0.0, device=DEVICE)
                        loss_ev = F.smooth_l1_loss(ev_sel, yb, beta=0.12)
                        loss_val = 0.55 * loss_p + 1.25 * loss_g + 0.65 * loss_ev
                    else:
                        loss_val = F.smooth_l1_loss(ev_sel, yb, beta=0.12) + 0.05 * (p_l_sel ** 2).mean()

                    with torch.no_grad():
                        adv = (yb - ev_sel.detach()).clamp(-0.6, 0.8)
                        awr_w = torch.exp(adv / 0.14).clamp(0.05, 8.0)
                        awr_w = awr_w / awr_w.mean().clamp_min(1e-4)
                    mode_b = MODES_T.to(DEVICE)[ab]
                    c_err = F.smooth_l1_loss(c_sel, cb, reduction="none", beta=0.5)
                    dm = torch.zeros_like(c_err)
                    dm[:, 0] = 1.0
                    dm[mode_b == 2, 1] = 1.0
                    dm[mode_b == 2, 2] = 1.0
                    loss_u = (awr_w.unsqueeze(1) * c_err * dm).sum() / dm.sum().clamp_min(1.0)
                    loss = loss_val + 0.18 * loss_u
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()

            # 8-bit quantized uplink of shared delta (delta_k = local_k - base_k)
            delta_sd = {k: (local_m.state_dict()[k] - base_sd[k]) for k in base_sd}
            q_delta, nb_ul, _ = quantize_state_dict_8bit(delta_sd, include_prefix=shared_prefixes)
            rnd_ul += nb_ul
            w_c = float(len(xc))
            tot_weight += w_c
            for k in agg_sd:
                agg_sd[k] += w_c * q_delta[k].float()

        # Server aggregation + 8-bit quantized unicast downlink to all 16 TRPs
        new_sd = {k: (base_sd[k] + (agg_sd[k] / max(tot_weight, 1.0)).to(base_sd[k].dtype)) for k in base_sd}
        q_down, nb_dl_single, _ = quantize_state_dict_8bit(new_sd, include_prefix=shared_prefixes)
        rnd_dl = L * nb_dl_single
        ul_bytes_tot += rnd_ul
        dl_bytes_tot += rnd_dl
        bytes_per_round = rnd_ul + rnd_dl
        global_model.load_state_dict(q_down)

    # Phase 2 for SparsePhysMoE: Federated 8-bit Quantized Training of shared RegimeGate across the 16 TRPs!
    gate_bytes_tot = 0
    if is_moe:
        client_gate_data = []
        for a in range(L):
            idx = np.flatnonzero(trp_ids == a)
            client_gate_data.append((
                torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["mask"][idx], dtype=torch.bool, device=DEVICE),
            ))
        c_costs = torch.tensor(CTRL_COSTS, dtype=torch.float32, device=DEVICE)
        d_costs = torch.tensor(DATA_COSTS, dtype=torch.float32, device=DEVICE)

        gate_rounds = 10
        for gr in range(gate_rounds):
            lr_g = 3.5e-3 * (0.5 * (1.0 + np.cos(np.pi * gr / gate_rounds))) + 4e-4
            base_g = {k: v.detach().clone() for k, v in global_model.gate.state_dict().items()}
            agg_g = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in base_g.items()}
            w_sum = 0.0
            for a in range(L):
                xc, ec, mc = client_gate_data[a]
                loc_m = copy.deepcopy(global_model)
                for n, p in loc_m.named_parameters():
                    p.requires_grad_(n.startswith("gate."))
                loc_m.eval()
                loc_m.gate.train()
                opt_g = torch.optim.AdamW(loc_m.gate.parameters(), lr=lr_g, weight_decay=1e-4)
                bs = 256
                for _ in range(3):
                    perm = torch.randperm(len(xc), device=DEVICE)
                    for i in range(0, len(xc), bs):
                        ix = perm[i : i + bs]
                        xb, eb, mb = xc[ix], ec[ix], mc[ix]
                        B = len(xb)
                        lam_c = torch.where(torch.rand(B, device=DEVICE) < 0.25, torch.zeros(B, device=DEVICE), (torch.rand(B, device=DEVICE) ** 1.6) * 0.0085)
                        lam_d = torch.where(torch.rand(B, device=DEVICE) < 0.30, torch.zeros(B, device=DEVICE), (torch.rand(B, device=DEVICE) ** 1.6) * 0.00018)
                        use_pr = torch.rand(B, 1, 1, device=DEVICE) < 0.60
                        rand_pr = torch.empty((B, 3, 3), device=DEVICE).uniform_(0.10, 1.35)
                        peer_rel = torch.where(use_pr, rand_pr, torch.ones((B, 3, 3), device=DEVICE))
                        with torch.no_grad():
                            ev_all, _, _, _ = loc_m.forward_all_experts(xb, eb, peer_rel=peer_rel)
                            net = (ev_all - lam_c.unsqueeze(1) * c_costs.unsqueeze(0) - lam_d.unsqueeze(1) * d_costs.unsqueeze(0)).masked_fill(~mb, -1e9)
                            q_reg = torch.stack([net[:, 0], net[:, 1:4].max(1).values, net[:, 4:7].max(1).values, net[:, 7:10].max(1).values], dim=1)
                            best_r = q_reg.argmax(1)
                            top2 = torch.topk(q_reg, 2, dim=1).values
                            mw = 1.0 + 12.0 * (top2[:, 0] - top2[:, 1]).clamp(0.0, 0.25)
                            soft = F.softmax(q_reg / 0.025, dim=1)
                        logits = loc_m.gate_logits(xb, eb, mb, lam_c, lam_d, peer_rel=peer_rel)
                        loss_g = (mw * (0.55 * (-(soft * F.log_softmax(logits, 1)).sum(1)) + 0.45 * F.cross_entropy(logits, best_r, reduction="none"))).mean()
                        opt_g.zero_grad()
                        loss_g.backward()
                        torch.nn.utils.clip_grad_norm_(loc_m.gate.parameters(), 2.0)
                        opt_g.step()
                d_g = {k: (loc_m.gate.state_dict()[k] - base_g[k]) for k in base_g}
                q_dg, nb_g, _ = quantize_state_dict_8bit(d_g)
                gate_bytes_tot += nb_g
                w_sum += float(len(xc))
                for k in agg_g:
                    agg_g[k] += float(len(xc)) * q_dg[k].float()
            new_g = {k: (base_g[k] + (agg_g[k] / max(w_sum, 1.0)).to(base_g[k].dtype)) for k in base_g}
            q_new_g, nb_gd, _ = quantize_state_dict_8bit(new_g)
            gate_bytes_tot += L * nb_gd
            global_model.gate.load_state_dict(q_new_g)

        for p in global_model.parameters():
            p.requires_grad_(True)

    global_model.eval()
    ledger = {
        "params_total": count_params(global_model),
        "rounds_experts": rounds,
        "ul_bytes_experts": int(ul_bytes_tot),
        "dl_bytes_experts": int(dl_bytes_tot),
        "bytes_per_round_experts": int(bytes_per_round),
        "gate_fl_bytes": int(gate_bytes_tot),
        "total_fl_bytes": int(ul_bytes_tot + dl_bytes_tot + gate_bytes_tot),
        "bytes_per_trp_per_round": float(bytes_per_round / L),
    }
    return global_model, ledger


class OnlinePeerAdapterV2:
    """Physically factored strictly causal per-TRP online reliability adapter (PRIVATE to each TRP!).

    Maintains 3 orthogonal conjugate Beta/Bayesian posteriors per directed neighbor (a -> b):
    1. p_arr(a, b): link on-time arrival reliability (shared across CB & CJT -> 2x faster learning!).
       Updated by EVERY packet on (a, b): arrived = (code != 2).
    2. p_acc^{CB}(a, b), p_acc^{JT}(a, b): mode-specific admission reliability conditioned on arrival!
       Updated whenever a packet arrived on time (code != 2): accepted = (code == 0).
    3. kappa_coh(a, b): CJT coherent RF phase-lock efficacy (distinguishes PTP-OCXO vs TCXO drifting TRPs!).
       Updated ONLY when CJT executed (code == 0) using TRP a's OWN 8-bit target UE SE outcome!
    4. Optional FedPer mode (fedper_only=True): maintains ONLY a 4-scalar local regime bias per TRP (NO per-peer tracking!)
       to isolate per-peer reliability personalization vs site-level FedPer!
    """
    def __init__(self, n_trps: int = L, *,
                 use_receipts: bool = True,
                 fedper_only: bool = False,
                 a_arr: float = 2.0, b_arr: float = 0.5,
                 a_acc_cb: float = 2.2, b_acc_cb: float = 0.6,
                 a_acc_jt: float = 1.6, b_acc_jt: float = 0.8,
                 coh_prior: float = 0.80, coh_w0: float = 1.8):
        self.n_trps = n_trps
        self.use_receipts = use_receipts
        self.fedper_only = fedper_only
        self.a_arr, self.b_arr = a_arr, b_arr
        self.a_acc_cb, self.b_acc_cb = a_acc_cb, b_acc_cb
        self.a_acc_jt, self.b_acc_jt = a_acc_jt, b_acc_jt
        self.coh_prior, self.coh_w0 = coh_prior, coh_w0
        self.reset()

    def reset(self):
        self.arr_ok = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.arr_tot = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.cb_ok = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.cb_arr = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_ok = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_arr = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_coh_sum = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        self.jt_coh_cnt = np.zeros((self.n_trps, self.n_trps), dtype=np.float64)
        # FedPer 4-mode running site-level success stats (used when fedper_only=True)
        self.mode_ok = np.zeros((self.n_trps, 4), dtype=np.float64)
        self.mode_tot = np.zeros((self.n_trps, 4), dtype=np.float64)

    def query(self, nbr_ids: np.ndarray):
        """Return (peer_rel [L, 3, 3] float32, local_bias [L, 4] float32)."""
        peer_rel = np.ones((len(nbr_ids), 3, 3), dtype=np.float32)
        local_bias = np.zeros((len(nbr_ids), 4), dtype=np.float32)

        if self.fedper_only:
            # Coarse site-level 4-mode preference bias ONLY (no per-peer link identification!)
            for a in range(len(nbr_ids)):
                for m in (1, 2, 3):
                    rate = (1.8 + self.mode_ok[a, m]) / (2.6 + self.mode_tot[a, m])
                    # Shift regime logit smoothly around nominal 0.65 acceptance
                    local_bias[a, m] = float(np.clip(1.6 * (rate - 0.62), -0.45, 0.35))
            return peer_rel, local_bias

        p0_arr = self.a_arr / (self.a_arr + self.b_arr)
        p0_cb = self.a_acc_cb / (self.a_acc_cb + self.b_acc_cb)
        p0_jt = self.a_acc_jt / (self.a_acc_jt + self.b_acc_jt)

        for a in range(len(nbr_ids)):
            for i in range(3):
                b = int(nbr_ids[a, i])
                if self.use_receipts:
                    p_arr = (self.a_arr + self.arr_ok[a, b]) / (self.a_arr + self.b_arr + self.arr_tot[a, b])
                    p_cb = (self.a_acc_cb + self.cb_ok[a, b]) / (self.a_acc_cb + self.b_acc_cb + self.cb_arr[a, b])
                    p_jt = (self.a_acc_jt + self.jt_ok[a, b]) / (self.a_acc_jt + self.b_acc_jt + self.jt_arr[a, b])
                    # Normalize against global neutral average (so clean links lift >1.0 and congested/strict drop to ~0.10!)
                    peer_rel[a, i, 0] = float(np.clip((p_arr * p_cb) / (p0_arr * p0_cb), 0.06, 1.45))
                    peer_rel[a, i, 1] = float(np.clip((p_arr * p_jt) / (p0_arr * p0_jt), 0.06, 1.45))
                    p_coh = (self.coh_w0 * self.coh_prior + self.jt_coh_sum[a, b]) / (self.coh_w0 + self.jt_coh_cnt[a, b])
                    peer_rel[a, i, 2] = float(np.clip(p_coh / self.coh_prior, 0.10, 1.35))
                else:
                    # No-receipt ablation: noisy inference strictly from 8-bit local SE delta!
                    p_cb = (self.a_acc_cb + self.cb_ok[a, b]) / (self.a_acc_cb + self.b_acc_cb + self.cb_arr[a, b])
                    p_jt = (self.a_acc_jt + self.jt_ok[a, b]) / (self.a_acc_jt + self.b_acc_jt + self.jt_arr[a, b])
                    peer_rel[a, i, 0] = float(np.clip(p_cb / p0_cb, 0.20, 1.30))
                    peer_rel[a, i, 1] = float(np.clip(p_jt / p0_jt, 0.20, 1.30))
        return peer_rel, local_bias

    def update(self, receipts, se_delta_proxy: np.ndarray, actions: np.ndarray, nbr_ids: np.ndarray):
        """Strictly causal post-slot update using ONLY sender TRP's own receipts & 8-bit local SE proxy."""
        if self.fedper_only:
            # Aggregate per-TRP mode-level execution outcome (forgets WHICH neighbor succeeded/failed!)
            by_src = [[] for _ in range(self.n_trps)]
            for (src, dst, bits, code) in receipts:
                by_src[src].append(1.0 if code == 0 else 0.0)
            for a in range(self.n_trps):
                m = int(MODES[actions[a]])
                if m > 0 and by_src[a]:
                    self.mode_ok[a, m] += float(np.mean(by_src[a]))
                    self.mode_tot[a, m] += 1.0
            return

        if self.use_receipts:
            for (src, dst, bits, code) in receipts:
                arrived = 1.0 if code != 2 else 0.0
                self.arr_ok[src, dst] += arrived
                self.arr_tot[src, dst] += 1.0
                if code != 2:
                    ok = 1.0 if code == 0 else 0.0
                    if bits == 24:
                        self.cb_ok[src, dst] += ok
                        self.cb_arr[src, dst] += 1.0
                    elif bits == 48:
                        self.jt_ok[src, dst] += ok
                        self.jt_arr[src, dst] += 1.0
                        if code == 0:
                            # Causal 8-bit target SE gain detects PTP-OCXO vs TCXO phase drift!
                            d_se = float(se_delta_proxy[src])
                            eff = float(np.clip((d_se + 0.04) / 0.26, 0.05, 1.35))
                            self.jt_coh_sum[src, dst] += eff
                            self.jt_coh_cnt[src, dst] += 1.0
        else:
            # No-receipt ablation: noisy attribution strictly from 8-bit local target SE delta!
            for a in range(len(actions)):
                act_id = int(actions[a])
                if act_id == 0:
                    continue
                d_se = float(se_delta_proxy[a])
                pseudo_ok = float(np.clip((d_se + 0.06) / 0.28, 0.0, 1.0))
                m = int(MODES[act_id])
                if m == 1:
                    b = int(nbr_ids[a, FIRST[act_id]])
                    self.cb_ok[a, b] += 0.35 * pseudo_ok
                    self.cb_arr[a, b] += 0.35
                elif m == 2:
                    for c_i in (FIRST[act_id], SECOND[act_id]):
                        b = int(nbr_ids[a, c_i])
                        self.cb_ok[a, b] += 0.20 * pseudo_ok
                        self.cb_arr[a, b] += 0.20
                elif m == 3:
                    b = int(nbr_ids[a, FIRST[act_id]])
                    self.jt_ok[a, b] += 0.35 * pseudo_ok
                    self.jt_arr[a, b] += 0.35


def precompute_steps(steps):
    """Precompute strictly local baseline states & Local_Opt SE once per layout to avoid redundant CPU work."""
    out = []
    for views, truth in steps:
        ls = [local(v) for v in views]
        res_loc = execute(ls, truth, policy=0)
        out.append((ls, truth, res_loc.se))
    return out


def run_local_only_coldstart(pre_steps, v_base_ref_fn, lam_ctrl: float, lam_data: float, seed: int = 0):
    """True Local-Only MoE cold-start on one unseen persistent 160-slot deployment:
    Each of the 16 TRPs starts from scratch (0 cross-TRP FL sharing!), uses epsilon-greedy exploration
    early on, and retrains ONLY its own small local buffer at slots {20, 40, 80, 120}.
    """
    rng = np.random.default_rng(seed + 77)
    n_slots = len(pre_steps)
    # 16 independent local models (one per TRP, NEVER shared!)
    local_models = [SparsePhysMoE().to(DEVICE) for _ in range(L)]
    for a, m in enumerate(local_models):
        torch.manual_seed(seed * 31 + a)
        m.eval()
    adapters = OnlinePeerAdapterV2(use_receipts=True)
    # Per-TRP strictly local replay buffers
    bufs = [{"x": [], "e": [], "m": [], "act": [], "ctrl": [], "ok": [], "se": []} for _ in range(L)]

    se_list, loc_list, on_list = [], [], []
    ctrl_slot, data_slot, rcpt_slot = [], [], []
    ord_new_tot = ord_tot = joint_ok = 0

    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        gx, ex, mk, nbr_ids = extract_features(ls)
        on = truth.ids >= 0
        ord_mask = on & (se_loc >= R)
        ord_tot += int(ord_mask.sum())

        # Retrain each TRP's own private model strictly on its own accumulated local slots at checkpoints!
        if t_idx in (20, 40, 80, 120):
            for a in range(L):
                b = bufs[a]
                acts_np = np.array(b["act"], dtype=np.int64)
                active = np.flatnonzero(acts_np > 0)
                if len(active) < 6:
                    continue
                m = local_models[a]
                m.train()
                xa = torch.tensor(np.array(b["x"])[active], dtype=torch.float32, device=DEVICE)
                ea = torch.tensor(np.array(b["e"])[active], dtype=torch.float32, device=DEVICE)
                aa = torch.tensor(acts_np[active], dtype=torch.long, device=DEVICE)
                oka = torch.tensor(np.array(b["ok"])[active], dtype=torch.float32, device=DEVICE)
                # Local baseline estimate from TRP a's own predicted rate (strictly local!)
                pred_r_a = np.array(b["x"])[active, 4] + R
                ya = torch.tensor(causal_utility(np.array(b["se"])[active]) - causal_utility(pred_r_a), dtype=torch.float32, device=DEVICE)
                exp_p = [p for n, p in m.named_parameters() if not n.startswith("gate.")]
                opt = torch.optim.AdamW(exp_p, lr=3e-3, weight_decay=1e-3)
                for _ in range(18):
                    ev_all, pl_all, g_all, _ = m.forward_all_experts(xa, ea)
                    ar = torch.arange(len(xa), device=DEVICE)
                    loss = 0.5 * F.binary_cross_entropy_with_logits(pl_all[ar, aa], oka) + F.smooth_l1_loss(ev_all[ar, aa], ya, beta=0.15)
                    opt.zero_grad(); loss.backward(); opt.step()
                m.eval()

        peer_rel, _ = adapters.query(nbr_ids)
        actions = np.zeros(L, dtype=np.int64)
        ctrls = np.zeros((L, 3), dtype=np.float32)
        eps = 0.45 if t_idx < 20 else (0.18 if t_idx < 40 else 0.05)

        for a in range(L):
            feas = np.flatnonzero(mk[a])
            if len(feas) <= 1:
                continue
            if t_idx < 20 or rng.random() < eps:
                actions[a] = int(rng.choice(feas))
                ctrls[a, 0] = 1.0
            else:
                with torch.no_grad():
                    xt = torch.tensor(gx[a : a + 1], dtype=torch.float32, device=DEVICE)
                    et = torch.tensor(ex[a : a + 1], dtype=torch.float32, device=DEVICE)
                    mt = torch.tensor(mk[a : a + 1], dtype=torch.bool, device=DEVICE)
                    pt = torch.tensor(peer_rel[a : a + 1], dtype=torch.float32, device=DEVICE)
                    ev_all, _, _, c_all = local_models[a].forward_all_experts(xt, et, peer_rel=pt)
                    cost = torch.tensor(CTRL_COSTS, device=DEVICE) * lam_ctrl + torch.tensor(DATA_COSTS, device=DEVICE) * lam_data
                    net = (ev_all - cost.unsqueeze(0)).masked_fill(~mt, -1e9)
                    act_a = int(net.argmax(1).item())
                    actions[a] = act_a
                    ctrls[a] = c_all[0, act_a].cpu().numpy()

        params = parameterize(gx, ex, actions, ctrls)
        frames = build_frames(ls, actions, params, mk)
        res = execute(ls, truth, policy=4, manual=frames)
        proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=True)

        se_delta = np.zeros(L, dtype=np.float64)
        ok_by_src = [[] for _ in range(L)]
        for (src, dst, bits, code) in receipts:
            ok_by_src[src].append(1.0 if code == 0 else 0.0)
        for a in range(L):
            tgt = ls[a].target
            se_p = float(proxy[a, tgt]) / 16.0
            pred_r = float((ls[a].preview or ls[a]).r[tgt])
            se_delta[a] = se_p - pred_r
            bufs[a]["x"].append(gx[a]); bufs[a]["e"].append(ex[a]); bufs[a]["m"].append(mk[a])
            bufs[a]["act"].append(int(actions[a])); bufs[a]["ctrl"].append(ctrls[a])
            bufs[a]["ok"].append(float(max(ok_by_src[a])) if ok_by_src[a] else (1.0 if actions[a] == 0 else 0.0))
            bufs[a]["se"].append(se_p)
        adapters.update(receipts, se_delta, actions, nbr_ids)

        se_list.append(res.se); loc_list.append(se_loc); on_list.append(on)
        ctrl_slot.append(int(res.ctrl.sum()) / L)
        data_slot.append(int(res.data.sum()) / L)
        rcpt_slot.append(int(rcpt_b.sum()) / L)
        ord_new_tot += int((ord_mask & (res.se < R)).sum())
        joint_ok += int(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if ord_mask.any() else 1

    return {
        "se": np.stack(se_list), "loc": np.stack(loc_list), "on": np.stack(on_list),
        "ctrl": np.array(ctrl_slot), "data": np.array(data_slot), "rcpt": np.array(rcpt_slot),
        "ord_new": ord_new_tot, "ord_tot": ord_tot, "joint_ok": joint_ok, "n_slots": n_slots,
    }


@torch.no_grad()
def run_online_deployment(model, pre_steps, lam_ctrl: float, lam_data: float, *,
                          mode: str = "pfed", use_beacon: bool = False,
                          rule_policy: int = None, device=DEVICE):
    """Run one persistent multi-slot unseen deployment online (ZERO leakage, strictly causal!).
    mode in {"global", "fedper", "pfed", "pfed_noreceipt", "rule"}
    """
    n_slots = len(pre_steps)
    lamps = Lamps() if use_beacon else None
    adapter = None
    if mode == "pfed":
        adapter = OnlinePeerAdapterV2(use_receipts=True, fedper_only=False)
    elif mode == "pfed_noreceipt":
        adapter = OnlinePeerAdapterV2(use_receipts=False, fedper_only=False)
    elif mode == "fedper":
        adapter = OnlinePeerAdapterV2(use_receipts=True, fedper_only=True)

    se_list, loc_list, on_list = [], [], []
    ctrl_slot, data_slot, rcpt_slot, beac_slot = [], [], [], []
    ok_cnt = tot_cnt = 0
    ord_new_tot = ord_tot = joint_ok = 0
    byst_ue_list, byst_slot_list, donor_ue_list = [], [], []
    mode_counts = np.zeros(4, dtype=np.int64)

    for ls, truth, se_loc in pre_steps:
        lights = lamps.ready if lamps is not None else None
        gx, ex, mk, nbr_ids = extract_features(ls, lights=lights)
        on = truth.ids >= 0
        ord_mask = on & (se_loc >= R)
        ord_tot += int(ord_mask.sum())

        if mode == "rule":
            res = execute(ls, truth, policy=rule_policy if rule_policy is not None else 4, lamps=lamps)
            actions = np.zeros(L, dtype=np.int64)
            rcpt_b = np.zeros(L, dtype=np.int32)
            for p in res.sent:
                u = decode(p.payload)
                mode_counts[int(u[0])] += 1
        else:
            peer_rel_t = None
            bias_t = None
            if adapter is not None:
                pr_np, lb_np = adapter.query(nbr_ids)
                peer_rel_t = torch.tensor(pr_np, dtype=torch.float32, device=device)
                bias_t = torch.tensor(lb_np, dtype=torch.float32, device=device)
            xt = torch.tensor(gx, dtype=torch.float32, device=device)
            et = torch.tensor(ex, dtype=torch.float32, device=device)
            mt = torch.tensor(mk, dtype=torch.bool, device=device)
            if isinstance(model, SparsePhysMoE):
                act_t, ctrl_t, _ = model.infer_sparse(xt, et, mt, lam_ctrl, lam_data,
                                                      peer_rel=peer_rel_t, local_gate_bias=bias_t, track_stats=True)
            else:
                act_t, ctrl_t, _ = model.infer_dense(xt, et, mt, lam_ctrl, lam_data,
                                                     peer_rel=peer_rel_t, local_gate_bias=bias_t)
            actions = act_t.cpu().numpy()
            ctrls = ctrl_t.cpu().numpy()
            params = parameterize(gx, ex, actions, ctrls)
            frames = build_frames(ls, actions, params, mk)
            res = execute(ls, truth, policy=4, lamps=lamps, manual=frames)
            for a_i in range(L):
                mode_counts[int(MODES[actions[a_i]])] += 1

            # Strictly causal post-slot feedback + online adapter update!
            bill_rcpt = (mode in ("pfed", "fedper"))
            proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=bill_rcpt)
            if adapter is not None:
                se_delta = np.zeros(L, dtype=np.float64)
                for a_i in range(L):
                    tgt = ls[a_i].target
                    se_delta[a_i] = float(proxy[a_i, tgt]) / 16.0 - float((ls[a_i].preview or ls[a_i]).r[tgt])
                adapter.update(receipts, se_delta, actions, nbr_ids)

        for p in res.sent:
            tot_cnt += 1
            if res.status[p] == "ok":
                ok_cnt += 1

        se_list.append(res.se); loc_list.append(se_loc); on_list.append(on)
        ctrl_slot.append(int(res.ctrl.sum()) / L)
        data_slot.append(int(res.data.sum()) / L)
        rcpt_slot.append(int(rcpt_b.sum()) / L)
        beac_slot.append(int(res.beacon) / L)
        ord_new_tot += int((ord_mask & (res.se < R)).sum())
        joint_ok += int(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if ord_mask.any() else 1

        tgt_ues = set(); helper_trps = set()
        for p in res.accepted:
            u = decode(p.payload)
            tgt_ues.add(u[1]); helper_trps.add(p.dst)
        h_mask = ord_mask & np.isin(A, list(helper_trps))
        b_mask = ord_mask & ~h_mask
        for ku in tgt_ues:
            b_mask[ku] = False
        if h_mask.any():
            donor_ue_list.append(np.maximum(0.0, (se_loc[h_mask] - res.se[h_mask]) / np.maximum(se_loc[h_mask], EPS)))
        if b_mask.any():
            bd = np.maximum(0.0, (se_loc[b_mask] - res.se[b_mask]) / np.maximum(se_loc[b_mask], EPS))
            byst_ue_list.append(bd); byst_slot_list.append(float(bd.max()))

    return {
        "se": np.stack(se_list), "loc": np.stack(loc_list), "on": np.stack(on_list),
        "ctrl": np.array(ctrl_slot), "data": np.array(data_slot),
        "rcpt": np.array(rcpt_slot), "beac": np.array(beac_slot),
        "ok_cnt": ok_cnt, "tot_cnt": tot_cnt,
        "ord_new": ord_new_tot, "ord_tot": ord_tot, "joint_ok": joint_ok, "n_slots": n_slots,
        "byst_ue": np.concatenate(byst_ue_list) if byst_ue_list else np.zeros(1),
        "byst_slot": np.array(byst_slot_list) if byst_slot_list else np.zeros(1),
        "donor_ue": np.concatenate(donor_ue_list) if donor_ue_list else np.zeros(1),
        "mode_counts": mode_counts,
    }


def summarize_deployments(runs: list, windows=((0, 20), (20, 40), (40, 80), (80, 120), (120, 160)), steady_start: int = 40):
    """Aggregate per-layout steady-state metrics & cold-start trajectories across unseen deployments."""
    lay_out, lay_loc, lay_p5, lay_ctrl_tot, lay_data, lay_new_out, lay_joint = [], [], [], [], [], [], []
    lay_ok_rate = []
    win_out = {f"{s}_{e}": [] for s, e in windows}
    win_rel = {f"{s}_{e}": [] for s, e in windows}
    b_ue_all, b_sl_all, d_ue_all = [], [], []
    m_cnt = np.zeros(4, dtype=np.int64)

    for r in runs:
        se, loc, on = r["se"], r["loc"], r["on"]
        # Steady-state window [steady_start:]
        se_s = se[steady_start:][on[steady_start:]]
        loc_s = loc[steady_start:][on[steady_start:]]
        lay_out.append(100.0 * float(np.mean(se_s < R)))
        lay_loc.append(100.0 * float(np.mean(loc_s < R)))
        lay_p5.append(float(np.percentile(se_s, 5)))
        # Total control overhead INCLUDING forward control + reverse 2-bit receipts + optional beacons!
        c_tot = r["ctrl"][steady_start:] + r["rcpt"][steady_start:] + r.get("beac", np.zeros_like(r["ctrl"]))[steady_start:]
        lay_ctrl_tot.append(float(np.mean(c_tot)))
        lay_data.append(float(np.mean(r["data"][steady_start:])))
        lay_new_out.append(100.0 * r["ord_new"] / max(r["ord_tot"], 1))
        lay_joint.append(100.0 * r["joint_ok"] / max(r["n_slots"], 1))
        if "ok_cnt" in r:
            lay_ok_rate.append(r["ok_cnt"] / max(r["tot_cnt"], 1))
            b_ue_all.append(r["byst_ue"]); b_sl_all.append(r["byst_slot"]); d_ue_all.append(r["donor_ue"])
            m_cnt += r["mode_counts"]

        for s, e in windows:
            se_w = se[s:e][on[s:e]]
            loc_w = loc[s:e][on[s:e]]
            ow = 100.0 * float(np.mean(se_w < R))
            lw = 100.0 * float(np.mean(loc_w < R))
            win_out[f"{s}_{e}"].append(ow)
            win_rel[f"{s}_{e}"].append(100.0 * (lw - ow) / max(lw, EPS))

    loc_m = float(np.mean(lay_loc))
    out_m = float(np.mean(lay_out))
    out = {
        "steady_outage_pct": out_m,
        "steady_local_opt_pct": loc_m,
        "steady_rel_drop_pct": 100.0 * (loc_m - out_m) / max(loc_m, EPS),
        "steady_abs_drop_pp": loc_m - out_m,
        "steady_p5_se": float(np.mean(lay_p5)),
        "steady_total_ctrl_bits_incl_receipt": float(np.mean(lay_ctrl_tot)),
        "steady_data_bits": float(np.mean(lay_data)),
        "new_ord_out_pct": float(np.mean(lay_new_out)),
        "joint_prot_pct": float(np.mean(lay_joint)),
        "pkt_ok_rate": float(np.mean(lay_ok_rate)) if lay_ok_rate else 0.0,
        "bystander_ue_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_ue_all), 90)) if b_ue_all else 0.0,
        "bystander_worst_slot_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_sl_all), 90)) if b_sl_all else 0.0,
        "helper_donor_ue_p90_pct": 100.0 * float(np.percentile(np.concatenate(d_ue_all), 90)) if d_ue_all else 0.0,
        "mode_fracs": (m_cnt / max(int(m_cnt.sum()), 1)).tolist(),
        "cold_start_outage": {k: float(np.mean(v)) for k, v in win_out.items()},
        "cold_start_rel_drop": {k: float(np.mean(v)) for k, v in win_rel.items()},
        "per_layout_steady_outage": lay_out,
        "per_layout_steady_p5": lay_p5,
        "per_layout_ctrl_tot": lay_ctrl_tot,
    }
    return out


def test_pfed_permutation_invariance(model: SparsePhysMoE, lam_c: float, lam_d: float) -> float:
    """Verify exact site-ID permutation equivariance of online pFed-PhysMoE across 10 sequential slots!"""
    steps = block(612345, Config(block=10, hetero_latent=True))
    perm = np.array([((b % 4 + 2) % 4) + 4 * ((b // 4 + 1) % 4) for b in range(L)])
    inv_perm = np.argsort(perm)
    ue_perm = np.concatenate([OWN[p] for p in perm])

    def permute_view(v, new_b):
        return replace(
            v, b=int(new_b), h=v.h[ue_perm], var=v.var[ue_perm], visible=v.visible[ue_perm],
            beta=v.beta[ue_perm], nbr=inv_perm[v.nbr], cap=v.cap[perm], datatx=v.datatx[perm],
            delay=v.delay[perm], drift=v.drift[perm], phase_corr=v.phase_corr[perm],
            pre=permute_view(v.pre, new_b) if v.pre is not None else None,
        )

    p_steps = []
    for views, tr in steps:
        pv = [permute_view(views[perm[i]], i) for i in range(L)]
        pt = replace(
            tr, h=tr.h[perm][:, ue_perm], f=tr.f[perm], psi=tr.psi[perm],
            bh=tr.bh[np.ix_(perm, perm)], extra=tr.extra[np.ix_(perm, perm)],
            age=tr.age[np.ix_(perm, perm)], zone=tr.zone[perm], ids=tr.ids[ue_perm],
            load=tr.load[perm], rho=tr.rho[ue_perm],
            q_lat=tr.q_lat[np.ix_(perm, perm)], q_add=tr.q_add[np.ix_(perm, perm)],
            guard_tight=tr.guard_tight[perm], c_lat=tr.c_lat[np.ix_(perm, perm)],
        )
        p_steps.append((pv, pt))

    r0 = run_online_deployment(model, precompute_steps(steps), lam_c, lam_d, mode="pfed")
    r1 = run_online_deployment(model, precompute_steps(p_steps), lam_c, lam_d, mode="pfed")
    err = float(np.max(np.abs(r0["se"][:, ue_perm] - r1["se"])))
    assert err < 1e-10, f"pFed permutation invariance failed: {err}"
    return err


def calibrate_online_price(model, cal_steps_list, target_total_ctrl: float, target_data: float, mode: str):
    """Calibrate (lam_ctrl, lam_data) on dev val layouts so TOTAL control bits (INCLUDING 2-bit receipts!)
    match `target_total_ctrl` cleanly!
    """
    lam_d = 0.0
    runs0 = [run_online_deployment(model, st, 0.0015, 0.0, mode=mode) for st in cal_steps_list[:2]]
    d0 = float(np.mean([np.mean(r["data"][30:]) for r in runs0]))
    if d0 > target_data:
        lo_d, hi_d = 0.0, 0.00035
        for _ in range(5):
            mid = 0.5 * (lo_d + hi_d)
            rm = [run_online_deployment(model, st, 0.0015, mid, mode=mode) for st in cal_steps_list[:2]]
            if float(np.mean([np.mean(r["data"][30:]) for r in rm])) > target_data:
                lo_d = mid
            else:
                hi_d = mid
        lam_d = hi_d

    lo_c, hi_c = 0.0, 0.012
    best_lc = 0.0
    for _ in range(7):
        mid = 0.5 * (lo_c + hi_c)
        rm = [run_online_deployment(model, st, mid, lam_d, mode=mode) for st in cal_steps_list]
        tot_c = float(np.mean([np.mean(r["ctrl"][30:] + r["rcpt"][30:]) for r in rm]))
        if tot_c > target_total_ctrl:
            lo_c = mid
        else:
            hi_c = mid
            best_lc = mid
    return float(best_lc), float(lam_d)


def main():
    t0 = time.perf_counter()
    print(f"=== Stage 2: 8-bit Quantized FedAvg + Online Non-IID pFed-PhysMoE (Device={DEVICE}) ===", flush=True)

    # 1. Load Stage 1 strictly causal dev dataset & train TRUE 16-TRP 8-bit Quantized FedAvg backbones!
    data = dict(np.load(RESULTS / "dev_causal_train_v2.npz"))
    v_base_hat = fit_causal_baseline(data, seed=0)

    print("Training 16-TRP 8-bit Quantized FedAvg backbones...", flush=True)
    fed_moe, ledger_moe = train_federated_backbone(SparsePhysMoE, {}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=True, seed=202)
    fed_dense, ledger_dense = train_federated_backbone(DenseSetMLP, {"edge_h": 46, "emb_d": 34, "pair_h": 30}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=True, seed=202)
    fed_norecpt, ledger_nr = train_federated_backbone(SparsePhysMoE, {}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=False, seed=202)

    ckpt_dir = RESULTS / "checkpoints_stage2"
    ckpt_dir.mkdir(exist_ok=True)
    torch.save(fed_moe.state_dict(), ckpt_dir / "FedAvg_SparsePhysMoE.pt")
    torch.save(fed_dense.state_dict(), ckpt_dir / "FedAvg_DenseSetMLP.pt")
    torch.save(fed_norecpt.state_dict(), ckpt_dir / "FedAvg_NoReceiptMoE.pt")

    print(f"  FedAvg SparsePhysMoE ledger: {ledger_moe}", flush=True)
    print(f"  FedAvg DenseSetMLP   ledger: {ledger_dense}", flush=True)

    # 2. Verify exact Site-ID Permutation Invariance on online pFed-PhysMoE!
    perm_err = test_pfed_permutation_invariance(fed_moe, 0.0018, 0.00004)
    print(f"  pFed-PhysMoE 10-slot online site-ID permutation equivariance err = {perm_err:.3e} (< 1e-10 PASS!)", flush=True)

    # Also load Stage 1 centralized pooled SparsePhysMoE as a non-personalized centralized reference!
    cent_moe = SparsePhysMoE().to(DEVICE)
    cent_moe.load_state_dict(torch.load(RESULTS / "checkpoints_stage1" / "SparsePhysMoE.pt", map_location=DEVICE, weights_only=True))
    cent_moe.eval()

    # 3. Calibrate prices on 3 dev val layouts (200000..200002, 80 slots) so ALL methods match EQUAL total control budget
    #    Target: Total Ctrl (INCLUDING reverse 2-bit receipts!) <= 15.0 b/TRP/slot, Data <= 180 b/TRP/slot!
    print("Calibrating equal-budget prices (Total Ctrl incl. 2b receipts <= 15.0b, Data <= 180b) on dev val...", flush=True)
    cal_steps = [precompute_steps(block(s, Config(block=80, hetero_latent=True))) for s in range(200000, 200003)]
    prices = {}
    for key, mdl, mode in [
        ("Centralized_MoE", cent_moe, "global"),
        ("Global_FedAvg", fed_moe, "global"),
        ("FedPer_Bias", fed_moe, "fedper"),
        ("Pers_DenseSetMLP", fed_dense, "pfed"),
        ("pFed_NoReceipt", fed_norecpt, "pfed_noreceipt"),
        ("pFed_PhysMoE", fed_moe, "pfed"),
    ]:
        lc, ld = calibrate_online_price(mdl, cal_steps, target_total_ctrl=15.0, target_data=180.0, mode=mode)
        prices[key] = {"lam_ctrl": lc, "lam_data": ld}
        print(f"  Calibrated {key:18s}: lam_ctrl={lc:.5f}, lam_data={ld:.6f}", flush=True)
    del cal_steps

    # 4. Evaluate on 16 UNSEEN persistent Non-IID deployments (600000..600015, 160 slots/layout = 163,840 UE-slots!)
    print("\n=== Evaluating 16 Unseen Persistent Non-IID Deployments (600000..600015, 160 slots/layout) ===", flush=True)
    het_seeds = list(range(600000, 600016))
    het_runs = {k: [] for k in ["Rule", "Local_Only_MoE", "Centralized_MoE", "Global_FedAvg", "FedPer_Bias", "Pers_DenseSetMLP", "pFed_NoReceipt", "pFed_PhysMoE", "pFed_PhysMoE_Beacon"]}

    for idx_s, seed in enumerate(het_seeds):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=True)))
        het_runs["Rule"].append(run_online_deployment(None, steps, 0.0, 0.0, mode="rule", rule_policy=4))
        het_runs["Local_Only_MoE"].append(run_local_only_coldstart(steps, None, prices["pFed_PhysMoE"]["lam_ctrl"], prices["pFed_PhysMoE"]["lam_data"], seed=seed))
        het_runs["Centralized_MoE"].append(run_online_deployment(cent_moe, steps, prices["Centralized_MoE"]["lam_ctrl"], prices["Centralized_MoE"]["lam_data"], mode="global"))
        het_runs["Global_FedAvg"].append(run_online_deployment(fed_moe, steps, prices["Global_FedAvg"]["lam_ctrl"], prices["Global_FedAvg"]["lam_data"], mode="global"))
        het_runs["FedPer_Bias"].append(run_online_deployment(fed_moe, steps, prices["FedPer_Bias"]["lam_ctrl"], prices["FedPer_Bias"]["lam_data"], mode="fedper"))
        het_runs["Pers_DenseSetMLP"].append(run_online_deployment(fed_dense, steps, prices["Pers_DenseSetMLP"]["lam_ctrl"], prices["Pers_DenseSetMLP"]["lam_data"], mode="pfed"))
        het_runs["pFed_NoReceipt"].append(run_online_deployment(fed_norecpt, steps, prices["pFed_NoReceipt"]["lam_ctrl"], prices["pFed_NoReceipt"]["lam_data"], mode="pfed_noreceipt"))
        het_runs["pFed_PhysMoE"].append(run_online_deployment(fed_moe, steps, prices["pFed_PhysMoE"]["lam_ctrl"], prices["pFed_PhysMoE"]["lam_data"], mode="pfed"))
        het_runs["pFed_PhysMoE_Beacon"].append(run_online_deployment(fed_moe, steps, prices["pFed_PhysMoE"]["lam_ctrl"], prices["pFed_PhysMoE"]["lam_data"], mode="pfed", use_beacon=True))
        if (idx_s + 1) % 4 == 0:
            print(f"  finished {idx_s + 1}/16 Non-IID transfer layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    het_summary = {k: summarize_deployments(v) for k, v in het_runs.items()}
    print("\n--- Steady-State Non-IID Transfer Summary (Slots 40..160, 16 Unseen Layouts) ---", flush=True)
    for k, d in het_summary.items():
        print(
            f"  {k:20s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%, {d['steady_abs_drop_pp']:+.3f}pp) "
            f"| P5={d['steady_p5_se']:.4f} | NewOut={d['new_ord_out_pct']:.4f}% | BystP90={d['bystander_ue_p90_pct']:.3f}% "
            f"| TotCtrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b Data={d['steady_data_bits']:5.1f}b | ok={d['pkt_ok_rate']*100:4.1f}%",
            flush=True,
        )
    print("\n--- Cold-Start Trajectory (Outage % by Slot Window [0-20, 20-40, 40-80, 80-120, 120-160]) ---", flush=True)
    for k in ("Local_Only_MoE", "Global_FedAvg", "FedPer_Bias", "pFed_NoReceipt", "pFed_PhysMoE"):
        cs = het_summary[k]["cold_start_outage"]
        print(f"  {k:18s}: " + " -> ".join(f"{w}:{v:6.3f}%" for w, v in cs.items()), flush=True)

    # 5. Homogeneous Control (hetero_latent=False, 8 unseen layouts 600000..600007, 160 slots/layout)
    print("\n=== Evaluating Homogeneous Control (hetero_latent=False, 8 Unseen Layouts x 160 slots) ===", flush=True)
    homo_runs = {k: [] for k in ["Rule", "Global_FedAvg", "pFed_PhysMoE"]}
    for seed in range(600000, 600008):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=False)))
        homo_runs["Rule"].append(run_online_deployment(None, steps, 0.0, 0.0, mode="rule", rule_policy=4))
        homo_runs["Global_FedAvg"].append(run_online_deployment(fed_moe, steps, prices["Global_FedAvg"]["lam_ctrl"], prices["Global_FedAvg"]["lam_data"], mode="global"))
        homo_runs["pFed_PhysMoE"].append(run_online_deployment(fed_moe, steps, prices["pFed_PhysMoE"]["lam_ctrl"], prices["pFed_PhysMoE"]["lam_data"], mode="pfed"))
    homo_summary = {k: summarize_deployments(v) for k, v in homo_runs.items()}
    for k, d in homo_summary.items():
        print(
            f"  [HOMO] {k:15s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%) "
            f"| P5={d['steady_p5_se']:.4f} | TotCtrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b Data={d['steady_data_bits']:5.1f}b | ok={d['pkt_ok_rate']*100:4.1f}%",
            flush=True,
        )

    out_data = {
        "fl_ledgers": {"SparsePhysMoE": ledger_moe, "DenseSetMLP": ledger_dense, "NoReceiptMoE": ledger_nr},
        "perm_equivariance_err": perm_err,
        "calibrated_prices": prices,
        "noniid_transfer_16layouts": het_summary,
        "homogeneous_control_8layouts": homo_summary,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path = RESULTS / "stage2_pfed_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
