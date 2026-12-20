"""V10-WCL Core Causal Execution, Async Feedback Queues, Decentralized FedAvg & Unified Accounting Engine.

Resolves EVERY P0 & P1 audit finding:
1. True Asynchronous Causal Feedback Queues (`AsyncFeedbackBus`):
   - Arrived 2-bit reverse receipts (code 0=ok, 1=denied) arrive over reverse link (b -> a) at
     `avail_slot = t + 1 + max(1, ceil(truth.bh[b, a] / 0.5))` (>= t + 2, NEVER usable at t + 1!).
   - Timeout / late packets (code 2=late) are declared timed-out at `avail_slot = t + 3` (1.5 ms timeout).
   - 8-bit local UE SE proxy (HARQ/CQI uplink) arrives at `avail_slot = t + 3` (1.5 ms NR k1=3 delay).
2. Optional exponential forgetting factor `gamma` in `OnlinePeerAdapterV3` for non-stationary congestion tracking.
3. 100% Decentralized Local Baseline Fitting (`fit_decentralized_local_baselines`): each TRP fits its OWN
   `LocalBaselineModel_a` strictly on its own local `act == 0` slots (ZERO centralized data pooling!).
4. Full Strong Baseline Suite including `Rule + OnlinePeerAdapterV3` (`run_rule_online`) & `Rule_CB_Only`.
5. Unified Steady-State Accounting Window `[steady_start..n_slots)` for ALL metrics (outage, P5 SE, ok_rate,
   NewOut, Joint, 3-group ordinary UE drops: Helper Donor / Requester Non-Target / Strict External Bystander)
   reporting EXACT active scheduled UE-slots (NEVER conflated with theoretical capacity!).
"""
import copy
import heapq
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v9 import L, K, N, A, OWN, R, DATA, PROC, EPS, Config, block
from power import local
from exchange import execute, decode, choose_rule, request, Lamps
from frontend import (
    GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND,
    extract_features, parameterize, build_frames, extract_causal_feedback,
)
from models_v10 import (
    SparsePhysMoE, DenseSetMLP, SingleUnfold, count_params, estimate_macs,
    CTRL_COSTS, DATA_COSTS, MODES_T,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def causal_utility(se_val: np.ndarray) -> np.ndarray:
    """Low-variance outage-focused smooth threshold-crossing utility strictly from TRP's own 8-bit SE proxy."""
    z = np.clip((se_val - R) / 0.11, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z)) + 0.03 * np.minimum(se_val, R + 0.20)


class LocalBaselineModel(nn.Module):
    """Per-TRP strictly local baseline value regressor V_base_a(x_preview, r_fresh_local)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(GLOBAL_DIM + 2, 32), nn.SiLU(),
            nn.Linear(32, 24), nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_decentralized_local_baselines(data: dict, seed: int = 0) -> np.ndarray:
    """100% DECENTRALIZED baseline fitting: each TRP a in 0..15 fits its OWN LocalBaselineModel_a
    STRICTLY on TRP a's own local `act == 0` samples (ZERO cross-TRP raw data sharing, ZERO FL bytes!).
    """
    n_tot = len(data["x"])
    trp_ids = np.arange(n_tot) % L
    rf = data["fresh_r"]
    rf_feat = np.stack([rf - R, causal_utility(rf)], axis=1).astype(np.float32)
    x_aug = np.concatenate([data["x"], rf_feat], axis=1)
    v_all = causal_utility(data["se_proxy"]).astype(np.float32)
    v_base_hat = np.zeros(n_tot, dtype=np.float32)

    for a in range(L):
        torch.manual_seed(seed * 100 + a)
        own_idx = np.flatnonzero(trp_ids == a)
        loc_idx = np.flatnonzero((trp_ids == a) & (data["act"] == 0))
        xa_all = torch.tensor(x_aug[own_idx], dtype=torch.float32, device=DEVICE)
        xa_loc = torch.tensor(x_aug[loc_idx], dtype=torch.float32, device=DEVICE)
        va_loc = torch.tensor(v_all[loc_idx], dtype=torch.float32, device=DEVICE)

        m = LocalBaselineModel().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=2e-4)
        bs = 256
        for _ in range(35):
            perm = torch.randperm(len(xa_loc), device=DEVICE)
            for i in range(0, len(xa_loc), bs):
                ix = perm[i : i + bs]
                loss = F.smooth_l1_loss(m(xa_loc[ix]), va_loc[ix], beta=0.08)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v_base_hat[own_idx] = m(xa_all).cpu().numpy()
    return v_base_hat


def quantize_tensor_8bit(t: torch.Tensor):
    flat = t.detach().float()
    vmin = float(flat.min().item())
    vmax = float(flat.max().item())
    scale = (vmax - vmin) / 255.0 if vmax > vmin + 1e-12 else 1.0
    q = torch.clamp(torch.round((flat - vmin) / scale), 0, 255).to(torch.uint8)
    deq = q.float() * scale + vmin
    return deq.to(t.dtype), 10 + int(flat.numel())


def quantize_state_dict_8bit(sd: dict, include_prefix=None):
    q_sd = {}
    total_bytes = 30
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


def train_ecw_fedavg_v10(model_cls, model_kwargs, data: dict, v_base_hat: np.ndarray, *,
                         rounds: int = 18, local_epochs: int = 3,
                         use_receipt: bool = True, seed: int = 11,
                         layout_subset=None):
    """100% Decentralized Expert-Count-Weighted (ECW) 8-bit Quantized FedAvg across 16 TRP clients.
    Supports optional `layout_subset` (indices in 0..127) for true multi-replicate data+init stability!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_tot = len(data["x"])
    trp_ids = np.arange(n_tot) % L
    # Each dev layout occupies 40 * 16 = 640 consecutive rows!
    lay_ids = np.arange(n_tot) // (40 * L)
    if layout_subset is not None:
        in_sub = np.isin(lay_ids, layout_subset)
    else:
        in_sub = np.ones(n_tot, dtype=bool)

    y_gain_all = (causal_utility(data["se_proxy"]) - v_base_hat).astype(np.float32)
    # CRITICAL FIX: For Dual-CB (modes==2), use per-packet execution fraction 0.5*(ok_any + ok_both) (~0.459)
    # instead of inflated ok_any (~0.715), eliminating the +51% Dual-CB execution-probability bias!
    ok_target_all = np.where(MODES[data["act"]] == 2, 0.5 * (data["ok_any"] + data["ok_both"]), data["ok_any"]).astype(np.float32)

    client_data = []
    client_mode_cnts = np.zeros((L, 4), dtype=np.float64)
    for a in range(L):
        idx = np.flatnonzero(in_sub & (trp_ids == a) & (data["act"] > 0))
        acts_a = data["act"][idx]
        modes_a = MODES[acts_a]
        for m_id in (1, 2, 3):
            client_mode_cnts[a, m_id] = float(np.sum(modes_a == m_id))
        client_mode_cnts[a, 0] = float(len(idx))
        client_data.append((
            torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(acts_a, dtype=torch.long, device=DEVICE),
            torch.tensor(data["ctrl"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(ok_target_all[idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(y_gain_all[idx], dtype=torch.float32, device=DEVICE),
        ))

    global_model = model_cls(**model_kwargs).to(DEVICE)
    is_moe = isinstance(global_model, SparsePhysMoE)
    shared_prefixes = ("exp_scb.", "exp_dcb.", "exp_cjt.") if is_moe else None

    def key_weight(k: str, a: int) -> float:
        if not is_moe:
            return client_mode_cnts[a, 0]
        if k.startswith("exp_scb."):
            return client_mode_cnts[a, 1]
        if k.startswith("exp_dcb."):
            return client_mode_cnts[a, 2]
        if k.startswith("exp_cjt."):
            return client_mode_cnts[a, 3]
        return client_mode_cnts[a, 0]

    ul_bytes_tot = dl_bytes_tot = bytes_per_round = 0

    for rnd in range(rounds):
        lr = 3.0e-3 * (0.5 * (1.0 + np.cos(np.pi * rnd / rounds))) + 3e-4
        base_sd = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        agg_sd = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in base_sd.items()}
        w_sum_by_key = {k: 0.0 for k in base_sd}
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
                        # Weight conditional gain strictly by execution fraction okb (>0) so full 2/2 Dual-CB
                        # contributes 2x weight vs partial 1/2 execution, cleanly aligning p * g == E[y_gain]!
                        okm = okb > 0.25
                        if okm.any():
                            w_g = okb[okm]
                            loss_g = (w_g * F.smooth_l1_loss(g_sel[okm], yb[okm], reduction="none", beta=0.12)).sum() / w_g.sum().clamp_min(1.0)
                        else:
                            loss_g = torch.tensor(0.0, device=DEVICE)
                        loss_ev = F.smooth_l1_loss(ev_sel, yb, beta=0.12)
                        loss_val = 0.60 * loss_p + 1.15 * loss_g + 0.85 * loss_ev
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
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()

            delta_sd = {k: (local_m.state_dict()[k] - base_sd[k]) for k in base_sd}
            q_delta, nb_ul, _ = quantize_state_dict_8bit(delta_sd, include_prefix=shared_prefixes)
            rnd_ul += nb_ul
            for k in agg_sd:
                wk = key_weight(k, a)
                if wk > 0:
                    agg_sd[k] += wk * q_delta[k].float()
                    w_sum_by_key[k] += wk

        new_sd = {k: (base_sd[k] + (agg_sd[k] / max(w_sum_by_key[k], 1.0)).to(base_sd[k].dtype)) for k in base_sd}
        q_down, nb_dl_single, _ = quantize_state_dict_8bit(new_sd, include_prefix=shared_prefixes)
        rnd_dl = L * nb_dl_single
        ul_bytes_tot += rnd_ul
        dl_bytes_tot += rnd_dl
        bytes_per_round = rnd_ul + rnd_dl
        global_model.load_state_dict(q_down)

    # Federated 8-bit Quantized RegimeGate training for SparsePhysMoE
    gate_bytes_tot = 0
    if is_moe:
        client_gate_data = []
        for a in range(L):
            idx = np.flatnonzero(in_sub & (trp_ids == a))
            client_gate_data.append((
                torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["mask"][idx], dtype=torch.bool, device=DEVICE),
            ))
        c_costs = torch.tensor(CTRL_COSTS, dtype=torch.float32, device=DEVICE)
        d_costs = torch.tensor(DATA_COSTS, dtype=torch.float32, device=DEVICE)

        gate_rounds = 18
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
                loc_m.eval(); loc_m.gate.train()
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
                        use_pr = torch.rand(B, 1, 1, device=DEVICE) < 0.70
                        # Realistic bimodal synthetic reliability (clean [1.05..1.40] vs degraded [0.08..0.48])
                        is_bad = torch.rand((B, 3, 3), device=DEVICE) < 0.35
                        bad_v = torch.empty((B, 3, 3), device=DEVICE).uniform_(0.08, 0.48)
                        good_v = torch.empty((B, 3, 3), device=DEVICE).uniform_(1.05, 1.40)
                        rand_pr = torch.where(is_bad, bad_v, good_v)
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
                        opt_g.zero_grad(); loss_g.backward()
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


class AsyncFeedbackBus:
    """P0 FIX: Exact Physical Asynchronous Feedback Arrival Queue.

    Guarantees ZERO instant post-slot or t+1 causality violations:
    - Arrived reverse 2-bit receipt from receiver `dst` -> sender `src`:
      usable at `avail_slot = t + 1 + max(1, ceil(truth.bh[dst, src] / 0.5))` (>= t + 2!).
    - Late/dropped forward packet (`code == 2`):
      sender `src` declares ACK timeout at `avail_slot = t + 3` (1.5 ms timeout window).
    - 8-bit local UE SE proxy (HARQ/CQI uplink):
      usable at `avail_slot = t + 3` (1.5 ms NR k1=3 UL reporting delay).
    """
    def __init__(self, se_delay_slots: int = 3, timeout_slots: int = 3):
        self.se_delay_slots = se_delay_slots
        self.timeout_slots = timeout_slots
        self.receipt_q = []  # min-heap of (avail_slot, seq_id, (src, dst, bits, code, origin_slot))
        self.se_q = []       # min-heap of (avail_slot, seq_id, (origin_slot, actions_copy, nbr_ids_copy, se_delta_copy))
        self._seq = 0

    def push_slot(self, slot_t: int, truth, receipts, se_delta: np.ndarray, actions: np.ndarray, nbr_ids: np.ndarray):
        for (src, dst, bits, code) in receipts:
            if code == 2:
                # Forward packet never arrived -> sender observes timeout after timeout_slots (t + 3)
                avail = slot_t + self.timeout_slots
            else:
                # Reverse 2-bit ACK/NACK traverses physical reverse link bh[dst, src]
                rev_slots = max(1, int(np.ceil(float(truth.bh[dst, src]) / 0.5)))
                avail = slot_t + 1 + rev_slots  # Always >= slot_t + 2!
            self._seq += 1
            heapq.heappush(self.receipt_q, (avail, self._seq, (src, dst, bits, code, slot_t)))

        self._seq += 1
        heapq.heappush(
            self.se_q,
            (slot_t + self.se_delay_slots, self._seq, (slot_t, actions.copy(), nbr_ids.copy(), se_delta.copy())),
        )

    def pop_arrived(self, current_slot: int):
        arr_rcpts = []
        while self.receipt_q and self.receipt_q[0][0] <= current_slot:
            _, _, item = heapq.heappop(self.receipt_q)
            arr_rcpts.append(item)
        arr_se = []
        while self.se_q and self.se_q[0][0] <= current_slot:
            _, _, item = heapq.heappop(self.se_q)
            arr_se.append(item)
        return arr_rcpts, arr_se


class OnlinePeerAdapterV3:
    """Strictly Causal Asynchronous Online Per-Peer Reliability Adapter with Optional Forgetting Factor `gamma`."""

    def __init__(self, n_trps: int = L, *,
                 use_receipts: bool = True,
                 fedper_only: bool = False,
                 gamma: float = 1.0,  # 1.0 = stationary; e.g. 0.94 = exponential forgetting for non-stationary links!
                 a_arr: float = 2.0, b_arr: float = 0.5,
                 a_acc_cb: float = 2.2, b_acc_cb: float = 0.6,
                 a_acc_jt: float = 1.6, b_acc_jt: float = 0.8,
                 coh_prior: float = 0.80, coh_w0: float = 1.8):
        self.n_trps = n_trps
        self.use_receipts = use_receipts
        self.fedper_only = fedper_only
        self.gamma = float(gamma)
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
        self.mode_ok = np.zeros((self.n_trps, 4), dtype=np.float64)
        self.mode_tot = np.zeros((self.n_trps, 4), dtype=np.float64)
        # Buffer executed CJT events waiting for delayed 8-bit UE SE arrival at origin_slot + 3!
        self._pending_jt_ok = {}  # (origin_slot, src) -> dst

    def query(self, nbr_ids: np.ndarray):
        peer_rel = np.ones((len(nbr_ids), 3, 3), dtype=np.float32)
        local_bias = np.zeros((len(nbr_ids), 4), dtype=np.float32)

        if self.fedper_only:
            for a in range(len(nbr_ids)):
                for m in (1, 2, 3):
                    rate = (1.8 + self.mode_ok[a, m]) / (2.6 + self.mode_tot[a, m])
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
                    peer_rel[a, i, 0] = float(np.clip((p_arr * p_cb) / (p0_arr * p0_cb), 0.06, 1.45))
                    peer_rel[a, i, 1] = float(np.clip((p_arr * p_jt) / (p0_arr * p0_jt), 0.06, 1.45))
                    p_coh = (self.coh_w0 * self.coh_prior + self.jt_coh_sum[a, b]) / (self.coh_w0 + self.jt_coh_cnt[a, b])
                    peer_rel[a, i, 2] = float(np.clip(p_coh / self.coh_prior, 0.10, 1.35))
                else:
                    p_cb = (self.a_acc_cb + self.cb_ok[a, b]) / (self.a_acc_cb + self.b_acc_cb + self.cb_arr[a, b])
                    p_jt = (self.a_acc_jt + self.jt_ok[a, b]) / (self.a_acc_jt + self.b_acc_jt + self.jt_arr[a, b])
                    peer_rel[a, i, 0] = float(np.clip(p_cb / p0_cb, 0.20, 1.30))
                    peer_rel[a, i, 1] = float(np.clip(p_jt / p0_jt, 0.20, 1.30))
        return peer_rel, local_bias

    def ingest_arrived(self, arr_rcpts, arr_se):
        """Consume ONLY causally arrived receipts & delayed 8-bit UE SE proxies."""
        g = self.gamma
        if self.fedper_only:
            for (src, dst, bits, code, origin_slot) in arr_rcpts:
                m = 3 if bits == 48 else 1  # receipt bits identify CJT vs CB; mode bias updated cleanly
                if g < 1.0:
                    self.mode_ok[src, m] *= g
                    self.mode_tot[src, m] *= g
                self.mode_ok[src, m] += (1.0 if code == 0 else 0.0)
                self.mode_tot[src, m] += 1.0
            return

        if self.use_receipts:
            for (src, dst, bits, code, origin_slot) in arr_rcpts:
                arrived = 1.0 if code != 2 else 0.0
                if g < 1.0:
                    self.arr_ok[src, dst] *= g
                    self.arr_tot[src, dst] *= g
                self.arr_ok[src, dst] += arrived
                self.arr_tot[src, dst] += 1.0
                if code != 2:
                    ok = 1.0 if code == 0 else 0.0
                    if bits == 24:
                        if g < 1.0:
                            self.cb_ok[src, dst] *= g
                            self.cb_arr[src, dst] *= g
                        self.cb_ok[src, dst] += ok
                        self.cb_arr[src, dst] += 1.0
                    elif bits == 48:
                        if g < 1.0:
                            self.jt_ok[src, dst] *= g
                            self.jt_arr[src, dst] *= g
                        self.jt_ok[src, dst] += ok
                        self.jt_arr[src, dst] += 1.0
                        if code == 0:
                            self._pending_jt_ok[(origin_slot, src)] = dst

            # Match delayed 8-bit UE SE proxy ONLY with already-confirmed executed CJT packets!
            for (origin_slot, acts_o, nbrs_o, se_d_o) in arr_se:
                for src in range(self.n_trps):
                    key = (origin_slot, src)
                    if key in self._pending_jt_ok:
                        dst = self._pending_jt_ok.pop(key)
                        d_se = float(se_d_o[src])
                        eff = float(np.clip((d_se + 0.04) / 0.26, 0.05, 1.35))
                        if g < 1.0:
                            self.jt_coh_sum[src, dst] *= g
                            self.jt_coh_cnt[src, dst] *= g
                        self.jt_coh_sum[src, dst] += eff
                        self.jt_coh_cnt[src, dst] += 1.0
        else:
            # No-receipt ablation: delayed 8-bit SE proxy ONLY (arrives at t + 3!)
            for (origin_slot, acts_o, nbrs_o, se_d_o) in arr_se:
                for a in range(len(acts_o)):
                    act_id = int(acts_o[a])
                    if act_id == 0:
                        continue
                    d_se = float(se_d_o[a])
                    pseudo_ok = float(np.clip((d_se + 0.06) / 0.28, 0.0, 1.0))
                    m = int(MODES[act_id])
                    if m == 1:
                        b = int(nbrs_o[a, FIRST[act_id]])
                        if g < 1.0:
                            self.cb_ok[a, b] *= g; self.cb_arr[a, b] *= g
                        self.cb_ok[a, b] += 0.35 * pseudo_ok
                        self.cb_arr[a, b] += 0.35
                    elif m == 2:
                        for c_i in (FIRST[act_id], SECOND[act_id]):
                            b = int(nbrs_o[a, c_i])
                            if g < 1.0:
                                self.cb_ok[a, b] *= g; self.cb_arr[a, b] *= g
                            self.cb_ok[a, b] += 0.20 * pseudo_ok
                            self.cb_arr[a, b] += 0.20
                    elif m == 3:
                        b = int(nbrs_o[a, FIRST[act_id]])
                        if g < 1.0:
                            self.jt_ok[a, b] *= g; self.jt_arr[a, b] *= g
                        self.jt_ok[a, b] += 0.35 * pseudo_ok
                        self.jt_arr[a, b] += 0.35


def precompute_steps(steps):
    out = []
    for views, truth in steps:
        ls = [local(v) for v in views]
        res_loc = execute(ls, truth, policy=0)
        out.append((ls, truth, res_loc.se))
    return out


def _choose_rule_with_rel(l, policy: int, rel_vec: np.ndarray = None,
                          opp_thresh: float = -99.0, cui_siir: bool = False,
                          cb_only: bool = False):
    """Physical Rule controller WITH optional causal Bayesian neighbor reliability vector `rel_vec (3, 3)`.
    When `rel_vec is None`, reduces identically to standard Rule / Rule_Capped / Rule_CB_Only.
    """
    x = l.x
    j = l.target
    if policy == 0 or not x.on[j] or l.r[j] >= R + 0.28:
        return []
    nb = x.nbr[j]
    ii = x.contributors[j]
    beta = x.rsrp[j]
    deficit = max(l.d[j], 0.04)
    c = x.cap[nb]
    available = (x.delay[nb] + PROC < x.lead) & (c >= 24)
    if not available.any():
        return []

    if rel_vec is None:
        cb_r = np.ones(3, dtype=np.float64)
        jt_r = np.ones(3, dtype=np.float64)
    else:
        cb_r = rel_vec[:, 0].astype(np.float64)
        jt_r = (rel_vec[:, 1] * rel_vec[:, 2]).astype(np.float64)

    # Reliability-weighted causal opportunity score for budget capping!
    aff = np.sort(ii * available * cb_r)
    res_sc = (aff[-1] + (x.tx >= 48) * aff[-2]) / (1.0 + x.i_ext[j])
    width = 0.17 + 0.4 * np.sqrt(1.0 - min(1.0, float(x.rho[j]) ** 2))
    gain = 0.65 * min(1.0, float(res_sc))
    center = R - 0.35 * gain + 0.035
    opp = (gain / width) * np.exp(-0.5 * ((l.r[j] - center) / width) ** 2) if res_sc > 0 else -10.0
    if opp < opp_thresh:
        return []

    if cui_siir:
        sig = l.g[j, j] * l.p[j]
        siir = sig / np.maximum(ii, EPS)
        cand = np.flatnonzero(available & (siir < 4.0) & (ii > 0.25 * deficit))
        if not len(cand) or x.tx < 24:
            return []
        top_c = cand[np.argsort(-ii[cand] * cb_r[cand])]
        if len(top_c) >= 2 and x.tx >= 48 and ii[top_c[0]] < deficit:
            return [request(l, nb[t], 2, 0.92) for t in top_c[:2]]
        return [request(l, nb[top_c[0]], 1, 0.92)]

    # Rank neighbors by expected interference reduction (ii * cb_r)!
    eff_ii = ii * available * cb_r
    top = np.argsort(-eff_ii)
    a, b = top[:2]
    allow = (not cb_only) & (x.datatx[nb] >= DATA) & (c >= 48) & available & (x.tx >= 48)
    jt_score = beta * (x.drift[nb] ** 2) * jt_r * allow
    jt = int(jt_score.argmax())
    # Skip clearly unreliable 2nd neighbor in Dual-CB when Adapter knows it's congested/tight!
    dual = bool(available[b] and x.tx >= 48 and (rel_vec is None or cb_r[b] > 0.45))

    mode = policy
    if policy == 4:
        if (not cb_only) and jt_score[jt] > 0 and x.drift[nb[jt]] > 0.78 and (rel_vec is None or jt_r[jt] > 0.45) and (
            0.95 * (eff_ii[a] + eff_ii[b] * dual) < deficit or eff_ii[a] < 1.2
        ):
            mode = 3
        elif dual and (0.35 * eff_ii[a] < deficit or eff_ii[b] > 0.18 * eff_ii[a]):
            mode = 2
        else:
            mode = 1

    if mode == 3 and allow[jt]:
        return [request(l, nb[jt], 3, 0.13)]
    if mode == 2 and dual:
        f = float(np.clip(2.0 * deficit / (ii[a] + ii[b] + EPS), 0.85, 0.995))
        return [request(l, nb[t], 2, f) for t in (a, b)]
    if mode == 1 and available[a] and x.tx >= 24 and (rel_vec is None or cb_r[a] > 0.25):
        return [request(l, nb[a], 1, float(np.clip(2.0 * deficit / (ii[a] + EPS), 0.85, 0.995)))]
    return []


def _record_slot_metrics(res, se_loc, on, rcpt_b, slot_idx: int, steady_start: int, acc: dict):
    """Exact unified steady-state AND full-window metric recorder with 3-group ordinary UE separation!"""
    ord_mask = on & (se_loc >= R)
    n_active = int(on.sum())
    n_ord = int(ord_mask.sum())
    n_new_out = int((ord_mask & (res.se < R)).sum())
    j_ok = int(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if n_ord > 0 else 1

    # Split ordinary UEs into 3 mutually exclusive groups:
    # (1) helper_donor: ordinary UEs served by any helper TRP (p.dst of accepted pkt)
    # (2) req_non_tgt:  ordinary UEs served by any requesting TRP (p.src of accepted pkt, not targeted & not helper)
    # (3) strict_byst:  ordinary UEs served by TRPs that are NEITHER p.src NOR p.dst of any accepted pkt!
    tgt_ues = set(); helper_trps = set(); req_trps = set()
    for p in res.accepted:
        u = decode(p.payload)
        tgt_ues.add(u[1]); helper_trps.add(p.dst); req_trps.add(p.src)

    h_mask = ord_mask & np.isin(A, list(helper_trps))
    r_mask = ord_mask & (~h_mask) & np.isin(A, list(req_trps))
    b_mask = ord_mask & (~h_mask) & (~r_mask)
    for ku in tgt_ues:
        r_mask[ku] = False
        b_mask[ku] = False

    h_drop = np.maximum(0.0, (se_loc[h_mask] - res.se[h_mask]) / np.maximum(se_loc[h_mask], EPS)) if h_mask.any() else np.empty(0)
    r_drop = np.maximum(0.0, (se_loc[r_mask] - res.se[r_mask]) / np.maximum(se_loc[r_mask], EPS)) if r_mask.any() else np.empty(0)
    b_drop = np.maximum(0.0, (se_loc[b_mask] - res.se[b_mask]) / np.maximum(se_loc[b_mask], EPS)) if b_mask.any() else np.empty(0)

    n_sent = len(res.sent)
    n_ok = sum(1 for p in res.sent if res.status[p] == "ok")

    # Full-window accumulators
    acc["se"].append(res.se); acc["loc"].append(se_loc); acc["on"].append(on)
    acc["ctrl"].append(int(res.ctrl.sum()) / L)
    acc["data"].append(int(res.data.sum()) / L)
    acc["rcpt"].append(int(rcpt_b.sum()) / L)
    acc["full_ord_new"] += n_new_out; acc["full_ord_tot"] += n_ord
    acc["full_joint_ok"] += j_ok; acc["full_slots"] += 1
    acc["full_ok"] += n_ok; acc["full_sent"] += n_sent

    # STRICT UNIFIED STEADY-STATE WINDOW [steady_start..n_slots)!
    if slot_idx >= steady_start:
        acc["st_active_ues"] += n_active
        acc["st_ord_new"] += n_new_out; acc["st_ord_tot"] += n_ord
        acc["st_joint_ok"] += j_ok; acc["st_slots"] += 1
        acc["st_ok"] += n_ok; acc["st_sent"] += n_sent
        if len(h_drop):
            acc["st_donor_ue"].append(h_drop)
        if len(r_drop):
            acc["st_req_ue"].append(r_drop)
        if len(b_drop):
            acc["st_byst_ue"].append(b_drop)
            acc["st_byst_slot"].append(float(b_drop.max()))


def _new_acc():
    return {
        "se": [], "loc": [], "on": [], "ctrl": [], "data": [], "rcpt": [],
        "full_ord_new": 0, "full_ord_tot": 0, "full_joint_ok": 0, "full_slots": 0, "full_ok": 0, "full_sent": 0,
        "st_active_ues": 0, "st_ord_new": 0, "st_ord_tot": 0, "st_joint_ok": 0, "st_slots": 0, "st_ok": 0, "st_sent": 0,
        "st_donor_ue": [], "st_req_ue": [], "st_byst_ue": [], "st_byst_slot": [],
        "mode_counts": np.zeros(4, dtype=np.int64),
    }


def _finalize_acc(acc):
    return {
        "se": np.stack(acc["se"]), "loc": np.stack(acc["loc"]), "on": np.stack(acc["on"]),
        "ctrl": np.array(acc["ctrl"]), "data": np.array(acc["data"]), "rcpt": np.array(acc["rcpt"]),
        "full_ord_new": acc["full_ord_new"], "full_ord_tot": acc["full_ord_tot"],
        "full_joint_ok": acc["full_joint_ok"], "full_slots": acc["full_slots"],
        "full_ok": acc["full_ok"], "full_sent": acc["full_sent"],
        "st_active_ues": acc["st_active_ues"],
        "st_ord_new": acc["st_ord_new"], "st_ord_tot": acc["st_ord_tot"],
        "st_joint_ok": acc["st_joint_ok"], "st_slots": acc["st_slots"],
        "st_ok": acc["st_ok"], "st_sent": acc["st_sent"],
        "st_donor_ue": np.concatenate(acc["st_donor_ue"]) if acc["st_donor_ue"] else np.zeros(1),
        "st_req_ue": np.concatenate(acc["st_req_ue"]) if acc["st_req_ue"] else np.zeros(1),
        "st_byst_ue": np.concatenate(acc["st_byst_ue"]) if acc["st_byst_ue"] else np.zeros(1),
        "st_byst_slot": np.array(acc["st_byst_slot"]) if acc["st_byst_slot"] else np.zeros(1),
        "mode_counts": acc["mode_counts"],
    }


@torch.no_grad()
def run_online_v10(model, pre_steps, lam_ctrl: float = 0.0, lam_data: float = 0.0, *,
                   mode: str = "pfed", gamma: float = 1.0,
                   rule_policy: int = 4, rule_opp_thresh: float = -99.0,
                   cui_siir: bool = False, cb_only: bool = False,
                   steady_start: int = 40, device=DEVICE):
    """Unified V10 online deployment runner with TRUE asynchronous feedback queues!
    Supported modes:
    - "rule"            : Rule / Rule_Capped / Rule_CB_Only / CuiSIIR (no adapter)
    - "rule_adapt"      : Rule + Asynchronous OnlinePeerAdapterV3 + billed 2-bit receipts!
    - "global"          : Neural model without online adapter
    - "fedper"          : Neural model + async FedPer 4-mode bias + billed 2-bit receipts
    - "pfed"            : Neural model + async OnlinePeerAdapterV3 + billed 2-bit receipts
    - "pfed_noreceipt"  : Neural model + async OnlinePeerAdapterV3 (8-bit SE only, no 2-bit receipt)
    """
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    adapter = None
    if mode in ("pfed", "rule_adapt"):
        adapter = OnlinePeerAdapterV3(use_receipts=True, fedper_only=False, gamma=gamma)
    elif mode == "pfed_noreceipt":
        adapter = OnlinePeerAdapterV3(use_receipts=False, fedper_only=False, gamma=gamma)
    elif mode == "fedper":
        adapter = OnlinePeerAdapterV3(use_receipts=True, fedper_only=True, gamma=gamma)

    acc = _new_acc()
    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        # 1. FIRST ingest ONLY feedback that physically arrived by slot t_idx (NEVER t_idx-1!)
        if adapter is not None:
            arr_rcpts, arr_se = bus.pop_arrived(t_idx)
            adapter.ingest_arrived(arr_rcpts, arr_se)

        gx, ex, mk, nbr_ids = extract_features(ls)
        on = truth.ids >= 0

        if mode in ("rule", "rule_adapt"):
            pr_np = adapter.query(nbr_ids)[0] if adapter is not None else None
            sent = []
            for a_i, l_late in enumerate(ls):
                l = l_late.preview or l_late
                sent.extend(_choose_rule_with_rel(
                    l, rule_policy,
                    rel_vec=pr_np[a_i] if pr_np is not None else None,
                    opp_thresh=rule_opp_thresh, cui_siir=cui_siir, cb_only=cb_only,
                ))
            res = execute(ls, truth, policy=rule_policy, manual=sent)
            actions = np.zeros(L, dtype=np.int64)
            by_src = [0] * L
            for p in res.sent:
                u = decode(p.payload)
                by_src[p.src] = int(u[0])
            if t_idx >= steady_start:
                for a_i in range(L):
                    acc["mode_counts"][by_src[a_i]] += 1
            bill_rcpt = (mode == "rule_adapt")
            proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=bill_rcpt)
        else:
            peer_rel_t = bias_t = None
            if adapter is not None:
                pr_np, lb_np = adapter.query(nbr_ids)
                peer_rel_t = torch.tensor(pr_np, dtype=torch.float32, device=device)
                bias_t = torch.tensor(lb_np, dtype=torch.float32, device=device)
            xt = torch.tensor(gx, dtype=torch.float32, device=device)
            et = torch.tensor(ex, dtype=torch.float32, device=device)
            mt = torch.tensor(mk, dtype=torch.bool, device=device)
            if cb_only:
                mt = mt.clone(); mt[:, 7:10] = False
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
            res = execute(ls, truth, policy=4, manual=frames)
            if t_idx >= steady_start:
                for a_i in range(L):
                    acc["mode_counts"][int(MODES[actions[a_i]])] += 1
            bill_rcpt = (mode in ("pfed", "fedper"))
            proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=bill_rcpt)

        # 2. Enqueue post-slot feedback into physical asynchronous delay bus (arrives at >= t+2 / t+3!)
        if adapter is not None:
            se_delta = np.zeros(L, dtype=np.float64)
            for a_i in range(L):
                tgt = ls[a_i].target
                se_delta[a_i] = float(proxy[a_i, tgt]) / 16.0 - float((ls[a_i].preview or ls[a_i]).r[tgt])
            bus.push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

        _record_slot_metrics(res, se_loc, on, rcpt_b, t_idx, steady_start, acc)

    return _finalize_acc(acc)


def run_local_only_v10(pre_steps, lam_ctrl: float, lam_data: float, *,
                       use_adapter: bool = True, seed: int = 0, steady_start: int = 40):
    """True Local-Only MoE (0 FL sharing) WITH optional async adapter (2x2 FL x Adapter factorial!)."""
    rng = np.random.default_rng(seed + 77)
    local_models = [SparsePhysMoE().to(DEVICE) for _ in range(L)]
    for a, m in enumerate(local_models):
        torch.manual_seed(seed * 31 + a)
        m.eval()
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    adapter = OnlinePeerAdapterV3(use_receipts=True) if use_adapter else None
    bufs = [{"x": [], "e": [], "act": [], "ok": [], "se": []} for _ in range(L)]
    pending_buf = {}  # (origin_slot, a) -> dict waiting for delayed SE & receipts!

    acc = _new_acc()
    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        arr_rcpts, arr_se = bus.pop_arrived(t_idx)
        if adapter is not None:
            adapter.ingest_arrived(arr_rcpts, arr_se)

        # Ingest causally arrived local training samples into each TRP's own private replay buffer!
        rcpt_by_key = {}
        for (src, dst, bits, code, o_slot) in arr_rcpts:
            rcpt_by_key.setdefault((o_slot, src), []).append(1.0 if code == 0 else 0.0)
        for (o_slot, acts_o, _, se_d_o) in arr_se:
            for a in range(L):
                key = (o_slot, a)
                if key in pending_buf:
                    rec = pending_buf.pop(key)
                    oks = rcpt_by_key.get(key, [])
                    bufs[a]["x"].append(rec["x"]); bufs[a]["e"].append(rec["e"])
                    bufs[a]["act"].append(rec["act"])
                    bufs[a]["ok"].append(float(max(oks)) if oks else (1.0 if rec["act"] == 0 else 0.0))
                    bufs[a]["se"].append(rec["pred_r"] + float(se_d_o[a]))

        gx, ex, mk, nbr_ids = extract_features(ls)
        on = truth.ids >= 0

        if t_idx in (24, 48, 88, 128):
            for a in range(L):
                b = bufs[a]
                acts_np = np.array(b["act"], dtype=np.int64)
                active = np.flatnonzero(acts_np > 0)
                if len(active) < 6:
                    continue
                m = local_models[a]; m.train()
                xa = torch.tensor(np.array(b["x"])[active], dtype=torch.float32, device=DEVICE)
                ea = torch.tensor(np.array(b["e"])[active], dtype=torch.float32, device=DEVICE)
                aa = torch.tensor(acts_np[active], dtype=torch.long, device=DEVICE)
                oka = torch.tensor(np.array(b["ok"])[active], dtype=torch.float32, device=DEVICE)
                pred_r_a = np.array(b["x"])[active, 4] + R
                ya = torch.tensor(causal_utility(np.array(b["se"])[active]) - causal_utility(pred_r_a), dtype=torch.float32, device=DEVICE)
                exp_p = [p for n, p in m.named_parameters() if not n.startswith("gate.")]
                opt = torch.optim.AdamW(exp_p, lr=3e-3, weight_decay=1e-3)
                for _ in range(18):
                    ev_all, pl_all, _, _ = m.forward_all_experts(xa, ea)
                    ar = torch.arange(len(xa), device=DEVICE)
                    loss = 0.5 * F.binary_cross_entropy_with_logits(pl_all[ar, aa], oka) + F.smooth_l1_loss(ev_all[ar, aa], ya, beta=0.15)
                    opt.zero_grad(); loss.backward(); opt.step()
                m.eval()

        peer_rel = adapter.query(nbr_ids)[0] if adapter is not None else None
        actions = np.zeros(L, dtype=np.int64)
        ctrls = np.zeros((L, 3), dtype=np.float32)
        eps = 0.40 if t_idx < 24 else (0.15 if t_idx < 48 else 0.05)

        for a in range(L):
            feas = np.flatnonzero(mk[a])
            if len(feas) <= 1:
                continue
            if t_idx < 24 or rng.random() < eps:
                actions[a] = int(rng.choice(feas))
                ctrls[a, 0] = 1.0
            else:
                with torch.no_grad():
                    xt = torch.tensor(gx[a : a + 1], dtype=torch.float32, device=DEVICE)
                    et = torch.tensor(ex[a : a + 1], dtype=torch.float32, device=DEVICE)
                    mt = torch.tensor(mk[a : a + 1], dtype=torch.bool, device=DEVICE)
                    pt = torch.tensor(peer_rel[a : a + 1], dtype=torch.float32, device=DEVICE) if peer_rel is not None else None
                    ev_all, _, _, c_all = local_models[a].forward_all_experts(xt, et, peer_rel=pt)
                    cost = torch.tensor(CTRL_COSTS, device=DEVICE) * lam_ctrl + torch.tensor(DATA_COSTS, device=DEVICE) * lam_data
                    net = (ev_all - cost.unsqueeze(0)).masked_fill(~mt, -1e9)
                    act_a = int(net.argmax(1).item())
                    actions[a] = act_a
                    ctrls[a] = c_all[0, act_a].cpu().numpy()

        params = parameterize(gx, ex, actions, ctrls)
        frames = build_frames(ls, actions, params, mk)
        res = execute(ls, truth, policy=4, manual=frames)
        if t_idx >= steady_start:
            for a_i in range(L):
                acc["mode_counts"][int(MODES[actions[a_i]])] += 1
        proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=use_adapter)

        se_delta = np.zeros(L, dtype=np.float64)
        for a in range(L):
            tgt = ls[a].target
            pred_r = float((ls[a].preview or ls[a]).r[tgt])
            se_delta[a] = float(proxy[a, tgt]) / 16.0 - pred_r
            pending_buf[(t_idx, a)] = {"x": gx[a], "e": ex[a], "act": int(actions[a]), "pred_r": pred_r}
        bus.push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

        _record_slot_metrics(res, se_loc, on, rcpt_b, t_idx, steady_start, acc)

    return _finalize_acc(acc)


def summarize_v10(runs: list, windows=((0, 20), (20, 40), (40, 80), (80, 120), (120, 160)), steady_start: int = 40):
    """STRICT UNIFIED steady-state [steady_start:] summary across layouts (ALL metrics on identical window!)."""
    lay_out, lay_loc, lay_p5, lay_ctrl, lay_data, lay_ok = [], [], [], [], [], []
    lay_new_out, lay_joint, lay_byst_p90, lay_req_p90, lay_donor_p90 = [], [], [], [], []
    lay_active_ues, lay_ord_ues = [], []
    win_out = {f"{s}_{e}": [] for s, e in windows}
    win_rel = {f"{s}_{e}": [] for s, e in windows}
    win_ok = {f"{s}_{e}": [] for s, e in windows}
    b_ue_all, r_ue_all, d_ue_all, b_sl_all = [], [], [], []
    m_cnt = np.zeros(4, dtype=np.int64)
    full_ord_new = full_ord_tot = 0

    for r in runs:
        se, loc, on = r["se"], r["loc"], r["on"]
        se_s = se[steady_start:][on[steady_start:]]
        loc_s = loc[steady_start:][on[steady_start:]]
        lay_out.append(100.0 * float(np.mean(se_s < R)))
        lay_loc.append(100.0 * float(np.mean(loc_s < R)))
        lay_p5.append(float(np.percentile(se_s, 5)))
        lay_ctrl.append(float(np.mean(r["ctrl"][steady_start:] + r["rcpt"][steady_start:])))
        lay_data.append(float(np.mean(r["data"][steady_start:])))
        lay_ok.append(100.0 * r["st_ok"] / max(r["st_sent"], 1))
        lay_new_out.append(100.0 * r["st_ord_new"] / max(r["st_ord_tot"], 1))
        lay_joint.append(100.0 * r["st_joint_ok"] / max(r["st_slots"], 1))
        lay_byst_p90.append(100.0 * float(np.percentile(r["st_byst_ue"], 90)))
        lay_req_p90.append(100.0 * float(np.percentile(r["st_req_ue"], 90)))
        lay_donor_p90.append(100.0 * float(np.percentile(r["st_donor_ue"], 90)))
        lay_active_ues.append(int(r["st_active_ues"]))
        lay_ord_ues.append(int(r["st_ord_tot"]))
        full_ord_new += int(r["full_ord_new"]); full_ord_tot += int(r["full_ord_tot"])
        b_ue_all.append(r["st_byst_ue"]); r_ue_all.append(r["st_req_ue"])
        d_ue_all.append(r["st_donor_ue"]); b_sl_all.append(r["st_byst_slot"])
        m_cnt += r["mode_counts"]

        for s, e in windows:
            if e <= len(se):
                se_w = se[s:e][on[s:e]]
                loc_w = loc[s:e][on[s:e]]
                ow = 100.0 * float(np.mean(se_w < R))
                lw = 100.0 * float(np.mean(loc_w < R))
                win_out[f"{s}_{e}"].append(ow)
                win_rel[f"{s}_{e}"].append(100.0 * (lw - ow) / max(lw, EPS))

    loc_m = float(np.mean(lay_loc))
    out_m = float(np.mean(lay_out))
    return {
        "steady_start_slot": steady_start,
        "steady_active_ue_slots_total": int(sum(lay_active_ues)),
        "steady_ord_ue_slots_total": int(sum(lay_ord_ues)),
        "steady_outage_pct": out_m,
        "steady_local_opt_pct": loc_m,
        "steady_rel_drop_pct": 100.0 * (loc_m - out_m) / max(loc_m, EPS),
        "steady_abs_drop_pp": loc_m - out_m,
        "steady_p5_se": float(np.mean(lay_p5)),
        "steady_total_ctrl_bits_incl_receipt": float(np.mean(lay_ctrl)),
        "steady_max_layout_ctrl_bits": float(np.max(lay_ctrl)),
        "steady_data_bits": float(np.mean(lay_data)),
        "steady_pkt_ok_pct": float(np.mean(lay_ok)),
        "steady_new_ord_out_pct": float(np.mean(lay_new_out)),
        "full_window_new_ord_out_pct": 100.0 * full_ord_new / max(full_ord_tot, 1),
        "steady_joint_prot_pct": float(np.mean(lay_joint)),
        "steady_strict_bystander_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_ue_all), 90)),
        "steady_strict_bystander_worst_slot_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_sl_all), 90)),
        "steady_requester_nontgt_p90_pct": 100.0 * float(np.percentile(np.concatenate(r_ue_all), 90)),
        "steady_helper_donor_p90_pct": 100.0 * float(np.percentile(np.concatenate(d_ue_all), 90)),
        "steady_mode_fracs": (m_cnt / max(int(m_cnt.sum()), 1)).tolist(),
        "cold_start_outage": {k: float(np.mean(v)) for k, v in win_out.items() if v},
        "cold_start_rel_drop": {k: float(np.mean(v)) for k, v in win_rel.items() if v},
        "per_layout_outage": lay_out,
        "per_layout_p5": lay_p5,
        "per_layout_ok_pct": lay_ok,
        "per_layout_ctrl": lay_ctrl,
        "per_layout_data": lay_data,
        "per_layout_new_out": lay_new_out,
        "per_layout_joint": lay_joint,
        "per_layout_strict_byst_p90": lay_byst_p90,
        "per_layout_active_ues": lay_active_ues,
    }


def calibrate_online_price_v10(model, cal_steps_list, target_total_ctrl: float, target_data: float,
                               mode: str, gamma: float = 1.0, cb_only: bool = False):
    lam_d = 0.0
    if not cb_only:
        runs0 = [run_online_v10(model, st, 0.0012, 0.0, mode=mode, gamma=gamma, steady_start=30) for st in cal_steps_list[:2]]
        d0 = float(np.mean([np.mean(r["data"][30:]) for r in runs0]))
        if d0 > target_data:
            lo_d, hi_d = 0.0, 0.00035
            for _ in range(5):
                mid = 0.5 * (lo_d + hi_d)
                rm = [run_online_v10(model, st, 0.0012, mid, mode=mode, gamma=gamma, steady_start=30) for st in cal_steps_list[:2]]
                if float(np.mean([np.mean(r["data"][30:]) for r in rm])) > target_data:
                    lo_d = mid
                else:
                    hi_d = mid
            lam_d = hi_d

    lo_c, hi_c = 0.0, 0.012
    best_lc = 0.0
    for _ in range(8):
        mid = 0.5 * (lo_c + hi_c)
        rm = [run_online_v10(model, st, mid, lam_d, mode=mode, gamma=gamma, cb_only=cb_only, steady_start=30) for st in cal_steps_list]
        tot_c = float(np.mean([np.mean(r["ctrl"][30:] + r["rcpt"][30:]) for r in rm]))
        if tot_c > target_total_ctrl:
            lo_c = mid
        else:
            hi_c = mid
            best_lc = mid
    return float(best_lc), float(lam_d)


def calibrate_rule_opp_v10(cal_steps_list, target_total_ctrl: float, *,
                           mode: str = "rule", cb_only: bool = False) -> float:
    lo, hi = -1.0, 3.0
    best = 0.0
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        rm = [run_online_v10(None, st, mode=mode, rule_policy=4, rule_opp_thresh=mid, cb_only=cb_only, steady_start=30) for st in cal_steps_list]
        tot_c = float(np.mean([np.mean(r["ctrl"][30:] + r["rcpt"][30:]) for r in rm]))
        if tot_c > target_total_ctrl:
            lo = mid
        else:
            hi = mid
            best = mid
    return float(best)


def paired_exact_stats(a_vals, b_vals, n_boot: int = 20000, seed: int = 42, higher_is_better: bool = False):
    """Exact paired comparison.
    If higher_is_better=False (e.g. outage %): positive diff = b - a means a is BETTER (lower outage).
    If higher_is_better=True  (e.g. ok_rate %): positive diff = a - b means a is BETTER (higher ok_rate).
    """
    a_vals = np.asarray(a_vals, dtype=np.float64)
    b_vals = np.asarray(b_vals, dtype=np.float64)
    d = (a_vals - b_vals) if higher_is_better else (b_vals - a_vals)
    n = len(d)
    obs = float(np.mean(d))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    assert n <= 18
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    perm_means = (signs @ d) / n
    p_exact = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))

    return {
        "n_layouts": n,
        "mean_gain": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_exact_2sided": p_exact,
        "wins_a_better_than_b": int(np.sum(d > 0.0)),
    }


def holm_bonferroni(p_list):
    m = len(p_list)
    order = np.argsort(p_list)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_list[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
