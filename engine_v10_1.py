"""V10.1-WCL Core Causal Engine: Async Queues, 100% Fair FL vs Local-Private, Complete Metrics & Dynamic Shock Analytics.

Resolves EVERY remaining Codex V10 audit finding:
1. `fit_decentralized_local_baselines` is strictly scoped inside each disjoint 32-layout fold (ZERO cross-fold leakage!).
2. Adds TRUE gold-standard FL baseline `train_local_private_nofl_v10_1` (same 32-layout fold, same SparsePhysMoE,
   same loss, same epochs, same RegimeGate training, ZERO FedAvg sharing) + online `run_online_per_trp_v10_1`!
3. Fixes `run_local_online_v10_1` cross-slot receipt cache bug (`rcpt_cache` persists from t+2 until SE arrives at t+3;
   no fake ok=0 labels when `use_adapter=False`)!
4. Supports exact mathematically-aligned Dual-CB target/modulation modes (`iw`, `mean`, `product`).
5. Separates Network Active-UE Outage, Baseline-Outage Rescue Rate, Targeted Weak-UE Outage, Weak-UE Remaining Gap,
   P5 SE, Execution Efficiency (`ok%`), Wasted Control Bits, Rescued UEs per 100 Control Bits, BOTH Pooled AND
   Per-Slot Worst External Bystander P90, Worst-Layout NewOut, Real Confirmation Dispatch MACs, and Dynamic Recovery Time!
"""
import copy
import heapq
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v10_1 import L, K, N, A, OWN, R, DATA, PROC, EPS
from power import local
from exchange import execute, decode, request
from frontend import (
    GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND,
    extract_features, parameterize, build_frames, extract_causal_feedback,
)
from models_v10_1 import (
    SparsePhysMoE, DenseSetMLP, SingleUnfold, count_params, estimate_macs,
    CTRL_COSTS, DATA_COSTS,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODES_T = torch.tensor(MODES, dtype=torch.long)


def causal_utility(se_val: np.ndarray) -> np.ndarray:
    z = np.clip((se_val - R) / 0.11, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z)) + 0.03 * np.minimum(se_val, R + 0.20)


class LocalBaselineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(GLOBAL_DIM + 2, 32), nn.SiLU(),
            nn.Linear(32, 24), nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_decentralized_local_baselines(data: dict, seed: int = 0, layout_subset=None) -> np.ndarray:
    """100% DECENTRALIZED baseline fitting STRICTLY inside `layout_subset` (zero cross-fold leakage!)."""
    n_tot = len(data["x"])
    trp_ids = data["trp_idx"]
    lay_ids = data["lay_idx"]
    in_sub = np.isin(lay_ids, layout_subset) if layout_subset is not None else np.ones(n_tot, dtype=bool)

    rf = data["fresh_r"] if "fresh_r" in data else data["pred_r"]
    rf_feat = np.stack([rf - R, causal_utility(rf)], axis=1).astype(np.float32)
    x_aug = np.concatenate([data["x"], rf_feat], axis=1)
    v_all = causal_utility(data["se_tgt"]).astype(np.float32)
    v_base_hat = np.zeros(n_tot, dtype=np.float32)

    for a in range(L):
        torch.manual_seed(seed * 100 + a)
        own_idx = np.flatnonzero(in_sub & (trp_ids == a))
        loc_idx = np.flatnonzero(in_sub & (trp_ids == a) & (data["act"] == 0))
        if len(loc_idx) < 8:
            v_base_hat[own_idx] = causal_utility(rf[own_idx])
            continue
        xa_all = torch.tensor(x_aug[own_idx], dtype=torch.float32, device=DEVICE)
        xa_loc = torch.tensor(x_aug[loc_idx], dtype=torch.float32, device=DEVICE)
        va_loc = torch.tensor(v_all[loc_idx], dtype=torch.float32, device=DEVICE)

        m = LocalBaselineModel().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=2e-4)
        bs = min(256, max(32, len(xa_loc) // 4))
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


def _get_ok_targets(data: dict, dual_mode: str = "decomp") -> np.ndarray:
    """Mathematically 1-to-1 aligned Dual-CB training label for each reliability modulation mode."""
    m = MODES[data["act"]]
    if dual_mode == "iw":
        return data["ok_iw"].astype(np.float32)
    elif dual_mode == "mean":
        return np.where(m == 2, 0.5 * (data["ok_any"] + data["ok_both"]), data["ok_any"]).astype(np.float32)
    elif dual_mode in ("product", "decomp"):
        return np.where(m == 2, data["ok_both"], data["ok_any"]).astype(np.float32)
    raise ValueError(dual_mode)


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


def _expert_step(model, xb, eb, ab, cb, okb, yb, use_receipt: bool, disabled_modes=(),
                 ok_p0b=None, ok_p1b=None):
    ev_all, p_l_all, g_all, c_pred = model.forward_all_experts(xb, eb)
    dual_mode = getattr(model, "dual_mode", "decomp")
    if disabled_modes:
        mode_b = MODES_T.to(DEVICE)[ab]
        keep = torch.ones(len(ab), dtype=torch.bool, device=DEVICE)
        for dm in disabled_modes:
            keep &= (mode_b != dm)
        if not keep.any():
            return None
        xb, eb, ab, cb, okb, yb = xb[keep], eb[keep], ab[keep], cb[keep], okb[keep], yb[keep]
        if ok_p0b is not None:
            ok_p0b, ok_p1b = ok_p0b[keep], ok_p1b[keep]
        ev_all, p_l_all, g_all, c_pred = ev_all[keep], p_l_all[keep], g_all[keep], c_pred[keep]
        pm_l_all, gm_all = model._last_dual_marg[0][keep], model._last_dual_marg[1][keep]
    else:
        pm_l_all, gm_all = model._last_dual_marg

    ar = torch.arange(len(xb), device=DEVICE)
    mode_b = MODES_T.to(DEVICE)[ab]
    p_l_sel, g_sel, ev_sel, c_sel = p_l_all[ar, ab], g_all[ar, ab], ev_all[ar, ab], c_pred[ar, ab]

    if use_receipt:
        loss_p = F.binary_cross_entropy_with_logits(p_l_sel, okb)
        okm = okb > 0.25
        if okm.any():
            w_g = okb[okm]
            loss_g = (w_g * F.smooth_l1_loss(g_sel[okm], yb[okm], reduction="none", beta=0.12)).sum() / w_g.sum().clamp_min(1.0)
        else:
            loss_g = torch.tensor(0.0, device=DEVICE)
        loss_ev = F.smooth_l1_loss(ev_sel, yb, beta=0.12)
        loss_val = 0.60 * loss_p + 1.15 * loss_g + 0.85 * loss_ev

        # Exact Law-of-Total-Expectation Dual-CB marginal supervision (ok_p0, ok_p1 & partial-success gains!)
        if dual_mode == "decomp" and ok_p0b is not None:
            is_d = (mode_b == 2)
            if is_d.any():
                idx_d = is_d.nonzero(as_tuple=True)[0]
                ab_d = ab[idx_d] - 4
                i0 = torch.tensor(PAIR[:, 0], device=DEVICE)[ab_d]
                i1 = torch.tensor(PAIR[:, 1], device=DEVICE)[ab_d]
                loss_pm = 0.5 * (
                    F.binary_cross_entropy_with_logits(pm_l_all[idx_d, i0], ok_p0b[idx_d]) +
                    F.binary_cross_entropy_with_logits(pm_l_all[idx_d, i1], ok_p1b[idx_d])
                )
                only0 = (ok_p0b[idx_d] > 0.5) & (ok_p1b[idx_d] < 0.5)
                only1 = (ok_p1b[idx_d] > 0.5) & (ok_p0b[idx_d] < 0.5)
                loss_gm = torch.tensor(0.0, device=DEVICE)
                if only0.any():
                    loss_gm = loss_gm + F.smooth_l1_loss(gm_all[idx_d[only0], i0[only0]], yb[idx_d[only0]], beta=0.12)
                if only1.any():
                    loss_gm = loss_gm + F.smooth_l1_loss(gm_all[idx_d[only1], i1[only1]], yb[idx_d[only1]], beta=0.12)
                loss_val = loss_val + 0.45 * loss_pm + 0.45 * loss_gm
    else:
        loss_val = F.smooth_l1_loss(ev_sel, yb, beta=0.12) + 0.05 * (p_l_sel ** 2).mean()

    with torch.no_grad():
        adv = (yb - ev_sel.detach()).clamp(-0.6, 0.8)
        awr_w = torch.exp(adv / 0.14).clamp(0.05, 8.0)
        awr_w = awr_w / awr_w.mean().clamp_min(1e-4)
    c_err = F.smooth_l1_loss(c_sel, cb, reduction="none", beta=0.5)
    dm = torch.zeros_like(c_err)
    dm[:, 0] = 1.0
    dm[mode_b == 2, 1] = 1.0
    dm[mode_b == 2, 2] = 1.0
    loss_u = (awr_w.unsqueeze(1) * c_err * dm).sum() / dm.sum().clamp_min(1.0)
    return loss_val + 0.18 * loss_u


def _gate_step(model, xb, eb, mb, c_costs, d_costs):
    B = len(xb)
    lam_c = torch.where(torch.rand(B, device=DEVICE) < 0.25, torch.zeros(B, device=DEVICE), (torch.rand(B, device=DEVICE) ** 1.6) * 0.0085)
    lam_d = torch.where(torch.rand(B, device=DEVICE) < 0.30, torch.zeros(B, device=DEVICE), (torch.rand(B, device=DEVICE) ** 1.6) * 0.00018)
    use_pr = torch.rand(B, 1, 1, device=DEVICE) < 0.70
    is_bad = torch.rand((B, 3, 3), device=DEVICE) < 0.35
    bad_v = torch.empty((B, 3, 3), device=DEVICE).uniform_(0.08, 0.48)
    good_v = torch.empty((B, 3, 3), device=DEVICE).uniform_(1.05, 1.40)
    peer_rel = torch.where(use_pr, torch.where(is_bad, bad_v, good_v), torch.ones((B, 3, 3), device=DEVICE))
    mb_eff = mb
    if model.disabled_modes:
        mb_eff = mb.clone()
        if 3 in model.disabled_modes:
            mb_eff[:, 7:10] = False
        if 2 in model.disabled_modes:
            mb_eff[:, 4:7] = False
    with torch.no_grad():
        ev_all, _, _, _ = model.forward_all_experts(xb, eb, peer_rel=peer_rel)
        net = (ev_all - lam_c.unsqueeze(1) * c_costs.unsqueeze(0) - lam_d.unsqueeze(1) * d_costs.unsqueeze(0)).masked_fill(~mb_eff, -1e9)
        q_reg = torch.stack([net[:, 0], net[:, 1:4].max(1).values, net[:, 4:7].max(1).values, net[:, 7:10].max(1).values], dim=1)
        for dm in model.disabled_modes:
            q_reg[:, dm] = -1e9
        best_r = q_reg.argmax(1)
        top2 = torch.topk(q_reg, 2, dim=1).values
        mw = 1.0 + 12.0 * (top2[:, 0] - top2[:, 1]).clamp(0.0, 0.25)
        soft = F.softmax(q_reg / 0.025, dim=1)
    logits = model.gate_logits(xb, eb, mb_eff, lam_c, lam_d, peer_rel=peer_rel)
    return (mw * (0.55 * (-(soft * F.log_softmax(logits, 1)).sum(1)) + 0.45 * F.cross_entropy(logits, best_r, reduction="none"))).mean()


def train_ecw_fedavg_v10_1(model_cls, model_kwargs, data: dict, v_base_hat: np.ndarray, *,
                           rounds: int = 18, gate_rounds: int = 18, local_epochs: int = 3,
                           use_receipt: bool = True, seed: int = 11,
                           layout_subset=None):
    """100% Decentralized ECW 8-bit Quantized FedAvg across 16 TRP clients inside `layout_subset`."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_tot = len(data["x"])
    trp_ids = data["trp_idx"]
    lay_ids = data["lay_idx"]
    in_sub = np.isin(lay_ids, layout_subset) if layout_subset is not None else np.ones(n_tot, dtype=bool)

    global_model = model_cls(**model_kwargs).to(DEVICE)
    is_moe = isinstance(global_model, SparsePhysMoE)
    dual_mode = getattr(global_model, "dual_mode", "iw")
    disabled_modes = getattr(global_model, "disabled_modes", ())

    y_gain_all = (causal_utility(data["se_tgt"]) - v_base_hat).astype(np.float32)
    ok_target_all = _get_ok_targets(data, dual_mode=dual_mode)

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
            torch.tensor(data["ok_p0"][idx], dtype=torch.float32, device=DEVICE),
            torch.tensor(data["ok_p1"][idx], dtype=torch.float32, device=DEVICE),
        ))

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
            xc, ec, ac, cc, okc, yc, op0c, op1c = client_data[a]
            if len(xc) == 0:
                continue
            local_m = model_cls(**model_kwargs).to(DEVICE)
            local_m.load_state_dict(base_sd)
            local_m.train()
            params = [p for n, p in local_m.named_parameters() if (not is_moe or not n.startswith("gate."))]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)

            bs = min(256, max(64, len(xc) // 4))
            for _ in range(local_epochs):
                perm = torch.randperm(len(xc), device=DEVICE)
                for i in range(0, len(xc), bs):
                    ix = perm[i : i + bs]
                    loss = _expert_step(local_m, xc[ix], ec[ix], ac[ix], cc[ix], okc[ix], yc[ix], use_receipt, disabled_modes, op0c[ix], op1c[ix])
                    if loss is None:
                        continue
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
                bs = min(256, max(64, len(xc) // 4))
                for _ in range(local_epochs):
                    perm = torch.randperm(len(xc), device=DEVICE)
                    for i in range(0, len(xc), bs):
                        ix = perm[i : i + bs]
                        loss_g = _gate_step(loc_m, xc[ix], ec[ix], mc[ix], c_costs, d_costs)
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
        "rounds_gate": gate_rounds if is_moe else 0,
        "ul_bytes_experts": int(ul_bytes_tot),
        "dl_bytes_experts": int(dl_bytes_tot),
        "bytes_per_round_experts": int(bytes_per_round),
        "gate_fl_bytes": int(gate_bytes_tot),
        "total_fl_bytes": int(ul_bytes_tot + dl_bytes_tot + gate_bytes_tot),
        "bytes_per_trp_per_round": float(bytes_per_round / L),
    }
    return global_model, ledger


def train_local_private_nofl_v10_1(model_cls, model_kwargs, data: dict, v_base_hat: np.ndarray, *,
                                   rounds: int = 18, gate_rounds: int = 18, local_epochs: int = 3,
                                   seed: int = 11, layout_subset=None):
    """GOLD-STANDARD FAIR FL CONTROL (`Local_Private_NoFL`):
    Same offline fold `layout_subset`, SAME SparsePhysMoE architecture, SAME loss, SAME total epochs
    (`rounds * local_epochs` expert + `gate_rounds * local_epochs` gate), ZERO FedAvg sharing!
    Each TRP `a in 0..15` trains its OWN private model strictly on its own `trp_idx == a` observations.
    """
    n_tot = len(data["x"])
    trp_ids = data["trp_idx"]
    lay_ids = data["lay_idx"]
    in_sub = np.isin(lay_ids, layout_subset) if layout_subset is not None else np.ones(n_tot, dtype=bool)

    y_gain_all = (causal_utility(data["se_tgt"]) - v_base_hat).astype(np.float32)
    dual_mode = model_kwargs.get("dual_mode", "decomp")
    ok_target_all = _get_ok_targets(data, dual_mode=dual_mode)
    c_costs = torch.tensor(CTRL_COSTS, dtype=torch.float32, device=DEVICE)
    d_costs = torch.tensor(DATA_COSTS, dtype=torch.float32, device=DEVICE)

    priv_models = []
    for a in range(L):
        torch.manual_seed(seed * 1000 + a)
        m = model_cls(**model_kwargs).to(DEVICE)
        is_moe = isinstance(m, SparsePhysMoE)
        disabled_modes = getattr(m, "disabled_modes", ())

        idx = np.flatnonzero(in_sub & (trp_ids == a) & (data["act"] > 0))
        xc = torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE)
        ec = torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE)
        ac = torch.tensor(data["act"][idx], dtype=torch.long, device=DEVICE)
        cc = torch.tensor(data["ctrl"][idx], dtype=torch.float32, device=DEVICE)
        okc = torch.tensor(ok_target_all[idx], dtype=torch.float32, device=DEVICE)
        yc = torch.tensor(y_gain_all[idx], dtype=torch.float32, device=DEVICE)
        op0c = torch.tensor(data["ok_p0"][idx], dtype=torch.float32, device=DEVICE)
        op1c = torch.tensor(data["ok_p1"][idx], dtype=torch.float32, device=DEVICE)

        # Match EXACT same expert training schedule (rounds x local_epochs) without FedAvg!
        params = [p for n, p in m.named_parameters() if (not is_moe or not n.startswith("gate."))]
        bs = min(256, max(64, len(xc) // 4))
        m.train()
        for rnd in range(rounds):
            lr = 3.0e-3 * (0.5 * (1.0 + np.cos(np.pi * rnd / rounds))) + 3e-4
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)
            for _ in range(local_epochs):
                perm = torch.randperm(len(xc), device=DEVICE)
                for i in range(0, len(xc), bs):
                    ix = perm[i : i + bs]
                    loss = _expert_step(m, xc[ix], ec[ix], ac[ix], cc[ix], okc[ix], yc[ix], True, disabled_modes, op0c[ix], op1c[ix])
                    if loss is None:
                        continue
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()

        # Match EXACT same RegimeGate training schedule (gate_rounds x local_epochs) without FedAvg!
        if is_moe:
            idx_g = np.flatnonzero(in_sub & (trp_ids == a))
            xg = torch.tensor(data["x"][idx_g], dtype=torch.float32, device=DEVICE)
            eg = torch.tensor(data["e"][idx_g], dtype=torch.float32, device=DEVICE)
            mg = torch.tensor(data["mask"][idx_g], dtype=torch.bool, device=DEVICE)
            for n, p in m.named_parameters():
                p.requires_grad_(n.startswith("gate."))
            m.eval(); m.gate.train()
            bs_g = min(256, max(64, len(xg) // 4))
            for gr in range(gate_rounds):
                lr_g = 3.5e-3 * (0.5 * (1.0 + np.cos(np.pi * gr / gate_rounds))) + 4e-4
                opt_g = torch.optim.AdamW(m.gate.parameters(), lr=lr_g, weight_decay=1e-4)
                for _ in range(local_epochs):
                    perm = torch.randperm(len(xg), device=DEVICE)
                    for i in range(0, len(xg), bs_g):
                        ix = perm[i : i + bs_g]
                        loss_g = _gate_step(m, xg[ix], eg[ix], mg[ix], c_costs, d_costs)
                        opt_g.zero_grad(); loss_g.backward()
                        torch.nn.utils.clip_grad_norm_(m.gate.parameters(), 2.0)
                        opt_g.step()
            for p in m.parameters():
                p.requires_grad_(True)
        m.eval()
        priv_models.append(m)
    return priv_models


class AsyncFeedbackBus:
    """Exact Physical Asynchronous Feedback Arrival Queue (ZERO t+1 leak!)."""
    def __init__(self, se_delay_slots: int = 3, timeout_slots: int = 3):
        self.se_delay_slots = se_delay_slots
        self.timeout_slots = timeout_slots
        self.receipt_q = []
        self.se_q = []
        self._seq = 0

    def push_slot(self, slot_t: int, truth, receipts, se_delta: np.ndarray, actions: np.ndarray, nbr_ids: np.ndarray):
        for (src, dst, bits, code) in receipts:
            if code == 2:
                avail = slot_t + self.timeout_slots
            else:
                rev_slots = max(1, int(np.ceil(float(truth.bh[dst, src]) / 0.5)))
                avail = slot_t + 1 + rev_slots  # Strictly >= slot_t + 2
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
                 use_receipts: bool = True, fedper_only: bool = False, gamma: float = 1.0,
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
        self._pending_jt_ok = {}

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
        g = self.gamma
        if self.fedper_only:
            for (src, dst, bits, code, origin_slot) in arr_rcpts:
                m = 3 if bits == 48 else 1
                if g < 1.0:
                    self.mode_ok[src, m] *= g; self.mode_tot[src, m] *= g
                self.mode_ok[src, m] += (1.0 if code == 0 else 0.0)
                self.mode_tot[src, m] += 1.0
            return

        if self.use_receipts:
            for (src, dst, bits, code, origin_slot) in arr_rcpts:
                arrived = 1.0 if code != 2 else 0.0
                if g < 1.0:
                    self.arr_ok[src, dst] *= g; self.arr_tot[src, dst] *= g
                self.arr_ok[src, dst] += arrived; self.arr_tot[src, dst] += 1.0
                if code != 2:
                    ok = 1.0 if code == 0 else 0.0
                    if bits == 24:
                        if g < 1.0:
                            self.cb_ok[src, dst] *= g; self.cb_arr[src, dst] *= g
                        self.cb_ok[src, dst] += ok; self.cb_arr[src, dst] += 1.0
                    elif bits == 48:
                        if g < 1.0:
                            self.jt_ok[src, dst] *= g; self.jt_arr[src, dst] *= g
                        self.jt_ok[src, dst] += ok; self.jt_arr[src, dst] += 1.0
                        if code == 0:
                            self._pending_jt_ok[(origin_slot, src)] = dst
            for (origin_slot, acts_o, nbrs_o, se_d_o) in arr_se:
                for src in range(self.n_trps):
                    key = (origin_slot, src)
                    if key in self._pending_jt_ok:
                        dst = self._pending_jt_ok.pop(key)
                        eff = float(np.clip((float(se_d_o[src]) + 0.04) / 0.26, 0.05, 1.35))
                        if g < 1.0:
                            self.jt_coh_sum[src, dst] *= g; self.jt_coh_cnt[src, dst] *= g
                        self.jt_coh_sum[src, dst] += eff; self.jt_coh_cnt[src, dst] += 1.0
        else:
            for (origin_slot, acts_o, nbrs_o, se_d_o) in arr_se:
                for a in range(len(acts_o)):
                    act_id = int(acts_o[a])
                    if act_id == 0:
                        continue
                    pseudo_ok = float(np.clip((float(se_d_o[a]) + 0.06) / 0.28, 0.0, 1.0))
                    m = int(MODES[act_id])
                    if m == 1:
                        b = int(nbrs_o[a, FIRST[act_id]])
                        if g < 1.0:
                            self.cb_ok[a, b] *= g; self.cb_arr[a, b] *= g
                        self.cb_ok[a, b] += 0.35 * pseudo_ok; self.cb_arr[a, b] += 0.35
                    elif m == 2:
                        for c_i in (FIRST[act_id], SECOND[act_id]):
                            b = int(nbrs_o[a, c_i])
                            if g < 1.0:
                                self.cb_ok[a, b] *= g; self.cb_arr[a, b] *= g
                            self.cb_ok[a, b] += 0.20 * pseudo_ok; self.cb_arr[a, b] += 0.20
                    elif m == 3:
                        b = int(nbrs_o[a, FIRST[act_id]])
                        if g < 1.0:
                            self.jt_ok[a, b] *= g; self.jt_arr[a, b] *= g
                        self.jt_ok[a, b] += 0.35 * pseudo_ok; self.jt_arr[a, b] += 0.35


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

    eff_ii = ii * available * cb_r
    top = np.argsort(-eff_ii)
    a, b = top[:2]
    allow = (not cb_only) & (x.datatx[nb] >= DATA) & (c >= 48) & available & (x.tx >= 48)
    jt_score = beta * (x.drift[nb] ** 2) * jt_r * allow
    jt = int(jt_score.argmax())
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


def _record_slot_metrics(ls, res, se_loc, on, rcpt_b, mode_vec, slot_idx: int, steady_start: int, acc: dict):
    """Complete per-slot accounting: Network Outage, Baseline-Outage Rescue Rate, Targeted Weak-UE Outage,
    Weak-UE Gap, Wasted Control Bits, 3-Group Ordinary UE Drops & Per-Slot Worst Bystander!
    """
    ord_mask = on & (se_loc >= R)
    base_fail_mask = on & (se_loc < R)
    n_active = int(on.sum())
    n_ord = int(ord_mask.sum())
    n_base_fail = int(base_fail_mask.sum())
    n_rescued = int((base_fail_mask & (res.se >= R)).sum())
    n_new_out = int((ord_mask & (res.se < R)).sum())
    j_ok = int(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if n_ord > 0 else 1

    # Sender-identified target weak UEs (pre-slot `ls[a].target` whose baseline SE < R)
    tgt_idx = np.array([a * K + ls[a].target for a in range(L)], dtype=np.int64)
    tgt_fail_mask = on[tgt_idx] & (se_loc[tgt_idx] < R)
    n_tgt_weak = int(tgt_fail_mask.sum())
    n_tgt_still_out = int((tgt_fail_mask & (res.se[tgt_idx] < R)).sum())
    weak_gap_sum = float(np.maximum(0.0, R - res.se[base_fail_mask]).sum()) if n_base_fail > 0 else 0.0

    tgt_ues = set(); helper_trps = set(); req_trps = set()
    for p in res.accepted:
        u = decode(p.payload)
        tgt_ues.add(u[1]); helper_trps.add(p.dst); req_trps.add(p.src)

    h_mask = ord_mask & np.isin(A, list(helper_trps))
    r_mask = ord_mask & (~h_mask) & np.isin(A, list(req_trps))
    b_mask = ord_mask & (~h_mask) & (~r_mask)
    for ku in tgt_ues:
        r_mask[ku] = False; b_mask[ku] = False

    h_drop = np.maximum(0.0, (se_loc[h_mask] - res.se[h_mask]) / np.maximum(se_loc[h_mask], EPS)) if h_mask.any() else np.empty(0)
    r_drop = np.maximum(0.0, (se_loc[r_mask] - res.se[r_mask]) / np.maximum(se_loc[r_mask], EPS)) if r_mask.any() else np.empty(0)
    b_drop = np.maximum(0.0, (se_loc[b_mask] - res.se[b_mask]) / np.maximum(se_loc[b_mask], EPS)) if b_mask.any() else np.empty(0)

    n_sent = len(res.sent)
    n_ok = sum(1 for p in res.sent if res.status[p] == "ok")
    wasted_b = sum(p.bits for p in res.sent if res.status[p] != "ok") / L

    acc["se"].append(res.se); acc["loc"].append(se_loc); acc["on"].append(on)
    acc["ctrl"].append(int(res.ctrl.sum()) / L)
    acc["data"].append(int(res.data.sum()) / L)
    acc["rcpt"].append(int(rcpt_b.sum()) / L)
    acc["wasted_ctrl"].append(float(wasted_b))
    acc["ok_slot"].append(n_ok); acc["sent_slot"].append(n_sent)
    acc["rescued_slot"].append(n_rescued); acc["base_fail_slot"].append(n_base_fail)
    acc["modes_slot"].append(mode_vec.copy())
    acc["full_ord_new"] += n_new_out; acc["full_ord_tot"] += n_ord

    if slot_idx >= steady_start:
        acc["st_active_ues"] += n_active
        acc["st_ord_new"] += n_new_out; acc["st_ord_tot"] += n_ord
        acc["st_base_fail"] += n_base_fail; acc["st_rescued"] += n_rescued
        acc["st_tgt_weak"] += n_tgt_weak; acc["st_tgt_still_out"] += n_tgt_still_out
        acc["st_weak_gap_sum"] += weak_gap_sum
        acc["st_joint_ok"] += j_ok; acc["st_slots"] += 1
        acc["st_ok"] += n_ok; acc["st_sent"] += n_sent
        for m_v in mode_vec:
            acc["mode_counts"][int(m_v)] += 1
        if len(h_drop):
            acc["st_donor_ue"].append(h_drop)
        if len(r_drop):
            acc["st_req_ue"].append(r_drop)
        if len(b_drop):
            acc["st_byst_ue"].append(b_drop)
            acc["st_byst_slot"].append(float(b_drop.max()))


def _new_acc():
    return {
        "se": [], "loc": [], "on": [], "ctrl": [], "data": [], "rcpt": [], "wasted_ctrl": [],
        "ok_slot": [], "sent_slot": [], "rescued_slot": [], "base_fail_slot": [], "modes_slot": [],
        "full_ord_new": 0, "full_ord_tot": 0,
        "st_active_ues": 0, "st_ord_new": 0, "st_ord_tot": 0,
        "st_base_fail": 0, "st_rescued": 0, "st_tgt_weak": 0, "st_tgt_still_out": 0, "st_weak_gap_sum": 0.0,
        "st_joint_ok": 0, "st_slots": 0, "st_ok": 0, "st_sent": 0,
        "st_donor_ue": [], "st_req_ue": [], "st_byst_ue": [], "st_byst_slot": [],
        "mode_counts": np.zeros(4, dtype=np.int64),
        "dispatch_counts": np.zeros(4, dtype=np.int64),
    }


def _finalize_acc(acc):
    return {
        "se": np.stack(acc["se"]), "loc": np.stack(acc["loc"]), "on": np.stack(acc["on"]),
        "ctrl": np.array(acc["ctrl"]), "data": np.array(acc["data"]), "rcpt": np.array(acc["rcpt"]),
        "wasted_ctrl": np.array(acc["wasted_ctrl"]),
        "ok_slot": np.array(acc["ok_slot"], dtype=np.int32),
        "sent_slot": np.array(acc["sent_slot"], dtype=np.int32),
        "rescued_slot": np.array(acc["rescued_slot"], dtype=np.int32),
        "base_fail_slot": np.array(acc["base_fail_slot"], dtype=np.int32),
        "modes_slot": np.stack(acc["modes_slot"]),
        "full_ord_new": acc["full_ord_new"], "full_ord_tot": acc["full_ord_tot"],
        "st_active_ues": acc["st_active_ues"], "st_ord_new": acc["st_ord_new"], "st_ord_tot": acc["st_ord_tot"],
        "st_base_fail": acc["st_base_fail"], "st_rescued": acc["st_rescued"],
        "st_tgt_weak": acc["st_tgt_weak"], "st_tgt_still_out": acc["st_tgt_still_out"],
        "st_weak_gap_sum": acc["st_weak_gap_sum"],
        "st_joint_ok": acc["st_joint_ok"], "st_slots": acc["st_slots"],
        "st_ok": acc["st_ok"], "st_sent": acc["st_sent"],
        "st_donor_ue": np.concatenate(acc["st_donor_ue"]) if acc["st_donor_ue"] else np.zeros(1),
        "st_req_ue": np.concatenate(acc["st_req_ue"]) if acc["st_req_ue"] else np.zeros(1),
        "st_byst_ue": np.concatenate(acc["st_byst_ue"]) if acc["st_byst_ue"] else np.zeros(1),
        "st_byst_slot": np.array(acc["st_byst_slot"]) if acc["st_byst_slot"] else np.zeros(1),
        "mode_counts": acc["mode_counts"],
        "dispatch_counts": acc["dispatch_counts"],
    }


@torch.no_grad()
def run_online_v10_1(model, pre_steps, lam_ctrl: float = 0.0, lam_data: float = 0.0, *,
                     mode: str = "pfed", gamma: float = 1.0,
                     rule_policy: int = 4, rule_opp_thresh: float = -99.0,
                     cui_siir: bool = False, cb_only: bool = False,
                     steady_start: int = 40, device=DEVICE):
    """Unified V10.1 online runner with TRUE async queues AND exact steady-state gate dispatch tracking!"""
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
            mode_vec = np.zeros(L, dtype=np.int64)
            for p in res.sent:
                u = decode(p.payload)
                mode_vec[p.src] = int(u[0])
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
                act_t, ctrl_t, reg_t = model.infer_sparse(
                    xt, et, mt, lam_ctrl, lam_data, peer_rel=peer_rel_t, local_gate_bias=bias_t, track_stats=False,
                )
                if t_idx >= steady_start:
                    reg_np = reg_t.cpu().numpy()
                    for r_id in range(4):
                        acc["dispatch_counts"][r_id] += int(np.sum(reg_np == r_id))
            else:
                act_t, ctrl_t, _ = model.infer_dense(xt, et, mt, lam_ctrl, lam_data, peer_rel=peer_rel_t)
            actions = act_t.cpu().numpy()
            ctrls = ctrl_t.cpu().numpy()
            mode_vec = MODES[actions]
            params = parameterize(gx, ex, actions, ctrls)
            frames = build_frames(ls, actions, params, mk)
            res = execute(ls, truth, policy=4, manual=frames)
            bill_rcpt = (mode in ("pfed", "fedper"))
            proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=bill_rcpt)

        if adapter is not None:
            se_delta = np.zeros(L, dtype=np.float64)
            for a_i in range(L):
                tgt = ls[a_i].target
                se_delta[a_i] = float(proxy[a_i, tgt]) / 16.0 - float((ls[a_i].preview or ls[a_i]).r[tgt])
            bus.push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

        _record_slot_metrics(ls, res, se_loc, on, rcpt_b, mode_vec, t_idx, steady_start, acc)

    return _finalize_acc(acc)


@torch.no_grad()
def run_online_per_trp_v10_1(priv_models: list, pre_steps, lam_ctrl: float = 0.0, lam_data: float = 0.0, *,
                             mode: str = "pfed", gamma: float = 1.0,
                             steady_start: int = 40, device=DEVICE):
    """Run 16 independent per-TRP private models (`Local_Private_NoFL`) with EXACT same async adapter & sparse gate!"""
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    adapter = OnlinePeerAdapterV3(use_receipts=True, fedper_only=False, gamma=gamma) if mode == "pfed" else None
    acc = _new_acc()

    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        if adapter is not None:
            arr_rcpts, arr_se = bus.pop_arrived(t_idx)
            adapter.ingest_arrived(arr_rcpts, arr_se)

        gx, ex, mk, nbr_ids = extract_features(ls)
        on = truth.ids >= 0
        pr_np = adapter.query(nbr_ids)[0] if adapter is not None else None

        actions = np.zeros(L, dtype=np.int64)
        ctrls = np.zeros((L, 3), dtype=np.float32)
        for a in range(L):
            xt = torch.tensor(gx[a : a + 1], dtype=torch.float32, device=device)
            et = torch.tensor(ex[a : a + 1], dtype=torch.float32, device=device)
            mt = torch.tensor(mk[a : a + 1], dtype=torch.bool, device=device)
            pt = torch.tensor(pr_np[a : a + 1], dtype=torch.float32, device=device) if pr_np is not None else None
            act_t, ctrl_t, reg_t = priv_models[a].infer_sparse(xt, et, mt, lam_ctrl, lam_data, peer_rel=pt, track_stats=False)
            actions[a] = int(act_t.item())
            ctrls[a] = ctrl_t[0].cpu().numpy()
            if t_idx >= steady_start:
                acc["dispatch_counts"][int(reg_t.item())] += 1

        params = parameterize(gx, ex, actions, ctrls)
        frames = build_frames(ls, actions, params, mk)
        res = execute(ls, truth, policy=4, manual=frames)
        bill_rcpt = (mode == "pfed")
        proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=bill_rcpt)

        if adapter is not None:
            se_delta = np.zeros(L, dtype=np.float64)
            for a_i in range(L):
                tgt = ls[a_i].target
                se_delta[a_i] = float(proxy[a_i, tgt]) / 16.0 - float((ls[a_i].preview or ls[a_i]).r[tgt])
            bus.push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

        _record_slot_metrics(ls, res, se_loc, on, rcpt_b, MODES[actions], t_idx, steady_start, acc)

    return _finalize_acc(acc)


def run_local_online_v10_1(pre_steps, lam_ctrl: float, lam_data: float, *,
                           use_adapter: bool = True, seed: int = 0, steady_start: int = 40):
    """FIXED Online Cold-Start Local Learning (0 offline prior, 0 FL).
    P0 BUG FIX: `rcpt_cache` persists across slots (t+2 receipts NEVER dropped before t+3 SE arrival!),
    and when `use_adapter=False` (no receipts), probability head is NOT corrupted with fake ok=0 labels!
    """
    rng = np.random.default_rng(seed + 77)
    local_models = [SparsePhysMoE().to(DEVICE) for _ in range(L)]
    for a, m in enumerate(local_models):
        torch.manual_seed(seed * 31 + a)
        m.eval()
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    adapter = OnlinePeerAdapterV3(use_receipts=True) if use_adapter else None
    bufs = [{"x": [], "e": [], "act": [], "ok": [], "se": []} for _ in range(L)]
    pending_buf = {}
    rcpt_cache = {}  # PERSISTENT cross-slot receipt cache (fixes Codex Problem 1!)
    t_plus_2_matched = 0

    acc = _new_acc()
    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        arr_rcpts, arr_se = bus.pop_arrived(t_idx)
        if adapter is not None:
            adapter.ingest_arrived(arr_rcpts, arr_se)

        # Accumulate arrived receipts across slots (arrives at t+2 or t+3!)
        for (src, dst, bits, code, o_slot) in arr_rcpts:
            rcpt_cache.setdefault((o_slot, src), []).append((dst, 1.0 if code == 0 else 0.0, t_idx - o_slot))

        for (o_slot, acts_o, nbrs_o, se_d_o) in arr_se:
            for a in range(L):
                key = (o_slot, a)
                if key in pending_buf:
                    rec = pending_buf.pop(key)
                    rcpts_a = rcpt_cache.pop(key, [])
                    for _, _, lag in rcpts_a:
                        if lag == 2:
                            t_plus_2_matched += 1
                    aid = rec["act"]
                    md = int(MODES[aid])
                    if md == 0:
                        ok_v = 1.0
                    elif use_adapter and rcpts_a:
                        if md == 2:
                            rmap = {d: v for d, v, _ in rcpts_a}
                            i0, i1 = int(FIRST[aid]), int(SECOND[aid])
                            ii0 = float(np.expm1(max(0.0, rec["e"][i0, 0])))
                            ii1 = float(np.expm1(max(0.0, rec["e"][i1, 0])))
                            v0 = rmap.get(int(rec["nbr"][i0]), 0.0)
                            v1 = rmap.get(int(rec["nbr"][i1]), 0.0)
                            ok_v = (ii0 * v0 + ii1 * v1) / max(ii0 + ii1, EPS)
                        else:
                            ok_v = float(max(v for _, v, _ in rcpts_a))
                    else:
                        ok_v = -1.0  # Sentinel: no receipt available -> skip BCE loss cleanly!
                    bufs[a]["x"].append(rec["x"]); bufs[a]["e"].append(rec["e"])
                    bufs[a]["act"].append(aid); bufs[a]["ok"].append(ok_v)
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
                    loss = F.smooth_l1_loss(ev_all[ar, aa], ya, beta=0.15)
                    has_r = oka >= 0.0
                    if has_r.any():
                        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(pl_all[ar[has_r], aa[has_r]], oka[has_r])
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
                actions[a] = int(rng.choice(feas)); ctrls[a, 0] = 1.0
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
                    actions[a] = act_a; ctrls[a] = c_all[0, act_a].cpu().numpy()

        params = parameterize(gx, ex, actions, ctrls)
        frames = build_frames(ls, actions, params, mk)
        res = execute(ls, truth, policy=4, manual=frames)
        proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=use_adapter)

        se_delta = np.zeros(L, dtype=np.float64)
        for a in range(L):
            tgt = ls[a].target
            pred_r = float((ls[a].preview or ls[a]).r[tgt])
            se_delta[a] = float(proxy[a, tgt]) / 16.0 - pred_r
            pending_buf[(t_idx, a)] = {"x": gx[a], "e": ex[a], "act": int(actions[a]), "pred_r": pred_r, "nbr": nbr_ids[a].copy()}
        bus.push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

        _record_slot_metrics(ls, res, se_loc, on, rcpt_b, MODES[actions], t_idx, steady_start, acc)

    out = _finalize_acc(acc)
    out["t_plus_2_matched"] = int(t_plus_2_matched)
    return out


def summarize_v10_1(runs: list, windows=((0, 20), (20, 40), (40, 80), (80, 120), (120, 160)), steady_start: int = 40):
    """Complete unified steady-state [steady_start:] summary preserving BOTH pooled AND per-slot worst bystander P90!"""
    lay_out, lay_loc, lay_p5, lay_ctrl, lay_data, lay_ok = [], [], [], [], [], []
    lay_rescue, lay_tgt_out, lay_weak_gap, lay_wasted, lay_res_per_100b = [], [], [], [], []
    lay_new_out, lay_joint, lay_byst_p90, lay_byst_worst_p90 = [], [], [], []
    lay_active_ues, lay_ord_ues, lay_base_fail = [], [], []
    win_out = {f"{s}_{e}": [] for s, e in windows}
    win_rel = {f"{s}_{e}": [] for s, e in windows}
    b_ue_all, r_ue_all, d_ue_all, b_sl_all = [], [], [], []
    m_cnt = np.zeros(4, dtype=np.int64)
    disp_cnt = np.zeros(4, dtype=np.int64)
    full_ord_new = full_ord_tot = 0

    for r in runs:
        se, loc, on = r["se"], r["loc"], r["on"]
        se_s = se[steady_start:][on[steady_start:]]
        loc_s = loc[steady_start:][on[steady_start:]]
        lay_out.append(100.0 * float(np.mean(se_s < R)))
        lay_loc.append(100.0 * float(np.mean(loc_s < R)))
        lay_p5.append(float(np.percentile(se_s, 5)))
        ctrl_tot = float(np.mean(r["ctrl"][steady_start:] + r["rcpt"][steady_start:]))
        lay_ctrl.append(ctrl_tot)
        lay_data.append(float(np.mean(r["data"][steady_start:])))
        lay_wasted.append(float(np.mean(r["wasted_ctrl"][steady_start:])))
        lay_ok.append(100.0 * r["st_ok"] / max(r["st_sent"], 1))
        lay_rescue.append(100.0 * r["st_rescued"] / max(r["st_base_fail"], 1))
        lay_tgt_out.append(100.0 * r["st_tgt_still_out"] / max(r["st_tgt_weak"], 1))
        lay_weak_gap.append(float(r["st_weak_gap_sum"] / max(r["st_base_fail"], 1)))
        tot_bits_steady = float(np.sum(r["ctrl"][steady_start:] + r["rcpt"][steady_start:]) * L)
        lay_res_per_100b.append(100.0 * r["st_rescued"] / max(tot_bits_steady, 1.0))
        lay_new_out.append(100.0 * r["st_ord_new"] / max(r["st_ord_tot"], 1))
        lay_joint.append(100.0 * r["st_joint_ok"] / max(r["st_slots"], 1))
        lay_byst_p90.append(100.0 * float(np.percentile(r["st_byst_ue"], 90)))
        lay_byst_worst_p90.append(100.0 * float(np.percentile(r["st_byst_slot"], 90)))
        lay_active_ues.append(int(r["st_active_ues"]))
        lay_ord_ues.append(int(r["st_ord_tot"]))
        lay_base_fail.append(int(r["st_base_fail"]))
        full_ord_new += int(r["full_ord_new"]); full_ord_tot += int(r["full_ord_tot"])
        b_ue_all.append(r["st_byst_ue"]); r_ue_all.append(r["st_req_ue"])
        d_ue_all.append(r["st_donor_ue"]); b_sl_all.append(r["st_byst_slot"])
        m_cnt += r["mode_counts"]
        disp_cnt += r["dispatch_counts"]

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
    disp_tot = int(disp_cnt.sum())
    disp_fracs = (disp_cnt / max(disp_tot, 1)).tolist() if disp_tot > 0 else [0.0, 0.0, 0.0, 0.0]

    return {
        "steady_start_slot": steady_start,
        "steady_active_ue_slots_total": int(sum(lay_active_ues)),
        "steady_ord_ue_slots_total": int(sum(lay_ord_ues)),
        "steady_base_fail_ue_slots_total": int(sum(lay_base_fail)),
        "steady_net_outage_pct": out_m,
        "steady_local_opt_pct": loc_m,
        "steady_rel_drop_pct": 100.0 * (loc_m - out_m) / max(loc_m, EPS),
        "steady_abs_drop_pp": loc_m - out_m,
        "steady_rescue_rate_pct": float(np.mean(lay_rescue)),
        "steady_weak_tgt_outage_pct": float(np.mean(lay_tgt_out)),
        "steady_weak_gap_se": float(np.mean(lay_weak_gap)),
        "steady_p5_se": float(np.mean(lay_p5)),
        "steady_total_ctrl_bits_incl_receipt": float(np.mean(lay_ctrl)),
        "steady_max_layout_ctrl_bits": float(np.max(lay_ctrl)),
        "steady_wasted_ctrl_bits": float(np.mean(lay_wasted)),
        "steady_rescued_per_100b": float(np.mean(lay_res_per_100b)),
        "steady_data_bits": float(np.mean(lay_data)),
        "steady_pkt_ok_pct": float(np.mean(lay_ok)),
        "steady_new_ord_out_pct": float(np.mean(lay_new_out)),
        "max_layout_new_ord_out_pct": float(np.max(lay_new_out)),
        "n_layouts_new_out_gt_005": int(sum(x > 0.05 for x in lay_new_out)),
        "full_window_new_ord_out_pct": 100.0 * full_ord_new / max(full_ord_tot, 1),
        "steady_joint_prot_pct": float(np.mean(lay_joint)),
        "min_layout_joint_prot_pct": float(np.min(lay_joint)),
        "steady_strict_bystander_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_ue_all), 90)),
        "steady_strict_bystander_worst_slot_p90_pct": 100.0 * float(np.percentile(np.concatenate(b_sl_all), 90)),
        "steady_requester_nontgt_p90_pct": 100.0 * float(np.percentile(np.concatenate(r_ue_all), 90)),
        "steady_helper_donor_p90_pct": 100.0 * float(np.percentile(np.concatenate(d_ue_all), 90)),
        "steady_mode_fracs": (m_cnt / max(int(m_cnt.sum()), 1)).tolist(),
        "confirm_dispatch_fracs": disp_fracs,
        "confirm_dispatch_total": disp_tot,
        "cold_start_outage": {k: float(np.mean(v)) for k, v in win_out.items() if v},
        "cold_start_rel_drop": {k: float(np.mean(v)) for k, v in win_rel.items() if v},
        "per_layout_outage": lay_out,
        "per_layout_rescue": lay_rescue,
        "per_layout_tgt_out": lay_tgt_out,
        "per_layout_p5": lay_p5,
        "per_layout_ok_pct": lay_ok,
        "per_layout_ctrl": lay_ctrl,
        "per_layout_wasted": lay_wasted,
        "per_layout_res_per_100b": lay_res_per_100b,
        "per_layout_data": lay_data,
        "per_layout_new_out": lay_new_out,
        "per_layout_joint": lay_joint,
        "per_layout_strict_byst_p90": lay_byst_p90,
        "per_layout_strict_byst_worst_slot_p90": lay_byst_worst_p90,
    }


def summarize_dynamic_v10_1(runs: list, shock_slots=(80, 160), windows=((30, 80), (80, 105), (105, 160), (160, 185), (185, 240))):
    """Comprehensive Dynamic Two-Shock Non-Stationary Analytics (Codex recommended metrics!):
    Computes post-shock outage, transient outage, execution efficiency, wasted control bits,
    rescued UEs per 100 control bits, collaboration recovery time (slots), and regime-switch rate!
    """
    base = summarize_v10_1(runs, windows=windows, steady_start=80)
    trans_out, trans_ok, rec_times, mode_sw_rates = [], [], [], []
    s1, s2 = shock_slots
    for r in runs:
        se, on = r["se"], r["on"]
        t_mask = np.zeros(len(se), dtype=bool)
        t_mask[s1 : s1 + 25] = True
        t_mask[s2 : s2 + 25] = True
        se_tr = se[t_mask][on[t_mask]]
        trans_out.append(100.0 * float(np.mean(se_tr < R)))
        trans_ok.append(100.0 * float(r["ok_slot"][t_mask].sum()) / max(int(r["sent_slot"][t_mask].sum()), 1))

        # Recovery time after Shock 1 & Shock 2: slots until 6-slot rolling ok% >= 90% of pre-shock ok%
        pre_ok = float(r["ok_slot"][30:s1].sum()) / max(int(r["sent_slot"][30:s1].sum()), 1)
        tgt_ok = 0.90 * pre_ok
        rt_lay = []
        for sc in shock_slots:
            rec = 60
            for d in range(1, 61):
                lo = sc + d
                hi = min(len(se), lo + 6)
                if hi <= lo:
                    break
                ok_win = float(r["ok_slot"][lo:hi].sum()) / max(int(r["sent_slot"][lo:hi].sum()), 1)
                if ok_win >= tgt_ok:
                    rec = d
                    break
            rt_lay.append(rec)
        rec_times.append(float(np.mean(rt_lay)))

        # Mode switch rate in post-shock 20-slot windows vs pre-shock 20-slot dominant mode per TRP
        ms = r["modes_slot"]  # (T, L)
        pre_dom = np.array([np.bincount(ms[40:s1, a], minlength=4).argmax() for a in range(L)])
        post1 = ms[s1 + 5 : s1 + 35]
        mode_sw_rates.append(100.0 * float(np.mean(post1 != pre_dom[None, :])))

    base.update({
        "transient_outage_pct": float(np.mean(trans_out)),
        "transient_ok_pct": float(np.mean(trans_ok)),
        "recovery_time_slots": float(np.mean(rec_times)),
        "post_shock_mode_switch_pct": float(np.mean(mode_sw_rates)),
        "per_layout_transient_out": trans_out,
        "per_layout_transient_ok": trans_ok,
        "per_layout_recovery_slots": rec_times,
    })
    return base


def calibrate_online_price_v10_1(model, cal_steps_list, target_total_ctrl: float, target_data: float,
                                 mode: str, gamma: float = 1.0, cb_only: bool = False,
                                 per_trp_models=None):
    lam_d = 0.0
    if not cb_only:
        # Fast check at lam_d=0.0 first (skips 7 wasted bisections whenever CJT data is already <= target_data!)
        if per_trp_models is not None:
            rs0 = [run_online_per_trp_v10_1(per_trp_models, st, 0.001, 0.0, mode=mode, gamma=gamma, steady_start=20) for st in cal_steps_list]
        else:
            rs0 = [run_online_v10_1(model, st, 0.001, 0.0, mode=mode, gamma=gamma, cb_only=False, steady_start=20) for st in cal_steps_list]
        if float(np.mean([r["data"][20:].mean() for r in rs0])) > target_data:
            lo_d, hi_d = 0.0, 0.0005
            for _ in range(7):
                mid = 0.5 * (lo_d + hi_d)
                if per_trp_models is not None:
                    rs = [run_online_per_trp_v10_1(per_trp_models, st, 0.001, mid, mode=mode, gamma=gamma, steady_start=20) for st in cal_steps_list]
                else:
                    rs = [run_online_v10_1(model, st, 0.001, mid, mode=mode, gamma=gamma, cb_only=False, steady_start=20) for st in cal_steps_list]
                d_bits = float(np.mean([r["data"][20:].mean() for r in rs]))
                if d_bits > target_data:
                    lo_d = mid
                else:
                    hi_d = mid
            lam_d = hi_d

    lo_c, hi_c = 0.0, 0.015
    for _ in range(10):
        mid = 0.5 * (lo_c + hi_c)
        if per_trp_models is not None:
            rs = [run_online_per_trp_v10_1(per_trp_models, st, mid, lam_d, mode=mode, gamma=gamma, steady_start=20) for st in cal_steps_list]
        else:
            rs = [run_online_v10_1(model, st, mid, lam_d, mode=mode, gamma=gamma, cb_only=cb_only, steady_start=20) for st in cal_steps_list]
        c_bits = float(np.mean([(r["ctrl"][20:] + r["rcpt"][20:]).mean() for r in rs]))
        if c_bits > target_total_ctrl:
            lo_c = mid
        else:
            hi_c = mid
    return float(0.5 * (lo_c + hi_c)), float(lam_d)


def calibrate_rule_opp_v10_1(cal_steps_list, target_total_ctrl: float, mode: str = "rule",
                             cb_only: bool = False, gamma: float = 1.0):
    lo, hi = 0.0, 2.5
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        rs = [run_online_v10_1(None, st, mode=mode, gamma=gamma, rule_policy=4, rule_opp_thresh=mid, cb_only=cb_only, steady_start=20) for st in cal_steps_list]
        c_bits = float(np.mean([(r["ctrl"][20:] + r["rcpt"][20:]).mean() for r in rs]))
        if c_bits > target_total_ctrl:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def paired_exact_stats(arr_a, arr_b, n_boot: int = 20000, seed: int = 42, higher_is_better: bool = False) -> dict:
    a = np.asarray(arr_a, dtype=np.float64)
    b = np.asarray(arr_b, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    if n <= 16:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
        perm_means = (signs @ diff) / n
        p_exact = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm_means = (signs @ diff) / n
        p_exact = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))

    return {
        "n_layouts": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_gain": obs,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wins_a_better_than_b": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "p_exact_2sided": p_exact,
    }


def holm_bonferroni(p_vals: list) -> list:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()
