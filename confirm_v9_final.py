"""Stage 3: Pre-Registered Frozen 16-Layout Confirmation Suite (500000..500015) + Exact Statistical Inference.

Strict Pre-Registration Protocol:
1. Expert-Count-Weighted (ECW) 8-bit Quantized FedAvg training strictly on dev layouts (100000..100127),
   eliminating cross-zone expert dilution (e.g., Zone-2 CJTExpert weighted by actual CJT sample counts!).
2. ALL operating-point prices (OP-1 <= 14.0b, OP-2 <= 19.5b, Rule_14b, Homo <= 14.0b, Budget Sweep)
   calibrated STRICTLY on disjoint Dev Val layouts (200000..200003 / 210000..210002).
3. Freeze & write `results/confirmation_plan.json` BEFORE generating any confirmation layout!
4. Run 16 completely unseen persistent 160-slot Non-IID confirmation deployments (500000..500015 = 163,840 UE-slots)
   + 8 completely unseen persistent 160-slot Homogeneous Control deployments (510000..510007 = 81,920 UE-slots).
5. Compute paired bootstrap 95% CIs (20,000 resamples) + EXACT two-sided paired sign-flip permutation p-values
   (all 2^16 = 65,536 sign assignments!) + Holm-Bonferroni step-down correction across all primary hypotheses.
6. Persist raw per-layout arrays (`results/confirm_raw_per_layout.npz`) so `verify_v9_final.py` can independently
   recompute every table, CI, and p-value to < 1e-10!
"""
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from phy_world_v9 import L, K, N, A, OWN, R, DATA, EPS, Config, block
from power import local
from exchange import execute, decode, choose_rule, Lamps
from frontend import (
    GLOBAL_DIM, EDGE_DIM, PAIR, MODES, FIRST, SECOND,
    extract_features, parameterize, build_frames, extract_causal_feedback,
)
from models_v9 import (
    SparsePhysMoE, DenseSetMLP, SingleUnfold, count_params, estimate_macs,
    CTRL_COSTS, DATA_COSTS, MODES_T,
)
from train_moe_v9 import causal_utility, fit_causal_baseline, DEVICE
from federated_v9 import (
    quantize_state_dict_8bit, OnlinePeerAdapterV2, precompute_steps,
    run_online_deployment, summarize_deployments, calibrate_online_price,
    test_pfed_permutation_invariance,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def train_ecw_federated_backbone(model_cls, model_kwargs, data: dict, v_base_hat: np.ndarray, *,
                                 rounds: int = 18, local_epochs: int = 3,
                                 use_receipt: bool = True, seed: int = 303):
    """Expert-Count-Weighted (ECW) 8-bit Quantized FedAvg across 16 Non-IID TRP clients!
    For SparsePhysMoE, each expert subnetwork (exp_scb, exp_dcb, exp_cjt) is aggregated weighted
    by each TRP's actual sample count for THAT expert's regime (zero extra wire bytes beyond 3 ints in header!),
    completely preventing cross-zone expert dilution!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_tot = len(data["x"])
    trp_ids = np.arange(n_tot) % L
    y_gain_all = (causal_utility(data["se_proxy"]) - v_base_hat).astype(np.float32)

    client_data = []
    client_mode_cnts = np.zeros((L, 4), dtype=np.float64)
    for a in range(L):
        idx = np.flatnonzero((trp_ids == a) & (data["act"] > 0))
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
            torch.tensor(data["ok_any"][idx], dtype=torch.float32, device=DEVICE),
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
            idx = np.flatnonzero(trp_ids == a)
            client_gate_data.append((
                torch.tensor(data["x"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["e"][idx], dtype=torch.float32, device=DEVICE),
                torch.tensor(data["mask"][idx], dtype=torch.bool, device=DEVICE),
            ))
        c_costs = torch.tensor(CTRL_COSTS, dtype=torch.float32, device=DEVICE)
        d_costs = torch.tensor(DATA_COSTS, dtype=torch.float32, device=DEVICE)

        gate_rounds = 12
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


def run_rule_capped(pre_steps, opp_thresh: float, policy: int = 4, cui_siir: bool = False):
    """Budget-capped Rule baseline: sends Rule's packet ONLY when causal opportunity score >= opp_thresh!"""
    n_slots = len(pre_steps)
    se_list, loc_list, on_list = [], [], []
    ctrl_slot, data_slot, rcpt_slot = [], [], []
    ok_cnt = tot_cnt = 0
    ord_new_tot = ord_tot = joint_ok = 0
    byst_ue_list, byst_slot_list, donor_ue_list = [], [], []
    mode_counts = np.zeros(4, dtype=np.int64)

    for ls, truth, se_loc in pre_steps:
        on = truth.ids >= 0
        ord_mask = on & (se_loc >= R)
        ord_tot += int(ord_mask.sum())

        sent = []
        for l_late in ls:
            l = l_late.preview or l_late
            x = l.x
            j = l.target
            if not x.on[j]:
                continue
            # Causal opportunity score from power.local() (strictly local!)
            avail = (x.cap[x.nbr[j]] >= 24) & (x.delay[x.nbr[j]] + 0.05 < x.lead)
            aff = np.sort(x.contributors[j] * avail)
            res_sc = (aff[-1] + (x.tx >= 48) * aff[-2]) / (1.0 + x.i_ext[j])
            width = 0.17 + 0.4 * np.sqrt(1.0 - min(1.0, float(x.rho[j]) ** 2))
            gain = 0.65 * min(1.0, float(res_sc))
            center = R - 0.35 * gain + 0.035
            opp = (gain / width) * np.exp(-0.5 * ((l.r[j] - center) / width) ** 2) if (l.r[j] < R + 0.28 and res_sc > 0) else -10.0
            if opp >= opp_thresh:
                sent.extend(choose_rule(l, policy, None, cui_siir=cui_siir))

        res = execute(ls, truth, policy=policy, manual=sent)
        by_src = [0] * L
        for p in res.sent:
            u = decode(p.payload)
            by_src[p.src] = int(u[0])
            tot_cnt += 1
            if res.status[p] == "ok":
                ok_cnt += 1
        for a_i in range(L):
            mode_counts[by_src[a_i]] += 1

        se_list.append(res.se); loc_list.append(se_loc); on_list.append(on)
        ctrl_slot.append(int(res.ctrl.sum()) / L)
        data_slot.append(int(res.data.sum()) / L)
        rcpt_slot.append(0.0)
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
        "ctrl": np.array(ctrl_slot), "data": np.array(data_slot), "rcpt": np.array(rcpt_slot),
        "ok_cnt": ok_cnt, "tot_cnt": tot_cnt,
        "ord_new": ord_new_tot, "ord_tot": ord_tot, "joint_ok": joint_ok, "n_slots": n_slots,
        "byst_ue": np.concatenate(byst_ue_list) if byst_ue_list else np.zeros(1),
        "byst_slot": np.array(byst_slot_list) if byst_slot_list else np.zeros(1),
        "donor_ue": np.concatenate(donor_ue_list) if donor_ue_list else np.zeros(1),
        "mode_counts": mode_counts,
    }


def run_local_only_full(pre_steps, lam_ctrl: float, lam_data: float, seed: int = 0):
    """Local-Only MoE cold-start WITH complete packet & protection telemetry."""
    rng = np.random.default_rng(seed + 77)
    n_slots = len(pre_steps)
    local_models = [SparsePhysMoE().to(DEVICE) for _ in range(L)]
    for a, m in enumerate(local_models):
        torch.manual_seed(seed * 31 + a)
        m.eval()
    adapters = OnlinePeerAdapterV2(use_receipts=True)
    bufs = [{"x": [], "e": [], "act": [], "ok": [], "se": []} for _ in range(L)]

    se_list, loc_list, on_list = [], [], []
    ctrl_slot, data_slot, rcpt_slot = [], [], []
    ok_cnt = tot_cnt = ord_new_tot = ord_tot = joint_ok = 0
    byst_ue_list, byst_slot_list, donor_ue_list = [], [], []
    mode_counts = np.zeros(4, dtype=np.int64)

    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        gx, ex, mk, nbr_ids = extract_features(ls)
        on = truth.ids >= 0
        ord_mask = on & (se_loc >= R)
        ord_tot += int(ord_mask.sum())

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

        peer_rel, _ = adapters.query(nbr_ids)
        actions = np.zeros(L, dtype=np.int64)
        ctrls = np.zeros((L, 3), dtype=np.float32)
        eps = 0.40 if t_idx < 20 else (0.15 if t_idx < 40 else 0.05)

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
        for a_i in range(L):
            mode_counts[int(MODES[actions[a_i]])] += 1
        for p in res.sent:
            tot_cnt += 1
            if res.status[p] == "ok":
                ok_cnt += 1

        se_delta = np.zeros(L, dtype=np.float64)
        ok_by_src = [[] for _ in range(L)]
        for (src, dst, bits, code) in receipts:
            ok_by_src[src].append(1.0 if code == 0 else 0.0)
        for a in range(L):
            tgt = ls[a].target
            se_p = float(proxy[a, tgt]) / 16.0
            pred_r = float((ls[a].preview or ls[a]).r[tgt])
            se_delta[a] = se_p - pred_r
            bufs[a]["x"].append(gx[a]); bufs[a]["e"].append(ex[a])
            bufs[a]["act"].append(int(actions[a]))
            bufs[a]["ok"].append(float(max(ok_by_src[a])) if ok_by_src[a] else (1.0 if actions[a] == 0 else 0.0))
            bufs[a]["se"].append(se_p)
        adapters.update(receipts, se_delta, actions, nbr_ids)

        se_list.append(res.se); loc_list.append(se_loc); on_list.append(on)
        ctrl_slot.append(int(res.ctrl.sum()) / L)
        data_slot.append(int(res.data.sum()) / L)
        rcpt_slot.append(int(rcpt_b.sum()) / L)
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
        "ctrl": np.array(ctrl_slot), "data": np.array(data_slot), "rcpt": np.array(rcpt_slot),
        "ok_cnt": ok_cnt, "tot_cnt": tot_cnt,
        "ord_new": ord_new_tot, "ord_tot": ord_tot, "joint_ok": joint_ok, "n_slots": n_slots,
        "byst_ue": np.concatenate(byst_ue_list) if byst_ue_list else np.zeros(1),
        "byst_slot": np.array(byst_slot_list) if byst_slot_list else np.zeros(1),
        "donor_ue": np.concatenate(donor_ue_list) if donor_ue_list else np.zeros(1),
        "mode_counts": mode_counts,
    }


def calibrate_rule_opp_thresh(cal_steps_list, target_ctrl: float) -> float:
    lo, hi = -1.0, 2.5
    best = 0.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        rm = [run_rule_capped(st, mid, policy=4) for st in cal_steps_list]
        c = float(np.mean([np.mean(r["ctrl"][30:]) for r in rm]))
        if c > target_ctrl:
            lo = mid
        else:
            hi = mid
            best = mid
    return float(best)


def paired_exact_stats(a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 20000, seed: int = 42):
    """Exact paired statistical comparison of `diff = b_vals - a_vals` (positive means a < b, i.e., a has LOWER outage!).
    Computes:
    - mean_diff = mean(b - a)
    - 95% paired bootstrap CI (20,000 resamples)
    - EXACT two-sided paired sign-flip permutation p-value across all 2^n sign assignments (n=16 -> 65,536!)
    """
    a_vals = np.asarray(a_vals, dtype=np.float64)
    b_vals = np.asarray(b_vals, dtype=np.float64)
    d = b_vals - a_vals
    n = len(d)
    obs = float(np.mean(d))

    # 20,000 paired bootstrap resamples
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Exact two-sided paired sign-flip permutation test (2^n exact enumeration for n <= 18)
    assert n <= 18
    bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0  # (2^n, n)
    perm_means = (signs @ d) / n
    p_exact = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))

    return {
        "n_layouts": n,
        "mean_diff_b_minus_a": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_exact_2sided": p_exact,
        "wins_a_better_than_b": int(np.sum(d > 0.0)),
    }


def holm_bonferroni(p_list):
    """Step-down Holm-Bonferroni multiplicity correction."""
    m = len(p_list)
    order = np.argsort(p_list)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_list[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def main():
    t0 = time.perf_counter()
    print(f"=== Stage 3: Pre-Registered Frozen 16-Layout Confirmation (Device={DEVICE}) ===", flush=True)

    # 1. Train Expert-Count-Weighted (ECW) 8-bit Quantized FedAvg Backbones on Dev Data ONLY!
    data = dict(np.load(RESULTS / "dev_causal_train_v2.npz"))
    v_base_hat = fit_causal_baseline(data, seed=0)

    print("Training Expert-Count-Weighted 8-bit Quantized FedAvg backbones (Dev 100000..100127)...", flush=True)
    fed_moe, ledger_moe = train_ecw_federated_backbone(SparsePhysMoE, {}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=True, seed=303)
    fed_dense, ledger_dense = train_ecw_federated_backbone(DenseSetMLP, {"edge_h": 46, "emb_d": 34, "pair_h": 30}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=True, seed=303)
    fed_norecpt, ledger_nr = train_ecw_federated_backbone(SparsePhysMoE, {}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=False, seed=303)
    fed_unfold, ledger_unf = train_ecw_federated_backbone(SingleUnfold, {"hidden": 28}, data, v_base_hat, rounds=18, local_epochs=3, use_receipt=True, seed=303)

    ckpt_dir = RESULTS / "checkpoints_confirm"
    ckpt_dir.mkdir(exist_ok=True)
    torch.save(fed_moe.state_dict(), ckpt_dir / "ECW_FedAvg_SparsePhysMoE.pt")
    torch.save(fed_dense.state_dict(), ckpt_dir / "ECW_FedAvg_DenseSetMLP.pt")
    torch.save(fed_norecpt.state_dict(), ckpt_dir / "ECW_FedAvg_NoReceiptMoE.pt")
    torch.save(fed_unfold.state_dict(), ckpt_dir / "ECW_FedAvg_SingleUnfold.pt")

    # Verify online permutation invariance on the frozen confirmation backbone
    perm_err = test_pfed_permutation_invariance(fed_moe, 0.0008, 0.00002)
    print(f"  ECW-FedAvg SparsePhysMoE ledger: {ledger_moe}", flush=True)
    print(f"  Online permutation equivariance err = {perm_err:.3e}", flush=True)

    # 2. Calibrate ALL operating points STRICTLY on Dev Val (200000..200003 hetero, 210000..210002 homo)!
    print("Calibrating ALL frozen operating-point prices on Dev Val ONLY...", flush=True)
    cal_het = [precompute_steps(block(s, Config(block=80, hetero_latent=True))) for s in range(200000, 200004)]
    cal_hom = [precompute_steps(block(s, Config(block=80, hetero_latent=False))) for s in range(210000, 210003)]

    rule_opp_14 = calibrate_rule_opp_thresh(cal_het, target_ctrl=14.0)
    rule_opp_8 = calibrate_rule_opp_thresh(cal_het, target_ctrl=8.0)

    plan = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed_partitions": {
            "dev_train": [100000, 100127],
            "dev_val_cal_hetero": [200000, 200003],
            "dev_val_cal_homo": [210000, 210002],
            "confirm_primary_hetero": [500000, 500015],
            "confirm_control_homo": [510000, 510007],
        },
        "block_slots": 160,
        "steady_start_slot": 40,
        "fl_ledgers": {
            "SparsePhysMoE": ledger_moe, "DenseSetMLP": ledger_dense,
            "NoReceiptMoE": ledger_nr, "SingleUnfold": ledger_unf,
        },
        "perm_equivariance_err": perm_err,
        "rule_opp_thresh_14b": rule_opp_14,
        "rule_opp_thresh_8b": rule_opp_8,
        "op1_14b_prices": {},
        "op2_19b_prices": {},
        "homo_14b_prices": {},
        "budget_sweep_prices": {},
        "primary_hypotheses": [
            ("H1_pFed_vs_LocalOpt", "pFed_OP1", "Local_Opt"),
            ("H2_pFed_vs_Rule14b", "pFed_OP1", "Rule_14b"),
            ("H3_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("H4_pFed_vs_LocalOnly", "pFed_OP1", "Local_Only_MoE"),
            ("H5_pFed_vs_FedPer", "pFed_OP1", "FedPer_OP1"),
            ("H6_pFed_vs_NoReceipt", "pFed_OP1", "pFed_NoReceipt_OP1"),
            ("H7_pFed_vs_PersDense", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
            ("H8_pFedOP2_vs_FullRule", "pFed_OP2", "Rule_Full"),
            ("H9_pFed_vs_GlobalUnfold", "pFed_OP1", "Global_Unfold_OP1"),
        ],
    }

    for key, mdl, mode in [
        ("Global_FedAvg_OP1", fed_moe, "global"),
        ("Global_Unfold_OP1", fed_unfold, "global"),
        ("FedPer_OP1", fed_moe, "fedper"),
        ("Pers_DenseSetMLP_OP1", fed_dense, "pfed"),
        ("pFed_NoReceipt_OP1", fed_norecpt, "pfed_noreceipt"),
        ("pFed_OP1", fed_moe, "pfed"),
    ]:
        lc, ld = calibrate_online_price(mdl, cal_het, target_total_ctrl=14.0, target_data=160.0, mode=mode)
        plan["op1_14b_prices"][key] = {"lam_ctrl": lc, "lam_data": ld}
        print(f"  [OP1-14b] {key:22s}: lam_ctrl={lc:.5f}, lam_data={ld:.6f}", flush=True)

    for key, mdl, mode in [
        ("Global_FedAvg_OP2", fed_moe, "global"),
        ("Pers_DenseSetMLP_OP2", fed_dense, "pfed"),
        ("pFed_OP2", fed_moe, "pfed"),
    ]:
        lc, ld = calibrate_online_price(mdl, cal_het, target_total_ctrl=19.5, target_data=260.0, mode=mode)
        plan["op2_19b_prices"][key] = {"lam_ctrl": lc, "lam_data": ld}
        print(f"  [OP2-19b] {key:22s}: lam_ctrl={lc:.5f}, lam_data={ld:.6f}", flush=True)

    # Budget-sweep calibration points for Fig 1 (Ctrl = 7b, 10b for pFed & Global_FedAvg)
    for b_tgt in (7.0, 10.0):
        lc_p, ld_p = calibrate_online_price(fed_moe, cal_het, target_total_ctrl=b_tgt, target_data=160.0, mode="pfed")
        lc_g, ld_g = calibrate_online_price(fed_moe, cal_het, target_total_ctrl=b_tgt, target_data=160.0, mode="global")
        plan["budget_sweep_prices"][f"pFed_{int(b_tgt)}b"] = {"lam_ctrl": lc_p, "lam_data": ld_p}
        plan["budget_sweep_prices"][f"Global_{int(b_tgt)}b"] = {"lam_ctrl": lc_g, "lam_data": ld_g}

    # Equal-budget calibration on Homogeneous Control (hetero_latent=False, target <= 14.0b!)
    for key, mdl, mode in [("Homo_Global_14b", fed_moe, "global"), ("Homo_pFed_14b", fed_moe, "pfed")]:
        lc, ld = calibrate_online_price(mdl, cal_hom, target_total_ctrl=14.0, target_data=160.0, mode=mode)
        plan["homo_14b_prices"][key] = {"lam_ctrl": lc, "lam_data": ld}
        print(f"  [HOMO-14b] {key:20s}: lam_ctrl={lc:.5f}, lam_data={ld:.6f}", flush=True)

    del cal_het, cal_hom

    # FREEZE & WRITE PRE-REGISTERED PLAN BEFORE GENERATING ANY CONFIRMATION LAYOUT!
    plan_path = RESULTS / "confirmation_plan.json"
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"FROZEN pre-registered plan saved to {plan_path} BEFORE touching seeds 500000..500015!", flush=True)

    # 3. EXECUTE FROZEN 16-LAYOUT CONFIRMATION (500000..500015, 160 slots/layout = 163,840 UE-slots!)
    print("\n=== Running Frozen 16-Layout Non-IID Confirmation (500000..500015, 160 slots/layout) ===", flush=True)
    conf_seeds = list(range(500000, 500016))
    method_keys = [
        "CuiSIIR", "Single_CB", "Dual_CB", "CJT", "Rule_8b", "Rule_14b", "Rule_Full",
        "Local_Only_MoE",
        "Global_FedAvg_OP1", "Global_Unfold_OP1", "FedPer_OP1", "Pers_DenseSetMLP_OP1", "pFed_NoReceipt_OP1", "pFed_OP1", "pFed_OP1_Beacon",
        "Global_FedAvg_OP2", "Pers_DenseSetMLP_OP2", "pFed_OP2",
        "pFed_7b", "pFed_10b", "Global_7b", "Global_10b",
    ]
    conf_runs = {k: [] for k in method_keys}
    # Also track per-zone mode distribution of pFed_OP1 & pFed_OP2 for Fig 2!
    zone_modes_op1 = np.zeros((4, 4), dtype=np.int64)
    zone_modes_op2 = np.zeros((4, 4), dtype=np.int64)

    for idx_s, seed in enumerate(conf_seeds):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=True)))
        conf_runs["CuiSIIR"].append(run_rule_capped(steps, -99.0, policy=4, cui_siir=True))
        conf_runs["Single_CB"].append(run_rule_capped(steps, -99.0, policy=1))
        conf_runs["Dual_CB"].append(run_rule_capped(steps, -99.0, policy=2))
        conf_runs["CJT"].append(run_rule_capped(steps, -99.0, policy=3))
        conf_runs["Rule_8b"].append(run_rule_capped(steps, rule_opp_8, policy=4))
        conf_runs["Rule_14b"].append(run_rule_capped(steps, rule_opp_14, policy=4))
        conf_runs["Rule_Full"].append(run_rule_capped(steps, -99.0, policy=4))

        p1 = plan["op1_14b_prices"]
        p2 = plan["op2_19b_prices"]
        ps = plan["budget_sweep_prices"]

        conf_runs["Local_Only_MoE"].append(run_local_only_full(steps, p1["pFed_OP1"]["lam_ctrl"], p1["pFed_OP1"]["lam_data"], seed=seed))
        conf_runs["Global_FedAvg_OP1"].append(run_online_deployment(fed_moe, steps, p1["Global_FedAvg_OP1"]["lam_ctrl"], p1["Global_FedAvg_OP1"]["lam_data"], mode="global"))
        conf_runs["Global_Unfold_OP1"].append(run_online_deployment(fed_unfold, steps, p1["Global_Unfold_OP1"]["lam_ctrl"], p1["Global_Unfold_OP1"]["lam_data"], mode="global"))
        conf_runs["FedPer_OP1"].append(run_online_deployment(fed_moe, steps, p1["FedPer_OP1"]["lam_ctrl"], p1["FedPer_OP1"]["lam_data"], mode="fedper"))
        conf_runs["Pers_DenseSetMLP_OP1"].append(run_online_deployment(fed_dense, steps, p1["Pers_DenseSetMLP_OP1"]["lam_ctrl"], p1["Pers_DenseSetMLP_OP1"]["lam_data"], mode="pfed"))
        conf_runs["pFed_NoReceipt_OP1"].append(run_online_deployment(fed_norecpt, steps, p1["pFed_NoReceipt_OP1"]["lam_ctrl"], p1["pFed_NoReceipt_OP1"]["lam_data"], mode="pfed_noreceipt"))
        conf_runs["pFed_OP1"].append(run_online_deployment(fed_moe, steps, p1["pFed_OP1"]["lam_ctrl"], p1["pFed_OP1"]["lam_data"], mode="pfed"))
        conf_runs["pFed_OP1_Beacon"].append(run_online_deployment(fed_moe, steps, p1["pFed_OP1"]["lam_ctrl"], p1["pFed_OP1"]["lam_data"], mode="pfed", use_beacon=True))

        conf_runs["Global_FedAvg_OP2"].append(run_online_deployment(fed_moe, steps, p2["Global_FedAvg_OP2"]["lam_ctrl"], p2["Global_FedAvg_OP2"]["lam_data"], mode="global"))
        conf_runs["Pers_DenseSetMLP_OP2"].append(run_online_deployment(fed_dense, steps, p2["Pers_DenseSetMLP_OP2"]["lam_ctrl"], p2["Pers_DenseSetMLP_OP2"]["lam_data"], mode="pfed"))
        conf_runs["pFed_OP2"].append(run_online_deployment(fed_moe, steps, p2["pFed_OP2"]["lam_ctrl"], p2["pFed_OP2"]["lam_data"], mode="pfed"))

        conf_runs["pFed_7b"].append(run_online_deployment(fed_moe, steps, ps["pFed_7b"]["lam_ctrl"], ps["pFed_7b"]["lam_data"], mode="pfed"))
        conf_runs["pFed_10b"].append(run_online_deployment(fed_moe, steps, ps["pFed_10b"]["lam_ctrl"], ps["pFed_10b"]["lam_data"], mode="pfed"))
        conf_runs["Global_7b"].append(run_online_deployment(fed_moe, steps, ps["Global_7b"]["lam_ctrl"], ps["Global_7b"]["lam_data"], mode="global"))
        conf_runs["Global_10b"].append(run_online_deployment(fed_moe, steps, ps["Global_10b"]["lam_ctrl"], ps["Global_10b"]["lam_data"], mode="global"))

        if (idx_s + 1) % 4 == 0:
            print(f"  finished {idx_s + 1}/16 confirmation layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    conf_summary = {k: summarize_deployments(v) for k, v in conf_runs.items()}

    # Extract Local_Opt per-layout steady outage & P5 for statistical tests & raw archive!
    loc_out_per_lay = [
        100.0 * float(np.mean(r["loc"][40:][r["on"][40:]] < R))
        for r in conf_runs["Rule_Full"]
    ]
    loc_p5_per_lay = [
        float(np.percentile(r["loc"][40:][r["on"][40:]], 5))
        for r in conf_runs["Rule_Full"]
    ]

    # 4. Run Pre-Registered Paired Bootstrap (20,000) + Exact 2^16 Sign-Flip Permutation + Holm-Bonferroni!
    out_arrays = {k: np.array(conf_summary[k]["per_layout_steady_outage"], dtype=np.float64) for k in method_keys}
    out_arrays["Local_Opt"] = np.array(loc_out_per_lay, dtype=np.float64)
    p5_arrays = {k: np.array(conf_summary[k]["per_layout_steady_p5"], dtype=np.float64) for k in method_keys}
    p5_arrays["Local_Opt"] = np.array(loc_p5_per_lay, dtype=np.float64)

    hyp_results = {}
    raw_pvals = []
    hyp_names = []
    for h_name, m_a, m_b in plan["primary_hypotheses"]:
        st = paired_exact_stats(out_arrays[m_a], out_arrays[m_b], n_boot=20000, seed=42)
        st["method_a"] = m_a
        st["method_b"] = m_b
        st["p5_diff_a_minus_b"] = float(np.mean(p5_arrays[m_a] - p5_arrays[m_b]))
        hyp_results[h_name] = st
        hyp_names.append(h_name)
        raw_pvals.append(st["p_exact_2sided"])

    holm_p = holm_bonferroni(raw_pvals)
    for h_name, hp in zip(hyp_names, holm_p):
        hyp_results[h_name]["p_holm"] = hp

    print("\n=== FROZEN 16-LAYOUT CONFIRMATION RESULTS (Slots 40..160, 163,840 UE-slots) ===", flush=True)
    print(f"  {'Local_Opt (0 bit)':22s} | Out={np.mean(loc_out_per_lay):6.3f}% | P5={np.mean(loc_p5_per_lay):.4f}", flush=True)
    for k in method_keys:
        d = conf_summary[k]
        print(
            f"  {k:22s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%, {d['steady_abs_drop_pp']:+.3f}pp) "
            f"| P5={d['steady_p5_se']:.4f} | NewOut={d['new_ord_out_pct']:.4f}% | BystP90={d['bystander_ue_p90_pct']:.3f}% "
            f"| TotCtrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b Data={d['steady_data_bits']:5.1f}b | ok={d['pkt_ok_rate']*100:4.1f}%",
            flush=True,
        )

    print("\n=== PRE-REGISTERED PAIRED STATISTICAL TESTS (20,000 Bootstrap + Exact 2^16 Permutation + Holm) ===", flush=True)
    for h_name in hyp_names:
        s = hyp_results[h_name]
        print(
            f"  {h_name:26s} ({s['method_a']} vs {s['method_b']}): "
            f"Delta={s['mean_diff_b_minus_a']:+.4f}pp | 95%CI=[{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}] "
            f"| wins={s['wins_a_better_than_b']:2d}/16 | p_exact={s['p_exact_2sided']:.5f} | p_holm={s['p_holm']:.5f}",
            flush=True,
        )

    # 5. Frozen Equal-Budget Homogeneous Control (510000..510007, hetero_latent=False, 8 unseen layouts x 160 slots)
    print("\n=== Running Frozen Equal-Budget Homogeneous Control (510000..510007, hetero_latent=False) ===", flush=True)
    homo_runs = {"Rule_Full": [], "Homo_Global_14b": [], "Homo_pFed_14b": []}
    ph = plan["homo_14b_prices"]
    for seed in range(510000, 510008):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=False)))
        homo_runs["Rule_Full"].append(run_rule_capped(steps, -99.0, policy=4))
        homo_runs["Homo_Global_14b"].append(run_online_deployment(fed_moe, steps, ph["Homo_Global_14b"]["lam_ctrl"], ph["Homo_Global_14b"]["lam_data"], mode="global"))
        homo_runs["Homo_pFed_14b"].append(run_online_deployment(fed_moe, steps, ph["Homo_pFed_14b"]["lam_ctrl"], ph["Homo_pFed_14b"]["lam_data"], mode="pfed"))
    homo_summary = {k: summarize_deployments(v) for k, v in homo_runs.items()}
    homo_stat = paired_exact_stats(
        np.array(homo_summary["Homo_pFed_14b"]["per_layout_steady_outage"]),
        np.array(homo_summary["Homo_Global_14b"]["per_layout_steady_outage"]),
        n_boot=20000, seed=42,
    )
    for k, d in homo_summary.items():
        print(
            f"  [HOMO] {k:18s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%) "
            f"| P5={d['steady_p5_se']:.4f} | NewOut={d['new_ord_out_pct']:.4f}% "
            f"| TotCtrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b Data={d['steady_data_bits']:5.1f}b | ok={d['pkt_ok_rate']*100:4.1f}%",
            flush=True,
        )
    print(f"  [HOMO Paired Test pFed vs Global]: Delta={homo_stat['mean_diff_b_minus_a']:+.4f}pp, p_exact={homo_stat['p_exact_2sided']:.4f}", flush=True)

    # 6. Save RAW per-layout arrays for independent recomputation by verify_v9_final.py!
    raw_npz = {f"out_{k}": out_arrays[k] for k in out_arrays}
    raw_npz.update({f"p5_{k}": p5_arrays[k] for k in p5_arrays})
    raw_npz.update({f"ctrl_{k}": np.array(conf_summary[k]["per_layout_ctrl_tot"], dtype=np.float64) for k in method_keys})
    raw_npz["homo_out_global"] = np.array(homo_summary["Homo_Global_14b"]["per_layout_steady_outage"], dtype=np.float64)
    raw_npz["homo_out_pfed"] = np.array(homo_summary["Homo_pFed_14b"]["per_layout_steady_outage"], dtype=np.float64)
    np.savez_compressed(RESULTS / "confirm_raw_per_layout.npz", **raw_npz)

    final_out = {
        "confirmation_plan": plan,
        "local_opt_steady_outage_pct": float(np.mean(loc_out_per_lay)),
        "local_opt_steady_p5_se": float(np.mean(loc_p5_per_lay)),
        "confirmation_16layouts": conf_summary,
        "paired_hypothesis_tests": hyp_results,
        "homogeneous_control_8layouts": homo_summary,
        "homogeneous_paired_test": homo_stat,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path = RESULTS / "confirmation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"\nSaved {out_path} & confirm_raw_per_layout.npz in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
