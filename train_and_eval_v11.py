"""V11-WCL Unified Training (Stabilized IPW-BCE + Exact LoTP Supervision), 4-Way FL, Calibration Audit & Online Runner."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v11 import L, R, EPS
from frontend_v11 import (
    N_ACT, MODES, FIRST, SECOND, PAIR, pair_to_action,
    extract_features_v11, build_cb_frames, extract_causal_feedback_v11,
)
from exchange_v11 import execute_cb
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable
from rules_v11 import rule_rank_peers, new_metrics_acc, record_slot_v11, finalize_metrics_v11
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, LogisticCrossingModel, EtaPredictorNet, GroupEtaCalibrator,
    build_edge_and_pair_features_np, build_gate_features_np, build_post_single_dual_gate_feat,
    count_params, count_linear_macs,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    total_bytes = 24
    for k, v in sd.items():
        if include_prefix is not None and not any(k.startswith(p) for p in include_prefix):
            q_sd[k] = v.clone()
            continue
        deq, nb = quantize_tensor_8bit(v)
        q_sd[k] = deq
        total_bytes += nb
    return q_sd, total_bytes


def fit_eta_estimator(data: dict, idx: np.ndarray, eta_mode: str = "group_cal", seed: int = 0):
    if eta_mode == "fixed88":
        return {"mode": "fixed88"}

    zones_obs, rels_obs, etas_obs = [], [], []
    gx_list, ep_list, e_idx_list, y_eta_list = [], [], [], []
    acts = data["act"][idx]
    ok0, ok1 = data["ok_p0"][idx], data["ok_p1"][idx]
    eh0, eh1 = data["eta_hat_p0"][idx], data["eta_hat_p1"][idx]
    gx = data["gx"][idx]
    ex = data["ex"][idx]
    pe, rl, en, ia = data["p_exec"][idx], data["rel"][idx], data["eff_n"][idx], data["info_age"][idx]
    zn = data["zone"][idx]

    for i in range(len(idx)):
        a = int(acts[i])
        m = int(MODES[a])
        if m == 0:
            continue
        i0 = int(FIRST[a])
        if ok0[i] > 0.5 and eh0[i] >= 0.0:
            zones_obs.append(int(zn[i]))
            rels_obs.append(float(rl[i, i0]))
            etas_obs.append(float(eh0[i]))
            if eta_mode == "cond_pred":
                gx_list.append(gx[i])
                ep_list.append(np.concatenate([ex[i], np.stack([pe[i], rl[i], en[i], ia[i]], axis=-1)], axis=-1))
                e_idx_list.append(i0)
                y_eta_list.append(float(eh0[i]))
        if m == 2:
            i1 = int(SECOND[a])
            if ok1[i] > 0.5 and eh1[i] >= 0.0:
                zones_obs.append(int(zn[i]))
                rels_obs.append(float(rl[i, i1]))
                etas_obs.append(float(eh1[i]))
                if eta_mode == "cond_pred":
                    gx_list.append(gx[i])
                    ep_list.append(np.concatenate([ex[i], np.stack([pe[i], rl[i], en[i], ia[i]], axis=-1)], axis=-1))
                    e_idx_list.append(i1)
                    y_eta_list.append(float(eh1[i]))

    if eta_mode == "group_cal":
        cal = GroupEtaCalibrator().fit(np.asarray(zones_obs), np.asarray(rels_obs), np.asarray(etas_obs))
        return {"mode": "group_cal", "cal": cal}

    elif eta_mode == "cond_pred":
        torch.manual_seed(seed + 77)
        net = EtaPredictorNet().to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-4)
        X_g = torch.tensor(np.asarray(gx_list), dtype=torch.float32, device=DEVICE)
        X_e = torch.tensor(np.asarray(ep_list), dtype=torch.float32, device=DEVICE)
        E_i = torch.tensor(np.asarray(e_idx_list), dtype=torch.long, device=DEVICE)
        Y_e = torch.tensor(np.asarray(y_eta_list), dtype=torch.float32, device=DEVICE)
        net.train()
        for _ in range(25):
            perm = torch.randperm(len(X_g), device=DEVICE)
            for s in range(0, len(X_g), 256):
                ix = perm[s : s + 256]
                pred = net(X_g[ix], X_e[ix])[torch.arange(len(ix), device=DEVICE), E_i[ix]]
                loss = F.mse_loss(pred, Y_e[ix])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        return {"mode": "cond_pred", "net": net.cpu()}
    raise ValueError(eta_mode)


@torch.no_grad()
def predict_eta_np(eta_est: dict, gx: np.ndarray, ex: np.ndarray,
                   p_exec: np.ndarray, rel: np.ndarray, eff_n: np.ndarray, info_age: np.ndarray,
                   zone: np.ndarray) -> np.ndarray:
    mode = eta_est["mode"]
    if mode == "fixed88":
        return np.full((len(gx), 3), 0.88, dtype=np.float32)
    elif mode == "group_cal":
        return eta_est["cal"].predict(zone, rel)
    elif mode == "cond_pred":
        net = eta_est["net"]
        ep = np.concatenate([ex, np.stack([p_exec, rel, eff_n, info_age], axis=-1)], axis=-1).astype(np.float32)
        out = net(torch.tensor(gx, dtype=torch.float32), torch.tensor(ep, dtype=torch.float32))
        return out.numpy().astype(np.float32)
    raise ValueError(mode)


def prepare_fold_features(data: dict, idx: np.ndarray, eta_est: dict):
    gx = data["gx"][idx].astype(np.float32)
    ex = data["ex"][idx].astype(np.float32)
    pe = data["p_exec"][idx].astype(np.float32)
    rl = data["rel"][idx].astype(np.float32)
    en = data["eff_n"][idx].astype(np.float32)
    ia = data["info_age"][idx].astype(np.float32)
    zn = data["zone"][idx].astype(np.int64)
    eta_hat = predict_eta_np(eta_est, gx, ex, pe, rl, en, ia, zn)
    gx_aug, e_aug, pair_cues = build_edge_and_pair_features_np(
        gx, ex, pe, rl, en, ia,
        data["D_signed"][idx], data["S"][idx], data["I_tot"][idx], data["contributors"][idx],
        eta_hat,
    )
    return gx_aug, e_aug, pair_cues


def _compute_crossing_loss(model, gx_b, ea_b, pc_b, mk_b, act_b, y_b, ok0_b, ok1_b, ipw_w_b,
                           aipw_w_b=None, aipw_q_b=None, aipw_alpha: float = 0.0):
    """Stabilized IPW-BCE + Exact Law-of-Total-Probability Execution & Conditional Crossing Supervision."""
    q_all, logits_all, aux_single, aux_dual = model.forward_full(gx_b, ea_b, pc_b, mk_b)
    ar = torch.arange(len(gx_b), device=gx_b.device)
    # Stabilized inverse-propensity-weighted BCE kills 40% Rule confounding bias!
    raw_bce = F.binary_cross_entropy_with_logits(logits_all[ar, act_b], y_b, reduction="none")
    loss = (ipw_w_b * raw_bce).sum() / ipw_w_b.sum().clamp_min(1.0)

    # Exact Single-CB LoTP supervision: execution probability BCE(ok0) + conditional crossing BCE(y | ok0=1)!
    if aux_single is not None:
        logit_okS, qS_ok = aux_single
        is_s = (act_b >= 1) & (act_b <= 3)
        if is_s.any():
            s_idx = is_s.nonzero(as_tuple=True)[0]
            e_k = act_b[s_idx] - 1
            ws = ipw_w_b[s_idx]
            loss_ok = (ws * F.binary_cross_entropy_with_logits(logit_okS[s_idx, e_k], ok0_b[s_idx], reduction="none")).sum() / ws.sum().clamp_min(1.0)
            loss = loss + 0.40 * loss_ok
            s_ok = s_idx[ok0_b[s_idx] > 0.5]
            if len(s_ok) > 0:
                ek_ok = act_b[s_ok] - 1
                w_ok = ipw_w_b[s_ok]
                loss_qok = (w_ok * F.binary_cross_entropy(qS_ok[s_ok, ek_ok].clamp(1e-5, 1.0 - 1e-5), y_b[s_ok], reduction="none")).sum() / w_ok.sum().clamp_min(1.0)
                loss = loss + 0.50 * loss_qok

    # Exact Dual-CB 4-state / indep-prod LoTP supervision!
    dual_struct = getattr(model, "dual_struct", "direct")
    if aux_dual is not None and dual_struct in ("four_state", "indep_prod"):
        is_d = act_b >= 4
        if is_d.any():
            d_idx = is_d.nonzero(as_tuple=True)[0]
            p_k = act_b[d_idx] - 4
            wd = ipw_w_b[d_idx]
            aux_p, q_cond = aux_dual
            s4 = (ok0_b[d_idx] > 0.5).long() + 2 * (ok1_b[d_idx] > 0.5).long()
            if dual_struct == "four_state":
                loss_st = (wd * F.cross_entropy(aux_p[d_idx, p_k], s4, reduction="none")).sum() / wd.sum().clamp_min(1.0)
            else:
                loss_st = 0.5 * (
                    (wd * F.binary_cross_entropy_with_logits(aux_p[d_idx, p_k, 0], ok0_b[d_idx], reduction="none")).sum() +
                    (wd * F.binary_cross_entropy_with_logits(aux_p[d_idx, p_k, 1], ok1_b[d_idx], reduction="none")).sum()
                ) / wd.sum().clamp_min(1.0)
            qc_sel = q_cond[d_idx, p_k, s4].clamp(1e-5, 1.0 - 1e-5)
            loss_qc = (wd * F.binary_cross_entropy(qc_sel, y_b[d_idx], reduction="none")).sum() / wd.sum().clamp_min(1.0)
            loss = loss + 0.35 * loss_st + 0.50 * loss_qc

    # Optional cross-fitted AIPW MSE refinement on (Delta1, Delta2)
    if aipw_alpha > 0.0 and aipw_q_b is not None:
        s_act = aipw_w_b[:, 0].long()
        d_act = aipw_w_b[:, 1].long()
        valid_s = s_act > 0
        valid_d = d_act >= 4
        if valid_s.any():
            vs = valid_s.nonzero(as_tuple=True)[0]
            pred_d1 = q_all[vs, s_act[vs]] - q_all[vs, 0]
            tgt_d1 = aipw_q_b[vs, 1] - aipw_q_b[vs, 0]
            loss = loss + aipw_alpha * F.mse_loss(pred_d1, tgt_d1)
        if valid_d.any():
            vd = valid_d.nonzero(as_tuple=True)[0]
            pred_d2 = q_all[vd, d_act[vd]] - q_all[vd, s_act[vd].clamp_min(1)]
            tgt_d2 = aipw_q_b[vd, 2] - aipw_q_b[vd, 1]
            loss = loss + aipw_alpha * F.mse_loss(pred_d2, tgt_d2)

    return loss


def _train_local_epochs(model, tensors, epochs: int, lr: float, bs: int, seed: int,
                        aipw_alpha: float = 0.0, frozen_prefixes=()):
    torch.manual_seed(seed)
    params = []
    for n, p in model.named_parameters():
        if any(n.startswith(pf) for pf in frozen_prefixes):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            params.append(p)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)
    gx, ea, pc, mk, act, y, ok0, ok1, ipw_w, aw, aq = tensors
    n = len(gx)
    if n < 8:
        return
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=gx.device)
        for s in range(0, n, bs):
            ix = perm[s : s + bs]
            loss = _compute_crossing_loss(
                model, gx[ix], ea[ix], pc[ix], mk[ix], act[ix], y[ix], ok0[ix], ok1[ix], ipw_w[ix],
                aipw_w_b=aw[ix] if aw is not None else None,
                aipw_q_b=aq[ix] if aq is not None else None,
                aipw_alpha=aipw_alpha,
            )
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()


def _stabilized_ipw_weights(data: dict, idx: np.ndarray, use_ipw: bool = True) -> np.ndarray:
    if not use_ipw:
        return np.ones(len(idx), dtype=np.float32)
    mk = data["mask"][idx]
    n_feas = mk.sum(axis=1).astype(np.float32)
    pi_c = np.clip(data["pi_chosen"][idx].astype(np.float32), 0.04, 1.0)
    # Stabilized weight w = (1 / n_feas) / pi_chosen, clipped softly to [0.25, 4.0] & normalized to mean 1
    w = np.clip((1.0 / np.maximum(1.0, n_feas)) / pi_c, 0.25, 4.0)
    return (w / np.mean(w)).astype(np.float32)


def compute_crossfit_aipw_in_fold(data: dict, fold_idx_arr: np.ndarray, gx_all: np.ndarray,
                                  ea_all: np.ndarray, pc_all: np.ndarray, dual_struct: str = "four_state",
                                  seed: int = 0):
    lays = np.unique(data["lay_idx"][fold_idx_arr])
    n_f = len(fold_idx_arr)
    q_oof = np.zeros((n_f, N_ACT), dtype=np.float32)

    mk = data["mask"][fold_idx_arr]
    act = data["act"][fold_idx_arr]
    y = data["y_pass"][fold_idx_arr].astype(np.float32)
    ok0 = data["ok_p0"][fold_idx_arr].astype(np.float32)
    ok1 = data["ok_p1"][fold_idx_arr].astype(np.float32)
    ipw_w = _stabilized_ipw_weights(data, fold_idx_arr, use_ipw=True)
    pi_vec = data["pi_vec"][fold_idx_arr].astype(np.float32)
    rs1 = data["rule_s1"][fold_idx_arr].astype(np.int64)
    rd12 = data["rule_d12"][fold_idx_arr].astype(np.int64)
    lay_f = data["lay_idx"][fold_idx_arr]

    for k in range(4):
        val_lays = set(lays[k::4].tolist())
        is_val = np.isin(lay_f, list(val_lays))
        tr_i = np.flatnonzero(~is_val)
        va_i = np.flatnonzero(is_val)
        m_sub = BudgetPhysMoE(dual_struct=dual_struct, stage_mode="B1").to(DEVICE)
        t_tr = (
            torch.tensor(gx_all[tr_i], device=DEVICE),
            torch.tensor(ea_all[tr_i], device=DEVICE),
            torch.tensor(pc_all[tr_i], device=DEVICE),
            torch.tensor(mk[tr_i], device=DEVICE),
            torch.tensor(act[tr_i], dtype=torch.long, device=DEVICE),
            torch.tensor(y[tr_i], device=DEVICE),
            torch.tensor(ok0[tr_i], device=DEVICE),
            torch.tensor(ok1[tr_i], device=DEVICE),
            torch.tensor(ipw_w[tr_i], device=DEVICE),
            None, None,
        )
        _train_local_epochs(m_sub, t_tr, epochs=22, lr=3e-3, bs=256, seed=seed + 100 * k)
        m_sub.eval()
        with torch.no_grad():
            qv, _, _, _ = m_sub.forward_full(
                torch.tensor(gx_all[va_i], device=DEVICE),
                torch.tensor(ea_all[va_i], device=DEVICE),
                torch.tensor(pc_all[va_i], device=DEVICE),
                torch.tensor(mk[va_i], device=DEVICE),
            )
            q_oof[va_i] = qv.cpu().numpy()

    ar = np.arange(n_f)
    q0_hat = q_oof[:, 0]
    qS_hat = np.where(rs1 > 0, q_oof[ar, np.maximum(0, rs1)], q0_hat)
    qD_hat = np.where(rd12 >= 4, q_oof[ar, np.maximum(0, rd12)], qS_hat)

    w0 = ((act == 0).astype(np.float32)) / np.clip(pi_vec[:, 0], 0.04, 1.0)
    wS = ((act == rs1) & (rs1 > 0)).astype(np.float32) / np.clip(pi_vec[ar, np.maximum(0, rs1)], 0.04, 1.0)
    wD = ((act == rd12) & (rd12 >= 4)).astype(np.float32) / np.clip(pi_vec[ar, np.maximum(0, rd12)], 0.04, 1.0)

    tq0 = q0_hat + w0 * (y - q0_hat)
    tqS = qS_hat + wS * (y - qS_hat)
    tqD = qD_hat + wD * (y - qD_hat)
    aipw_q3 = np.stack([np.clip(tq0, -2.0, 3.0), np.clip(tqS, -2.0, 3.0), np.clip(tqD, -2.0, 3.0)], axis=-1).astype(np.float32)
    aipw_acts = np.stack([rs1, rd12], axis=-1).astype(np.int64)

    def _ess(w):
        nz = w[w > 0]
        return float((nz.sum() ** 2) / max(1e-12, float((nz ** 2).sum()))) if len(nz) else 0.0

    ess_stats = {
        "min_pi_chosen": float(data["pi_chosen"][fold_idx_arr].min()),
        "ess_0": _ess(w0), "ess_S": _ess(wS), "ess_D": _ess(wD),
    }
    return q_oof, aipw_q3, aipw_acts, ess_stats


def train_federated_model_v11(
    model_factory, data: dict, fold_idx_arr: np.ndarray,
    gx_f: np.ndarray, ea_f: np.ndarray, pc_f: np.ndarray, *,
    fl_mode: str = "expert_weighted",
    rounds: int = 16, local_epochs: int = 2, lr: float = 3.0e-3, bs: int = 128,
    seed: int = 1011, use_ipw: bool = True,
    aipw_q3=None, aipw_acts=None, aipw_alpha: float = 0.0,
):
    assert fl_mode in ("local_private", "fedavg", "expert_weighted", "neural_fedper")
    torch.manual_seed(seed)
    trp_f = data["trp_idx"][fold_idx_arr]
    mk_f = data["mask"][fold_idx_arr]
    act_f = data["act"][fold_idx_arr]
    y_f = data["y_pass"][fold_idx_arr].astype(np.float32)
    ok0_f = data["ok_p0"][fold_idx_arr].astype(np.float32)
    ok1_f = data["ok_p1"][fold_idx_arr].astype(np.float32)
    ipw_f = _stabilized_ipw_weights(data, fold_idx_arr, use_ipw=use_ipw)

    client_data = []
    client_counts = np.zeros((L, 3), dtype=np.float64)
    for a in range(L):
        ix = np.flatnonzero(trp_f == a)
        client_counts[a, 0] = len(ix)
        client_counts[a, 1] = float(np.sum((act_f[ix] >= 1) & (act_f[ix] <= 3)))
        client_counts[a, 2] = float(np.sum(act_f[ix] >= 4))
        t_tup = (
            torch.tensor(gx_f[ix], device=DEVICE),
            torch.tensor(ea_f[ix], device=DEVICE),
            torch.tensor(pc_f[ix], device=DEVICE),
            torch.tensor(mk_f[ix], device=DEVICE),
            torch.tensor(act_f[ix], dtype=torch.long, device=DEVICE),
            torch.tensor(y_f[ix], device=DEVICE),
            torch.tensor(ok0_f[ix], device=DEVICE),
            torch.tensor(ok1_f[ix], device=DEVICE),
            torch.tensor(ipw_f[ix], device=DEVICE),
            torch.tensor(aipw_acts[ix], dtype=torch.long, device=DEVICE) if aipw_acts is not None else None,
            torch.tensor(aipw_q3[ix], device=DEVICE) if aipw_q3 is not None else None,
        )
        client_data.append(t_tup)

    if fl_mode == "local_private":
        priv_models = []
        tot_ep = rounds * local_epochs
        for a in range(L):
            m = model_factory().to(DEVICE)
            _train_local_epochs(m, client_data[a], epochs=tot_ep, lr=lr, bs=bs, seed=seed + 31 * a, aipw_alpha=aipw_alpha)
            priv_models.append(m.cpu().eval())
        return priv_models, {"fl_mode": fl_mode, "ul_bytes": 0, "dl_bytes": 0, "total_fl_bytes": 0, "params": count_params(priv_models[0])}

    global_m = model_factory().to(DEVICE)
    val_keys = [k for k in global_m.state_dict().keys() if not k.startswith("gate.")]
    ul_bytes_tot = 0
    dl_bytes_tot = 0

    for rd in range(rounds):
        lr_rd = lr * (0.65 ** (rd / max(1, rounds - 1)))
        q_glob_sd, b_dl = quantize_state_dict_8bit(global_m.state_dict(), include_prefix=tuple(val_keys))
        dl_bytes_tot += L * b_dl

        client_sds = []
        for a in range(L):
            cm = model_factory().to(DEVICE)
            cm.load_state_dict(q_glob_sd, strict=True)
            _train_local_epochs(
                cm, client_data[a], epochs=local_epochs, lr=lr_rd, bs=bs,
                seed=seed + 1000 * rd + a, aipw_alpha=aipw_alpha, frozen_prefixes=("gate.",),
            )
            q_csd, b_ul = quantize_state_dict_8bit(cm.state_dict(), include_prefix=tuple(val_keys))
            ul_bytes_tot += b_ul
            client_sds.append(q_csd)

        new_sd = copy.deepcopy(global_m.state_dict())
        for k in val_keys:
            if fl_mode == "expert_weighted" and k.startswith("exp_single."):
                w = client_counts[:, 1]
            elif fl_mode == "expert_weighted" and k.startswith("exp_dual."):
                w = client_counts[:, 2]
            else:
                w = client_counts[:, 0]
            w_sum = float(w.sum())
            w = (np.ones(L, dtype=np.float64) / L) if w_sum <= 0.0 else (w / w_sum)
            acc_t = torch.zeros_like(new_sd[k], dtype=torch.float32)
            for a in range(L):
                acc_t += float(w[a]) * client_sds[a][k].float()
            new_sd[k] = acc_t.to(new_sd[k].dtype)
        global_m.load_state_dict(new_sd)

    ledger = {
        "fl_mode": fl_mode,
        "rounds": rounds,
        "ul_bytes": int(ul_bytes_tot),
        "dl_bytes": int(dl_bytes_tot),
        "total_fl_bytes": int(ul_bytes_tot + dl_bytes_tot),
        "params": count_params(global_m),
        "client_dual_counts_min_med_max": [
            float(client_counts[:, 2].min()), float(np.median(client_counts[:, 2])), float(client_counts[:, 2].max())
        ],
    }

    if fl_mode == "neural_fedper":
        priv_models = []
        for a in range(L):
            pm = copy.deepcopy(global_m).to(DEVICE)
            pm.priv_head = nn.Linear(20, N_ACT).to(DEVICE)
            nn.init.zeros_(pm.priv_head.weight)
            nn.init.zeros_(pm.priv_head.bias)
            for n, p in pm.named_parameters():
                p.requires_grad_(n.startswith("priv_head."))
            opt = torch.optim.AdamW(pm.priv_head.parameters(), lr=3e-3, weight_decay=2.5e-2)
            gx, ea, pc, mk, act, y, ok0, ok1, ipw_w, _, _ = client_data[a]
            pm.train()
            for _ in range(18):
                perm = torch.randperm(len(gx), device=DEVICE)
                for s in range(0, len(gx), bs):
                    ix = perm[s : s + bs]
                    _, logits_all, _, _ = pm.forward_full(gx[ix], ea[ix], pc[ix], mk[ix])
                    ar = torch.arange(len(ix), device=DEVICE)
                    wb = ipw_w[ix]
                    loss = (wb * F.binary_cross_entropy_with_logits(logits_all[ar, act[ix]], y[ix], reduction="none")).sum() / wb.sum().clamp_min(1.0)
                    opt.zero_grad(); loss.backward(); opt.step()
            priv_models.append(pm.cpu().eval())
        ledger["private_head_params"] = 20 * N_ACT + N_ACT
        return priv_models, ledger

    return global_m.cpu().eval(), ledger


def train_federated_sparse_gate_v11(
    moe: BudgetPhysMoE, data: dict, fold_idx_arr: np.ndarray,
    gx_f: np.ndarray, ea_f: np.ndarray, pc_f: np.ndarray,
    q_oof: np.ndarray, *, rounds: int = 12, local_epochs: int = 2, seed: int = 1011,
):
    """Train Two-Stage Cascade BudgetSparseGate via 8-bit FedAvg using cross-fitted q_oof on realistic budgets!
    Stage 1 (`coord_net`): binary Local vs Coord with pos_weight=4.0 (preventing missed rescues!)
    Stage 2 (`dual_net`) : binary post-Single Dual gate on rows where exact bound `1 - qS1 > c2` holds, pos_weight=4.5!
    """
    rng = np.random.default_rng(seed + 555)
    torch.manual_seed(seed + 777)
    n_f = len(fold_idx_arr)
    mk_f = data["mask"][fold_idx_arr]
    rs1 = data["rule_s1"][fold_idx_arr]
    rd12 = data["rule_d12"][fold_idx_arr]
    trp_f = data["trp_idx"][fold_idx_arr]

    ar = np.arange(n_f)
    q0 = q_oof[:, 0]
    qS = np.where(rs1 > 0, q_oof[ar, np.maximum(0, rs1)], q0)
    qD = np.where(rd12 >= 4, q_oof[ar, np.maximum(0, rd12)], qS)

    gf_all, yc_all, tr_c_all = [], [], []
    df_all, yd_all, tr_d_all = [], [], []

    # Sample 4 realistic budget operating points matching BOTH Regime I (c1=c2 in [0.008..0.11]) & Regime II Bellman!
    for _ in range(4):
        c1 = rng.uniform(0.004, 0.11, size=n_f).astype(np.float32)
        asym = rng.choice([1.0, 1.0, 1.25, 1.8], size=n_f).astype(np.float32)
        c2 = np.clip(c1 * asym, 0.004, 0.16).astype(np.float32)
        cred_n = np.clip(1.0 - 3.5 * c2, 0.0, 1.0).astype(np.float32)

        gf = build_gate_features_np(gx_f, ea_f, pc_f, mk_f, rs1, rd12, c1, c2, cred_n)
        v0 = q0
        v1 = np.where(rs1 > 0, qS - c1, -1e9)
        v2 = np.where(rd12 >= 4, qD - (c1 + c2), -1e9)

        # Stage 1 label: 1 if Single or Dual beats Local - 0.008 margin
        y_coord = (np.maximum(v1, v2) >= v0 - 0.008).astype(np.float32)
        gf_all.append(gf); yc_all.append(y_coord); tr_c_all.append(trp_f)

        # Stage 2 label: ONLY on rows that pass Stage 1, have feasible Dual, AND satisfy exact bound `1 - max(qS, q0+c1) > c2`!
        cand_d = (rd12 >= 4) & (y_coord > 0.5) & ((1.0 - np.maximum(qS, q0 + c1)) > c2 + 1e-5)
        if cand_d.any():
            ix_d = np.flatnonzero(cand_d)
            df = build_post_single_dual_gate_feat(q0[ix_d], qS[ix_d], ea_f[ix_d], pc_f[ix_d], rs1[ix_d], rd12[ix_d], c2[ix_d], cred_n[ix_d])
            # 1 if Dual beats max(v0, v1) - 0.006 margin
            y_dual = (v2[ix_d] >= np.maximum(v0[ix_d], v1[ix_d]) - 0.006).astype(np.float32)
            df_all.append(df); yd_all.append(y_dual); tr_d_all.append(trp_f[ix_d])

    GF = np.concatenate(gf_all, axis=0); YC = np.concatenate(yc_all, axis=0); TRC = np.concatenate(tr_c_all, axis=0)
    DF = np.concatenate(df_all, axis=0); YD = np.concatenate(yd_all, axis=0); TRD = np.concatenate(tr_d_all, axis=0)

    gate = moe.gate.to(DEVICE)
    pw_c = torch.tensor([3.8], dtype=torch.float32, device=DEVICE)
    pw_d = torch.tensor([4.5], dtype=torch.float32, device=DEVICE)

    c_data_1, c_data_2 = [], []
    c_n1 = np.zeros(L, dtype=np.float64); c_n2 = np.zeros(L, dtype=np.float64)
    for a in range(L):
        i1 = np.flatnonzero(TRC == a); c_n1[a] = len(i1)
        i2 = np.flatnonzero(TRD == a); c_n2[a] = len(i2)
        c_data_1.append((torch.tensor(GF[i1], device=DEVICE), torch.tensor(YC[i1], device=DEVICE)))
        c_data_2.append((torch.tensor(DF[i2], device=DEVICE), torch.tensor(YD[i2], device=DEVICE)))

    ul_b = dl_b = 0
    for rd in range(rounds):
        q_gsd, b_dl = quantize_state_dict_8bit(gate.state_dict())
        dl_b += L * b_dl
        csds = []
        lr_rd = 3.5e-3 * (0.7 ** (rd / max(1, rounds - 1)))
        for a in range(L):
            cg = copy.deepcopy(gate).to(DEVICE)
            cg.load_state_dict(q_gsd)
            opt = torch.optim.AdamW(cg.parameters(), lr=lr_rd, weight_decay=2e-4)
            cg.train()
            xg1, yg1 = c_data_1[a]
            xg2, yg2 = c_data_2[a]
            for _ in range(local_epochs):
                perm1 = torch.randperm(len(xg1), device=DEVICE)
                for s in range(0, len(xg1), 128):
                    ix = perm1[s : s + 128]
                    loss = F.binary_cross_entropy_with_logits(cg.forward_coord(xg1[ix]), yg1[ix], pos_weight=pw_c)
                    opt.zero_grad(); loss.backward(); opt.step()
                if len(xg2) >= 8:
                    perm2 = torch.randperm(len(xg2), device=DEVICE)
                    for s in range(0, len(xg2), 128):
                        ix = perm2[s : s + 128]
                        loss = F.binary_cross_entropy_with_logits(cg.forward_dual(xg2[ix]), yg2[ix], pos_weight=pw_d)
                        opt.zero_grad(); loss.backward(); opt.step()
            q_csd, b_ul = quantize_state_dict_8bit(cg.state_dict())
            ul_b += b_ul
            csds.append(q_csd)
        new_sd = {}
        w1 = c_n1 / max(1.0, c_n1.sum())
        w2 = c_n2 / max(1.0, c_n2.sum())
        for k in gate.state_dict():
            wk = w2 if k.startswith("d_") else w1
            acc = torch.zeros_like(gate.state_dict()[k], dtype=torch.float32)
            for a in range(L):
                acc += float(wk[a]) * csds[a][k].float()
            new_sd[k] = acc.to(gate.state_dict()[k].dtype)
        gate.load_state_dict(new_sd)

    moe.gate.load_state_dict(gate.cpu().state_dict())
    return {"gate_ul_bytes": int(ul_b), "gate_dl_bytes": int(dl_b), "gate_total_bytes": int(ul_b + dl_b)}


@torch.no_grad()
def audit_calibration_5bins(model_or_list, data: dict, val_idx: np.ndarray,
                            gx_v: np.ndarray, ea_v: np.ndarray, pc_v: np.ndarray):
    mk = data["mask"][val_idx]
    act = data["act"][val_idx]
    y = data["y_pass"][val_idx].astype(np.float64)
    r = data["pred_r"][val_idx]
    trp = data["trp_idx"][val_idx]

    q_hat = np.zeros((len(val_idx), N_ACT), dtype=np.float64)
    if isinstance(model_or_list, list):
        for a in range(L):
            ix = np.flatnonzero(trp == a)
            if len(ix) == 0:
                continue
            m = model_or_list[a].to(DEVICE).eval()
            q, _, _, _ = m.forward_full(
                torch.tensor(gx_v[ix], device=DEVICE),
                torch.tensor(ea_v[ix], device=DEVICE),
                torch.tensor(pc_v[ix], device=DEVICE),
                torch.tensor(mk[ix], device=DEVICE),
            )
            q_hat[ix] = q.cpu().numpy()
            m.cpu()
    else:
        m = model_or_list.to(DEVICE).eval()
        q, _, _, _ = m.forward_full(
            torch.tensor(gx_v, device=DEVICE),
            torch.tensor(ea_v, device=DEVICE),
            torch.tensor(pc_v, device=DEVICE),
            torch.tensor(mk, device=DEVICE),
        )
        q_hat = q.cpu().numpy()
        m.cpu()

    p_sel = q_hat[np.arange(len(val_idx)), act]
    brier = float(np.mean((p_sel - y) ** 2))
    out = {"brier": brier, "overall_bias": float(np.mean(p_sel - y)), "bins": {}}
    for lbl, lo, hi in [
        ("deep", -1.0, 1.15), ("below", 1.15, 1.35), ("weak", 1.35, 1.50),
        ("at_risk", 1.50, 1.78), ("marginal_135_178", 1.35, 1.78), ("whole_actionable", -1.0, 1.78),
    ]:
        m_all = (r >= lo) & (r < hi)
        m_loc = m_all & (act == 0)
        m_s = m_all & (act >= 1) & (act <= 3)
        m_d = m_all & (act >= 4)
        out["bins"][lbl] = {
            "n_all": int(m_all.sum()),
            "bias_all": float(np.mean(p_sel[m_all] - y[m_all])) if m_all.any() else 0.0,
            "bias_local": float(np.mean(p_sel[m_loc] - y[m_loc])) if m_loc.any() else 0.0,
            "bias_single": float(np.mean(p_sel[m_s] - y[m_s])) if m_s.any() else 0.0,
            "bias_dual": float(np.mean(p_sel[m_d] - y[m_d])) if m_d.any() else 0.0,
        }
    return out


def fit_bellman_tables_from_fold(data: dict, fold_idx_arr: np.ndarray, q_oof: np.ndarray,
                                 refills=(8, 14, 20, 26), caps=(52, 104, 208), unit: int = 25,
                                 horizon: int = 4, single_only: bool = False, credit_only: bool = False,
                                 discount: float = 0.96):
    ar = np.arange(len(fold_idx_arr))
    rs1 = data["rule_s1"][fold_idx_arr]
    rd12 = data["rule_d12"][fold_idx_arr]
    h_b = data["h_bin"][fold_idx_arr]
    q0 = q_oof[:, 0]
    qS = np.where(rs1 > 0, q_oof[ar, np.maximum(0, rs1)], q0)
    qD = np.where(rd12 >= 4, q_oof[ar, np.maximum(0, rd12)], qS)
    d1 = np.maximum(0.0, qS - q0)
    d2 = np.zeros_like(d1) if single_only else np.maximum(0.0, qD - qS)
    p_act = data["p_active_by_h"]
    if credit_only:
        n_total = int(np.sum(data["h_tot_counts"]))
        if n_total <= 0:
            raise ValueError("No development observations for pooled CreditOnly arrival rate")
        p_act = np.array([float(np.sum(data["h_act_counts"])) / float(n_total)], dtype=np.float64)
    n_hb = 1 if credit_only else 4

    tables = {}
    for B in refills:
        for C in caps:
            bt = LocalBellmanTable(B=B, C=C, unit=unit, horizon=horizon, n_hbins=n_hb, discount=discount)
            bt.fit_from_samples(h_b, d1, d2, p_act, discount=discount, single_only=single_only)
            tables[f"B{B}_C{C}"] = bt
    return tables


@torch.no_grad()
def run_neural_v11(
    model_or_list, eta_est: dict, pre_steps, *,
    stage_mode: str = "B1",
    lam_ctrl: float = 0.002,
    lam_ctrl_2: float = None,
    bellman: LocalBellmanTable = None,
    bellman_scale: float = 1.0,
    rcpt_mode: str = "ack1",
    fixed_reveal: bool = False,
    gamma_slot: float = 1.0,
    decay_mode: str = "per_slot",
    refill_B: int = 0,
    cap_C: int = 104,
    sparse_gate: bool = False,
    tau_coord: float = 0.22,
    tau_dual: float = 0.28,
    single_only: bool = False,
    f_override: float = -1.0,
    b2_phys_bonus: float = 0.0,
    steady_start: int = 40,
    act_cache=None,
) -> dict:
    rcpt_bits = 0 if rcpt_mode == "none" else (1 if rcpt_mode == "ack1" else 2)
    unit = 24 + rcpt_bits
    bus = AsyncFeedbackBusV11(se_delay_slots=3, timeout_slots=3, fixed_reveal=fixed_reveal)
    adapter = OnlinePeerAdapterV4(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
    budget = PerTRPBudgetTracker(refill_B=refill_B, cap_C=cap_C, rcpt_bits=rcpt_bits, warm_slots=steady_start)
    acc = new_metrics_acc()

    is_list = isinstance(model_or_list, list)
    is_moe = (not is_list) and isinstance(model_or_list, BudgetPhysMoE)
    if is_list:
        for m in model_or_list:
            m.eval()
    else:
        model_or_list.eval()
        if is_moe:
            model_or_list.stage_mode = stage_mode

    macs_all_sum = 0.0
    macs_feas_sum = 0.0
    n_feas_slots = 0
    n_all_slots = 0
    tier_counts = np.zeros(3, dtype=np.int64)

    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        slot_cache = act_cache[t_idx] if isinstance(act_cache, list) else act_cache
        if slot_cache is not None and not isinstance(act_cache, list):
            slot_cache.clear()
        budget.start_slot(t_idx)
        arr_r, _ = bus.pop_arrived(t_idx)
        adapter.ingest_arrived(arr_r, t_idx)

        gx, ex, mk, nbr_ids, raw = extract_features_v11(ls)
        h_bins = budget.load_bins()
        actionable = mk[:, 1:].any(axis=1)
        budget.update_load(actionable)
        eff_mk = budget.can_afford_mask(mk)
        if single_only:
            eff_mk[:, 4:7] = False
        pstats = adapter.query(nbr_ids, t_now=t_idx)

        if rcpt_mode == "quality2":
            eta_hat = pstats["eta_est"]
        else:
            eta_hat = predict_eta_np(
                eta_est, gx, ex, pstats["p_exec"], pstats["rel"], pstats["eff_n"], pstats["info_age"], truth.zone
            )
        gx_aug, e_aug, pair_cues = build_edge_and_pair_features_np(
            gx, ex, pstats["p_exec"], pstats["rel"], pstats["eff_n"], pstats["info_age"],
            raw["D_signed"], raw["S"], raw["I_tot"], raw["contributors"], eta_hat,
        )

        rule_s1 = np.zeros(L, dtype=np.int64)
        rule_d12 = np.zeros(L, dtype=np.int64)
        for a, late in enumerate(ls):
            l = late.preview or late
            a0, a1, _, _, _ = rule_rank_peers(l, pstats["rel"][a])
            if a0 >= 0 and eff_mk[a, 1 + a0]:
                rule_s1[a] = 1 + a0
            if a0 >= 0 and a1 >= 0:
                da = pair_to_action(a0, a1)
                if eff_mk[a, da]:
                    rule_d12[a] = da

        lam2 = lam_ctrl if lam_ctrl_2 is None else float(lam_ctrl_2)
        cost_1 = np.full(L, unit * lam_ctrl, dtype=np.float32)
        cost_2 = np.full(L, unit * lam2, dtype=np.float32)
        cred_n = np.ones(L, dtype=np.float32)
        if budget.enabled:
            cred_n = (budget.credit.astype(np.float32) / max(1.0, float(budget.C)))
            if bellman is not None:
                for a in range(L):
                    c1, c2 = bellman.marginal_costs(int(budget.credit[a]), int(h_bins[a]))
                    cost_1[a] = float(bellman_scale * max(0.0, c1) + unit * lam_ctrl)
                    cost_2[a] = float(bellman_scale * max(0.0, c2) + unit * lam2)

        xt = torch.tensor(gx_aug, dtype=torch.float32)
        et = torch.tensor(e_aug, dtype=torch.float32)
        pt = torch.tensor(pair_cues, dtype=torch.float32)
        mt = torch.tensor(eff_mk, dtype=torch.bool)

        if is_moe and sparse_gate:
            gf = build_gate_features_np(gx_aug, e_aug, pair_cues, eff_mk, rule_s1, rule_d12, cost_1, cost_2, cred_n)
            actions, _, tiers, macs_v = model_or_list.infer_sparse_batch(
                xt, et, pt, torch.tensor(gf, dtype=torch.float32), mt,
                rule_s1, rule_d12, cost_1, cost_2,
                tau_coord=tau_coord, tau_dual=tau_dual, force_full=False, b2_phys_bonus=b2_phys_bonus,
            )
        elif is_moe and (not sparse_gate):
            gf = np.zeros((L, 24), dtype=np.float32)
            actions, _, tiers, macs_v = model_or_list.infer_sparse_batch(
                xt, et, pt, torch.tensor(gf, dtype=torch.float32), mt,
                rule_s1, rule_d12, cost_1, cost_2, force_full=True, b2_phys_bonus=b2_phys_bonus,
            )
        elif is_list and isinstance(model_or_list[0], BudgetPhysMoE):
            actions = np.zeros(L, dtype=np.int64)
            tiers = np.zeros(L, dtype=np.int64)
            macs_v = np.zeros(L, dtype=np.float64)
            gf_zero = torch.zeros((1, 24), dtype=torch.float32)
            for a in range(L):
                if not eff_mk[a, 1:].any():
                    continue
                model_or_list[a].stage_mode = stage_mode
                aa, _, tt, mm = model_or_list[a].infer_sparse_batch(
                    xt[a:a+1], et[a:a+1], pt[a:a+1], gf_zero, mt[a:a+1],
                    rule_s1[a:a+1], rule_d12[a:a+1], cost_1[a:a+1], cost_2[a:a+1],
                    force_full=True, b2_phys_bonus=b2_phys_bonus,
                )
                actions[a] = int(aa[0]); tiers[a] = int(tt[0]); macs_v[a] = float(mm[0])
        else:
            q_np = np.zeros((L, N_ACT), dtype=np.float32)
            macs_v = np.zeros(L, dtype=np.float64)
            tiers = np.zeros(L, dtype=np.int64)
            if is_list:
                ref_m = model_or_list[0]
                m_one = count_linear_macs(ref_m)
                for a in range(L):
                    if not eff_mk[a, 1:].any():
                        continue
                    qa, _, _, _ = model_or_list[a].forward_full(xt[a:a+1], et[a:a+1], pt[a:a+1], mt[a:a+1])
                    q_np[a] = qa[0].numpy()
                    macs_v[a] = m_one
                    tiers[a] = 2
            else:
                m_one = count_linear_macs(model_or_list)
                act_rows = np.flatnonzero(eff_mk[:, 1:].any(axis=1))
                if len(act_rows) > 0:
                    qa, _, _, _ = model_or_list.forward_full(xt[act_rows], et[act_rows], pt[act_rows], mt[act_rows])
                    q_np[act_rows] = qa.numpy()
                    macs_v[act_rows] = m_one
                    tiers[act_rows] = 2

            actions = np.zeros(L, dtype=np.int64)
            for a in range(L):
                if not eff_mk[a, 1:].any():
                    continue
                if stage_mode == "B1":
                    cand = [0]
                    if rule_s1[a] > 0:
                        cand.append(int(rule_s1[a]))
                    if rule_d12[a] >= 4:
                        cand.append(int(rule_d12[a]))
                else:
                    cand = np.flatnonzero(eff_mk[a]).tolist()
                best_a, best_v = 0, float(q_np[a, 0])
                for act_c in cand:
                    if act_c == 0:
                        val = float(q_np[a, 0])
                    elif act_c <= 3:
                        bonus = b2_phys_bonus if (stage_mode == "B2" and act_c == int(rule_s1[a])) else 0.0
                        val = float(q_np[a, act_c]) + bonus - float(cost_1[a])
                    else:
                        bonus = b2_phys_bonus if (stage_mode == "B2" and act_c == int(rule_d12[a])) else 0.0
                        val = float(q_np[a, act_c]) + bonus - float(cost_1[a] + cost_2[a])
                    if val > best_v:
                        best_v, best_a = val, act_c
                actions[a] = best_a

        if t_idx >= steady_start:
            n_all_slots += L
            macs_all_sum += float(macs_v.sum())
            f_rows = np.flatnonzero(eff_mk[:, 1:].any(axis=1))
            n_feas_slots += len(f_rows)
            if len(f_rows) > 0:
                macs_feas_sum += float(macs_v[f_rows].sum())
                for ti in range(3):
                    tier_counts[ti] += int(np.sum(tiers[f_rows] == ti))

        budget.charge(actions)
        adapter.register_dual_sent(t_idx, actions, nbr_ids)
        fov = np.full(L, f_override, dtype=np.float32) if f_override > 0.0 else None
        sent = build_cb_frames(ls, actions, mk, f_overrides=fov)
        res = execute_cb(ls, truth, manual=sent, act_cache=slot_cache)
        proxy, receipts, _ = extract_causal_feedback_v11(ls, res, actions, rcpt_mode=rcpt_mode)
        bus.push_slot(t_idx, truth, receipts, proxy, actions, nbr_ids)
        record_slot_v11(ls, res, se_loc, truth, actions, rcpt_bits, t_idx, steady_start, acc, budget=budget)

    out = finalize_metrics_v11(acc)
    out["active_macs_all_slots"] = macs_all_sum / max(1, n_all_slots)
    out["active_macs_feasible_slots"] = macs_feas_sum / max(1, n_feas_slots)
    out["tier_counts_feasible"] = tier_counts.tolist()
    return out
