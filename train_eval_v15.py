"""V15-WCL Pure-Local Causal Bandit Federated Training & Unified Dual-Ended Evaluation Engine (`train_eval_v15.py`).

Zero counterfactual oracle anywhere:
- Helper-side FL trains strictly on helper-local certified LP feasibility outcomes `(eta > 0)` over GRID9.
- Sender-side FL trains strictly on sender-local executed-action UE SE transitions `(ref_se, post_se)`!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v15 import Config, block, L, K, R, OWN, EPS, sq
from rules_v15 import precompute_steps_v11, run_rule_v11, new_metrics_acc, record_slot_v11
from frontend_v15 import build_cb_frames, extract_causal_feedback_v11
import exchange_v15 as ex
from exchange_v15 import decode, act_cb
from spatial_v15 import projector, correct
from adapter_budget_v15 import PerTRPBudgetTracker, LocalBellmanTable
from protocol_v15 import (
    GRID9, N_ACT13, COST13, CAND_U12, SENDER_CAND_DIM, HELPER_FEAT_DIM, FLAT_IN_DIM,
    EndpointV15, extract_sender_obs_v15, build_candidate_matrix_v15, build_flat_slot_vector,
    decode_act13_to_v15, choose_multiue_rule_v15, execute_slot_v15,
    helper_primary_hdr, helper_raw_features, helper_expand_40, helper_step_v15, propose_4tries_grid9,
)
from models_v15 import (
    HelperResponseNet, SenderCandidateNet, SelfEarlyExitSetDense, FlatDense13,
    quantize_state_dict_8bit, count_linear_macs,
)


# ===================== 1. PURE-LOCAL DATA COLLECTION (DEV POOL ONLY!) =====================
def collect_helper_layout_v15(seed: int):
    """Collect helper-local 9-level LP feasibility outcomes on one dev layout (ZERO air-interface counterfactuals!)."""
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    ep = EndpointV15(rcpt_mode="ack1")
    bud = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)
    rows_x, rows_b, rows_y = [], [], []

    for t, (ls, tr, _se) in enumerate(steps):
        bud.start_slot(t)
        ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v15(ls, ep, t, "old")
        bud.update_load(m[:, 1:].any(axis=1))
        m[bud.credit < 25, 1:] = False
        m[:, COST13 == 2] &= (bud.credit[:, None] >= 50)
        acts = choose_multiue_rule_v15(ls, m, cu, nu, ce, ep, t, opp_thresh=0.22, single_only=False, proto_mode="old", budget=bud)
        sub, tov, nch, mk7, tues = decode_act13_to_v15(acts, cu, nu, m)
        bud.charge(sub)
        frames = build_cb_frames(ls, sub, mk7, target_overrides=tov)

        if t < 40:
            res = ex.execute_cb(ls, tr, frames)
            ep.push_feedback(ls, t, tr, res, sub, nch, tues, "old", None, {})
            continue

        orig_act = ex.act_cb
        def _tap(l, inbox):
            valid = [p for p in inbox if l.x.visible[decode(p.payload)[1]]]
            if len(valid) == 1:
                hdr = helper_primary_hdr(l, valid)
                raw32 = helper_raw_features(l, hdr)
                pr_mat = projector(l)
                y9 = np.zeros(len(GRID9), dtype=np.float32)
                if float(l.x.guard_tight) <= 0.0:
                    for j_i, fac in enumerate(GRID9):
                        _, eta = helper_step_v15(l, int(hdr[2]), float(hdr[3]) * float(fac), pr_mat)
                        y9[j_i] = 1.0 if eta > 0.0 else 0.0
                rows_x.append(raw32); rows_b.append(int(l.x.b)); rows_y.append(y9)
            return orig_act(l, inbox)

        ex.act_cb = _tap
        try:
            res = ex.execute_cb(ls, tr, frames)
        finally:
            ex.act_cb = orig_act
        ep.push_feedback(ls, t, tr, res, sub, nch, tues, "old", None, {})

    return {
        "raw32": np.asarray(rows_x, dtype=np.float32),
        "b": np.asarray(rows_b, dtype=np.int32),
        "y9": np.asarray(rows_y, dtype=np.float32),
    }


@torch.no_grad()
def collect_sender_bandit_layout_v15(args):
    """Collect PURE-LOCAL causal bandit samples (ONLY executed action outcome observed!) on one dev layout."""
    lay_i, seed, helper_sd, helper_mu, helper_sd_norm = args
    torch.set_num_threads(1)
    hnet = HelperResponseNet(3, 8)
    hnet.load_state_dict(helper_sd)
    hnet.set_norm(helper_mu, helper_sd_norm)
    hnet.eval()

    rng = np.random.default_rng(seed + 19)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    ep = EndpointV15(rcpt_mode="ack1")
    bud = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)

    r_b, r_x, r_role, r_flat, r_act, r_ref, r_se, r_hbin = [], [], [], [], [], [], [], []
    h_tot = np.zeros(4, dtype=np.int64)
    h_act = np.zeros(4, dtype=np.int64)

    for t, (ls, tr, se_loc) in enumerate(steps):
        bud.start_slot(t)
        ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v15(ls, ep, t, "new")
        hb = bud.load_bins()
        has_any = m[:, 1:].any(axis=1)
        bud.update_load(has_any)
        m[bud.credit < 25, 1:] = False
        m[:, COST13 == 2] &= (bud.credit[:, None] >= 50)

        anchor = choose_multiue_rule_v15(ls, m, cu, nu, ce, ep, t, opp_thresh=0.24, single_only=False, proto_mode="new", budget=bud)
        r_ix, a_ix, val, role = build_candidate_matrix_v15(u, e, ce, m, only_single=False)
        flat_v = build_flat_slot_vector(u, e, g, cm, ce)

        # Full-support exploratory logging policy on feasible actions (50% anchor, 50% random feasible cost-matched)
        acts = np.zeros(L, dtype=np.int64)
        for a_i in range(L):
            feas_a = np.flatnonzero(m[a_i, 1:]) + 1
            if len(feas_a) == 0:
                continue
            if int(anchor[a_i]) > 0 and rng.random() < 0.55:
                acts[a_i] = int(anchor[a_i])
            else:
                # Sample random feasible action with 72% Single / 28% Dual when Dual feasible
                s_f = feas_a[COST13[feas_a] == 1]
                d_f = feas_a[COST13[feas_a] == 2]
                if len(d_f) > 0 and rng.random() < 0.30:
                    acts[a_i] = int(rng.choice(d_f))
                elif len(s_f) > 0:
                    acts[a_i] = int(rng.choice(s_f))

        sub, _, _, _, _ = decode_act13_to_v15(acts, cu, nu, m)
        bud.charge(sub)
        res, _, _, _ = execute_slot_v15(ls, tr, t, acts, cu, nu, m, ep, "new", hnet.predict_raw32, ({}, {}, {}))

        if t >= 40:
            h_tot += np.bincount(hb, minlength=4)
            h_act += np.bincount(hb[has_any], minlength=4)
        if t < 12 or len(r_ix) == 0:
            continue

        # Log STRICTLY the single executed action per coordinating TRP (pure local bandit outcome!)
        chosen_mask = (a_ix == acts[r_ix])
        if chosen_mask.any():
            ci = np.flatnonzero(chosen_mask)
            b_sel = r_ix[ci]
            act_sel = a_ix[ci]
            u_sel = CAND_U12[act_sel - 1]
            tgt_gl = cu[b_sel, u_sel] + K * b_sel
            r_b.append(b_sel.astype(np.int32))
            r_x.append(val[ci])
            r_role.append(role[ci])
            r_flat.append(flat_v[b_sel])
            r_act.append(act_sel.astype(np.int64))
            r_ref.append(se_loc[tgt_gl].astype(np.float32))
            r_se.append(res.se[tgt_gl].astype(np.float32))
            r_hbin.append(hb[b_sel].astype(np.int32))

    n_rows = sum(len(a) for a in r_b)
    return {
        "b": np.concatenate(r_b),
        "x": np.concatenate(r_x),
        "role": np.concatenate(r_role),
        "flat_x": np.concatenate(r_flat),
        "act": np.concatenate(r_act),
        "ref": np.concatenate(r_ref),
        "se": np.concatenate(r_se),
        "h_bin": np.concatenate(r_hbin),
        "lay": np.full(n_rows, lay_i, dtype=np.int32),
    }, h_tot, h_act


# ===================== 2. FEDERATED TRAINING (8-BIT QUANTIZED, PURE LOCAL) =====================
def train_helper_fl_v15(h_data: dict, n_exp: int, h: int, *, rounds: int = 18, local_ep: int = 2,
                        lr: float = 0.012, wd: float = 2e-3, seed: int = 1011, quant8: bool = True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 77)
    raw32 = h_data["raw32"]; b = h_data["b"]; y9 = h_data["y9"]
    v40, reg = helper_expand_40(raw32)
    ok = (raw32[:, 23] == 0.0)
    mu = v40[ok].mean(axis=0); sd = np.maximum(v40[ok].std(axis=0), 1e-4)
    z = np.clip((v40 - mu) / sd, -5.0, 5.0).astype(np.float32)

    clients = []
    for a in range(L):
        ia = np.flatnonzero((b == a) & ok)
        clients.append((torch.tensor(z[ia]), torch.tensor(reg[ia]), torch.tensor(y9[ia])))

    gm = HelperResponseNet(n_exp=n_exp, h=h)
    gm.set_norm(mu, sd)
    comm_bytes = 0
    param_per_exp = sum(p.numel() for p in gm.mods[0].parameters())

    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict()) if quant8 else {k: v.clone() for k, v in gm.state_dict().items()}
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        counts = np.zeros(n_exp, dtype=np.float64)
        cur_lr = lr * (0.45 ** (rd / max(1, rounds - 1)))

        for a in range(L):
            zv, rv, yv = clients[a]
            if len(zv) == 0:
                continue
            loc = HelperResponseNet(n_exp=n_exp, h=h); loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            for _ in range(local_ep):
                for ix in torch.randperm(len(zv), generator=gen).split(160):
                    loss = F.binary_cross_entropy_with_logits(loc.forward_norm(zv[ix], rv[ix]), yv[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            q_loc = quantize_state_dict_8bit(loc.state_dict()) if quant8 else loc.state_dict()
            w_a = np.bincount(rv.numpy(), minlength=3).astype(np.float64) if n_exp == 3 else np.array([float(len(rv))])
            counts += w_a
            active_exps = int((w_a > 0).sum())
            comm_bytes += (n_exp + active_exps) * param_per_exp  # DL global + UL only active experts!
            for k, w in q_loc.items():
                if k.startswith("mods."):
                    e_id = int(k.split(".")[1])
                    if w_a[e_id] > 0:
                        agg[k] += float(w_a[e_id]) * w.float()
        nsd = {}
        for k, v in qg.items():
            if k.startswith("mods."):
                e_id = int(k.split(".")[1])
                nsd[k] = (agg[k] / max(1.0, counts[e_id])).to(v.dtype) if counts[e_id] > 0 else v
            else:
                nsd[k] = v
        gm.load_state_dict(nsd)
    return gm.eval(), comm_bytes


def mask_old24_bandit_data(s_data: dict) -> dict:
    """Create 100% fair `24+1 bit` (or `24+0 bit`) bandit training set by zeroing the 8-bit capability columns."""
    x = s_data["x"].copy()
    x[:, 6] = x[:, 8]
    x[:, 7] = x[:, 12] * x[:, 13]
    x[:, 9] = 1.0; x[:, 10] = 0.0; x[:, 11] = 0.0
    x[:, 18:22] = 0.0
    x[:, 28:32] = 0.0
    out = dict(s_data)
    out["x"] = x
    out["role"] = np.zeros_like(s_data["role"])
    return out


def mask_norcpt_bandit_data(s_data: dict) -> dict:
    """Create 100% fair `0-bit receipt` bandit training set (prior-only reliability, zero capability)."""
    out = mask_old24_bandit_data(s_data)
    x = out["x"].copy()
    # Set online peer reliability [13,14,15] & [23,24,25] to constant prior neutral values
    x[:, 13] = 0.6286; x[:, 14] = 0.0; x[:, 15] = 0.6286
    x[:, 23] = 0.6286; x[:, 24] = 0.0; x[:, 25] = 0.6286
    x[:, 7] = x[:, 12] * 0.6286
    out["x"] = x
    return out


def train_sender_fl_v15(s_data: dict, n_exp: int, h: int, *, frac: float = 1.0, rounds: int = 16, local_ep: int = 5,
                        lr: float = 8e-3, wd: float = 2e-3, seed: int = 1011, local_private: bool = False,
                        std_fedavg: bool = False, quant8: bool = True):
    """Purely Local Causal Bandit 8-bit Federated Trainer for `SenderEpistemicMoE` (`n_exp=3`) & `SetDense` (`n_exp=1`)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 101)
    n_lays = int(s_data["lay"].max()) + 1
    n_keep = max(4, int(round(n_lays * frac)))
    km = s_data["lay"] < n_keep
    x_all = s_data["x"][km]; b_all = s_data["b"][km]; r_all = s_data["role"][km]
    ref_all = s_data["ref"][km]; se_all = s_data["se"][km]

    mu = x_all.mean(axis=0); sd = np.maximum(x_all.std(axis=0), 1e-3)
    z_all = np.clip((x_all - mu) / sd, -5.0, 5.0).astype(np.float32)

    y_resc = ((ref_all < R) & (se_all >= R)).astype(np.float32)
    y_harm = ((ref_all >= R) & (se_all < R)).astype(np.float32)
    soft_g = np.clip(
        1.0 / (1.0 + np.exp(-(se_all - R) / 0.08)) - 1.0 / (1.0 + np.exp(-(ref_all - R) / 0.08)),
        -1.0, 1.0,
    ).astype(np.float32)

    clients = []
    for a in range(L):
        ia = np.flatnonzero(b_all == a)
        clients.append((
            torch.tensor(z_all[ia]), torch.tensor(r_all[ia]),
            torch.tensor(y_resc[ia]), torch.tensor(y_harm[ia]), torch.tensor(soft_g[ia]),
        ))

    def _bloss(net, zt, rt, yr, yh, sg):
        o = net.forward_norm(zt, rt)
        g_hat = torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])
        return (F.binary_cross_entropy_with_logits(o[:, 0], yr)
                + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], yh)
                + 0.45 * F.smooth_l1_loss(g_hat, sg, beta=0.08))

    if local_private:
        priv = []
        for a in range(L):
            torch.manual_seed(seed + a)
            na = SenderCandidateNet(n_exp=n_exp, h=h); na.set_norm(mu, sd)
            zt, rt, yr, yh, sg = clients[a]
            if len(zt) > 0:
                opt = torch.optim.AdamW(na.parameters(), lr=lr, weight_decay=wd)
                for _ in range(rounds * local_ep):
                    for ix in torch.randperm(len(zt), generator=gen).split(96):
                        loss = _bloss(na, zt[ix], rt[ix], yr[ix], yh[ix], sg[ix])
                        opt.zero_grad(); loss.backward(); opt.step()
            priv.append(na.eval())
        return priv, 0

    gm = SenderCandidateNet(n_exp=n_exp, h=h); gm.set_norm(mu, sd)
    comm_bytes = 0
    param_per_exp = sum(p.numel() for p in gm.experts[0].parameters())

    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict()) if quant8 else {k: v.clone() for k, v in gm.state_dict().items()}
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        counts = np.zeros(n_exp, dtype=np.float64)
        cur_lr = lr * (0.55 ** (rd / max(1, rounds - 1)))

        for a in range(L):
            zt, rt, yr, yh, sg = clients[a]
            if len(zt) == 0:
                continue
            loc = SenderCandidateNet(n_exp=n_exp, h=h); loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            for _ in range(local_ep):
                for ix in torch.randperm(len(zt), generator=gen).split(96):
                    loss = _bloss(loc, zt[ix], rt[ix], yr[ix], yh[ix], sg[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            q_loc = quantize_state_dict_8bit(loc.state_dict()) if quant8 else loc.state_dict()
            if n_exp == 3 and (not std_fedavg):
                w_a = np.bincount(rt.numpy(), minlength=3).astype(np.float64)
            else:
                w_a = np.full(n_exp, float(len(rt)), dtype=np.float64)
            counts += w_a
            active_e = int((w_a > 0).sum())
            comm_bytes += (n_exp + active_e) * param_per_exp
            for k, w in q_loc.items():
                if k.startswith("experts."):
                    e_id = int(k.split(".")[1])
                    if w_a[e_id] > 0:
                        agg[k] += float(w_a[e_id]) * w.float()
        nsd = {}
        for k, v in qg.items():
            if k.startswith("experts."):
                e_id = int(k.split(".")[1])
                nsd[k] = (agg[k] / max(1.0, counts[e_id])).to(v.dtype) if counts[e_id] > 0 else v
            else:
                nsd[k] = v
        gm.load_state_dict(nsd)
    return gm.eval(), comm_bytes


def train_self_ee_screener_v15(dense_net: SenderCandidateNet, s_data: dict, *, h_lite: int = 3,
                               rounds: int = 12, lr: float = 8e-3, seed: int = 1011):
    """100% Fair Self-Distilled Early-Exit Screener for `SetDense_Param` (ZERO MoE teacher leakage!)."""
    torch.manual_seed(seed + 555)
    gen = torch.Generator().manual_seed(seed + 555)
    dense_net.eval()
    x_all = s_data["x"]; b_all = s_data["b"]; r_all = s_data["role"]
    with torch.no_grad():
        o_d = dense_net.forward_raw(torch.tensor(x_all), torch.tensor(r_all))
        tp = torch.sigmoid(o_d[:, 0]); tn = torch.sigmoid(o_d[:, 1])

    sc = SenderCandidateNet(n_exp=1, h=h_lite)
    sc.mu.copy_(dense_net.mu); sc.sd.copy_(dense_net.sd)
    z_all = torch.clamp((torch.tensor(x_all) - sc.mu) / sc.sd, -5.0, 5.0)
    r_t = torch.tensor(r_all)
    clients = [(z_all[b_all == a], r_t[b_all == a], tp[b_all == a], tn[b_all == a]) for a in range(L)]

    for rd in range(rounds):
        qg = quantize_state_dict_8bit(sc.state_dict())
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        tot = 0.0
        cur_lr = lr * (0.60 ** (rd / max(1, rounds - 1)))
        for zv, rv, pv, nv in clients:
            if len(zv) == 0:
                continue
            loc = SenderCandidateNet(n_exp=1, h=h_lite); loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=1e-3)
            for _ in range(3):
                for ix in torch.randperm(len(zv), generator=gen).split(128):
                    o = loc.forward_norm(zv[ix], rv[ix])
                    loss = F.binary_cross_entropy_with_logits(o[:, 0], pv[ix]) + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], nv[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            ql = quantize_state_dict_8bit(loc.state_dict())
            tot += float(len(zv))
            for k, w in ql.items():
                if k.startswith("experts."):
                    agg[k] += float(len(zv)) * w.float()
        nsd = {k: ((agg[k] / max(1.0, tot)).to(v.dtype) if k.startswith("experts.") else v) for k, v in qg.items()}
        sc.load_state_dict(nsd)
    ee = SelfEarlyExitSetDense(dense_net, h_lite=h_lite)
    ee.screener.load_state_dict(sc.state_dict())
    return ee.eval()


def train_flat_dense_fl_v15(s_data: dict, h1: int = 12, h2: int = 10, *, rounds: int = 16, local_ep: int = 5,
                            lr: float = 5e-3, wd: float = 3e-3, seed: int = 1011):
    """Purely Local Causal Bandit 8-bit Federated Trainer for unstructured `FlatDense13`."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 303)
    fx = s_data["flat_x"]; b_all = s_data["b"]; act_all = s_data["act"]
    ref_all = s_data["ref"]; se_all = s_data["se"]
    mu = fx.mean(axis=0); sd = np.maximum(fx.std(axis=0), 1e-3)
    y_resc = ((ref_all < R) & (se_all >= R)).astype(np.float32)
    y_harm = ((ref_all >= R) & (se_all < R)).astype(np.float32)
    soft_g = np.clip(
        1.0 / (1.0 + np.exp(-(se_all - R) / 0.08)) - 1.0 / (1.0 + np.exp(-(ref_all - R) / 0.08)),
        -1.0, 1.0,
    ).astype(np.float32)

    clients = []
    for a in range(L):
        ia = np.flatnonzero(b_all == a)
        clients.append((
            torch.tensor(fx[ia]), torch.tensor(act_all[ia]),
            torch.tensor(y_resc[ia]), torch.tensor(y_harm[ia]), torch.tensor(soft_g[ia]),
        ))

    gm = FlatDense13(h1=h1, h2=h2); gm.set_norm(mu, sd)
    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict())
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        tot = 0.0
        cur_lr = lr * (0.55 ** (rd / max(1, rounds - 1)))
        for xt, at, yr, yh, sg in clients:
            if len(xt) == 0:
                continue
            loc = FlatDense13(h1=h1, h2=h2); loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            for _ in range(local_ep):
                for ix in torch.randperm(len(xt), generator=gen).split(96):
                    o_all = loc.forward_raw(xt[ix])
                    o = o_all[torch.arange(len(ix)), at[ix]]
                    g_hat = torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])
                    loss = (F.binary_cross_entropy_with_logits(o[:, 0], yr[ix])
                            + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], yh[ix])
                            + 0.45 * F.smooth_l1_loss(g_hat, sg[ix], beta=0.08))
                    opt.zero_grad(); loss.backward(); opt.step()
            ql = quantize_state_dict_8bit(loc.state_dict())
            tot += float(len(xt))
            for k, w in ql.items():
                if k not in ("mu", "sd"):
                    agg[k] += float(len(xt)) * w.float()
        nsd = {k: ((agg[k] / max(1.0, tot)).to(v.dtype) if k not in ("mu", "sd") else v) for k, v in qg.items()}
        gm.load_state_dict(nsd)
    return gm.eval()


# ===================== 3. EXACT MATCHED-UNIT BELLMAN DP TABLES =====================
def fit_bellman_tables_v15(model_or_list, s_data: dict, h_tot: np.ndarray, h_act: np.ndarray, *,
                           cells=((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104)),
                           unit: int = 25, horizon: int = 6, discount: float = 0.96,
                           credit_only: bool = False, single_only: bool = False, is_flat: bool = False):
    """Fit matched-unit empirical Bellman tables strictly from dev training distribution (exact pooled CreditOnly!)."""
    net = model_or_list[0] if isinstance(model_or_list, list) else model_or_list
    net.eval()
    with torch.no_grad():
        if is_flat:
            o_all = net.forward_raw(torch.tensor(s_data["flat_x"]))
            o = o_all[torch.arange(len(o_all)), torch.tensor(s_data["act"])]
        else:
            o = net.forward_raw(torch.tensor(s_data["x"]), torch.tensor(s_data["role"]))
        g = (torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])).numpy()

    is_dual = s_data["x"][:, 0] > 0.5
    hb_all = s_data["h_bin"]
    p_by_h = h_act.astype(np.float64) / np.maximum(1, h_tot)
    p_pooled = float(h_act.sum()) / max(1.0, float(h_tot.sum()))

    # Build aligned (h_bin, d1, d2) empirical samples per load bin
    hb_s, d1_s, d2_s = [], [], []
    for h_i in range(4):
        ms = (~is_dual) & (hb_all == h_i)
        md = is_dual & (hb_all == h_i)
        gs = np.maximum(0.0, g[ms]) if ms.any() else np.maximum(0.0, g[~is_dual])
        gd = np.maximum(0.0, g[md]) if md.any() else np.maximum(0.0, g[is_dual])
        n = min(len(gs), 3500)
        rng = np.random.default_rng(1234 + h_i)
        s_draw = rng.choice(gs, size=n, replace=(len(gs) < n))
        d_draw = rng.choice(gd, size=n, replace=(len(gd) < n))
        hb_s.append(np.full(n, h_i, dtype=np.int32))
        d1_s.append(s_draw)
        d2_s.append(np.maximum(0.0, d_draw - 0.85 * s_draw))
    hb_arr = np.concatenate(hb_s)
    d1_arr = np.concatenate(d1_s)
    d2_arr = np.concatenate(d2_s)

    tables = {}
    for B, C in cells:
        n_hb = 1 if credit_only else 4
        p_vec = np.array([p_pooled], dtype=np.float64) if credit_only else p_by_h
        bt = LocalBellmanTable(B=B, C=C, unit=unit, horizon=horizon, n_hbins=n_hb, discount=discount)
        bt.fit_from_samples(hb_arr, d1_arr, d2_arr, p_vec, discount=discount, single_only=single_only)
        tables[f"B{B}_C{C}"] = bt
    return tables


# ===================== 4. UNIFIED CLOSED-LOOP & HELPER-CONTROLLED EVALUATORS =====================
def _summarize_acc_v15(acc: dict, wire_bits_sum: float, sender_macs_f: float, sender_macs_a: float,
                       n_feas: int, n_all: int, helper_stats: dict, role_hist: np.ndarray):
    steady_trp = max(1, acc["steady_slots"] * L)
    def _p90(lst):
        if not lst:
            return 0.0
        v = np.concatenate(lst) if isinstance(lst[0], np.ndarray) else np.asarray(lst, dtype=np.float64)
        return float(100.0 * np.percentile(v, 90)) if len(v) > 0 else 0.0

    se_all = np.concatenate(acc["se_steady"]) if acc["se_steady"] else np.zeros(1)
    return {
        "outage_pct": 100.0 * (acc["base_fail"] - acc["rescued"] + acc["new_out"]) / max(1, acc["active"]),
        "net_resc": int(acc["rescued"] - acc["new_out"]),
        "rescued": int(acc["rescued"]),
        "new_out": int(acc["new_out"]),
        "active": int(acc["active"]),
        "mean_se": float(se_all.mean()),
        "p05_se": float(np.percentile(se_all, 5)),
        "billed_bits": float(acc["billed_bits_trp"].sum()) / steady_trp,
        "wire_bits": float(wire_bits_sum) / steady_trp,
        "ok_pct": 100.0 * acc["ok_pkts"] / max(1, acc["sent_pkts"]),
        "sent_pkts": int(acc["sent_pkts"]),
        "joint_ok_pct": 100.0 * acc["joint_ok_slots"] / max(1, acc["steady_slots"]),
        "donor_p90_pct": _p90(acc["donor_ue_all"]),
        "req_ord_p90_pct": _p90(acc["req_ord_ue_all"]),
        "byst_p90_pct": _p90(acc["byst_ue_all"]),
        "byst_slot_worst_p90_pct": _p90(acc["byst_slot_worst_all"]),
        "sender_macs_feas": float(sender_macs_f) / max(1, n_feas),
        "sender_macs_all": float(sender_macs_a) / max(1, n_all),
        "helper_macs_event": float(helper_stats["helper_macs"]) / max(1, helper_stats["single_events"]),
        "helper_solves": int(helper_stats["solves"]),
        "n_dual": int(acc["n_dual"]),
        "role_hist": role_hist.tolist(),
    }


@torch.no_grad()
def eval_closed_loop_v15(steps, *, proto_mode: str, kind: str, helper_predict_fn, slot_caches: list,
                         sender_model=None, bellman: LocalBellmanTable = None,
                         B_ref: int = 14, C_cap: int = 104, warm_slots: int = 40,
                         pricing_mode: str = "bellman", fixed_lam: tuple = (0.03, 0.03),
                         single_only: bool = False, sparse_dual_prune: bool = False,
                         dual_prune_slack: float = 0.035, tau_ee: float = 0.025,
                         drop_role: int = -1, opp_thresh: float = 0.28,
                         gamma_slot: float = 1.0, decay_mode: str = "per_slot",
                         use_legacy_5step: bool = False, eval_window: tuple = None):
    rcpt_bits = 0 if proto_mode == "none" else 1
    unit = 24 + rcpt_bits
    ep = EndpointV15(rcpt_mode=("none" if proto_mode == "none" else "ack1"), gamma_slot=gamma_slot, decay_mode=decay_mode)
    bud = PerTRPBudgetTracker(refill_B=B_ref, cap_C=C_cap, rcpt_bits=rcpt_bits, warm_slots=warm_slots)
    acc = new_metrics_acc()
    h_stats = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0}
    wire_bits_sum = 0.0
    sm_f = 0.0; sm_a = 0.0; n_f = 0; n_a = 0
    role_hist = np.zeros(3, dtype=np.int64)
    w_lo, w_hi = (warm_slots, len(steps)) if eval_window is None else eval_window

    for t, (ls, tr, se_loc) in enumerate(steps):
        bud.start_slot(t)
        ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v15(ls, ep, t, proto_mode)
        hb = bud.load_bins()
        bud.update_load(m[:, 1:].any(axis=1))
        if bud.enabled:
            m[bud.credit < unit, 1:] = False
            m[:, COST13 == 2] &= (bud.credit[:, None] >= 2 * unit)
        if single_only:
            m[:, COST13 == 2] = False

        acts = np.zeros(L, dtype=np.int64)
        mslot = np.zeros(L, dtype=np.float64)
        r_h = np.zeros(3, dtype=np.int64)

        if kind == "rule_multiue":
            acts = choose_multiue_rule_v15(
                ls, m, cu, nu, ce, ep, t, opp_thresh=opp_thresh, single_only=single_only,
                proto_mode=proto_mode, budget=bud,
            )
        else:
            c1 = np.zeros(L, dtype=np.float32); c2 = np.zeros(L, dtype=np.float32)
            if pricing_mode == "bellman":
                for a_i in range(L):
                    c1[a_i], c2[a_i] = bellman.marginal_costs(int(bud.credit[a_i]), int(hb[a_i]))
            elif pricing_mode == "fixed":
                c1[:] = float(fixed_lam[0]); c2[:] = float(fixed_lam[1])
            elif pricing_mode == "greedy":
                c1[:] = 0.0; c2[:] = 0.0

            if kind == "sender_cand":
                acts, mslot, r_h = sender_model.decide_slot(
                    u, e, ce, m, c1, c2, sparse_dual_prune=sparse_dual_prune,
                    dual_prune_slack=dual_prune_slack, drop_role=drop_role,
                )
            elif kind == "sender_ee":
                acts, mslot = sender_model.decide_slot(u, e, ce, m, c1, c2, tau_ee=tau_ee)
            elif kind == "sender_flat":
                xf = build_flat_slot_vector(u, e, g, cm, ce)
                acts, mslot = sender_model.decide_slot(xf, m, c1, c2)
            elif kind == "sender_priv_list":
                for a_i in range(L):
                    if m[a_i, 1:].any():
                        a1, m1, rh1 = sender_model[a_i].decide_slot(
                            u[a_i:a_i+1], e[a_i:a_i+1], ce[a_i:a_i+1], m[a_i:a_i+1],
                            c1[a_i:a_i+1], c2[a_i:a_i+1], sparse_dual_prune=False,
                        )
                        acts[a_i] = a1[0]; mslot[a_i] = m1[0]; r_h += rh1

        in_win = (w_lo <= t < w_hi)
        res, sub7, actual_wire, _ = execute_slot_v15(
            ls, tr, t, acts, cu, nu, m, ep, proto_mode, helper_predict_fn, slot_caches[t],
            helper_stats=(h_stats if in_win else None), use_legacy_5step=use_legacy_5step,
        )
        if in_win:
            bud.charge(sub7)
            record_slot_v11(ls, res, se_loc, tr, sub7, rcpt_bits, t, w_lo, acc, budget=bud)
            wire_bits_sum += actual_wire
            fm = m[:, 1:].any(axis=1)
            sm_f += float(mslot[fm].sum()); sm_a += float(mslot.sum())
            n_f += int(fm.sum()); n_a += L
            role_hist += r_h
        else:
            bud.charge(sub7)

    return _summarize_acc_v15(acc, wire_bits_sum, sm_f, sm_a, n_f, n_a, h_stats, role_hist)


def interp_strict_v15(xs: np.ndarray, ys: np.ndarray, target_x: float) -> float:
    """Strict-range linear interpolation returning NaN outside `[min(xs), max(xs)]` (ZERO extrapolation!)."""
    order = np.argsort(xs)
    x_s = np.asarray(xs, dtype=np.float64)[order]
    y_s = np.asarray(ys, dtype=np.float64)[order]
    if len(x_s) == 0 or target_x < float(x_s[0]) - 1e-12 or target_x > float(x_s[-1]) + 1e-12:
        return float("nan")
    return float(np.interp(target_x, x_s, y_s))
