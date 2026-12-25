"""V16-WCL Marginal-Ranking 8-Bit FL Trainer, Exact Out-of-Fold SameSlotMax Bellman & Unified Evaluator (`train_eval_v16.py`)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phy_world_v16 import Config, block, L, K, R, OWN, ZONE, EPS, sq
from rules_v16 import precompute_steps_v11, new_metrics_acc, record_slot_v11
from frontend_v16 import build_cb_frames
import exchange_v16 as ex
from exchange_v16 import decode
from spatial_v16 import projector
from adapter_budget_v16 import PerTRPBudgetTracker, LocalBellmanTable
from protocol_v16 import (
    GRID9, N_ACT13, COST13, CAND_U12, SENDER_CAND_DIM, HELPER_FEAT_DIM, FLAT_IN_DIM,
    DEFAULT_PHY_ROUTER_CFG, EndpointV16, extract_sender_obs_v16,
    build_candidate_matrix_v16, build_flat_slot_vector,
    compute_physics_role_from_features, compute_random_role,
    decode_act13_to_v16, choose_multiue_rule_v16, execute_slot_v16,
    evaluate_slot_counterfactuals_v16,
    helper_primary_hdr, helper_raw_features, helper_expand_40, helper_step_v16,
)
from models_v16 import (
    HelperResponseNet, SenderCandidateNet, FlatDense13, quantize_state_dict_8bit,
)


# ===================== 1. DEV DATA COLLECTION (STRICTLY DEV POOL ONLY!) =====================
def collect_helper_layout_v16(seed: int):
    """Collect helper-local 9-level LP feasibility outcomes on one dev layout (ZERO air-interface counterfactuals!)."""
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    ep = EndpointV16(rcpt_mode="ack1")
    bud = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)
    rows_x, rows_b, rows_y = [], [], []

    for t, (ls, tr, _se) in enumerate(steps):
        bud.start_slot(t); ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep, t, "old")
        bud.update_load(m[:, 1:].any(axis=1))
        m[bud.credit < 25, 1:] = False
        m[:, COST13 == 2] &= (bud.credit[:, None] >= 50)
        acts = choose_multiue_rule_v16(ls, m, cu, nu, ce, ep, t, opp_thresh=0.22, proto_mode="old", budget=bud)
        sub, tov, nch, mk7, tues = decode_act13_to_v16(acts, cu, nu, m)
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
                        _, eta = helper_step_v16(l, int(hdr[2]), float(hdr[3]) * float(fac), pr_mat)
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
def collect_sender_cf_and_bandit_layout_v16(args):
    """Collect BOTH:
      (a) Offline Same-Slot Counterfactual Marginal/Ranking dataset (all physically feasible actions per `(TRP, slot)`), AND
      (b) Pure-Local Causal Bandit dataset (strictly ONE executed action per `(TRP, slot)` for honest ablation!)
    strictly on ONE dev layout.
    """
    lay_i, seed, helper_sd, helper_mu, helper_sd_norm = args
    torch.set_num_threads(1)
    hnet = HelperResponseNet(3, 8)
    hnet.load_state_dict(helper_sd)
    hnet.set_norm(helper_mu, helper_sd_norm)
    hnet.eval()

    rng = np.random.default_rng(seed + 37)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    ep = EndpointV16(rcpt_mode="ack1")
    # Alternate background budget between B=14 (75%) and B=22 (25%) so receipts & Dual traffic are richly covered
    B_bg = 22 if (lay_i % 4 == 3) else 14
    bud = PerTRPBudgetTracker(refill_B=B_bg, cap_C=104, rcpt_bits=1, warm_slots=40)

    # Counterfactual group arrays
    cf_b, cf_x, cf_ep, cf_act, cf_hb, cf_se0, cf_sea, cf_yr, cf_yh, cf_gid = [], [], [], [], [], [], [], [], [], []
    # Pure-local bandit arrays (1 executed action per slot)
    bd_b, bd_x, bd_ep, bd_flat, bd_act, bd_hb, bd_ref, bd_se = [], [], [], [], [], [], [], []

    h_tot = np.zeros(4, dtype=np.int64)
    h_act = np.zeros(4, dtype=np.int64)
    gid_counter = lay_i * 10000

    for t, (ls, tr, se_loc) in enumerate(steps):
        bud.start_slot(t); ep.arrive(t)
        u, e, g, cm, ce, m_phy, cu, nu = extract_sender_obs_v16(ls, ep, t, "new")
        hb = bud.load_bins()
        has_any = m_phy[:, 1:].any(axis=1)
        bud.update_load(has_any)

        m_run = m_phy.copy()
        m_run[bud.credit < 25, 1:] = False
        m_run[:, COST13 == 2] &= (bud.credit[:, None] >= 50)

        anchor = choose_multiue_rule_v16(ls, m_run, cu, nu, ce, ep, t, opp_thresh=0.24, proto_mode="new", budget=bud)
        acts_bg = np.zeros(L, dtype=np.int64)
        for a_i in range(L):
            feas_a = np.flatnonzero(m_run[a_i, 1:]) + 1
            if len(feas_a) == 0:
                continue
            if int(anchor[a_i]) > 0 and rng.random() < 0.60:
                acts_bg[a_i] = int(anchor[a_i])
            else:
                s_f = feas_a[COST13[feas_a] == 1]; d_f = feas_a[COST13[feas_a] == 2]
                if len(d_f) > 0 and rng.random() < 0.30:
                    acts_bg[a_i] = int(rng.choice(d_f))
                elif len(s_f) > 0:
                    acts_bg[a_i] = int(rng.choice(s_f))

        sub_bg, _, nch_bg, _, tues_bg = decode_act13_to_v16(acts_bg, cu, nu, m_run)
        bud.charge(sub_bg)

        if t >= 40:
            h_tot += np.bincount(hb, minlength=4)
            h_act += np.bincount(hb[has_any], minlength=4)

        if t < 20 or (not has_any.any()):
            res_bg, _, _, _ = execute_slot_v16(ls, tr, t, acts_bg, cu, nu, m_run, ep, "new", hnet.predict_raw32, ({}, {}, {}))
            continue

        # Run bit-exact fast counterfactual evaluation across ALL physically feasible actions!
        cf_map, res_bg = evaluate_slot_counterfactuals_v16(
            ls, tr, acts_bg, cu, nu, m_phy, hnet.predict_raw32, proto_mode="new", shared_phy_cache={}
        )
        ep.push_feedback(ls, t, tr, res_bg, sub_bg, nch_bg, tues_bg, "new", hnet.predict_raw32, {})

        r_ix, a_ix, val36, _phy_r, ep_r = build_candidate_matrix_v16(u, e, ce, m_phy, only_single=False)
        flat_v = build_flat_slot_vector(u, e, g, cm, ce)

        # Log full same-slot counterfactual groups (for marginal/ranking training & CV SameSlotMax Bellman!)
        if len(r_ix) > 0:
            trp_to_gid = {}
            for k_i in range(len(r_ix)):
                bi = int(r_ix[k_i]); ai = int(a_ix[k_i])
                if (bi, ai) not in cf_map:
                    continue
                if bi not in trp_to_gid:
                    gid_counter += 1
                    trp_to_gid[bi] = gid_counter
                se0_v, sea_v, yr_v, yh_v = cf_map[(bi, ai)]
                cf_b.append(bi); cf_x.append(val36[k_i]); cf_ep.append(int(ep_r[k_i]))
                cf_act.append(ai); cf_hb.append(int(hb[bi]))
                cf_se0.append(se0_v); cf_sea.append(sea_v); cf_yr.append(yr_v); cf_yh.append(yh_v)
                cf_gid.append(trp_to_gid[bi])

            # Also log pure-local bandit subset (STRICTLY the single executed action `acts_bg[bi]`!)
            chosen_mask = (a_ix == acts_bg[r_ix])
            if chosen_mask.any():
                ci = np.flatnonzero(chosen_mask)
                b_sel = r_ix[ci]; act_sel = a_ix[ci]
                u_sel = CAND_U12[act_sel - 1]
                tgt_gl = cu[b_sel, u_sel] + K * b_sel
                bd_b.append(b_sel.astype(np.int32)); bd_x.append(val36[ci]); bd_ep.append(ep_r[ci].astype(np.int64))
                bd_flat.append(flat_v[b_sel]); bd_act.append(act_sel.astype(np.int64))
                bd_hb.append(hb[b_sel].astype(np.int32))
                bd_ref.append(se_loc[tgt_gl].astype(np.float32)); bd_se.append(res_bg.se[tgt_gl].astype(np.float32))

    n_cf = len(cf_b)
    n_bd = sum(len(a) for a in bd_b)
    cf_dict = {
        "b": np.asarray(cf_b, dtype=np.int32),
        "x": np.asarray(cf_x, dtype=np.float32),
        "ep_role": np.asarray(cf_ep, dtype=np.int64),
        "act": np.asarray(cf_act, dtype=np.int64),
        "h_bin": np.asarray(cf_hb, dtype=np.int32),
        "se0": np.asarray(cf_se0, dtype=np.float32),
        "sea": np.asarray(cf_sea, dtype=np.float32),
        "y_resc": np.asarray(cf_yr, dtype=np.float32),
        "y_harm": np.asarray(cf_yh, dtype=np.float32),
        "gid": np.asarray(cf_gid, dtype=np.int64),
        "lay": np.full(n_cf, lay_i, dtype=np.int32),
    }
    bd_dict = {
        "b": np.concatenate(bd_b) if n_bd > 0 else np.zeros(0, dtype=np.int32),
        "x": np.concatenate(bd_x) if n_bd > 0 else np.zeros((0, SENDER_CAND_DIM), dtype=np.float32),
        "ep_role": np.concatenate(bd_ep) if n_bd > 0 else np.zeros(0, dtype=np.int64),
        "flat_x": np.concatenate(bd_flat) if n_bd > 0 else np.zeros((0, FLAT_IN_DIM), dtype=np.float32),
        "act": np.concatenate(bd_act) if n_bd > 0 else np.zeros(0, dtype=np.int64),
        "h_bin": np.concatenate(bd_hb) if n_bd > 0 else np.zeros(0, dtype=np.int32),
        "ref": np.concatenate(bd_ref) if n_bd > 0 else np.zeros(0, dtype=np.float32),
        "se": np.concatenate(bd_se) if n_bd > 0 else np.zeros(0, dtype=np.float32),
        "lay": np.full(n_bd, lay_i, dtype=np.int32),
    }
    return cf_dict, bd_dict, h_tot, h_act


@torch.no_grad()
def collect_sender_cf_protocol_layout_v16(args):
    """Collect 100% online-exact counterfactual dataset for legacy protocol ablation (`old` 24+1b or `none` 24+0b).

    Calls the EXACT same `extract_sender_obs_v16(..., proto_mode)` + `build_candidate_matrix_v16(..., has_cap_rcpt=False)`
    + `evaluate_slot_counterfactuals_v16(..., proto_mode=proto_mode)` pipeline used online — ZERO post-hoc masking mismatch!
    """
    lay_i, seed, proto_mode, helper_sd, helper_mu, helper_sd_norm = args
    assert proto_mode in ("old", "none")
    torch.set_num_threads(1)
    hnet = HelperResponseNet(3, 8)
    hnet.load_state_dict(helper_sd)
    hnet.set_norm(helper_mu, helper_sd_norm)
    hnet.eval()

    rng = np.random.default_rng(seed + 37)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    rcpt_bits = 0 if proto_mode == "none" else 1
    unit = 24 + rcpt_bits
    ep = EndpointV16(rcpt_mode=("none" if proto_mode == "none" else "ack1"))
    B_bg = 22 if (lay_i % 4 == 3) else 14
    bud = PerTRPBudgetTracker(refill_B=B_bg, cap_C=104, rcpt_bits=rcpt_bits, warm_slots=40)

    cf_b, cf_x, cf_ep, cf_act, cf_hb, cf_se0, cf_sea, cf_yr, cf_yh, cf_gid = [], [], [], [], [], [], [], [], [], []
    h_tot = np.zeros(4, dtype=np.int64)
    h_act = np.zeros(4, dtype=np.int64)
    gid_counter = lay_i * 10000

    for t, (ls, tr, _se_loc) in enumerate(steps):
        bud.start_slot(t); ep.arrive(t)
        u, e, g, cm, ce, m_phy, cu, nu = extract_sender_obs_v16(ls, ep, t, proto_mode)
        hb = bud.load_bins()
        has_any = m_phy[:, 1:].any(axis=1)
        bud.update_load(has_any)

        m_run = m_phy.copy()
        m_run[bud.credit < unit, 1:] = False
        m_run[:, COST13 == 2] &= (bud.credit[:, None] >= 2 * unit)

        anchor = choose_multiue_rule_v16(ls, m_run, cu, nu, ce, ep, t, opp_thresh=0.24, proto_mode=proto_mode, budget=bud)
        acts_bg = np.zeros(L, dtype=np.int64)
        for a_i in range(L):
            feas_a = np.flatnonzero(m_run[a_i, 1:]) + 1
            if len(feas_a) == 0:
                continue
            if int(anchor[a_i]) > 0 and rng.random() < 0.60:
                acts_bg[a_i] = int(anchor[a_i])
            else:
                s_f = feas_a[COST13[feas_a] == 1]; d_f = feas_a[COST13[feas_a] == 2]
                if len(d_f) > 0 and rng.random() < 0.30:
                    acts_bg[a_i] = int(rng.choice(d_f))
                elif len(s_f) > 0:
                    acts_bg[a_i] = int(rng.choice(s_f))

        sub_bg, _, nch_bg, _, tues_bg = decode_act13_to_v16(acts_bg, cu, nu, m_run)
        bud.charge(sub_bg)

        if t >= 40:
            h_tot += np.bincount(hb, minlength=4)
            h_act += np.bincount(hb[has_any], minlength=4)

        if t < 20 or (not has_any.any()):
            execute_slot_v16(ls, tr, t, acts_bg, cu, nu, m_run, ep, proto_mode, hnet.predict_raw32, ({}, {}, {}))
            continue

        cf_map, res_bg = evaluate_slot_counterfactuals_v16(
            ls, tr, acts_bg, cu, nu, m_phy, hnet.predict_raw32, proto_mode=proto_mode, shared_phy_cache={}
        )
        ep.push_feedback(ls, t, tr, res_bg, sub_bg, nch_bg, tues_bg, proto_mode, hnet.predict_raw32, {})

        r_ix, a_ix, val36, _phy_r, ep_r = build_candidate_matrix_v16(
            u, e, ce, m_phy, only_single=False, has_cap_rcpt=False
        )
        if len(r_ix) > 0:
            trp_to_gid = {}
            for k_i in range(len(r_ix)):
                bi = int(r_ix[k_i]); ai = int(a_ix[k_i])
                if (bi, ai) not in cf_map:
                    continue
                if bi not in trp_to_gid:
                    gid_counter += 1
                    trp_to_gid[bi] = gid_counter
                se0_v, sea_v, yr_v, yh_v = cf_map[(bi, ai)]
                cf_b.append(bi); cf_x.append(val36[k_i]); cf_ep.append(int(ep_r[k_i]))
                cf_act.append(ai); cf_hb.append(int(hb[bi]))
                cf_se0.append(se0_v); cf_sea.append(sea_v); cf_yr.append(yr_v); cf_yh.append(yh_v)
                cf_gid.append(trp_to_gid[bi])

    n_cf = len(cf_b)
    return {
        "b": np.asarray(cf_b, dtype=np.int32),
        "x": np.asarray(cf_x, dtype=np.float32),
        "ep_role": np.asarray(cf_ep, dtype=np.int64),
        "act": np.asarray(cf_act, dtype=np.int64),
        "h_bin": np.asarray(cf_hb, dtype=np.int32),
        "se0": np.asarray(cf_se0, dtype=np.float32),
        "sea": np.asarray(cf_sea, dtype=np.float32),
        "y_resc": np.asarray(cf_yr, dtype=np.float32),
        "y_harm": np.asarray(cf_yh, dtype=np.float32),
        "gid": np.asarray(cf_gid, dtype=np.int64),
        "lay": np.full(n_cf, lay_i, dtype=np.int32),
    }, h_tot, h_act


# ===================== 2. DEV-ONLY PHYSICS ROUTER THRESHOLD CALIBRATION =====================
def calibrate_phy_router_v16(x_dev: np.ndarray, y_resc_dev: np.ndarray) -> dict:
    """Calibrate multi-dimensional physics hard-router thresholds strictly on dev pool so all 3 specialists
    have clean physical meaning AND balanced sample shares (`20% - 45%` each, ZERO expert starvation!).
    """
    abs_se = x_dev[:, 2]
    u_aging = x_dev[:, 3]
    width = 0.17 + 0.40 * u_aging
    best_known = x_dev[:, 18]
    best_age = x_dev[:, 20]
    m1_u = x_dev[:, 32]
    m2_u = x_dev[:, 33]
    dom = x_dev[:, 34]

    # Calibrate uncertainty threshold so ~33-38% fall into Expert 2 (Robust/Uncertainty-Aware)
    # and split the remaining reliable cases (~62-67%) roughly evenly between Expert 0 (Single-Rescue) & Expert 1 (Joint/Multi-Source)!
    best_cfg = None
    best_score = -1e9
    for tau_border in (0.18, 0.25, 0.32, 0.40):
        for tau_age in (0.55, 0.65, 0.72):
            for tau_low in (-0.65, -0.50, -0.35):
                is_unc = (
                    (abs_se <= tau_border * width)
                    | (u_aging >= tau_age)
                    | (best_known < 0.5)
                    | (best_age >= 0.85)
                    | (m2_u < tau_low)
                )
                frac2 = float(is_unc.mean())
                if not (0.28 <= frac2 <= 0.44):
                    continue
                rel = ~is_unc
                for q_m1 in (0.30, 0.40, 0.50, 0.60):
                    tau_m1 = float(np.quantile(m1_u[rel], q_m1))
                    for tau_dom in (0.52, 0.58, 0.64, 0.70):
                        is_s = rel & (m1_u >= tau_m1) & (dom >= tau_dom)
                        frac0 = float(is_s.mean())
                        frac1 = 1.0 - frac2 - frac0
                        if not (0.22 <= frac0 <= 0.44 and 0.22 <= frac1 <= 0.44):
                            continue
                        # Reward physical separation in rescue rate across the 3 specialists + balanced entropy!
                        r0 = float(y_resc_dev[is_s].mean())
                        r1 = float(y_resc_dev[rel & (~is_s)].mean())
                        r2 = float(y_resc_dev[is_unc].mean())
                        bal = -abs(frac0 - 0.333) - abs(frac1 - 0.333) - abs(frac2 - 0.333)
                        sep = abs(r0 - r1) + abs(r0 - r2) + 0.5 * abs(r1 - r2)
                        sc = 2.0 * sep + 0.4 * bal
                        if sc > best_score:
                            best_score = sc
                            best_cfg = {
                                "tau_border": round(float(tau_border), 4),
                                "tau_age": round(float(tau_age), 4),
                                "tau_rcpt_age": 0.85,
                                "tau_m1": round(float(tau_m1), 4),
                                "tau_dom": round(float(tau_dom), 4),
                                "tau_low": round(float(tau_low), 4),
                            }
    return best_cfg if best_cfg is not None else dict(DEFAULT_PHY_ROUTER_CFG)


# ===================== 3. HELPER & SENDER 8-BIT FEDERATED TRAINERS =====================
def train_helper_fl_v16(h_data: dict, n_exp: int, h: int, *, rounds: int = 18, local_ep: int = 2,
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

    gm = HelperResponseNet(n_exp=n_exp, h=h); gm.set_norm(mu, sd)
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
            comm_bytes += (n_exp + int((w_a > 0).sum())) * param_per_exp
            for k, w in q_loc.items():
                if k.startswith("mods."):
                    e_id = int(k.split(".")[1])
                    if w_a[e_id] > 0:
                        agg[k] += float(w_a[e_id]) * w.float()
        gm.load_state_dict({
            k: ((agg[k] / max(1.0, counts[int(k.split(".")[1])])).to(v.dtype) if k.startswith("mods.") and counts[int(k.split(".")[1])] > 0 else v)
            for k, v in qg.items()
        })
    return gm.eval(), comm_bytes


def _precompute_client_groups(z_c, r_c, yr_c, yh_c, act_c, gid_c):
    """Pre-index same-slot pairwise ranking pairs `(pos_i, neg_j)` and Dual-vs-Single marginal groups per client!"""
    # Group rows by gid (preserving contiguous blocks for fast vectorized group batching)
    order = np.argsort(gid_c, kind="stable")
    z_s = z_c[order]; r_s = r_c[order]; yr_s = yr_c[order]; yh_s = yh_c[order]
    act_s = act_c[order]; gid_s = gid_c[order]
    net_s = yr_s - yh_s
    is_d = (COST13[act_s] == 2)

    uniq_g, start_idx, counts = np.unique(gid_s, return_index=True, return_counts=True)
    # Build pairwise ranking indices (pos, neg) within each same-slot group where net_y(pos) > net_y(neg)!
    pair_pos, pair_neg, pair_w = [], [], []
    # Also build Dual-vs-Single marginal group bounds `(s_start, s_end, d_start, d_end, delta2_true)`?
    # Simpler: reorder within each group so Singles come before Duals -> exact slicing!
    marg_s_idx, marg_d_idx, marg_d2 = [], [], []

    for st, cnt in zip(start_idx, counts):
        en = st + cnt
        ny = net_s[st:en]
        dm = is_d[st:en]
        # Pairwise ranking pairs inside same (layout, slot, TRP)
        pos_l = np.flatnonzero(ny > 0.5)
        neg_l = np.flatnonzero(ny < 0.5)
        if len(pos_l) > 0 and len(neg_l) > 0:
            # Upweight Dual-only rescues where all Singles failed!
            s_any_ok = bool((ny[~dm] > 0.5).any()) if (~dm).any() else False
            for pi in pos_l:
                for ni in neg_l:
                    w_ij = 2.0 if (dm[pi] and (not dm[ni]) and (not s_any_ok)) else 1.0
                    pair_pos.append(st + pi); pair_neg.append(st + ni); pair_w.append(w_ij)
        # Dual marginal pair `(best_Single, best_Dual)` supervision!
        s_loc = np.flatnonzero(~dm)
        d_loc = np.flatnonzero(dm)
        if len(s_loc) > 0 and len(d_loc) > 0:
            s_max = float(ny[s_loc].max())
            d_max = float(ny[d_loc].max())
            d2_true = max(0.0, d_max - s_max)
            # Pick representative best-truth Single & best-truth Dual index in this group
            bi_s = st + int(s_loc[np.argmax(ny[s_loc])])
            bi_d = st + int(d_loc[np.argmax(ny[d_loc])])
            marg_s_idx.append(bi_s); marg_d_idx.append(bi_d); marg_d2.append(d2_true)

    return {
        "z": torch.tensor(z_s, dtype=torch.float32),
        "r": torch.tensor(r_s, dtype=torch.long),
        "yr": torch.tensor(yr_s, dtype=torch.float32),
        "yh": torch.tensor(yh_s, dtype=torch.float32),
        "p_pos": torch.tensor(pair_pos, dtype=torch.long),
        "p_neg": torch.tensor(pair_neg, dtype=torch.long),
        "p_w": torch.tensor(pair_w, dtype=torch.float32),
        "m_s": torch.tensor(marg_s_idx, dtype=torch.long),
        "m_d": torch.tensor(marg_d_idx, dtype=torch.long),
        "m_d2": torch.tensor(marg_d2, dtype=torch.float32),
    }


def _compute_role_array(x_arr: np.ndarray, ep_role: np.ndarray, b_arr: np.ndarray, act_arr: np.ndarray,
                        slot_arr: np.ndarray, routing_mode: str, router_cfg: dict,
                        has_cap_rcpt: bool = True) -> np.ndarray:
    if routing_mode == "physics":
        return compute_physics_role_from_features(x_arr, router_cfg=router_cfg, has_cap_rcpt=has_cap_rcpt)
    if routing_mode == "epistemic":
        return ep_role.astype(np.int64)
    return compute_random_role(b_arr, act_arr, slot_arr, n_exp=3)


def train_sender_cf_fl_v16(cf_data: dict, n_exp: int, h: int, *,
                           routing_mode: str = "physics", router_cfg: dict = None,
                           has_cap_rcpt: bool = True,
                           w_rank: float = 0.20, w_marg: float = 0.25, rank_temp: float = 0.10,
                           lay_mask: np.ndarray = None, frac: float = 1.0,
                           rounds: int = 12, local_ep: int = 2, lr: float = 8e-3, wd: float = 2e-3,
                           seed: int = 1011, local_private: bool = False, std_fedavg: bool = False,
                           quant8: bool = True):
    """8-bit Quantized FL Trainer with Calibrated Pure-BCE + Same-Slot Pairwise Ranking + Dual Marginal Supervision."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 101)

    if lay_mask is not None:
        km = lay_mask
    else:
        n_lays = int(cf_data["lay"].max()) + 1
        n_keep = max(4, int(round(n_lays * frac)))
        km = cf_data["lay"] < n_keep

    x_all = cf_data["x"][km]; b_all = cf_data["b"][km]
    ep_all = cf_data["ep_role"][km]; act_all = cf_data["act"][km]
    yr_all = cf_data["y_resc"][km]; yh_all = cf_data["y_harm"][km]
    gid_all = cf_data["gid"][km]

    r_all = _compute_role_array(
        x_all, ep_all, b_all, act_all, gid_all, routing_mode, router_cfg, has_cap_rcpt=has_cap_rcpt
    )
    mu = x_all.mean(axis=0); sd = np.maximum(x_all.std(axis=0), 1e-3)
    z_all = np.clip((x_all - mu) / sd, -5.0, 5.0).astype(np.float32)

    clients = []
    for a in range(L):
        ia = np.flatnonzero(b_all == a)
        clients.append(_precompute_client_groups(z_all[ia], r_all[ia], yr_all[ia], yh_all[ia], act_all[ia], gid_all[ia]))

    def _train_local_epochs(net, cd, opt, n_ep):
        z, r, yr, yh = cd["z"], cd["r"], cd["yr"], cd["yh"]
        n_rows = len(z)
        n_pairs = len(cd["p_pos"])
        n_marg = len(cd["m_s"])
        for _ in range(n_ep):
            perm = torch.randperm(n_rows, generator=gen)
            for ix in perm.split(1024):
                o = net.forward_norm(z[ix], r[ix])
                loss = F.binary_cross_entropy_with_logits(o[:, 0], yr[ix]) + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], yh[ix])
                if w_rank > 0.0 and n_pairs > 0:
                    p_ix = torch.randint(0, n_pairs, (min(512, n_pairs),), generator=gen)
                    ii = cd["p_pos"][p_ix]; jj = cd["p_neg"][p_ix]; ww = cd["p_w"][p_ix]
                    oi = net.forward_norm(z[ii], r[ii]); oj = net.forward_norm(z[jj], r[jj])
                    gi = torch.sigmoid(oi[:, 0]) - torch.sigmoid(oi[:, 1])
                    gj = torch.sigmoid(oj[:, 0]) - torch.sigmoid(oj[:, 1])
                    loss = loss + w_rank * (ww * F.softplus(-(gi - gj) / rank_temp)).mean()
                if w_marg > 0.0 and n_marg > 0:
                    m_ix = torch.randint(0, n_marg, (min(512, n_marg),), generator=gen)
                    si = cd["m_s"][m_ix]; di = cd["m_d"][m_ix]; d2t = cd["m_d2"][m_ix]
                    os_ = net.forward_norm(z[si], r[si]); od_ = net.forward_norm(z[di], r[di])
                    gs_ = torch.sigmoid(os_[:, 0]) - torch.sigmoid(os_[:, 1])
                    gd_ = torch.sigmoid(od_[:, 0]) - torch.sigmoid(od_[:, 1])
                    loss = loss + w_marg * F.smooth_l1_loss(F.relu(gd_ - gs_), d2t, beta=0.06)
                opt.zero_grad(); loss.backward(); opt.step()

    if local_private:
        priv = []
        for a in range(L):
            torch.manual_seed(seed + a)
            na = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
            na.set_norm(mu, sd)
            if len(clients[a]["z"]) > 0:
                opt = torch.optim.AdamW(na.parameters(), lr=lr, weight_decay=wd)
                _train_local_epochs(na, clients[a], opt, rounds * local_ep)
            priv.append(na.eval())
        return priv, 0

    gm = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
    gm.set_norm(mu, sd)
    comm_bytes = 0
    param_per_exp = sum(p.numel() for p in gm.experts[0].parameters())

    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict()) if quant8 else {k: v.clone() for k, v in gm.state_dict().items()}
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        counts = np.zeros(n_exp, dtype=np.float64)
        cur_lr = lr * (0.50 ** (rd / max(1, rounds - 1)))

        for a in range(L):
            cd = clients[a]
            if len(cd["z"]) == 0:
                continue
            loc = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
            loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            _train_local_epochs(loc, cd, opt, local_ep)
            q_loc = quantize_state_dict_8bit(loc.state_dict()) if quant8 else loc.state_dict()
            if n_exp == 3 and (not std_fedavg):
                w_a = np.bincount(cd["r"].numpy(), minlength=3).astype(np.float64)
            else:
                w_a = np.full(n_exp, float(len(cd["r"])), dtype=np.float64)
            counts += w_a
            comm_bytes += (n_exp + int((w_a > 0).sum())) * param_per_exp
            for k, w in q_loc.items():
                if k.startswith("experts."):
                    e_id = int(k.split(".")[1])
                    if w_a[e_id] > 0:
                        agg[k] += float(w_a[e_id]) * w.float()
        gm.load_state_dict({
            k: ((agg[k] / max(1.0, counts[int(k.split(".")[1])])).to(v.dtype) if k.startswith("experts.") and counts[int(k.split(".")[1])] > 0 else v)
            for k, v in qg.items()
        })
    return gm.eval(), comm_bytes


def train_sender_bandit_fl_v16(bd_data: dict, n_exp: int, h: int, *,
                               routing_mode: str = "physics", router_cfg: dict = None,
                               has_cap_rcpt: bool = True,
                               use_soft_g: bool = False, frac: float = 1.0,
                               rounds: int = 16, local_ep: int = 5, lr: float = 8e-3, wd: float = 2e-3,
                               seed: int = 1011, local_private: bool = False, quant8: bool = True):
    """Pure-Local Causal Bandit 8-bit FL Trainer (for honest supervision comparison against CF marginal/ranking!)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 151)
    n_lays = int(bd_data["lay"].max()) + 1
    n_keep = max(4, int(round(n_lays * frac)))
    km = bd_data["lay"] < n_keep

    x_all = bd_data["x"][km]; b_all = bd_data["b"][km]
    ep_all = bd_data["ep_role"][km]; act_all = bd_data["act"][km]
    ref_all = bd_data["ref"][km]; se_all = bd_data["se"][km]

    slot_seq = np.arange(len(b_all), dtype=np.int64)
    r_all = _compute_role_array(
        x_all, ep_all, b_all, act_all, slot_seq, routing_mode, router_cfg, has_cap_rcpt=has_cap_rcpt
    )
    mu = x_all.mean(axis=0); sd = np.maximum(x_all.std(axis=0), 1e-3)
    z_all = np.clip((x_all - mu) / sd, -5.0, 5.0).astype(np.float32)
    yr_all = ((ref_all < R) & (se_all >= R)).astype(np.float32)
    yh_all = ((ref_all >= R) & (se_all < R)).astype(np.float32)
    sg_all = np.clip(
        1.0 / (1.0 + np.exp(-(se_all - R) / 0.08)) - 1.0 / (1.0 + np.exp(-(ref_all - R) / 0.08)),
        -1.0, 1.0,
    ).astype(np.float32)

    clients = [(torch.tensor(z_all[b_all == a]), torch.tensor(r_all[b_all == a]),
                torch.tensor(yr_all[b_all == a]), torch.tensor(yh_all[b_all == a]),
                torch.tensor(sg_all[b_all == a])) for a in range(L)]

    def _bloss(net, zt, rt, yr, yh, sg):
        o = net.forward_norm(zt, rt)
        loss = F.binary_cross_entropy_with_logits(o[:, 0], yr) + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], yh)
        if use_soft_g:
            g_hat = torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])
            loss = loss + 0.45 * F.smooth_l1_loss(g_hat, sg, beta=0.08)
        return loss

    if local_private:
        priv = []
        for a in range(L):
            torch.manual_seed(seed + a)
            na = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
            na.set_norm(mu, sd)
            zt, rt, yr, yh, sg = clients[a]
            if len(zt) > 0:
                opt = torch.optim.AdamW(na.parameters(), lr=lr, weight_decay=wd)
                for _ in range(rounds * local_ep):
                    for ix in torch.randperm(len(zt), generator=gen).split(96):
                        loss = _bloss(na, zt[ix], rt[ix], yr[ix], yh[ix], sg[ix])
                        opt.zero_grad(); loss.backward(); opt.step()
            priv.append(na.eval())
        return priv, 0

    gm = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
    gm.set_norm(mu, sd)
    comm_bytes = 0
    param_per_exp = sum(p.numel() for p in gm.experts[0].parameters())

    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict()) if quant8 else {k: v.clone() for k, v in gm.state_dict().items()}
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        counts = np.zeros(n_exp, dtype=np.float64)
        cur_lr = lr * (0.55 ** (rd / max(1, rounds - 1)))
        for zt, rt, yr, yh, sg in clients:
            if len(zt) == 0:
                continue
            loc = SenderCandidateNet(n_exp=n_exp, h=h, d_in=SENDER_CAND_DIM, routing_mode=routing_mode)
            loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            for _ in range(local_ep):
                for ix in torch.randperm(len(zt), generator=gen).split(96):
                    loss = _bloss(loc, zt[ix], rt[ix], yr[ix], yh[ix], sg[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            q_loc = quantize_state_dict_8bit(loc.state_dict()) if quant8 else loc.state_dict()
            w_a = np.bincount(rt.numpy(), minlength=3).astype(np.float64) if n_exp == 3 else np.array([float(len(rt))])
            counts += w_a
            comm_bytes += (n_exp + int((w_a > 0).sum())) * param_per_exp
            for k, w in q_loc.items():
                if k.startswith("experts."):
                    e_id = int(k.split(".")[1])
                    if w_a[e_id] > 0:
                        agg[k] += float(w_a[e_id]) * w.float()
        gm.load_state_dict({
            k: ((agg[k] / max(1.0, counts[int(k.split(".")[1])])).to(v.dtype) if k.startswith("experts.") and counts[int(k.split(".")[1])] > 0 else v)
            for k, v in qg.items()
        })
    return gm.eval(), comm_bytes


def train_flat_dense_fl_v16(bd_data: dict, h1: int = 12, h2: int = 10, *, rounds: int = 16, local_ep: int = 5,
                            lr: float = 5e-3, wd: float = 3e-3, seed: int = 1011):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 303)
    fx = bd_data["flat_x"]; b_all = bd_data["b"]; act_all = bd_data["act"]
    ref_all = bd_data["ref"]; se_all = bd_data["se"]
    mu = fx.mean(axis=0); sd = np.maximum(fx.std(axis=0), 1e-3)
    yr = ((ref_all < R) & (se_all >= R)).astype(np.float32)
    yh = ((ref_all >= R) & (se_all < R)).astype(np.float32)
    clients = [(torch.tensor(fx[b_all == a]), torch.tensor(act_all[b_all == a]),
                torch.tensor(yr[b_all == a]), torch.tensor(yh[b_all == a])) for a in range(L)]
    gm = FlatDense13(h1=h1, h2=h2); gm.set_norm(mu, sd)
    for rd in range(rounds):
        qg = quantize_state_dict_8bit(gm.state_dict())
        agg = {k: torch.zeros_like(v) for k, v in qg.items()}
        tot = 0.0; cur_lr = lr * (0.55 ** (rd / max(1, rounds - 1)))
        for xt, at, yrt, yht in clients:
            if len(xt) == 0:
                continue
            loc = FlatDense13(h1=h1, h2=h2); loc.load_state_dict(qg)
            opt = torch.optim.AdamW(loc.parameters(), lr=cur_lr, weight_decay=wd)
            for _ in range(local_ep):
                for ix in torch.randperm(len(xt), generator=gen).split(96):
                    o_all = loc.forward_raw(xt[ix])
                    o = o_all[torch.arange(len(ix)), at[ix]]
                    loss = F.binary_cross_entropy_with_logits(o[:, 0], yrt[ix]) + 0.5 * F.binary_cross_entropy_with_logits(o[:, 1], yht[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            ql = quantize_state_dict_8bit(loc.state_dict())
            tot += float(len(xt))
            for k, w in ql.items():
                if k not in ("mu", "sd"):
                    agg[k] += float(len(xt)) * w.float()
        gm.load_state_dict({k: ((agg[k] / max(1.0, tot)).to(v.dtype) if k not in ("mu", "sd") else v) for k, v in qg.items()})
    return gm.eval()


# ===================== 4. EXACT SAME-SLOT BEST-ACTION BELLMAN DP (OUT-OF-FOLD CV!) =====================
@torch.no_grad()
def fit_sameslot_bellman_v16(g_pred_cf: np.ndarray, cf_data: dict, h_tot: np.ndarray, h_act: np.ndarray, *,
                             cells=((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104)),
                             unit: int = 25, horizon: int = 6, discount: float = 0.96,
                             credit_only: bool = False, single_only: bool = False):
    """Exact Same-Slot Best-Action Bellman DP using per-`(layout, slot, TRP)` group `(G_S*, G_D*)`!

    Zero random cross-slot pairing! Zero arbitrary `0.85` factor!
    Zero-demand slots are preserved exactly via empirical `p_by_h = h_act / h_tot`.
    """
    gid = cf_data["gid"]
    hb = cf_data["h_bin"]
    is_d = (COST13[cf_data["act"]] == 2)
    order = np.argsort(gid, kind="stable")
    gid_s = gid[order]; hb_s = hb[order]; d_s = is_d[order]; g_s = np.maximum(0.0, g_pred_cf[order])

    _, starts, counts = np.unique(gid_s, return_index=True, return_counts=True)
    n_g = len(starts)
    hb_g = np.empty(n_g, dtype=np.int32)
    d1_g = np.zeros(n_g, dtype=np.float64)
    d2_g = np.zeros(n_g, dtype=np.float64)
    for i, (st, cnt) in enumerate(zip(starts, counts)):
        en = st + cnt
        hb_g[i] = int(hb_s[st])
        gs_blk = g_s[st:en][~d_s[st:en]]
        gd_blk = g_s[st:en][d_s[st:en]]
        gs_max = float(gs_blk.max()) if len(gs_blk) > 0 else 0.0
        gd_max = float(gd_blk.max()) if len(gd_blk) > 0 else gs_max
        d1_g[i] = gs_max
        d2_g[i] = max(0.0, gd_max - gs_max)

    p_by_h = h_act.astype(np.float64) / np.maximum(1, h_tot)
    p_pooled = float(h_act.sum()) / max(1.0, float(h_tot.sum()))
    tables = {}
    for B, C in cells:
        n_hb = 1 if credit_only else 4
        p_vec = np.array([p_pooled], dtype=np.float64) if credit_only else p_by_h
        bt = LocalBellmanTable(B=B, C=C, unit=unit, horizon=horizon, n_hbins=n_hb, discount=discount)
        bt.fit_from_samples(hb_g, d1_g, d2_g, p_vec, discount=discount, single_only=single_only)
        tables[f"B{B}_C{C}"] = bt
    return tables


def predict_oof_cf_gains_v16(cf_data: dict, n_exp: int, h: int, *,
                             routing_mode: str = "physics", router_cfg: dict = None,
                             has_cap_rcpt: bool = True,
                             w_rank: float = 0.20, w_marg: float = 0.25, seed: int = 1011,
                             n_folds: int = 4, use_bandit_data: dict = None, use_soft_g: bool = False):
    """Generate strictly out-of-fold predictions on `cf_data` to prevent Bellman over-optimism bias!"""
    lays = cf_data["lay"]
    uniq_l = np.unique(lays)
    oof_g = np.zeros(len(lays), dtype=np.float32)
    r_full = _compute_role_array(
        cf_data["x"], cf_data["ep_role"], cf_data["b"], cf_data["act"], cf_data["gid"],
        routing_mode, router_cfg, has_cap_rcpt=has_cap_rcpt,
    )
    for f_i in range(n_folds):
        val_l = uniq_l[f_i::n_folds]
        val_m = np.isin(lays, val_l)
        tr_m = ~val_m
        if use_bandit_data is not None:
            bd_sub = {k: v[~np.isin(use_bandit_data["lay"], val_l)] for k, v in use_bandit_data.items() if isinstance(v, np.ndarray) and len(v) == len(use_bandit_data["lay"])}
            fm, _ = train_sender_bandit_fl_v16(
                bd_sub, n_exp=n_exp, h=h, routing_mode=routing_mode, router_cfg=router_cfg,
                has_cap_rcpt=has_cap_rcpt, use_soft_g=use_soft_g, rounds=10, local_ep=3, seed=seed + 31 * f_i,
            )
        else:
            fm, _ = train_sender_cf_fl_v16(
                cf_data, n_exp=n_exp, h=h, routing_mode=routing_mode, router_cfg=router_cfg,
                has_cap_rcpt=has_cap_rcpt, w_rank=w_rank, w_marg=w_marg, lay_mask=tr_m,
                rounds=10, local_ep=2, seed=seed + 31 * f_i,
            )
        with torch.no_grad():
            o = fm.forward_raw(torch.tensor(cf_data["x"][val_m]), torch.tensor(r_full[val_m]))
            oof_g[val_m] = (torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])).numpy()
    return oof_g


@torch.no_grad()
def fit_random_legacy_bellman_v16(model, bd_data: dict, h_tot: np.ndarray, h_act: np.ndarray, *,
                                  routing_mode: str = "physics", router_cfg: dict = None,
                                  has_cap_rcpt: bool = True,
                                  cells=((14, 104),), unit: int = 25, horizon: int = 6, discount: float = 0.96):
    """Legacy V15 random-action Bellman builder (strictly for controlled Bellman ablation!)."""
    slot_seq = np.arange(len(bd_data["b"]), dtype=np.int64)
    r_bd = _compute_role_array(
        bd_data["x"], bd_data["ep_role"], bd_data["b"], bd_data["act"], slot_seq,
        routing_mode, router_cfg, has_cap_rcpt=has_cap_rcpt,
    )
    o = model.forward_raw(torch.tensor(bd_data["x"]), torch.tensor(r_bd))
    g = (torch.sigmoid(o[:, 0]) - torch.sigmoid(o[:, 1])).numpy()
    is_d = bd_data["x"][:, 0] > 0.5
    hb_all = bd_data["h_bin"]
    p_by_h = h_act.astype(np.float64) / np.maximum(1, h_tot)
    hb_s, d1_s, d2_s = [], [], []
    for h_i in range(4):
        ms = (~is_d) & (hb_all == h_i); md = is_d & (hb_all == h_i)
        gs = np.maximum(0.0, g[ms]) if ms.any() else np.maximum(0.0, g[~is_d])
        gd = np.maximum(0.0, g[md]) if md.any() else np.maximum(0.0, g[is_d])
        n = min(len(gs), 3500)
        rng = np.random.default_rng(1234 + h_i)
        s_draw = rng.choice(gs, size=n, replace=(len(gs) < n))
        d_draw = rng.choice(gd, size=n, replace=(len(gd) < n))
        hb_s.append(np.full(n, h_i, dtype=np.int32)); d1_s.append(s_draw)
        d2_s.append(np.maximum(0.0, d_draw - 0.85 * s_draw))
    tables = {}
    for B, C in cells:
        bt = LocalBellmanTable(B=B, C=C, unit=unit, horizon=horizon, n_hbins=4, discount=discount)
        bt.fit_from_samples(np.concatenate(hb_s), np.concatenate(d1_s), np.concatenate(d2_s), p_by_h, discount=discount)
        tables[f"B{B}_C{C}"] = bt
    return tables


# ===================== 5. UNIFIED CLOSED-LOOP EVALUATOR WITH 4-ZONE & PER-SLOT MAC AUDIT =====================
def _summarize_acc_v16(acc: dict, wire_bits_sum: float, sender_macs_f: float, sender_macs_tot: float,
                       n_feas: int, n_all_trp_slots: int, helper_stats: dict,
                       role_by_zone: np.ndarray, zone_active: np.ndarray, zone_bf: np.ndarray,
                       zone_resc: np.ndarray, zone_new: np.ndarray):
    steady_trp = max(1, acc["steady_slots"] * L)
    def _p90(lst):
        if not lst:
            return 0.0
        v = np.concatenate(lst) if isinstance(lst[0], np.ndarray) else np.asarray(lst, dtype=np.float64)
        return float(100.0 * np.percentile(v, 90)) if len(v) > 0 else 0.0

    se_all = np.concatenate(acc["se_steady"]) if acc["se_steady"] else np.zeros(1)
    sm_slot = float(sender_macs_tot) / max(1, n_all_trp_slots)
    he_slot = float(helper_stats["helper_macs"]) / max(1, n_all_trp_slots)
    hf_slot = float(helper_stats["forecast_macs"]) / max(1, n_all_trp_slots)
    zone_out = [
        100.0 * float(zone_bf[z] - zone_resc[z] + zone_new[z]) / max(1.0, float(zone_active[z]))
        for z in range(4)
    ]
    zone_net = [int(zone_resc[z] - zone_new[z]) for z in range(4)]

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
        # STRICT UNIFIED PER-TRP-SLOT COMPUTE METRICS (single common denominator, includes 4-UE forecast!)
        "sender_macs_slot": sm_slot,
        "helper_exec_macs_slot": he_slot,
        "helper_forecast_macs_slot": hf_slot,
        "total_macs_slot": sm_slot + he_slot + hf_slot,
        # Auxiliary legacy per-event references
        "sender_macs_feas": float(sender_macs_f) / max(1, n_feas),
        "helper_macs_event": float(helper_stats["helper_macs"]) / max(1, helper_stats["single_events"]),
        "helper_solves": int(helper_stats["solves"]),
        "n_dual": int(acc["n_dual"]),
        "role_hist": role_by_zone.sum(axis=0).tolist(),
        "role_by_zone": role_by_zone.tolist(),
        "zone_outage_pct": zone_out,
        "zone_net_resc": zone_net,
    }


@torch.no_grad()
def eval_closed_loop_v16(steps, *, proto_mode: str, kind: str, helper_predict_fn, slot_caches: list,
                         sender_model=None, bellman: LocalBellmanTable = None,
                         B_ref: int = 14, C_cap: int = 104, warm_slots: int = 40,
                         pricing_mode: str = "bellman", fixed_lam: tuple = (0.03, 0.03),
                         single_only: bool = False, sparse_dual_prune: bool = False,
                         dual_prune_slack: float = 0.035, drop_role: int = -1, misroute_shift: int = 0,
                         router_cfg: dict = None, opp_thresh: float = 0.28,
                         gamma_slot: float = 1.0, decay_mode: str = "per_slot",
                         use_legacy_5step: bool = False, eval_window: tuple = None):
    rcpt_bits = 0 if proto_mode == "none" else 1
    unit = 24 + rcpt_bits
    ep = EndpointV16(rcpt_mode=("none" if proto_mode == "none" else "ack1"), gamma_slot=gamma_slot, decay_mode=decay_mode)
    bud = PerTRPBudgetTracker(refill_B=B_ref, cap_C=C_cap, rcpt_bits=rcpt_bits, warm_slots=warm_slots)
    acc = new_metrics_acc()
    h_stats = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0, "forecast_macs": 0.0, "forecast_calls": 0}
    wire_bits_sum = 0.0
    sm_f = 0.0; sm_tot = 0.0; n_f = 0; n_all = 0
    role_by_zone = np.zeros((4, 3), dtype=np.int64)
    z_act = np.zeros(4, dtype=np.int64); z_bf = np.zeros(4, dtype=np.int64)
    z_resc = np.zeros(4, dtype=np.int64); z_new = np.zeros(4, dtype=np.int64)
    w_lo, w_hi = (warm_slots, len(steps)) if eval_window is None else eval_window

    for t, (ls, tr, se_loc) in enumerate(steps):
        bud.start_slot(t); ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep, t, proto_mode)
        hb = bud.load_bins()
        bud.update_load(m[:, 1:].any(axis=1))
        if bud.enabled:
            m[bud.credit < unit, 1:] = False
            m[:, COST13 == 2] &= (bud.credit[:, None] >= 2 * unit)
        if single_only:
            m[:, COST13 == 2] = False

        acts = np.zeros(L, dtype=np.int64)
        mslot = np.zeros(L, dtype=np.float64)
        r_trp = np.zeros((L, 3), dtype=np.int64)

        if kind == "rule_multiue":
            acts = choose_multiue_rule_v16(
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

            has_cap = (proto_mode == "new")
            if kind == "sender_cand":
                acts, mslot, r_trp = sender_model.decide_slot(
                    u, e, ce, m, c1, c2, sparse_dual_prune=sparse_dual_prune,
                    dual_prune_slack=dual_prune_slack, drop_role=drop_role,
                    misroute_shift=misroute_shift, router_cfg=router_cfg,
                    has_cap_rcpt=has_cap, slot_idx=t,
                )
            elif kind == "sender_flat":
                xf = build_flat_slot_vector(u, e, g, cm, ce)
                acts, mslot = sender_model.decide_slot(xf, m, c1, c2)
            elif kind == "sender_priv_list":
                for a_i in range(L):
                    if m[a_i, 1:].any():
                        a1, m1, rt1 = sender_model[a_i].decide_slot(
                            u[a_i:a_i+1], e[a_i:a_i+1], ce[a_i:a_i+1], m[a_i:a_i+1],
                            c1[a_i:a_i+1], c2[a_i:a_i+1], sparse_dual_prune=sparse_dual_prune,
                            dual_prune_slack=dual_prune_slack, router_cfg=router_cfg,
                            has_cap_rcpt=has_cap, slot_idx=t,
                        )
                        acts[a_i] = a1[0]; mslot[a_i] = m1[0]; r_trp[a_i] += rt1[0]

        in_win = (w_lo <= t < w_hi)
        res, sub7, actual_wire, _ = execute_slot_v16(
            ls, tr, t, acts, cu, nu, m, ep, proto_mode, helper_predict_fn, slot_caches[t],
            helper_stats=(h_stats if in_win else None), use_legacy_5step=use_legacy_5step,
        )
        bud.charge(sub7)
        if in_win:
            record_slot_v11(ls, res, se_loc, tr, sub7, rcpt_bits, t, w_lo, acc, budget=bud)
            wire_bits_sum += actual_wire
            fm = m[:, 1:].any(axis=1)
            sm_f += float(mslot[fm].sum()); sm_tot += float(mslot.sum())
            n_f += int(fm.sum()); n_all += L
            for a_i in range(L):
                z_i = int(ZONE[a_i])
                role_by_zone[z_i] += r_trp[a_i]
                ids = OWN[a_i]
                on_a = tr.ids[ids] >= 0
                sl_a = se_loc[ids]; sr_a = res.se[ids]
                z_act[z_i] += int(on_a.sum())
                z_bf[z_i] += int((on_a & (sl_a < R)).sum())
                z_resc[z_i] += int((on_a & (sl_a < R) & (sr_a >= R)).sum())
                z_new[z_i] += int((on_a & (sl_a >= R) & (sr_a < R)).sum())

    return _summarize_acc_v16(acc, wire_bits_sum, sm_f, sm_tot, n_f, n_all, h_stats,
                              role_by_zone, z_act, z_bf, z_resc, z_new)


def interp_strict_v16(xs: np.ndarray, ys: np.ndarray, target_x: float) -> float:
    order = np.argsort(xs)
    x_s = np.asarray(xs, dtype=np.float64)[order]
    y_s = np.asarray(ys, dtype=np.float64)[order]
    if len(x_s) == 0 or target_x < float(x_s[0]) - 1e-12 or target_x > float(x_s[-1]) + 1e-12:
        return float("nan")
    return float(np.interp(target_x, x_s, y_s))
