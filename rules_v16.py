"""V11-WCL Unified Strong Rule Controllers & Full Metric Accumulator (Per-Layout Protection + Visible/Invisible Audit).

Includes ALL strong rule baselines on the exact same 7-action CB interface:
  - Local_Opt            : 0-bit local precoding
  - Rule_Single_1b       : 1-bit adaptive rule restricted to Single-CB
  - Rule_Adapt_1b        : 1-bit adaptive Single/Dual CB rule (original thresholds)
  - Rule_TunedDual_1b    : 1-bit adaptive rule with dev-tuned Dual-CB admission thresholds (no strawman!)
  - Rule_Reserve2_1b     : 1-bit adaptive rule + exact 2-single token reserve c >= 2b + 2*max(b - B, 0)
  - Rule_Status2 / Rule_Quality2 / Rule_NoRcpt0 : Receipt ablations on identical rule logic
"""
import numpy as np
from phy_world_v16 import L, K, N, OWN, R, PROC, EPS
from power_v16 import local
from exchange_v16 import execute_cb
from frontend_v16 import (
    MODES, FIRST, SECOND, PAIR, pair_to_action,
    extract_features_v11, build_cb_frames, extract_causal_feedback_v11, action_cost_bits,
)
from adapter_budget_v16 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker


def precompute_steps_v11(steps):
    out = []
    for views, truth in steps:
        ls = [local(v) for v in views]
        res_loc = execute_cb(ls, truth, manual=[])
        out.append((ls, truth, res_loc.se))
    return out


def rule_rank_peers(l, rel_vec: np.ndarray):
    """Return physical priority ordering (top0, top1, avail, eff_ii, opp) strictly from pre-decision state."""
    x = l.x
    j = l.target
    nb = x.nbr[j]
    ii = x.contributors[j].astype(np.float64)
    avail = (x.delay[nb] + PROC < x.lead) & (x.cap[nb] >= 24)
    if (not x.on[j]) or l.r[j] >= R + 0.28 or (not avail.any()) or x.tx < 24:
        return -1, -1, avail, np.zeros(3), -10.0
    cb_r = rel_vec.astype(np.float64)
    eff_ii = ii * avail * cb_r
    aff = np.sort(eff_ii)
    res_sc = (aff[-1] + (x.tx >= 48) * aff[-2]) / (1.0 + x.i_ext[j])
    width = 0.17 + 0.4 * np.sqrt(1.0 - min(1.0, float(x.rho[j]) ** 2))
    gain = 0.65 * min(1.0, float(res_sc))
    center = R - 0.35 * gain + 0.035
    opp = (gain / width) * np.exp(-0.5 * ((l.r[j] - center) / width) ** 2) if res_sc > 0 else -10.0
    top = np.argsort(-eff_ii)
    return int(top[0]), int(top[1]), avail, eff_ii, float(opp)


def choose_rule_actions_v11(
    ls, mask: np.ndarray, peer_stats: dict, *,
    opp_thresh: float = 0.3784,
    single_only: bool = False,
    dual_d_coeff: float = 0.35,
    dual_i2_ratio: float = 0.18,
    budget: PerTRPBudgetTracker = None,
    reserve2: bool = False,
    use_quality_scale: bool = False,
) -> np.ndarray:
    """Choose 7-action vector for all 16 TRPs using strictly causal pre-decision features."""
    actions = np.zeros(L, dtype=np.int64)
    rel_all = peer_stats["rel"]
    eta_all = peer_stats["eta_est"]
    eff_mask = budget.can_afford_mask(mask) if budget is not None else mask

    for a, late in enumerate(ls):
        l = late.preview or late
        j = l.target
        if not eff_mask[a, 1:].any():
            continue
        rel_vec = rel_all[a].copy()
        if use_quality_scale:
            scale = np.clip(eta_all[a] / 0.45, 0.5, 1.5)
            rel_vec = np.clip(rel_vec * scale, 0.06, 1.45)

        a0, a1, avail, eff_ii, opp = rule_rank_peers(l, rel_vec)
        if a0 < 0 or opp < opp_thresh:
            continue
        if rel_vec[a0] <= 0.25 or (not eff_mask[a, 1 + a0]):
            continue

        deficit = max(float(l.d[j]), 0.04)
        dual_act = pair_to_action(a0, a1) if a1 >= 0 else -1
        dual_feas = (
            (not single_only)
            and dual_act >= 4
            and bool(eff_mask[a, dual_act])
            and (rel_vec[a1] > 0.45)
        )
        want_dual = dual_feas and (dual_d_coeff * eff_ii[a0] < deficit or eff_ii[a1] > dual_i2_ratio * eff_ii[a0])
        if want_dual and reserve2 and budget is not None and budget.enabled:
            req_c = 2 * budget.unit + 2 * max(budget.unit - budget.B, 0)
            if int(budget.credit[a]) < req_c:
                want_dual = False

        actions[a] = dual_act if want_dual else (1 + a0)
    return actions


def new_metrics_acc():
    return {
        "se_steady": [],
        "active": 0, "base_fail": 0, "rescued": 0, "ord": 0, "new_out": 0,
        "joint_ok_slots": 0, "steady_slots": 0,
        "ctrl_bits_sum": 0.0, "rcpt_bits_sum": 0.0, "billed_bits_trp": np.zeros(L, dtype=np.float64),
        "actual_bh_bits_sum": 0.0,
        "sent_pkts": 0, "ok_pkts": 0, "late_pkts": 0, "denied_pkts": 0, "ingress_pkts": 0,
        "n_local": 0, "n_single": 0, "n_dual": 0,
        "byst_slot_worst_all": [],
        "byst_slot_worst_vis": [],
        "byst_slot_worst_constr": [],
        "byst_slot_worst_vis_unconstr": [],
        "byst_slot_worst_invis": [],
        "byst_ue_all": [],
        "donor_ue_all": [],
        "req_ord_ue_all": [],
        "per_slot_outage": [],
        "per_slot_bits": [],
        "per_slot_ok": [],
        "per_slot_sent": [],
        "per_slot_rescued": [],
        "per_slot_base_fail": [],
        "credit_end_sum": 0.0, "credit_starved_slots": 0,
    }


def record_slot_v11(ls, res, se_loc, truth, actions, rcpt_bits: int, slot_idx: int,
                    steady_start: int, acc: dict, budget: PerTRPBudgetTracker = None):
    on = truth.ids >= 0
    ord_mask = on & (se_loc >= R)
    bf_mask = on & (se_loc < R)

    n_act = int(on.sum())
    n_bf = int(bf_mask.sum())
    n_resc = int((bf_mask & (res.se >= R)).sum())
    n_new = int((ord_mask & (res.se < R)).sum())

    # Unified billing: 0 / (24+rb) / 2*(24+rb) reserved on send (late not double-charged)
    billed_trp = np.array([action_cost_bits(int(a), rcpt_bits) for a in actions], dtype=np.float64)
    # Separate actual backhaul wire bits (forward sent + reverse receipts only for non-late packets)
    actual_bh = float(res.ctrl.sum()) + float(sum(rcpt_bits for p in res.sent if not res.status[p].startswith("late")))

    acc["per_slot_outage"].append(100.0 * float(np.mean(res.se[on] < R)) if n_act > 0 else 0.0)
    acc["per_slot_bits"].append(float(billed_trp.mean()))
    acc["per_slot_ok"].append(len(res.accepted))
    acc["per_slot_sent"].append(len(res.sent))
    acc["per_slot_rescued"].append(n_resc)
    acc["per_slot_base_fail"].append(n_bf)

    if slot_idx < steady_start:
        return

    acc["steady_slots"] += 1
    acc["se_steady"].append(res.se[on])
    acc["active"] += n_act
    acc["base_fail"] += n_bf
    acc["rescued"] += n_resc
    acc["ord"] += int(ord_mask.sum())
    acc["new_out"] += n_new
    j_ok = int(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if ord_mask.any() else 1
    acc["joint_ok_slots"] += j_ok

    acc["ctrl_bits_sum"] += float(res.ctrl.sum()) / L
    acc["rcpt_bits_sum"] += float((billed_trp - res.ctrl.sum(axis=1)).sum()) / L
    acc["billed_bits_trp"] += billed_trp
    acc["actual_bh_bits_sum"] += actual_bh / L

    acc["sent_pkts"] += len(res.sent)
    acc["ok_pkts"] += len(res.accepted)
    for p in res.sent:
        st = res.status[p]
        if st.startswith("late"):
            acc["late_pkts"] += 1
        elif st == "ingress":
            acc["ingress_pkts"] += 1
        elif st != "ok":
            acc["denied_pkts"] += 1

    modes = MODES[actions]
    acc["n_local"] += int(np.sum(modes == 0))
    acc["n_single"] += int(np.sum(modes == 1))
    acc["n_dual"] += int(np.sum(modes == 2))

    if budget is not None and budget.enabled:
        acc["credit_end_sum"] += float(budget.credit.mean())
        acc["credit_starved_slots"] += int(np.sum(budget.credit < budget.unit))

    # Ordinary UE 3-group protection audit + visible vs invisible external bystanders (strictly post-hoc!)
    if len(res.accepted) > 0 and ord_mask.any():
        rel_drop = np.maximum(0.0, (se_loc - res.se) / np.maximum(se_loc, EPS))
        donors = {p.dst for p in res.accepted}
        requesters = {p.src for p in res.accepted}
        donor_m = np.zeros(N, dtype=bool)
        req_m = np.zeros(N, dtype=bool)
        vis_by_any_donor = np.zeros(N, dtype=bool)
        constr_by_any_donor = np.zeros(N, dtype=bool)
        for d in donors:
            donor_m[OWN[d]] = True
            vis_by_any_donor |= truth.visible_by_trp[d]
            l_d = ls[d]
            constr_by_any_donor |= (l_d.external & (l_d.x.beta >= 0.04))
        for s in requesters:
            req_m[OWN[s]] = True
        byst_m = ord_mask & (~donor_m) & (~req_m)
        if (ord_mask & donor_m).any():
            acc["donor_ue_all"].append(rel_drop[ord_mask & donor_m])
        if (ord_mask & req_m & (~donor_m)).any():
            acc["req_ord_ue_all"].append(rel_drop[ord_mask & req_m & (~donor_m)])
        if byst_m.any():
            bvals = rel_drop[byst_m]
            acc["byst_ue_all"].append(bvals)
            acc["byst_slot_worst_all"].append(float(bvals.max()))
            vis_m = byst_m & vis_by_any_donor
            constr_m = byst_m & constr_by_any_donor
            vis_unc_m = vis_m & (~constr_m)
            invis_m = byst_m & (~vis_by_any_donor)
            acc["byst_slot_worst_vis"].append(float(rel_drop[vis_m].max()) if vis_m.any() else 0.0)
            acc["byst_slot_worst_constr"].append(float(rel_drop[constr_m].max()) if constr_m.any() else 0.0)
            acc["byst_slot_worst_vis_unconstr"].append(float(rel_drop[vis_unc_m].max()) if vis_unc_m.any() else 0.0)
            acc["byst_slot_worst_invis"].append(float(rel_drop[invis_m].max()) if invis_m.any() else 0.0)
        else:
            acc["byst_slot_worst_all"].append(0.0)
            acc["byst_slot_worst_vis"].append(0.0)
            acc["byst_slot_worst_constr"].append(0.0)
            acc["byst_slot_worst_vis_unconstr"].append(0.0)
            acc["byst_slot_worst_invis"].append(0.0)
    else:
        acc["byst_slot_worst_all"].append(0.0)
        acc["byst_slot_worst_vis"].append(0.0)
        acc["byst_slot_worst_constr"].append(0.0)
        acc["byst_slot_worst_vis_unconstr"].append(0.0)
        acc["byst_slot_worst_invis"].append(0.0)


def finalize_metrics_v11(acc: dict) -> dict:
    se_all = np.concatenate(acc["se_steady"]) if acc["se_steady"] else np.zeros(1)
    n_st = max(1, acc["steady_slots"])
    bits_trp = acc["billed_bits_trp"] / n_st
    mean_bits = float(bits_trp.mean())
    tot_bits = float(acc["billed_bits_trp"].sum())
    byst_all = np.asarray(acc["byst_slot_worst_all"], dtype=np.float64)
    byst_vis = np.asarray(acc["byst_slot_worst_vis"], dtype=np.float64)
    byst_con = np.asarray(acc["byst_slot_worst_constr"], dtype=np.float64)
    byst_vun = np.asarray(acc["byst_slot_worst_vis_unconstr"], dtype=np.float64)
    byst_inv = np.asarray(acc["byst_slot_worst_invis"], dtype=np.float64)
    byst_ue = np.concatenate(acc["byst_ue_all"]) if acc["byst_ue_all"] else np.zeros(1)
    donor_ue = np.concatenate(acc["donor_ue_all"]) if acc["donor_ue_all"] else np.zeros(1)
    return {
        "outage_pct": 100.0 * float(np.mean(se_all < R)),
        "p5_se": float(np.percentile(se_all, 5)),
        "active": int(acc["active"]),
        "base_fail": int(acc["base_fail"]),
        "rescued": int(acc["rescued"]),
        "rescue_rate_pct": 100.0 * acc["rescued"] / max(1, acc["base_fail"]),
        "ord": int(acc["ord"]),
        "new_out": int(acc["new_out"]),
        "new_out_pct": 100.0 * acc["new_out"] / max(1, acc["ord"]),
        "joint_prot_pct": 100.0 * acc["joint_ok_slots"] / n_st,
        "bits_per_trp_slot": mean_bits,
        "max_trp_bits_slot": float(bits_trp.max()),
        "actual_bh_bits_slot": float(acc["actual_bh_bits_sum"] / n_st),
        "rescued_per_100b": 100.0 * acc["rescued"] / max(1.0, tot_bits),
        "ok_pct": 100.0 * acc["ok_pkts"] / max(1, acc["sent_pkts"]),
        "sent_pkts": int(acc["sent_pkts"]),
        "ok_pkts": int(acc["ok_pkts"]),
        "late_pkts": int(acc["late_pkts"]),
        "denied_pkts": int(acc["denied_pkts"]),
        "ingress_pkts": int(acc["ingress_pkts"]),
        "n_local": int(acc["n_local"]),
        "n_single": int(acc["n_single"]),
        "n_dual": int(acc["n_dual"]),
        "byst_slot_p90_pct": 100.0 * float(np.percentile(byst_all, 90)),
        "byst_slot_vis_p90_pct": 100.0 * float(np.percentile(byst_vis, 90)),
        "byst_slot_constr_p90_pct": 100.0 * float(np.percentile(byst_con, 90)),
        "byst_slot_vis_unconstr_p90_pct": 100.0 * float(np.percentile(byst_vun, 90)),
        "byst_slot_invis_p90_pct": 100.0 * float(np.percentile(byst_inv, 90)),
        "byst_pool_p90_pct": 100.0 * float(np.percentile(byst_ue, 90)),
        "donor_pool_p90_pct": 100.0 * float(np.percentile(donor_ue, 90)),
        "credit_end_mean": float(acc["credit_end_sum"] / n_st),
        "credit_starved_pct": 100.0 * acc["credit_starved_slots"] / (L * n_st),
        "per_slot_outage": acc["per_slot_outage"],
        "per_slot_bits": acc["per_slot_bits"],
        "per_slot_ok": acc["per_slot_ok"],
        "per_slot_sent": acc["per_slot_sent"],
    }


def run_rule_v11(
    pre_steps, *,
    opp_thresh: float = 0.3784,
    single_only: bool = False,
    dual_d_coeff: float = 0.35,
    dual_i2_ratio: float = 0.18,
    rcpt_mode: str = "ack1",
    fixed_reveal: bool = False,
    gamma_slot: float = 1.0,
    decay_mode: str = "per_slot",
    refill_B: int = 0,
    cap_C: int = 104,
    reserve2: bool = False,
    f_override: float = -1.0,
    steady_start: int = 40,
    act_cache: dict = None,
) -> dict:
    rcpt_bits = 0 if rcpt_mode == "none" else (1 if rcpt_mode == "ack1" else 2)
    bus = AsyncFeedbackBusV11(se_delay_slots=3, timeout_slots=3, fixed_reveal=fixed_reveal)
    adapter = OnlinePeerAdapterV4(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
    budget = PerTRPBudgetTracker(refill_B=refill_B, cap_C=cap_C, rcpt_bits=rcpt_bits, warm_slots=steady_start)
    acc = new_metrics_acc()

    for t_idx, (ls, truth, se_loc) in enumerate(pre_steps):
        if act_cache is not None and not isinstance(act_cache, list):
            act_cache.clear()
        slot_cache = act_cache[t_idx] if isinstance(act_cache, list) else act_cache
        budget.start_slot(t_idx)
        arr_r, _ = bus.pop_arrived(t_idx)
        adapter.ingest_arrived(arr_r, t_idx)

        _, _, mk, nbr_ids, _ = extract_features_v11(ls)
        budget.update_load(mk[:, 1:].any(axis=1))
        pstats = adapter.query(nbr_ids, t_now=t_idx)

        actions = choose_rule_actions_v11(
            ls, mk, pstats,
            opp_thresh=opp_thresh,
            single_only=single_only,
            dual_d_coeff=dual_d_coeff,
            dual_i2_ratio=dual_i2_ratio,
            budget=budget,
            reserve2=reserve2,
            use_quality_scale=(rcpt_mode == "quality2"),
        )
        budget.charge(actions)
        adapter.register_dual_sent(t_idx, actions, nbr_ids)
        fov = np.full(L, f_override, dtype=np.float32) if f_override > 0.0 else None
        sent = build_cb_frames(ls, actions, mk, f_overrides=fov)
        res = execute_cb(ls, truth, manual=sent, act_cache=slot_cache)
        proxy, receipts, _ = extract_causal_feedback_v11(ls, res, actions, rcpt_mode=rcpt_mode)
        bus.push_slot(t_idx, truth, receipts, proxy, actions, nbr_ids)
        record_slot_v11(ls, res, se_loc, truth, actions, rcpt_bits, t_idx, steady_start, acc, budget=budget)

    return finalize_metrics_v11(acc)
