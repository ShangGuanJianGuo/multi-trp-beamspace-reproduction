"""V16-WCL Step 2: True One-Shot Locked Blind Confirmation on Brand-New Never-Evaluated Seeds.

Locked Blind Pools (100% pairwise-disjoint from ALL V8..V15 dev/blind pools!):
  - 32 Static Blind Layouts  : `985000..985031` (160 slots, steady `[40, 160)`)
  - 16 Dynamic Blind Layouts : `995000..995015` (200 slots, Shock 1 @ t=90, Shock 2 @ t=140)
Evaluates ALL 6 comprehensive confirmation suites across 4 independent random seeds `(1011, 2022, 3033, 4044)`
with unified per-TRP-slot total MAC accounting (Sender + Helper Exec + 4-UE Capability Forecast) and
4-physical-zone heterogeneity & expert specialization audit.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from phy_world_v16 import Config, block, L, ZONE, ZONE_NAMES, R
from rules_v16 import precompute_steps_v11, run_rule_v11
from protocol_v16 import EndpointV16, extract_sender_obs_v16, choose_multiue_rule_v16, execute_slot_v16
from models_v16 import HelperResponseNet, SenderCandidateNet, FlatDense13
from stats_v16 import paired_stats, holm_adjust
import train_eval_v16 as te

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
CKPT = RES / "checkpoints_v16_frozen"

STATIC_SEEDS = list(range(985000, 985032))
DYN_SEEDS = list(range(995000, 995016))
CELLS = ((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104))
REG1_TARGETS = (5.5, 7.0, 8.5, 10.0)


def _load_seed_bundle(seed: int):
    ch = torch.load(CKPT / f"helper_seed{seed}.pt", map_location="cpu", weights_only=False)
    cs = torch.load(CKPT / f"sender_seed{seed}.pt", map_location="cpu", weights_only=False)
    h_moe = HelperResponseNet(3, 8); h_moe.load_state_dict(ch["h_moe"]); h_moe.eval()
    h_d8 = HelperResponseNet(1, 8); h_d8.load_state_dict(ch["h_d8"]); h_d8.eval()
    h_d24 = HelperResponseNet(1, 24); h_d24.load_state_dict(ch["h_d24"]); h_d24.eval()

    def _s(key, ne, h, rm="physics"):
        m = SenderCandidateNet(ne, h, routing_mode=rm); m.load_state_dict(cs[key]); return m.eval()

    def _sf(key, ne, h, rm="physics"):
        m = SenderCandidateNet(ne, h, routing_mode=rm); m.load_state_dict(cs["fl_pack"][key]); return m.eval()

    def _sp(key):
        out = []
        for sd in cs["fl_pack"][key]:
            m = SenderCandidateNet(3, 8, routing_mode="physics"); m.load_state_dict(sd); out.append(m.eval())
        return out

    s_flat = FlatDense13(); s_flat.load_state_dict(cs["s_flat"]); s_flat.eval()
    return {
        "h_moe": h_moe, "h_d8": h_d8, "h_d24": h_d24,
        "s_phy": _s("s_phy", 3, 8, "physics"), "bt_phy": cs["bt_phy"], "bt_phy_s": cs["bt_phy_s"],
        "bt_phy_cr": cs["bt_phy_cr"], "bt_phy_rand": cs["bt_phy_rand"],
        "s_ep": _s("s_ep", 3, 8, "epistemic"), "bt_ep": cs["bt_ep"],
        "s_rnd": _s("s_rnd", 3, 8, "random"), "bt_rnd": cs["bt_rnd"],
        "s_d8": _s("s_d8", 1, 8, "physics"), "bt_d8": cs["bt_d8"],
        "s_d24": _s("s_d24", 1, 24, "physics"), "bt_d24": cs["bt_d24"],
        "s_flat": s_flat, "bt_flat": cs["bt_flat"],
        "s_cf_bce": _s("s_cf_bce", 3, 8, "physics"), "bt_cf_bce": cs["bt_cf_bce"],
        "s_bd_phy": _s("s_bd_phy", 3, 8, "physics"), "bt_bd_phy": cs["bt_bd_phy"],
        "s_v15_orig": _s("s_v15_orig", 3, 8, "epistemic"), "bt_v15_orig": cs["bt_v15_orig"],
        "s_old24": _s("s_old24", 3, 8, "physics"), "bt_old24": cs["bt_old24"],
        "s_norcpt": _s("s_norcpt", 3, 8, "physics"), "bt_norcpt": cs["bt_norcpt"],
        "s_d8_old24": _s("s_d8_old24", 1, 8, "physics"), "bt_d8_old24": cs["bt_d8_old24"],
        "s_d8_norcpt": _s("s_d8_norcpt", 1, 8, "physics"), "bt_d8_norcpt": cs["bt_d8_norcpt"],
        "std_fedavg_100": _sf("std_fedavg_100", 3, 8, "physics"),
        "fed_phy_50": _sf("fed_phy_50", 3, 8, "physics"),
        "fed_phy_25": _sf("fed_phy_25", 3, 8, "physics"),
        "fed_phy_10": _sf("fed_phy_10", 3, 8, "physics"),
        "fed_d24_50": _sf("fed_d24_50", 1, 24, "physics"),
        "fed_d24_25": _sf("fed_d24_25", 1, 24, "physics"),
        "fed_d24_10": _sf("fed_d24_10", 1, 24, "physics"),
        "priv_phy_100": _sp("priv_phy_100"),
        "priv_phy_50": _sp("priv_phy_50"),
        "priv_phy_25": _sp("priv_phy_25"),
        "priv_phy_10": _sp("priv_phy_10"),
    }


def _avg_dicts(dlist: list) -> dict:
    keys = dlist[0].keys()
    out = {}
    for k in keys:
        v0 = dlist[0][k]
        if isinstance(v0, (int, float, np.floating, np.integer)):
            out[k] = float(np.mean([d[k] for d in dlist]))
        elif isinstance(v0, list):
            out[k] = np.mean([np.asarray(d[k], dtype=np.float64) for d in dlist], axis=0).tolist()
    return out


def _eval_static_layout_worker(args):
    """Run ALL Static Suites (1, 2, 3, 4, 5) on ONE blind layout averaged over ALL 4 seeds!"""
    seed_lay, manifest = args
    torch.set_num_threads(1)
    seeds = manifest["seeds"]
    rcfg = manifest["router_cfg"]
    slack = float(manifest["dual_prune_slack"])
    lam1p = float(manifest["fixed_price_1p"])
    lam2p = tuple(manifest["fixed_price_2p"])

    bundles = [_load_seed_bundle(s) for s in seeds]
    steps = precompute_steps_v11(block(seed_lay, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    # Share lossless physical LP cache across ALL methods on this layout!
    shared_phy = [{} for _ in range(len(steps))]

    def _fresh_caches():
        return [({}, shared_phy[t], {}) for t in range(len(steps))]

    res_out = {"s1": {}, "s2": {}, "s3": {}, "s4": {}, "s5": {}}

    # ===================== SUITE 1: 6-CELL TOKEN-BUCKET FRONTIER =====================
    for B, C in CELLS:
        bk = f"B{B}_C{C}"
        cell_d = {}
        # Deterministic baselines (once per cell!)
        r_loc = run_rule_v11(steps, opp_thresh=99.0, refill_B=B, cap_C=C, rcpt_mode="ack1")
        r_v12 = run_rule_v11(steps, opp_thresh=0.3784, refill_B=B, cap_C=C, rcpt_mode="ack1")
        # Per-zone outage for Local_Opt (computed cleanly via eval_closed_loop_v16 with opp_thresh=99.0)
        r_loc_z = te.eval_closed_loop_v16(steps, proto_mode="old", kind="rule_multiue", helper_predict_fn=None,
                                          slot_caches=_fresh_caches(), B_ref=B, C_cap=C, opp_thresh=99.0, use_legacy_5step=True)
        cell_d["Local_Opt"] = r_loc_z
        cell_d["Rule_V12_24+1b"] = {
            "outage_pct": r_v12["outage_pct"], "net_resc": float(r_v12["rescued"] - r_v12["new_out"]),
            "wire_bits": r_v12["actual_bh_bits_slot"], "billed_bits": r_v12["bits_per_trp_slot"],
            "ok_pct": r_v12["ok_pct"], "joint_ok_pct": r_v12["joint_prot_pct"],
            "donor_p90_pct": r_v12["donor_pool_p90_pct"], "byst_p90_pct": r_v12["byst_pool_p90_pct"],
            "byst_slot_worst_p90_pct": r_v12["byst_slot_p90_pct"],
            "sender_macs_slot": 0.0, "helper_exec_macs_slot": 0.0, "helper_forecast_macs_slot": 0.0, "total_macs_slot": 0.0,
            "helper_solves": 0.0, "n_dual": float(r_v12["n_dual"]), "active": float(r_v12["active"]),
        }
        cell_d["Rule_MultiUE_24+1b"] = te.eval_closed_loop_v16(
            steps, proto_mode="old", kind="rule_multiue", helper_predict_fn=bundles[0]["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), B_ref=B, C_cap=C, opp_thresh=0.28,
        )
        cell_d["Rule_MultiUE_16+9b"] = _avg_dicts([
            te.eval_closed_loop_v16(
                steps, proto_mode="new", kind="rule_multiue", helper_predict_fn=bn["h_moe"].predict_raw32,
                slot_caches=_fresh_caches(), B_ref=B, C_cap=C, opp_thresh=0.28,
            ) for bn in bundles
        ])

        # Learned methods averaged across all 4 independent seeds!
        def _avg4(fn):
            return _avg_dicts([fn(bn) for bn in bundles])

        cell_d["V15_Original_Bandit"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_v15_orig"], bellman=bn["bt_v15_orig"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
        ))
        cell_d["FlatDense13"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_flat", helper_predict_fn=bn["h_d24"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_flat"], bellman=bn["bt_flat"][bk],
            B_ref=B, C_cap=C, router_cfg=rcfg,
        ))
        cell_d["Dense8_Pruned"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_d8"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_d8"], bellman=bn["bt_d8"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
        ))
        cell_d["Dense24_Pruned"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_d24"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_d24"], bellman=bn["bt_d24"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
        ))
        if bk == "B14_C104":
            cell_d["Dense24_Full"] = _avg4(lambda bn: te.eval_closed_loop_v16(
                steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_d24"].predict_raw32,
                slot_caches=_fresh_caches(), sender_model=bn["s_d24"], bellman=bn["bt_d24"][bk],
                B_ref=B, C_cap=C, sparse_dual_prune=False, router_cfg=rcfg,
            ))
        cell_d["EpistMoE_Upgraded_Sparse"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_ep"], bellman=bn["bt_ep"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
        ))
        cell_d["V16_PhyMoE_Full"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=False, router_cfg=rcfg,
        ))
        cell_d["V16_PhyMoE_Sparse"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"][bk],
            B_ref=B, C_cap=C, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
        ))
        cell_d["V16_PhyMoE_SingleOnly"] = _avg4(lambda bn: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy_s"][bk],
            B_ref=B, C_cap=C, single_only=True, sparse_dual_prune=False, router_cfg=rcfg,
        ))
        res_out["s1"][bk] = cell_d

    # ===================== SUITE 2: REGIME I STRICT MATCHED REALIZED WIRE BITS =====================
    # Fair wide-cap sweep (B=26, C=156) with FULL low-to-high threshold coverage (~30-32/32 layouts) + synchronized MACs!
    r2_curves = {}
    w_v12, o_v12, m_v12 = [], [], []
    for th in (0.04, 0.12, 0.22, 0.34, 0.48, 0.68, 0.92, 1.25, 1.65, 2.20, 2.80):
        rr = run_rule_v11(steps, opp_thresh=th, refill_B=26, cap_C=156, rcpt_mode="ack1")
        w_v12.append(rr["actual_bh_bits_slot"]); o_v12.append(rr["outage_pct"]); m_v12.append(0.0)
    r2_curves["Rule_V12_24+1b"] = (np.asarray(w_v12), np.asarray(o_v12), np.asarray(m_v12))

    w_rm, o_rm, m_rm = [], [], []
    for th in (0.04, 0.10, 0.18, 0.28, 0.40, 0.56, 0.78, 1.05, 1.40, 1.85, 2.50):
        rr = _avg_dicts([
            te.eval_closed_loop_v16(steps, proto_mode="new", kind="rule_multiue",
                                    helper_predict_fn=bn["h_moe"].predict_raw32, slot_caches=_fresh_caches(),
                                    B_ref=26, C_cap=156, opp_thresh=th)
            for bn in bundles
        ])
        w_rm.append(rr["wire_bits"]); o_rm.append(rr["outage_pct"]); m_rm.append(rr["total_macs_slot"])
    r2_curves["Rule_MultiUE_16+9b"] = (np.asarray(w_rm), np.asarray(o_rm), np.asarray(m_rm))

    lams = (0.002, 0.008, 0.022, 0.042, 0.070, 0.110, 0.165)
    for m_nm, s_key, h_key, m_shift in [
        ("V15_Original_Bandit",      "s_v15_orig", "h_moe", 0),
        ("Bandit_Phy_SameSlot",      "s_bd_phy",   "h_moe", 0),
        ("Dense8_Pruned",            "s_d8",       "h_d8",  0),
        ("Dense24_Pruned",           "s_d24",      "h_d24", 0),
        ("EpistMoE_Upgraded_Sparse", "s_ep",       "h_moe", 0),
        ("Route_Random",             "s_rnd",      "h_moe", 0),
        ("Misrouted_PhyMoE",         "s_phy",      "h_moe", 1),
        ("V16_PhyMoE_Sparse",        "s_phy",      "h_moe", 0),
    ]:
        wm, om, mm = [], [], []
        for lam in lams:
            rr = _avg_dicts([
                te.eval_closed_loop_v16(steps, proto_mode="new", kind="sender_cand",
                                        helper_predict_fn=bn[h_key].predict_raw32, slot_caches=_fresh_caches(),
                                        sender_model=bn[s_key], B_ref=26, C_cap=156,
                                        pricing_mode="fixed", fixed_lam=(lam, lam),
                                        sparse_dual_prune=True, dual_prune_slack=slack,
                                        misroute_shift=m_shift, router_cfg=rcfg)
                for bn in bundles
            ])
            wm.append(rr["wire_bits"]); om.append(rr["outage_pct"]); mm.append(rr["total_macs_slot"])
        r2_curves[m_nm] = (np.asarray(wm), np.asarray(om), np.asarray(mm))

    for tb in REG1_TARGETS:
        res_out["s2"][f"b{tb:.1f}"] = {
            nm: (te.interp_strict_v16(xs, ys, tb), te.interp_strict_v16(xs, ms, tb))
            for nm, (xs, ys, ms) in r2_curves.items()
        }

    # ===================== SUITE 3: HELPER-SIDE CONTROLLED SAME-PACKET STUDY =====================
    # Fix incoming request stream identically across ALL helper methods using `Rule_MultiUE_24+1b` decisions!
    ep_ref = EndpointV16(rcpt_mode="ack1")
    bud_ref = te.PerTRPBudgetTracker(14, 104, 1, 40)
    fixed_stream = []
    for t, (ls, tr, se_loc) in enumerate(steps):
        bud_ref.start_slot(t); ep_ref.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep_ref, t, "old")
        bud_ref.update_load(m[:, 1:].any(axis=1))
        m[bud_ref.credit < 25, 1:] = False; m[:, te.COST13 == 2] &= (bud_ref.credit[:, None] >= 50)
        acts = choose_multiue_rule_v16(ls, m, cu, nu, ce, ep_ref, t, opp_thresh=0.28, proto_mode="old", budget=bud_ref)
        fixed_stream.append((acts.copy(), cu.copy(), nu.copy(), m.copy()))
        res_r, sub7_r, _, _ = execute_slot_v16(ls, tr, t, acts, cu, nu, m, ep_ref, "old", None, ({}, shared_phy[t], {}), use_legacy_5step=True)
        bud_ref.charge(sub7_r)

    def _run_helper_fixed(h_fn, use_leg=False, f4=None):
        acc_h = te.new_metrics_acc()
        ep_h = EndpointV16(rcpt_mode="ack1")
        hs = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0, "forecast_macs": 0.0, "forecast_calls": 0}
        for t, (ls, tr, se_loc) in enumerate(steps):
            ep_h.arrive(t)
            acts, cu, nu, m = fixed_stream[t]
            in_w = (t >= 40)
            res_h, sub7_h, _, _ = execute_slot_v16(
                ls, tr, t, acts, cu, nu, m, ep_h, "new", h_fn, ({}, shared_phy[t], {}),
                helper_stats=(hs if in_w else None), use_legacy_5step=use_leg, fixed_4grid=f4,
            )
            if in_w:
                te.record_slot_v11(ls, res_h, se_loc, tr, sub7_h, 1, t, 40, acc_h)
        st_trp = max(1, acc_h["steady_slots"] * L)
        return {
            "outage_pct": 100.0 * (acc_h["base_fail"] - acc_h["rescued"] + acc_h["new_out"]) / max(1, acc_h["active"]),
            "net_resc": float(acc_h["rescued"] - acc_h["new_out"]),
            "solves": float(hs["solves"]),
            "helper_macs_event": float(hs["helper_macs"]) / max(1, hs["single_events"]),
            "helper_total_macs_slot": float(hs["helper_macs"] + hs["forecast_macs"]) / st_trp,
        }

    res_out["s3"]["Legacy_5Step"] = _run_helper_fixed(None, use_leg=True)
    res_out["s3"]["Dev4Grid_Rule"] = _run_helper_fixed(None, use_leg=False, f4=(0, 3, 5, 7))
    res_out["s3"]["Helper_MoE_Misrouted"] = _avg_dicts([
        _run_helper_fixed(lambda r32, bn=bn: bn["h_moe"].predict_raw32(r32, misroute_shift=1)) for bn in bundles
    ])
    res_out["s3"]["Helper_Dense8"] = _avg_dicts([_run_helper_fixed(bn["h_d8"].predict_raw32) for bn in bundles])
    res_out["s3"]["Helper_Dense24"] = _avg_dicts([_run_helper_fixed(bn["h_d24"].predict_raw32) for bn in bundles])
    res_out["s3"]["Proposed_Helper_MoE"] = _avg_dicts([_run_helper_fixed(bn["h_moe"].predict_raw32) for bn in bundles])

    # ===================== SUITE 4: UNCONFOUNDED ABLATIONS AT B14_C104 =====================
    def _ab4(fn):
        return _avg_dicts([fn(bn) for bn in bundles])

    s4 = {}
    s4["DropExp0_SingleRescue"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, drop_role=0, router_cfg=rcfg))
    s4["DropExp1_JointMultiSrc"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, drop_role=1, router_cfg=rcfg))
    s4["DropExp2_RobustUnc"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, drop_role=2, router_cfg=rcfg))
    s4["Misrouted_PhyMoE"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, misroute_shift=1, router_cfg=rcfg))
    s4["Route_Random"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_rnd"], bellman=bn["bt_rnd"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Loss_CF_PureBCE"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_cf_bce"], bellman=bn["bt_cf_bce"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Sup_PureLocalBandit"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_bd_phy"], bellman=bn["bt_bd_phy"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Bellman_LegacyRand"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy_rand"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Pricing_Greedy0"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], B_ref=14, C_cap=104,
        pricing_mode="greedy", sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Pricing_Fixed1P"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], B_ref=14, C_cap=104,
        pricing_mode="fixed", fixed_lam=(lam1p, lam1p), sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Pricing_Fixed2P"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], B_ref=14, C_cap=104,
        pricing_mode="fixed", fixed_lam=lam2p, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Pricing_CreditOnly"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_phy"], bellman=bn["bt_phy_cr"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Proto_Old24_1b"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="old", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_old24"], bellman=bn["bt_old24"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Proto_NoRcpt_0b"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="none", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_norcpt"], bellman=bn["bt_norcpt"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    # Zero-routing pure-protocol controls (`Dense8` under 24+1b & 24+0b, isolating pure 9-bit receipt gain!)
    s4["Dense8_Old24_1b"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="old", kind="sender_cand", helper_predict_fn=bn["h_d8"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_d8_old24"], bellman=bn["bt_d8_old24"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    s4["Dense8_NoRcpt_0b"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="none", kind="sender_cand", helper_predict_fn=bn["h_d8"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["s_d8_norcpt"], bellman=bn["bt_d8_norcpt"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    res_out["s4"] = s4

    # ===================== SUITE 5: FL SCARCITY CURVE + 4-ZONE HETEROGENEITY =====================
    s5 = {}
    s5["StdFedAvg_100"] = _ab4(lambda bn: te.eval_closed_loop_v16(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
        slot_caches=_fresh_caches(), sender_model=bn["std_fedavg_100"], bellman=bn["bt_phy"]["B14_C104"],
        B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    for tag in ("100", "50", "25", "10"):
        if tag != "100":
            s5[f"FedPhyMoE_{tag}"] = _ab4(lambda bn, t=tag: te.eval_closed_loop_v16(
                steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
                slot_caches=_fresh_caches(), sender_model=bn[f"fed_phy_{t}"], bellman=bn["bt_phy"]["B14_C104"],
                B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
            s5[f"FedDense24_{tag}"] = _ab4(lambda bn, t=tag: te.eval_closed_loop_v16(
                steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_d24"].predict_raw32,
                slot_caches=_fresh_caches(), sender_model=bn[f"fed_d24_{t}"], bellman=bn["bt_d24"]["B14_C104"],
                B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
        s5[f"LocalPriv_PhyMoE_{tag}"] = _ab4(lambda bn, t=tag: te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_priv_list", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fresh_caches(), sender_model=bn[f"priv_phy_{t}"], bellman=bn["bt_phy"]["B14_C104"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg))
    res_out["s5"] = s5
    return seed_lay, res_out


def _eval_dynamic_layout_worker(args):
    """Run Suite 6 Two-Shock Dynamic Blind Confirmation on ONE dynamic layout (`995000..995015`), 4 seeds!"""
    seed_lay, manifest = args
    torch.set_num_threads(1)
    seeds = manifest["seeds"]; rcfg = manifest["router_cfg"]; slack = float(manifest["dual_prune_slack"])
    bundles = [_load_seed_bundle(s) for s in seeds]
    steps = precompute_steps_v11(block(
        seed_lay, Config(block=200, hetero_latent=True, ext_slack=0.0, switch_slot=90, guard_switch_slot=140)
    ))
    shared_phy = [{} for _ in range(len(steps))]
    def _fc(): return [({}, shared_phy[t], {}) for t in range(len(steps))]

    out = {}
    for w_nm, win in (("shock1_90_140", (90, 140)), ("shock2_140_200", (140, 200))):
        wd = {}
        wd["V16_16+9b_PerSlot"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
            gamma_slot=0.92, decay_mode="per_slot", eval_window=win) for bn in bundles])
        wd["V16_Stationary"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), sender_model=bn["s_phy"], bellman=bn["bt_phy"]["B14_C104"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
            gamma_slot=1.0, decay_mode="per_slot", eval_window=win) for bn in bundles])
        wd["V15_Orig_PerSlot"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), sender_model=bn["s_v15_orig"], bellman=bn["bt_v15_orig"]["B14_C104"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
            gamma_slot=0.92, decay_mode="per_slot", eval_window=win) for bn in bundles])
        wd["Old24+1b_PerSlot"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="old", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), sender_model=bn["s_old24"], bellman=bn["bt_old24"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
            gamma_slot=0.92, decay_mode="per_slot", eval_window=win) for bn in bundles])
        wd["Old24+1b_Stationary"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="old", kind="sender_cand", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), sender_model=bn["s_old24"], bellman=bn["bt_old24"],
            B_ref=14, C_cap=104, sparse_dual_prune=True, dual_prune_slack=slack, router_cfg=rcfg,
            gamma_slot=1.0, decay_mode="per_slot", eval_window=win) for bn in bundles])
        wd["Rule_MultiUE_16+9b_PerSlot"] = _avg_dicts([te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="rule_multiue", helper_predict_fn=bn["h_moe"].predict_raw32,
            slot_caches=_fc(), B_ref=14, C_cap=104, opp_thresh=0.28,
            gamma_slot=0.92, decay_mode="per_slot", eval_window=win) for bn in bundles])
        out[w_nm] = wd
    return seed_lay, out


def main():
    t0 = time.time()
    manifest = json.loads((RES / "frozen_manifest_v16.json").read_text(encoding="utf-8"))
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    print(f"[V16 Step 2] Launching Locked Blind Confirmation on 32 Static ({STATIC_SEEDS[0]}..{STATIC_SEEDS[-1]}) "
          f"+ 16 Dynamic ({DYN_SEEDS[0]}..{DYN_SEEDS[-1]}) using {n_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
        st_res = list(ex_pool.map(_eval_static_layout_worker, [(s, manifest) for s in STATIC_SEEDS]))
    print(f"  Completed 32 Static Blind Layouts in {time.time()-t0:.1f}s.", flush=True)

    t_d = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
        dy_res = list(ex_pool.map(_eval_dynamic_layout_worker, [(s, manifest) for s in DYN_SEEDS]))
    print(f"  Completed 16 Dynamic Blind Layouts in {time.time()-t_d:.1f}s (total {time.time()-t0:.1f}s).", flush=True)

    # Aggregate raw arrays for independent `< 1e-10` verification in `verify_v16.py`!
    raw = {
        "static_seeds": np.array(STATIC_SEEDS, dtype=np.int32),
        "dyn_seeds": np.array(DYN_SEEDS, dtype=np.int32),
    }
    conf = {
        "version": "v16_wcl_physics_moe",
        "static_seeds": [STATIC_SEEDS[0], STATIC_SEEDS[-1]],
        "dyn_seeds": [DYN_SEEDS[0], DYN_SEEDS[-1]],
        "n_static_layouts": len(STATIC_SEEDS),
        "n_dyn_layouts": len(DYN_SEEDS),
        "total_active_ue_slots": int(round(sum(r[1]["s1"]["B14_C104"]["Local_Opt"]["active"] for r in st_res))),
        "local_opt_outage_pct": float(np.mean([r[1]["s1"]["B14_C104"]["Local_Opt"]["outage_pct"] for r in st_res])),
        "suite1_reg2": {},
        "suite2_reg1_matched_wire": {},
        "suite3_helper": {},
        "suite3_helper_tests": {},
        "suite4_b14_ablations": {},
        "suite4_pure_protocol_dense8_tests": {},
        "suite5_fl_scarcity": {},
        "suite5_fl_tests": {},
        "suite5_four_zones": {},
        "suite6_dynamic": {},
        "suite6_dynamic_tests": {},
    }

    # --- SUITE 1 ---
    bks = [f"B{B}_C{C}" for B, C in CELLS]
    for bk in bks:
        mnames = list(st_res[0][1]["s1"][bk].keys())
        m_sum = {}
        for mn in mnames:
            arr_o = np.array([r[1]["s1"][bk][mn]["outage_pct"] for r in st_res], dtype=np.float64)
            raw[f"s1_{bk}_{mn}"] = arr_o
            entry = {
                "outage_pct": float(arr_o.mean()),
                "net_resc_total": float(sum(r[1]["s1"][bk][mn]["net_resc"] for r in st_res)),
                "wire_bits": float(np.mean([r[1]["s1"][bk][mn]["wire_bits"] for r in st_res])),
                "billed_bits": float(np.mean([r[1]["s1"][bk][mn]["billed_bits"] for r in st_res])),
                "ok_pct": float(np.mean([r[1]["s1"][bk][mn]["ok_pct"] for r in st_res])),
                "n_dual_total": float(sum(r[1]["s1"][bk][mn]["n_dual"] for r in st_res)),
                "sender_macs_slot": float(np.mean([r[1]["s1"][bk][mn]["sender_macs_slot"] for r in st_res])),
                "helper_exec_macs_slot": float(np.mean([r[1]["s1"][bk][mn]["helper_exec_macs_slot"] for r in st_res])),
                "helper_forecast_macs_slot": float(np.mean([r[1]["s1"][bk][mn]["helper_forecast_macs_slot"] for r in st_res])),
                "total_macs_slot": float(np.mean([r[1]["s1"][bk][mn]["total_macs_slot"] for r in st_res])),
                "joint_ok_pct": float(np.mean([r[1]["s1"][bk][mn]["joint_ok_pct"] for r in st_res])),
                "donor_p90_pct": float(np.mean([r[1]["s1"][bk][mn]["donor_p90_pct"] for r in st_res])),
                "byst_p90_pct": float(np.mean([r[1]["s1"][bk][mn]["byst_p90_pct"] for r in st_res])),
                "byst_slot_worst_p90_pct": float(np.mean([r[1]["s1"][bk][mn]["byst_slot_worst_p90_pct"] for r in st_res])),
                "byst_gt1_layouts": int(sum(1 for r in st_res if r[1]["s1"][bk][mn]["byst_slot_worst_p90_pct"] > 1.0)),
            }
            m_sum[mn] = entry
        conf["suite1_reg2"][bk] = {"methods": m_sum, "tests": {}}

    comp_s1 = [
        "Rule_V12_24+1b", "Rule_MultiUE_24+1b", "Rule_MultiUE_16+9b",
        "V15_Original_Bandit", "FlatDense13", "Dense8_Pruned",
        "Dense24_Pruned", "EpistMoE_Upgraded_Sparse", "V16_PhyMoE_Full", "V16_PhyMoE_SingleOnly",
    ]
    for ck in comp_s1:
        ps = []
        sts = []
        for bk in bks:
            st = paired_stats(raw[f"s1_{bk}_V16_PhyMoE_Sparse"] - raw[f"s1_{bk}_{ck}"])
            ps.append(st["p_perm"]); sts.append(st)
        for bk, st, ph in zip(bks, sts, holm_adjust(ps)):
            st["p_holm"] = float(ph)
            conf["suite1_reg2"][bk]["tests"][f"V16PhyMoE_minus_{ck}"] = st

    # --- SUITE 2 (Regime I Matched Realized Wire Bits, ZERO extrapolation, WITH synchronized MACs!) ---
    s2_mnames = list(st_res[0][1]["s2"][f"b{REG1_TARGETS[0]:.1f}"].keys())
    for tb in REG1_TARGETS:
        tk = f"b{tb:.1f}"
        entry = {"methods": {}, "tests": {}}
        for mn in s2_mnames:
            arr = np.array([r[1]["s2"][tk][mn][0] for r in st_res], dtype=np.float64)
            arr_m = np.array([r[1]["s2"][tk][mn][1] for r in st_res], dtype=np.float64)
            raw[f"s2_{tk}_{mn}"] = arr
            raw[f"s2_mac_{tk}_{mn}"] = arr_m
            fin = np.isfinite(arr)
            entry["methods"][mn] = {
                "mean_out_pct": float(np.nanmean(arr)) if fin.any() else float("nan"),
                "mean_total_macs_slot": float(np.nanmean(arr_m)) if np.isfinite(arr_m).any() else float("nan"),
                "n_valid": int(fin.sum()),
            }
        ref_arr = raw[f"s2_{tk}_V16_PhyMoE_Sparse"]
        cks = [m for m in s2_mnames if m != "V16_PhyMoE_Sparse"]
        ps, sts = [], []
        for ck in cks:
            st = paired_stats(ref_arr - raw[f"s2_{tk}_{ck}"])
            ps.append(st["p_perm"]); sts.append(st)
        for ck, st, ph in zip(cks, sts, holm_adjust(ps)):
            st["p_holm"] = float(ph)
            entry["tests"][ck] = st
        conf["suite2_reg1_matched_wire"][tk] = entry

    # --- SUITE 3 (Helper Controlled Same-Packet) ---
    hnames = list(st_res[0][1]["s3"].keys())
    for hn in hnames:
        ao = np.array([r[1]["s3"][hn]["outage_pct"] for r in st_res], dtype=np.float64)
        ar = np.array([r[1]["s3"][hn]["net_resc"] for r in st_res], dtype=np.float64)
        raw[f"s3_{hn}_out"] = ao; raw[f"s3_{hn}_resc"] = ar
        conf["suite3_helper"][hn] = {
            "outage_pct": float(ao.mean()),
            "net_resc_per_layout": float(ar.mean()),
            "solves_per_layout": float(np.mean([r[1]["s3"][hn]["solves"] for r in st_res])),
            "helper_macs_event": float(np.mean([r[1]["s3"][hn]["helper_macs_event"] for r in st_res])),
            "helper_total_macs_slot": float(np.mean([r[1]["s3"][hn]["helper_total_macs_slot"] for r in st_res])),
        }
    hcs = [h for h in hnames if h != "Proposed_Helper_MoE"]
    hps, hsts = [], []
    for hc in hcs:
        st_o = paired_stats(raw["s3_Proposed_Helper_MoE_out"] - raw[f"s3_{hc}_out"])
        st_r = paired_stats(raw["s3_Proposed_Helper_MoE_resc"] - raw[f"s3_{hc}_resc"])
        hps.append(st_o["p_perm"]); hsts.append((hc, st_o, st_r))
    for (hc, st_o, st_r), ph in zip(hsts, holm_adjust(hps)):
        st_o["p_holm"] = float(ph)
        conf["suite3_helper_tests"][hc] = {"out_diff": st_o, "resc_diff": st_r}

    # --- SUITE 4 (Unconfounded Ablations at B14_C104) ---
    ref14 = raw["s1_B14_C104_V16_PhyMoE_Sparse"]
    anames = list(st_res[0][1]["s4"].keys())
    aps, asts = [], []
    for an in anames:
        aa = np.array([r[1]["s4"][an]["outage_pct"] for r in st_res], dtype=np.float64)
        raw[f"s4_{an}"] = aa
        st = paired_stats(ref14 - aa)
        aps.append(st["p_perm"]); asts.append((an, aa, st))
    for (an, aa, st), ph in zip(asts, holm_adjust(aps)):
        st["p_holm"] = float(ph)
        conf["suite4_b14_ablations"][an] = {
            "outage_pct": float(aa.mean()),
            "net_resc_total": float(sum(r[1]["s4"][an]["net_resc"] for r in st_res)),
            "wire_bits": float(np.mean([r[1]["s4"][an]["wire_bits"] for r in st_res])),
            "ok_pct": float(np.mean([r[1]["s4"][an]["ok_pct"] for r in st_res])),
            "total_macs_slot": float(np.mean([r[1]["s4"][an]["total_macs_slot"] for r in st_res])),
            "role_hist_total": np.sum([np.asarray(r[1]["s4"][an]["role_hist"], dtype=np.float64) for r in st_res], axis=0).tolist(),
            "V16PhyMoE_minus_x": st,
        }
    # Zero-routing pure-protocol Dense8 paired tests (`Dense8_Pruned [16+9b]` vs `Dense8_Old24_1b` & `Dense8_NoRcpt_0b`)
    d8_ref14 = raw["s1_B14_C104_Dense8_Pruned"]
    d8_pairs = [
        ("Dense8_16+9b_minus_Dense8_Old24_1b", d8_ref14 - raw["s4_Dense8_Old24_1b"]),
        ("Dense8_16+9b_minus_Dense8_NoRcpt_0b", d8_ref14 - raw["s4_Dense8_NoRcpt_0b"]),
    ]
    d8_sts = [(k, paired_stats(d)) for k, d in d8_pairs]
    for (k, st), ph in zip(d8_sts, holm_adjust([x[1]["p_perm"] for x in d8_sts])):
        st["p_holm"] = float(ph)
        conf["suite4_pure_protocol_dense8_tests"][k] = st

    # --- SUITE 5 (FL Scarcity Curve + 4-Zone Heterogeneity) ---
    s5_names = list(st_res[0][1]["s5"].keys())
    for sn in s5_names:
        aa = np.array([r[1]["s5"][sn]["outage_pct"] for r in st_res], dtype=np.float64)
        raw[f"s5_{sn}"] = aa
        conf["suite5_fl_scarcity"][sn] = {
            "outage_pct": float(aa.mean()),
            "net_resc_total": float(sum(r[1]["s5"][sn]["net_resc"] for r in st_res)),
            "total_macs_slot": float(np.mean([r[1]["s5"][sn]["total_macs_slot"] for r in st_res])),
        }
    fl_pairs = [
        ("FedPhyMoE100_vs_LocalPriv100", ref14, raw["s5_LocalPriv_PhyMoE_100"]),
        ("FedPhyMoE100_vs_StdFedAvg100", ref14, raw["s5_StdFedAvg_100"]),
        ("FedPhyMoE50_vs_LocalPriv50", raw["s5_FedPhyMoE_50"], raw["s5_LocalPriv_PhyMoE_50"]),
        ("FedPhyMoE25_vs_LocalPriv25", raw["s5_FedPhyMoE_25"], raw["s5_LocalPriv_PhyMoE_25"]),
        ("FedPhyMoE10_vs_LocalPriv10", raw["s5_FedPhyMoE_10"], raw["s5_LocalPriv_PhyMoE_10"]),
    ]
    fps, fsts = [], []
    for k_p, av, bv in fl_pairs:
        st = paired_stats(av - bv); fps.append(st["p_perm"]); fsts.append((k_p, st))
    for (k_p, st), ph in zip(fsts, holm_adjust(fps)):
        st["p_holm"] = float(ph)
        conf["suite5_fl_tests"][k_p] = st

    # 4-Physical-Zone Specialization & FL Heterogeneity Matrix!
    z_role_sum = np.sum([np.asarray(r[1]["s1"]["B14_C104"]["V16_PhyMoE_Sparse"]["role_by_zone"], dtype=np.float64) for r in st_res], axis=0)
    z_role_pct = (100.0 * z_role_sum / np.maximum(1.0, z_role_sum.sum(axis=1, keepdims=True))).tolist()
    z_summary = {}
    for z_i in range(4):
        zn = ZONE_NAMES[z_i]
        z_summary[zn] = {
            "expert_activation_pct": [round(v, 2) for v in z_role_pct[z_i]],
            "Local_Opt_out_pct": float(np.mean([r[1]["s1"]["B14_C104"]["Local_Opt"]["zone_outage_pct"][z_i] for r in st_res])),
            "Rule_MultiUE_16+9b_out_pct": float(np.mean([r[1]["s1"]["B14_C104"]["Rule_MultiUE_16+9b"]["zone_outage_pct"][z_i] for r in st_res])),
            "Dense8_Pruned_out_pct": float(np.mean([r[1]["s1"]["B14_C104"]["Dense8_Pruned"]["zone_outage_pct"][z_i] for r in st_res])),
            "LocalPriv_10_out_pct": float(np.mean([r[1]["s5"]["LocalPriv_PhyMoE_10"]["zone_outage_pct"][z_i] for r in st_res])),
            "FedPhyMoE_10_out_pct": float(np.mean([r[1]["s5"]["FedPhyMoE_10"]["zone_outage_pct"][z_i] for r in st_res])),
            "LocalPriv_100_out_pct": float(np.mean([r[1]["s5"]["LocalPriv_PhyMoE_100"]["zone_outage_pct"][z_i] for r in st_res])),
            "V16_PhyMoE_Sparse_out_pct": float(np.mean([r[1]["s1"]["B14_C104"]["V16_PhyMoE_Sparse"]["zone_outage_pct"][z_i] for r in st_res])),
            "V16_PhyMoE_Sparse_net_resc": float(sum(r[1]["s1"]["B14_C104"]["V16_PhyMoE_Sparse"]["zone_net_resc"][z_i] for r in st_res)),
        }
    conf["suite5_four_zones"] = z_summary

    # --- SUITE 6 (Two-Shock Dynamic Blind Confirmation) ---
    d_tests = []
    for w_nm in ("shock1_90_140", "shock2_140_200"):
        mnames = list(dy_res[0][1][w_nm].keys())
        conf["suite6_dynamic"][w_nm] = {}
        for mn in mnames:
            aa = np.array([r[1][w_nm][mn]["outage_pct"] for r in dy_res], dtype=np.float64)
            raw[f"s6_{w_nm}_{mn}"] = aa
            conf["suite6_dynamic"][w_nm][mn] = {
                "outage_pct": float(aa.mean()),
                "wire_bits": float(np.mean([r[1][w_nm][mn]["wire_bits"] for r in dy_res])),
                "ok_pct": float(np.mean([r[1][w_nm][mn]["ok_pct"] for r in dy_res])),
            }
        ref_d = raw[f"s6_{w_nm}_V16_16+9b_PerSlot"]
        for ck in [m for m in mnames if m != "V16_16+9b_PerSlot"]:
            st = paired_stats(ref_d - raw[f"s6_{w_nm}_{ck}"])
            d_tests.append((f"{w_nm}_V16PerSlot_minus_{ck}", st))
    for (kt, st), ph in zip(d_tests, holm_adjust([x[1]["p_perm"] for x in d_tests])):
        st["p_holm"] = float(ph)
        conf["suite6_dynamic_tests"][kt] = st

    np.savez_compressed(RES / "confirm_raw_v16.npz", **raw)
    (RES / "confirmation_results_v16.json").write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8")

    # Print crisp executive summary!
    print("\n=== V16 LOCKED BLIND CONFIRMATION COMPLETE (32 Static 985000..985031 + 16 Dynamic 995000..995015) ===", flush=True)
    print(f"Active UE-Slots: {conf['total_active_ue_slots']}, Local_Opt Outage: {conf['local_opt_outage_pct']:.4f}%", flush=True)
    print("\n--- Suite 1: B14_C104 Core Table ---")
    for mn, mv in conf["suite1_reg2"]["B14_C104"]["methods"].items():
        print(f"  {mn:26s}: out={mv['outage_pct']:.4f}%  resc={mv['net_resc_total']:6.1f}  wire={mv['wire_bits']:5.2f}b  "
              f"ok={mv['ok_pct']:5.1f}%  totMACs/TRP-slot={mv['total_macs_slot']:6.1f} "
              f"(S={mv['sender_macs_slot']:.0f}+He={mv['helper_exec_macs_slot']:.0f}+Hf={mv['helper_forecast_macs_slot']:.0f})", flush=True)
    print("\n--- Suite 2: Regime I Matched Realized Wire Bits (ZERO Extrapolation) ---")
    for tk, e in conf["suite2_reg1_matched_wire"].items():
        print(f"  {tk}: V16={e['methods']['V16_PhyMoE_Sparse']['mean_out_pct']:.4f}% vs Rule_MultiUE={e['methods']['Rule_MultiUE_16+9b']['mean_out_pct']:.4f}% "
              f"(diff={e['tests']['Rule_MultiUE_16+9b']['mean']:+.4f} pp, p_holm={e['tests']['Rule_MultiUE_16+9b']['p_holm']:.5f}, n={e['tests']['Rule_MultiUE_16+9b']['n_layouts']}), "
              f"vs Dense8_Pr={e['tests']['Dense8_Pruned']['mean']:+.4f} pp (p_holm={e['tests']['Dense8_Pruned']['p_holm']:.5f})", flush=True)
    print(f"\n[DONE] Saved confirmation_results_v16.json & confirm_raw_v16.npz in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
