"""Step 2: True One-Shot Locked Blind Confirmation Suite (`step2_confirm_blind_v15.py`).

Evaluates frozen 4-seed checkpoints (`results/checkpoints_v15_frozen/`) & frozen dev manifest ONCE on brand-new,
strictly disjoint blind pools:
  - 32 Primary Static Blind Layouts:  980000..980031 (160 slots, steady [40, 160), ~240,000 active UE-slots)
  - 16 Two-Shock Dynamic Blind Layouts: 990000..990015 (200 slots, Shock 1 @ t=90, Shock 2 @ t=140)
Outputs:
  - `results/confirm_raw_v15.npz`         (every per-layout paired array for independent pure-NumPy audit)
  - `results/confirmation_results_v15.json` (all 6 publication tables, 4-seed means/SDs, 95% CIs, p_perm & p_holm)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from phy_world_v15 import Config, block, L, K, R, sq
from rules_v15 import precompute_steps_v11, run_rule_v11, new_metrics_acc, record_slot_v11
from adapter_budget_v15 import LocalBellmanTable, PerTRPBudgetTracker
from protocol_v15 import (
    COST13, EndpointV15, extract_sender_obs_v15, execute_slot_v15,
    decode_act13_to_v15,
)
from models_v15 import HelperResponseNet, SenderCandidateNet, SelfEarlyExitSetDense, FlatDense13
from train_eval_v15 import eval_closed_loop_v15, interp_strict_v15
from stats_v15 import paired_stats, holm_adjust

RES_DIR = ROOT / "results"
CKPT_DIR = RES_DIR / "checkpoints_v15_frozen"
SEEDS_4 = [1011, 2022, 3033, 4044]
BLIND_STATIC_32 = list(range(980000, 980032))
BLIND_DYN_16 = list(range(990000, 990016))
CELLS_6 = ((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104))
REG1_TARGETS = (6.0, 8.0, 10.0)


def _load_seed_models(seed: int):
    hp = torch.load(CKPT_DIR / f"helper_seed{seed}.pt", weights_only=False)
    sp = torch.load(CKPT_DIR / f"sender_seed{seed}.pt", weights_only=False)

    def _h(k, ne, hw):
        m = HelperResponseNet(ne, hw); m.load_state_dict(hp[k]); return m.eval()
    def _s(sd, ne, hw):
        m = SenderCandidateNet(ne, hw); m.load_state_dict(sd); return m.eval()

    out = {
        "h_moe": _h("h_moe", 3, 8), "h_d8": _h("h_d8", 1, 8), "h_d24": _h("h_d24", 1, 24),
        "s_moe": _s(sp["s_moe"], 3, 8), "s_sd8": _s(sp["s_sd8"], 1, 8), "s_sd24": _s(sp["s_sd24"], 1, 24),
        "s_old24": _s(sp["s_old24"], 1, 16), "s_norcpt": _s(sp["s_norcpt"], 1, 16),
        "s_stdavg": _s(sp["s_stdavg"], 3, 8),
        "s_priv100": [_s(d, 3, 8) for d in sp["s_priv100"]],
        "s_flat": FlatDense13(12, 10),
        "scarcity": {},
        "bellman": sp["bellman"],
    }
    out["s_flat"].load_state_dict(sp["s_flat"]); out["s_flat"].eval()
    ee = SelfEarlyExitSetDense(out["s_sd24"], h_lite=3)
    ee.screener.load_state_dict(sp["s_ee_screener"]); out["s_ee"] = ee.eval()

    for ft in ("10", "25", "50"):
        out["scarcity"][f"fed_moe_{ft}"] = _s(sp["scarcity"][f"fed_moe_{ft}"], 3, 8)
        out["scarcity"][f"fed_sd24_{ft}"] = _s(sp["scarcity"][f"fed_sd24_{ft}"], 1, 24)
        out["scarcity"][f"priv_moe_{ft}"] = [_s(d, 3, 8) for d in sp["scarcity"][f"priv_moe_{ft}"]]
    return out


def _eval_helper_same_packet(steps, s_moe: SenderCandidateNet, bt14: LocalBellmanTable, h_models: dict, shared_phy: list):
    """Suite 3: Controlled same-incoming-packet Helper-side comparison (identical 16-bit requests across all helpers!)."""
    # Generate frozen incoming 16-bit request trajectory using cold prior (identical bytes for every helper!)
    ep_gen = EndpointV15(rcpt_mode="ack1")
    bud_gen = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)
    req_seq = []
    for t, (ls, tr, _) in enumerate(steps):
        bud_gen.start_slot(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v15(ls, ep_gen, t, "old")
        hb = bud_gen.load_bins(); bud_gen.update_load(m[:, 1:].any(axis=1))
        m[bud_gen.credit < 25, 1:] = False; m[:, COST13 == 2] &= (bud_gen.credit[:, None] >= 50)
        c1 = np.zeros(L, dtype=np.float32); c2 = np.zeros(L, dtype=np.float32)
        for a_i in range(L): c1[a_i], c2[a_i] = bt14.marginal_costs(int(bud_gen.credit[a_i]), int(hb[a_i]))
        acts, _, _ = s_moe.decide_slot(u, e, ce, m, c1, c2)
        sub, _, _, _, _ = decode_act13_to_v15(acts, cu, nu, m)
        bud_gen.charge(sub)
        req_seq.append((acts, cu, nu, m))

    res_h = {}
    specs = [
        ("Legacy_5Step", None, True, None),
        ("Dev4Grid_Rule", None, False, (0, 2, 4, 7)),
        ("Helper_Dense8", lambda r32: h_models["h_d8"].predict_raw32(r32), False, None),
        ("Helper_Dense24", lambda r32: h_models["h_d24"].predict_raw32(r32), False, None),
        ("Helper_MoE", lambda r32: h_models["h_moe"].predict_raw32(r32), False, None),
        ("Helper_MoE_Misrouted", lambda r32: h_models["h_moe"].predict_raw32(r32, misroute_shift=1), False, None),
    ]
    for name, fn, leg, fg4 in specs:
        ep_dum = EndpointV15(rcpt_mode="none")
        acc = new_metrics_acc()
        h_st = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0}
        for t, (ls, tr, se_loc) in enumerate(steps):
            acts, cu, nu, m = req_seq[t]
            in_w = (t >= 40)
            res, sub7, _, _ = execute_slot_v15(
                ls, tr, t, acts, cu, nu, m, ep_dum, "old", fn, ({}, shared_phy[t], {}),
                helper_stats=(h_st if in_w else None), use_legacy_5step=leg, fixed_4grid=fg4,
            )
            if in_w:
                record_slot_v11(ls, res, se_loc, tr, sub7, 1, t, 40, acc, budget=None)
        res_h[name] = {
            "outage_pct": 100.0 * (acc["base_fail"] - acc["rescued"] + acc["new_out"]) / max(1, acc["active"]),
            "net_resc": int(acc["rescued"] - acc["new_out"]),
            "solves": int(h_st["solves"]),
            "macs_event": float(h_st["helper_macs"]) / max(1, h_st["single_events"]),
            "joint_ok_pct": 100.0 * acc["joint_ok_slots"] / max(1, acc["steady_slots"]),
        }
    return res_h


def _eval_static_layout_worker(args):
    seed_lay, manifest = args
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(seed_lay, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    loaded = {s: _load_seed_models(s) for s in SEEDS_4}
    fp1 = float(manifest["best_fixed_price_1p"])
    fp2 = tuple(manifest["best_fixed_price_2p"])
    tau_ee = float(manifest["best_tau_ee"])
    slack = float(manifest["best_dual_prune_slack"])

    # Per-slot cache pools sharing ONE 100% lossless physical LP/projector cache across all methods & seeds!
    shared_phy = [{} for _ in range(len(steps))]
    def _mkc(): return [({}, shared_phy[t_i], {}) for t_i in range(len(steps))]
    c_hmoe = {s: _mkc() for s in SEEDS_4}
    c_hd8 = {s: _mkc() for s in SEEDS_4}
    c_hd24 = {s: _mkc() for s in SEEDS_4}
    c_rule = [{} for _ in range(len(steps))]

    def _avg4(fn_per_seed):
        rs = [fn_per_seed(s) for s in SEEDS_4]
        out_m = {}
        for k in rs[0]:
            if isinstance(rs[0][k], list):
                out_m[k] = np.mean([r[k] for r in rs], axis=0).tolist()
            else:
                out_m[k] = float(np.mean([r[k] for r in rs]))
        out_m["fold_outs"] = [float(r["outage_pct"]) for r in rs]
        return out_m

    res = {"seed": seed_lay, "suite1": {}, "suite2_reg1": {}, "suite3_helper": {}, "suite4_abl": {}, "suite5_fl": {}}

    # Baseline Local_Opt (0 bit)
    loc_fail = 0; loc_act = 0
    for t in range(40, len(steps)):
        _, tr, se_l = steps[t]
        on = tr.ids >= 0
        loc_act += int(on.sum()); loc_fail += int((on & (se_l < R)).sum())
    res["local_opt_outage_pct"] = 100.0 * loc_fail / max(1, loc_act)
    res["active_ue_slots"] = loc_act

    # ---------------- SUITE 1: 6-CELL MULTI-BUDGET FRONTIER ----------------
    for B, C in CELLS_6:
        bk = f"B{B}_C{C}"
        cell = {}
        # V12 pre-committed rule (Single_378 for tight/med, Adapt_010 for B26)
        r_v12 = run_rule_v11(
            steps, opp_thresh=(0.10 if B >= 26 else 0.3784), single_only=(B < 26),
            rcpt_mode="ack1", refill_B=B, cap_C=C, steady_start=40, act_cache=c_rule,
        )
        cell["Rule_V12_24+1b"] = {
            "outage_pct": r_v12["outage_pct"], "net_resc": float(r_v12["rescued"] - r_v12["new_out"]),
            "billed_bits": r_v12["bits_per_trp_slot"], "wire_bits": r_v12["actual_bh_bits_slot"],
            "ok_pct": r_v12["ok_pct"],
            "sender_macs_feas": 0.0, "helper_macs_event": 0.0, "helper_solves": 0.0,
            "joint_ok_pct": r_v12["joint_prot_pct"], "byst_p90_pct": r_v12["byst_pool_p90_pct"],
            "byst_slot_worst_p90_pct": r_v12["byst_slot_p90_pct"], "donor_p90_pct": r_v12["donor_pool_p90_pct"],
            "req_ord_p90_pct": 0.0,
        }
        cell["Rule_MultiUE_24+1b"] = eval_closed_loop_v15(
            steps, proto_mode="old", kind="rule_multiue", helper_predict_fn=loaded[1011]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[1011], B_ref=B, C_cap=C, opp_thresh=(0.20 if B >= 26 else 0.28), single_only=(B < 20),
        )
        cell["Rule_MultiUE_16+9b"] = eval_closed_loop_v15(
            steps, proto_mode="new", kind="rule_multiue", helper_predict_fn=loaded[1011]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[1011], B_ref=B, C_cap=C, opp_thresh=(0.20 if B >= 26 else 0.28), single_only=(B < 20),
        )
        cell["Old24+1b_FairBandit"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="old", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[s], sender_model=loaded[s]["s_old24"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["old24"][bk]), B_ref=B, C_cap=C,
        ))
        cell["FlatDense13"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_flat", helper_predict_fn=loaded[s]["h_d24"].predict_raw32,
            slot_caches=c_hd24[s], sender_model=loaded[s]["s_flat"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["flat"][bk]), B_ref=B, C_cap=C,
        ))
        cell["Dual_SetDense8"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_d8"].predict_raw32,
            slot_caches=c_hd8[s], sender_model=loaded[s]["s_sd8"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["sd8"][bk]), B_ref=B, C_cap=C,
        ))
        cell["Dual_SetDense24"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_d24"].predict_raw32,
            slot_caches=c_hd24[s], sender_model=loaded[s]["s_sd24"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["sd24"][bk]), B_ref=B, C_cap=C,
        ))
        cell["Dual_SetDense24_SelfEE"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_ee", helper_predict_fn=loaded[s]["h_d24"].predict_raw32,
            slot_caches=c_hd24[s], sender_model=loaded[s]["s_ee"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["sd24"][bk]), B_ref=B, C_cap=C, tau_ee=tau_ee,
        ))
        cell["Proposed_V15_DualMoE"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"][bk]), B_ref=B, C_cap=C, sparse_dual_prune=False,
        ))
        cell["Proposed_V15_DualMoE_Sparse"] = _avg4(lambda s: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"][bk]), B_ref=B, C_cap=C,
            sparse_dual_prune=True, dual_prune_slack=slack,
        ))
        if bk in ("B14_C104", "B26_C104"):
            cell["V15_MoE_SingleOnly"] = _avg4(lambda s: eval_closed_loop_v15(
                steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
                slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
                bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe_s"][bk]), B_ref=B, C_cap=C, single_only=True,
            ))
        res["suite1"][bk] = cell

    # ---------------- SUITE 2: REGIME I STRICT-RANGE MATCHED WIRE BITS (6.0, 8.0, 10.0) ----------------
    # Sweep operating points strictly on this layout to build exact realized wire-bit curves!
    reg1_curves = {}
    # Rule_V12 curve across B in (6, 10, 14, 20, 26)
    xs, ys = [], []
    for B_s, ot_s, so_s in [(8, 0.55, True), (10, 0.38, True), (14, 0.3784, True), (18, 0.20, True), (24, 0.10, False)]:
        rr = run_rule_v11(steps, opp_thresh=ot_s, single_only=so_s, rcpt_mode="ack1", refill_B=B_s, cap_C=104, steady_start=40, act_cache=c_rule)
        xs.append(rr["actual_bh_bits_slot"]); ys.append(rr["outage_pct"])
    reg1_curves["Rule_V12_24+1b"] = (xs, ys)

    xs, ys = [], []
    for B_s, ot_s, so_s in [(8, 0.50, True), (12, 0.35, True), (14, 0.28, True), (18, 0.18, False), (26, 0.12, False)]:
        rr = eval_closed_loop_v15(steps, proto_mode="new", kind="rule_multiue", helper_predict_fn=loaded[1011]["h_moe"].predict_raw32, slot_caches=c_hmoe[1011], B_ref=B_s, C_cap=104, opp_thresh=ot_s, single_only=so_s)
        xs.append(rr["wire_bits"]); ys.append(rr["outage_pct"])
    reg1_curves["Rule_MultiUE_16+9b"] = (xs, ys)

    for m_key in ("Old24+1b_FairBandit", "FlatDense13", "Dual_SetDense24", "Proposed_V15_DualMoE", "Proposed_V15_DualMoE_Sparse"):
        bks_ord = ["B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"]
        reg1_curves[m_key] = ([res["suite1"][bk][m_key]["wire_bits"] for bk in bks_ord],
                              [res["suite1"][bk][m_key]["outage_pct"] for bk in bks_ord])

    for tb in REG1_TARGETS:
        res["suite2_reg1"][f"b{tb}"] = {mk: interp_strict_v15(np.array(xv), np.array(yv), tb) for mk, (xv, yv) in reg1_curves.items()}

    # ---------------- SUITE 3: HELPER-SIDE CONTROLLED SAME-PACKET (4 SEEDS) ----------------
    hs_runs = [_eval_helper_same_packet(steps, loaded[s]["s_moe"], LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]), loaded[s], shared_phy) for s in SEEDS_4]
    for hn in hs_runs[0]:
        res["suite3_helper"][hn] = {k: float(np.mean([r[hn][k] for r in hs_runs])) for k in hs_runs[0][hn]}

    # ---------------- SUITE 4: SENDER EXPERT, PRICING & PROTOCOL ABLATIONS @ B14_C104 ----------------
    abl = {}
    abl["DropRole0_Unprobed"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]), drop_role=0,
    ))
    abl["DropRole1_Constrained"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]), drop_role=1,
    ))
    abl["DropRole2_Capable"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]), drop_role=2,
    ))
    abl["Pricing_Greedy0"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"], pricing_mode="greedy",
    ))
    abl["Pricing_Fixed1P"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"], pricing_mode="fixed", fixed_lam=(fp1, fp1),
    ))
    abl["Pricing_Fixed2P"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"], pricing_mode="fixed", fixed_lam=fp2,
    ))
    abl["Pricing_CreditOnly_Pooled"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_moe"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe_co"]["B14_C104"]),
    ))
    abl["Proto_NoRcpt_0b_u24"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="none", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_norcpt"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["norcpt"]["B14_C104"]),
    ))
    res["suite4_abl"] = abl

    # ---------------- SUITE 5: PURE-LOCAL BANDIT FL DATA-SCARCITY CURVE (10%, 25%, 50%, 100%) ----------------
    fl = {}
    fl["FL_StdFedAvg_100"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_stdavg"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]),
    ))
    fl["LocalPriv_MoE_100"] = _avg4(lambda s: eval_closed_loop_v15(
        steps, proto_mode="new", kind="sender_priv_list", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
        slot_caches=c_hmoe[s], sender_model=loaded[s]["s_priv100"],
        bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]),
    ))
    for ft in ("10", "25", "50"):
        fl[f"FedMoE_{ft}"] = _avg4(lambda s, f=ft: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[s], sender_model=loaded[s]["scarcity"][f"fed_moe_{f}"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]),
        ))
        fl[f"FedSetDense24_{ft}"] = _avg4(lambda s, f=ft: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=loaded[s]["h_d24"].predict_raw32,
            slot_caches=c_hd24[s], sender_model=loaded[s]["scarcity"][f"fed_sd24_{f}"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["sd24"]["B14_C104"]),
        ))
        fl[f"LocalPriv_MoE_{ft}"] = _avg4(lambda s, f=ft: eval_closed_loop_v15(
            steps, proto_mode="new", kind="sender_priv_list", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
            slot_caches=c_hmoe[s], sender_model=loaded[s]["scarcity"][f"priv_moe_{f}"],
            bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"]["moe"]["B14_C104"]),
        ))
    res["suite5_fl"] = fl
    return res


def _eval_dynamic_layout_worker(seed_lay: int):
    """Suite 6: 16-Layout Two-Shock Dynamic Blind Confirmation (990000..990015, Shock 1 @ t=90, Shock 2 @ t=140)."""
    torch.set_num_threads(1)
    cfg = Config(block=200, hetero_latent=True, ext_slack=0.0, switch_slot=90, guard_switch_slot=140)
    steps = precompute_steps_v11(block(seed_lay, cfg))
    loaded = {s: _load_seed_models(s) for s in SEEDS_4}
    shared_phy = [{} for _ in range(len(steps))]
    c_m = {s: [({}, shared_phy[t_i], {}) for t_i in range(len(steps))] for s in SEEDS_4}
    out = {"seed": seed_lay, "shock1": {}, "shock2": {}}

    for sh_name, win in [("shock1", (90, 140)), ("shock2", (140, 200))]:
        r_rule = eval_closed_loop_v15(
            steps, proto_mode="old", kind="rule_multiue", helper_predict_fn=loaded[1011]["h_moe"].predict_raw32,
            slot_caches=c_m[1011], opp_thresh=0.28, single_only=True, gamma_slot=0.80, eval_window=win,
        )
        out[sh_name]["Rule_MultiUE_24+1b_PerSlot"] = r_rule["outage_pct"]
        for tag, proto, gam, sk in [
            ("Old24+1b_Stationary", "old", 1.0, "s_old24"),
            ("Old24+1b_PerSlot", "old", 0.80, "s_old24"),
            ("V15_16+9b_Stationary", "new", 1.0, "s_moe"),
            ("V15_16+9b_PerSlot", "new", 0.80, "s_moe"),
        ]:
            bk_k = "old24" if sk == "s_old24" else "moe"
            vals = [eval_closed_loop_v15(
                steps, proto_mode=proto, kind="sender_cand", helper_predict_fn=loaded[s]["h_moe"].predict_raw32,
                slot_caches=c_m[s], sender_model=loaded[s][sk],
                bellman=LocalBellmanTable.from_dict(loaded[s]["bellman"][bk_k]["B14_C104"]),
                gamma_slot=gam, eval_window=win,
            )["outage_pct"] for s in SEEDS_4]
            out[sh_name][tag] = float(np.mean(vals))
    return out


def main():
    t0 = time.time()
    manifest = json.loads((RES_DIR / "frozen_manifest_v15.json").read_text(encoding="utf-8"))
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    print(f"[Step 2A] Running ONE-SHOT LOCKED BLIND CONFIRMATION on 32 static layouts 980000..980031 ({workers} workers)...", flush=True)
    srows = []
    with mp.Pool(workers) as pool:
        for idx_done, r_one in enumerate(pool.imap_unordered(_eval_static_layout_worker, [(sd, manifest) for sd in BLIND_STATIC_32])):
            srows.append(r_one)
            if (idx_done + 1) % 4 == 0 or (idx_done + 1) == 32:
                print(f"  [Static {idx_done+1:2d}/32] elapsed={time.time()-t0:.1f}s (latest seed={r_one['seed']})", flush=True)
    srows.sort(key=lambda r: r["seed"])
    print(f"  Static 32-layout blind confirmation finished in {time.time()-t0:.1f}s!", flush=True)

    t1 = time.time()
    print(f"[Step 2B] Running ONE-SHOT TWO-SHOCK DYNAMIC CONFIRMATION on 16 layouts 990000..990015 ({workers} workers)...", flush=True)
    drows = []
    with mp.Pool(workers) as pool:
        for idx_done, r_one in enumerate(pool.imap_unordered(_eval_dynamic_layout_worker, BLIND_DYN_16)):
            drows.append(r_one)
    drows.sort(key=lambda r: r["seed"])
    print(f"  Dynamic 16-layout blind confirmation finished in {time.time()-t1:.1f}s!", flush=True)

    # ===================== AGGREGATE, SAVE RAW NPZ & COMPUTE ALL HOLM-ADJUSTED STATS =====================
    raw_npz = {
        "static_seeds": np.array(BLIND_STATIC_32, dtype=np.int32),
        "dyn_seeds": np.array(BLIND_DYN_16, dtype=np.int32),
        "local_opt_outage": np.array([r["local_opt_outage_pct"] for r in srows], dtype=np.float64),
    }
    conf = {
        "version": "v15_wcl_final",
        "blind_static_seeds": [BLIND_STATIC_32[0], BLIND_STATIC_32[-1]],
        "blind_dyn_seeds": [BLIND_DYN_16[0], BLIND_DYN_16[-1]],
        "total_active_ue_slots_32": int(sum(r["active_ue_slots"] for r in srows)),
        "local_opt_outage_pct": float(np.mean([r["local_opt_outage_pct"] for r in srows])),
        "suite1_reg2": {},
        "suite2_reg1_matched_wire": {},
        "suite3_helper_same_pkt": {},
        "suite4_b14_ablations": {},
        "suite5_fl_scarcity": {},
        "suite6_dynamic_2shock": {},
    }

    # Suite 1 summary + Holm across 6 policer cells (vs Rule_V12 & vs Rule_MultiUE_16+9b & vs FlatDense13)
    bks = [f"B{B}_C{C}" for B, C in CELLS_6]
    for bk in bks:
        mnames = list(srows[0]["suite1"][bk].keys())
        msum = {}
        for mn in mnames:
            ov = np.array([r["suite1"][bk][mn]["outage_pct"] for r in srows], dtype=np.float64)
            raw_npz[f"s1_{bk}_{mn}"] = ov
            fold_sd = float(np.std(np.mean([r["suite1"][bk][mn]["fold_outs"] for r in srows], axis=0))) if "fold_outs" in srows[0]["suite1"][bk][mn] else 0.0
            msum[mn] = {
                "outage_pct": float(ov.mean()),
                "fold_sd": fold_sd,
                "net_resc_sum32": float(np.sum([r["suite1"][bk][mn]["net_resc"] for r in srows])),
                "billed_bits": float(np.mean([r["suite1"][bk][mn]["billed_bits"] for r in srows])),
                "wire_bits": float(np.mean([r["suite1"][bk][mn]["wire_bits"] for r in srows])),
                "ok_pct": float(np.mean([r["suite1"][bk][mn]["ok_pct"] for r in srows])),
                "sender_macs_feas": float(np.mean([r["suite1"][bk][mn]["sender_macs_feas"] for r in srows])),
                "helper_macs_event": float(np.mean([r["suite1"][bk][mn]["helper_macs_event"] for r in srows])),
                "helper_solves_mean": float(np.mean([r["suite1"][bk][mn]["helper_solves"] for r in srows])),
                "joint_ok_pct": float(np.mean([r["suite1"][bk][mn]["joint_ok_pct"] for r in srows])),
                "byst_p90_pct": float(np.mean([r["suite1"][bk][mn]["byst_p90_pct"] for r in srows])),
            }
            if "byst_slot_worst_p90_pct" in srows[0]["suite1"][bk][mn]:
                bw = np.array([r["suite1"][bk][mn]["byst_slot_worst_p90_pct"] for r in srows])
                msum[mn]["byst_slot_worst_p90_mean"] = float(bw.mean())
                msum[mn]["byst_over_1pct_layouts"] = int((bw > 1.0).sum())
                msum[mn]["donor_p90_pct"] = float(np.mean([r["suite1"][bk][mn]["donor_p90_pct"] for r in srows]))
                msum[mn]["req_ord_p90_pct"] = float(np.mean([r["suite1"][bk][mn]["req_ord_p90_pct"] for r in srows]))
        conf["suite1_reg2"][bk] = {"methods": msum, "tests": {}}

    for comp_k in ("Rule_V12_24+1b", "Rule_MultiUE_24+1b", "Rule_MultiUE_16+9b", "Old24+1b_FairBandit", "FlatDense13", "Dual_SetDense8", "Dual_SetDense24", "Dual_SetDense24_SelfEE"):
        ps = []
        sts = {}
        for bk in bks:
            st = paired_stats(raw_npz[f"s1_{bk}_Proposed_V15_DualMoE"] - raw_npz[f"s1_{bk}_{comp_k}"])
            sts[bk] = st; ps.append(st["p_perm"])
        for bk, ph in zip(bks, holm_adjust(ps)):
            sts[bk]["p_holm"] = float(ph)
            conf["suite1_reg2"][bk]["tests"][f"DualMoE_minus_{comp_k}"] = sts[bk]

    # Sparse vs Full DualMoE & SingleOnly vs Dual
    for bk in bks:
        conf["suite1_reg2"][bk]["tests"]["Sparse_minus_Full"] = paired_stats(
            raw_npz[f"s1_{bk}_Proposed_V15_DualMoE_Sparse"] - raw_npz[f"s1_{bk}_Proposed_V15_DualMoE"]
        )
    for bk in ("B14_C104", "B26_C104"):
        conf["suite1_reg2"][bk]["tests"]["DualMoE_minus_SingleOnly"] = paired_stats(
            raw_npz[f"s1_{bk}_Proposed_V15_DualMoE"] - raw_npz[f"s1_{bk}_V15_MoE_SingleOnly"]
        )

    # Suite 2: Strict-range matched realized wire bits
    r1_comps = ["Rule_V12_24+1b", "Rule_MultiUE_16+9b", "Old24+1b_FairBandit", "FlatDense13", "Dual_SetDense24"]
    for tb in REG1_TARGETS:
        tk = f"b{tb}"
        ref_v = np.array([r["suite2_reg1"][tk]["Proposed_V15_DualMoE"] for r in srows], dtype=np.float64)
        raw_npz[f"s2_{tk}_Proposed_V15_DualMoE"] = ref_v
        entry = {"Proposed_V15_DualMoE_mean": float(np.nanmean(ref_v)), "tests": {}}
        ps = []
        for ck in r1_comps:
            cv = np.array([r["suite2_reg1"][tk][ck] for r in srows], dtype=np.float64)
            raw_npz[f"s2_{tk}_{ck}"] = cv
            st = paired_stats(ref_v - cv)
            entry["tests"][ck] = st; ps.append(st["p_perm"])
        for ck, ph in zip(r1_comps, holm_adjust(ps)):
            entry["tests"][ck]["p_holm"] = float(ph)
        conf["suite2_reg1_matched_wire"][tk] = entry

    # Suite 3: Helper-side same-packet benchmark
    h_names = list(srows[0]["suite3_helper"].keys())
    for hn in h_names:
        ov = np.array([r["suite3_helper"][hn]["outage_pct"] for r in srows], dtype=np.float64)
        nr = np.array([r["suite3_helper"][hn]["net_resc"] for r in srows], dtype=np.float64)
        sl = np.array([r["suite3_helper"][hn]["solves"] for r in srows], dtype=np.float64)
        raw_npz[f"s3_{hn}_out"] = ov; raw_npz[f"s3_{hn}_resc"] = nr; raw_npz[f"s3_{hn}_solves"] = sl
        conf["suite3_helper_same_pkt"][hn] = {
            "outage_pct": float(ov.mean()),
            "net_resc_per_layout": float(nr.mean()),
            "net_resc_sum32": float(nr.sum()),
            "solves_per_layout": float(sl.mean()),
            "macs_event": float(np.mean([r["suite3_helper"][hn]["macs_event"] for r in srows])),
            "joint_ok_pct": float(np.mean([r["suite3_helper"][hn]["joint_ok_pct"] for r in srows])),
        }
    h_comps = [k for k in h_names if k != "Helper_MoE"]
    hps = []
    conf["suite3_helper_tests"] = {}
    for hc in h_comps:
        st = paired_stats(raw_npz["s3_Helper_MoE_out"] - raw_npz[f"s3_{hc}_out"])
        st_r = paired_stats(raw_npz["s3_Helper_MoE_resc"] - raw_npz[f"s3_{hc}_resc"])
        conf["suite3_helper_tests"][hc] = {"out_diff": st, "resc_diff": st_r}
        hps.append(st["p_perm"])
    for hc, ph in zip(h_comps, holm_adjust(hps)):
        conf["suite3_helper_tests"][hc]["out_diff"]["p_holm"] = float(ph)

    # Suite 4: Sender Expert, Pricing & Protocol Ablations @ B14_C104
    ref14 = raw_npz["s1_B14_C104_Proposed_V15_DualMoE"]
    a_names = list(srows[0]["suite4_abl"].keys())
    aps = []
    for an in a_names:
        ov = np.array([r["suite4_abl"][an]["outage_pct"] for r in srows], dtype=np.float64)
        raw_npz[f"s4_{an}"] = ov
        st = paired_stats(ref14 - ov)
        conf["suite4_b14_ablations"][an] = {
            "outage_pct": float(ov.mean()),
            "net_resc_sum32": float(np.sum([r["suite4_abl"][an]["net_resc"] for r in srows])),
            "billed_bits": float(np.mean([r["suite4_abl"][an]["billed_bits"] for r in srows])),
            "wire_bits": float(np.mean([r["suite4_abl"][an]["wire_bits"] for r in srows])),
            "ok_pct": float(np.mean([r["suite4_abl"][an]["ok_pct"] for r in srows])),
            "DualMoE_minus_x": st,
        }
        aps.append(st["p_perm"])
    for an, ph in zip(a_names, holm_adjust(aps)):
        conf["suite4_b14_ablations"][an]["DualMoE_minus_x"]["p_holm"] = float(ph)

    # Suite 5: Pure-Local Bandit FL Scarcity Curve
    fl_names = list(srows[0]["suite5_fl"].keys())
    for fn in fl_names:
        ov = np.array([r["suite5_fl"][fn]["outage_pct"] for r in srows], dtype=np.float64)
        raw_npz[f"s5_{fn}"] = ov
        conf["suite5_fl_scarcity"][fn] = {
            "outage_pct": float(ov.mean()),
            "net_resc_sum32": float(np.sum([r["suite5_fl"][fn]["net_resc"] for r in srows])),
            "billed_bits": float(np.mean([r["suite5_fl"][fn]["billed_bits"] for r in srows])),
            "ok_pct": float(np.mean([r["suite5_fl"][fn]["ok_pct"] for r in srows])),
            "sender_macs_feas": float(np.mean([r["suite5_fl"][fn]["sender_macs_feas"] for r in srows])),
        }
    conf["suite5_fl_tests"] = {}
    fl_pairs = [
        ("FedMoE100_vs_LocalPriv100", ref14, raw_npz["s5_LocalPriv_MoE_100"]),
        ("FedMoE100_vs_StdFedAvg100", ref14, raw_npz["s5_FL_StdFedAvg_100"]),
        ("FedMoE50_vs_LocalPriv50", raw_npz["s5_FedMoE_50"], raw_npz["s5_LocalPriv_MoE_50"]),
        ("FedMoE25_vs_LocalPriv25", raw_npz["s5_FedMoE_25"], raw_npz["s5_LocalPriv_MoE_25"]),
        ("FedMoE10_vs_LocalPriv10", raw_npz["s5_FedMoE_10"], raw_npz["s5_LocalPriv_MoE_10"]),
    ]
    fps = []
    for k_p, a_v, b_v in fl_pairs:
        st = paired_stats(a_v - b_v); conf["suite5_fl_tests"][k_p] = st; fps.append(st["p_perm"])
    for (k_p, _, _), ph in zip(fl_pairs, holm_adjust(fps)):
        conf["suite5_fl_tests"][k_p]["p_holm"] = float(ph)

    # Suite 6: Two-Shock Dynamic Confirmation (16 layouts)
    d_tests = {}
    dps = []
    for sh in ("shock1", "shock2"):
        conf["suite6_dynamic_2shock"][sh] = {}
        for mn in drows[0][sh]:
            ov = np.array([r[sh][mn] for r in drows], dtype=np.float64)
            raw_npz[f"s6_{sh}_{mn}"] = ov
            conf["suite6_dynamic_2shock"][sh][mn] = float(ov.mean())
        ref_d = raw_npz[f"s6_{sh}_V15_16+9b_PerSlot"]
        for ck in ("Rule_MultiUE_24+1b_PerSlot", "Old24+1b_Stationary", "Old24+1b_PerSlot", "V15_16+9b_Stationary"):
            k_t = f"{sh}_V15PerSlot_minus_{ck}"
            st = paired_stats(ref_d - raw_npz[f"s6_{sh}_{ck}"])
            d_tests[k_t] = st; dps.append(st["p_perm"])
    for k_t, ph in zip(d_tests, holm_adjust(dps)):
        d_tests[k_t]["p_holm"] = float(ph)
    conf["suite6_dynamic_tests"] = d_tests

    np.savez_compressed(RES_DIR / "confirm_raw_v15.npz", **raw_npz)
    (RES_DIR / "confirmation_results_v15.json").write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8")

    # Print executive summary
    print("\n================ V15 ONE-SHOT BLIND CONFIRMATION SUMMARY (980000..980031, 32 LAYOUTS, 4 SEEDS) ================")
    m14 = conf["suite1_reg2"]["B14_C104"]["methods"]
    for mn, d in m14.items():
        print(f"  B14_C104 | {mn:<28} | Out={d['outage_pct']:.4f}% | NetResc={d['net_resc_sum32']:6.1f} | Wire={d['wire_bits']:5.2f}b | OK={d['ok_pct']:5.1f}% | MAC(S/H)={d['sender_macs_feas']:4.0f}/{d['helper_macs_event']:3.0f} | Solves={d['helper_solves_mean']:6.1f}")
    print("\n--- Helper Same-Packet (Suite 3) ---")
    for hn, d in conf["suite3_helper_same_pkt"].items():
        print(f"  {hn:<22} | Out={d['outage_pct']:.4f}% | NetResc/Lay={d['net_resc_per_layout']:5.2f} | Solves={d['solves_per_layout']:6.1f} | MAC={d['macs_event']:5.1f}")
    print("\n--- FL Scarcity Curve (Suite 5, B14_C104) ---")
    for k_p, st in conf["suite5_fl_tests"].items():
        print(f"  {k_p:<28} | diff={st['mean']:+.4f}pp | p_holm={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print(f"\nTotal Blind Confirmation elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
