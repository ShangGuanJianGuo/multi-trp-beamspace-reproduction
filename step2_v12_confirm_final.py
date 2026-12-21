"""V12 Final Frozen Unseen Confirmation (32 Primary Layouts 900000..900031 + 16 Dynamic 920000..920015).

Resolves ALL 5 P0 Audit Items + Adds Both Discriminator Experiments WITHOUT Retraining Frozen 4-Fold Weights:
  - P0-2: Strict NaN out-of-range check in Regime I matched-bits interpolation (zero endpoint substitution!).
  - P0-3: Exact hook-verified MAC accounting (cached 1st-neighbor reuse + 2x e_proj + exact B1 Full execution).
  - P0-4: Matched unit=24 / 25 / 26 Bellman tables for receipt ablations + order-invariant Dual receipt tracking.
  - P0-5: Strictly controlled ablation families (Full-MoE for architecture/Dual/FL; isolated Sparse vs Full; matched-unit receipts).
  - Exp 1: Bellman DP vs Greedy (0) vs Dev-Tuned FixedPrice (1-param & 2-param) vs Credit-Only (same frozen MoE weights!).
  - Exp 2: Same frozen MoE restricted to Single-Only (with own Single-Only Bellman table & same-table mechanical) vs Dual-Allowed!
  - Unified 4-fold total-interference denominator stratification + 3-way bystander decomposition (constrained / vis-unconstr / invis).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch

ROOT_V12 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V12))

from phy_world_v11 import Config, block, L, R, EPS, OWN
from frontend_v11 import extract_features_v11, build_cb_frames, extract_causal_feedback_v11, pair_to_action
from exchange_v11 import execute_cb
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable
from rules_v11 import precompute_steps_v11, run_rule_v11, choose_rule_actions_v11, rule_rank_peers
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, LogisticCrossingModel, GroupEtaCalibrator,
    build_edge_and_pair_features_np, build_gate_features_np,
)
from train_and_eval_v11 import run_neural_v11, predict_eta_np
from stats_v12 import paired_stats, holm_adjust

OPP_GRID = [-99.0, 0.10, 0.25, 0.3784, 0.55, 0.75, 0.95, 1.25]
LAM_GRID = [0.0005, 0.0010, 0.0015, 0.0020, 0.0028, 0.0038, 0.0052]
CELLS_REG2 = [(8, 104), (14, 52), (14, 104), (14, 208), (20, 52), (20, 104), (26, 104)]
CELLS_DISC = [(8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104)]

PRECOMMITTED_RULE_BY_CELL = {
    "B8_C104": "Rule_Single_378",
    "B14_C104": "Rule_Single_378",
    "B20_C104": "Rule_Single_010",
    "B26_C104": "Rule_Adapt_010",
    "B14_C52": "Rule_Single_010",
    "B20_C52": "Rule_Single_010",
    "B14_C208": "Rule_Single_378",
}
PRECOMMITTED_BURST_RULE = {
    "B14_C104": "Rule_Single_010",
    "B20_C104": "Rule_Res2_010",
}


def _extract_compact(r: dict) -> dict:
    return {
        "outage_pct": r["outage_pct"],
        "p5_se": r["p5_se"],
        "bits": r["bits_per_trp_slot"],
        "wire_bits": r["actual_bh_bits_slot"],
        "rescued": r["rescued"],
        "base_fail": r["base_fail"],
        "active": r["active"],
        "new_out": r["new_out"],
        "new_out_pct": r["new_out_pct"],
        "joint_prot_pct": r["joint_prot_pct"],
        "ok_pct": r["ok_pct"],
        "n_single": r["n_single"],
        "n_dual": r["n_dual"],
        "byst_slot_p90": r["byst_slot_p90_pct"],
        "byst_vis_p90": r["byst_slot_vis_p90_pct"],
        "byst_constr_p90": r["byst_slot_constr_p90_pct"],
        "byst_vis_unconstr_p90": r["byst_slot_vis_unconstr_p90_pct"],
        "byst_invis_p90": r["byst_slot_invis_p90_pct"],
        "byst_pool_p90": r["byst_pool_p90_pct"],
        "donor_pool_p90": r["donor_pool_p90_pct"],
        "active_macs_feas": r.get("active_macs_feasible_slots", 0.0),
        "active_macs_all": r.get("active_macs_all_slots", 0.0),
        "tier_counts": r.get("tier_counts_feasible", [0, 0, 0]),
    }


def _load_strict_nongate(m, sd, require_gate: bool = False):
    if require_gate:
        m.load_state_dict(sd, strict=True)
        return m
    # Full-only checkpoints only use encoder.*, exp_single.*, exp_dual.*, priv_head.* (strictly check EVERY required key!)
    clean_sd = {k: v for k, v in sd.items() if not k.startswith("gate.")}
    missing, unexpected = m.load_state_dict(clean_sd, strict=False)
    bad_miss = [k for k in missing if not k.startswith("gate.")]
    assert not bad_miss and not unexpected, f"Strict non-gate load failed: missing={bad_miss}, unexpected={unexpected}"
    return m


def _rebuild(mtype, mkw, sd, require_gate: bool = False):
    if mtype == "moe":
        m = BudgetPhysMoE(**mkw)
        _load_strict_nongate(m, sd, require_gate=require_gate)
    elif mtype == "moe_list":
        out = []
        for s_a in sd:
            ma = BudgetPhysMoE(**mkw)
            if "priv_head.weight" in s_a:
                ma.priv_head = torch.nn.Linear(20, 7)
            _load_strict_nongate(ma, s_a, require_gate=False)
            ma.eval(); out.append(ma)
        return out
    elif mtype == "dense":
        m = DenseCrossingNet(**mkw); m.load_state_dict(sd, strict=True)
    elif mtype == "logistic":
        m = LogisticCrossingModel(); m.load_state_dict(sd, strict=True)
    else:
        raise ValueError(mtype)
    return m.eval()


def _load_bt_dict(path: Path) -> dict:
    return {k: LocalBellmanTable.from_dict(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def _eval_primary_layout(args):
    seed, cfg_pkg = args
    torch.set_num_threads(1)
    ext_slack = cfg_pkg["ext_slack"]
    fc = cfg_pkg["fc"]
    tuned_dc, tuned_ir = cfg_pkg["tuned_dc"], cfg_pkg["tuned_ir"]
    ckpt_dir = Path(cfg_pkg["ckpt_dir"])
    strata_cuts = cfg_pkg["strata_cuts"]
    best_lam1p = cfg_pkg["best_lam1p"]
    best_l1_2p, best_l2_2p = cfg_pkg["best_lam2p_B14"]

    bell_H = int(fc["bellman_H"])
    stage_mode = fc["stage_mode"]
    mkw = dict(dual_struct=fc["dual_struct"], stage_mode=stage_mode)
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])

    etas = []
    bts_u24, bts_u25, bts_u26, bts_co, bts_so = [], [], [], [], []
    m_moe, m_dp, m_dc, m_log = [], [], [], []
    m_priv, m_fedavg, m_headft, m_indep, m_direct = [], [], [], [], []

    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        etas.append({"mode": "group_cal", "cal": cal})
        bts_u24.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_u24_h{bell_H}.json"))
        bts_u25.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_u25_h{bell_H}.json"))
        bts_u26.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_u26_h{bell_H}.json"))
        bts_co.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_creditonly_u25_h{bell_H}.json"))
        bts_so.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_singleonly_u25_h{bell_H}.json"))

        m_moe.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True), require_gate=True))
        m_dp.append(_rebuild("dense", fc["dense_param_kw"], torch.load(ckpt_dir / f"fold{f}_dense_param.pt", map_location="cpu", weights_only=True)))
        m_dc.append(_rebuild("dense", fc["dense_compute_kw"], torch.load(ckpt_dir / f"fold{f}_dense_compute.pt", map_location="cpu", weights_only=True)))
        m_log.append(_rebuild("logistic", {}, torch.load(ckpt_dir / f"fold{f}_logistic.pt", map_location="cpu", weights_only=True)))
        m_priv.append(_rebuild("moe_list", mkw, torch.load(ckpt_dir / f"fold{f}_fl_local_priv.pt", map_location="cpu", weights_only=True)))
        m_fedavg.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_fl_fedavg.pt", map_location="cpu", weights_only=True)))
        m_headft.append(_rebuild("moe_list", mkw, torch.load(ckpt_dir / f"fold{f}_fl_fedper.pt", map_location="cpu", weights_only=True)))
        m_indep.append(_rebuild("moe", dict(dual_struct="indep_prod", stage_mode=stage_mode), torch.load(ckpt_dir / f"fold{f}_dual_indep.pt", map_location="cpu", weights_only=True)))
        m_direct.append(_rebuild("moe", dict(dual_struct="direct", stage_mode=stage_mode), torch.load(ckpt_dir / f"fold{f}_dual_direct.pt", map_location="cpu", weights_only=True)))

    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack)))
    cl = [{} for _ in range(len(steps))]
    out = {
        "seed": seed, "local_opt": None, "reg1": {}, "reg2": {},
        "b14_full_abl": {}, "b14_rcpt_abl": {}, "disc_pricing": {}, "disc_single_dual": {},
        "burst": {}, "strata_4fold": {},
    }

    out["local_opt"] = _extract_compact(run_rule_v11(steps, opp_thresh=999.0, rcpt_mode="ack1", steady_start=40, act_cache=cl))

    # --- EXP 4A: REGIME I MATCHED-BITS CURVES ---
    for rname, kw in [
        ("Rule_Single_1b", dict(single_only=True)),
        ("Rule_Adapt_1b", dict(single_only=False)),
        ("Rule_TunedDual_1b", dict(single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
    ]:
        out["reg1"][rname] = [
            _extract_compact(run_rule_v11(steps, opp_thresh=thr, rcpt_mode="ack1", steady_start=40, act_cache=cl, **kw))
            for thr in OPP_GRID
        ]

    for mname, mlist, sp_flag in [
        ("MoE_Sparse", m_moe, True),
        ("MoE_Full", m_moe, False),
        ("Dense_Param", m_dp, False),
        ("Dense_Compute", m_dc, False),
        ("Logistic", m_log, False),
    ]:
        out["reg1"][mname] = [
            [
                _extract_compact(run_neural_v11(mlist[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=lam, rcpt_mode="ack1",
                                                sparse_gate=sp_flag, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]
            for lam in LAM_GRID
        ]

    # --- EXP 4B: REGIME II PER-TRP TOKEN-BUCKET SUITE ---
    for (B, C) in CELLS_REG2:
        bk = f"B{B}_C{C}"
        out["reg2"][bk] = {}
        for rtag, kw in [
            ("Rule_Single_378", dict(opp_thresh=0.3784, single_only=True)),
            ("Rule_Single_010", dict(opp_thresh=0.10, single_only=True)),
            ("Rule_Adapt_378", dict(opp_thresh=0.3784, single_only=False)),
            ("Rule_Adapt_010", dict(opp_thresh=0.10, single_only=False)),
            ("Rule_Tuned_010", dict(opp_thresh=0.10, single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
            ("Rule_Res2_378", dict(opp_thresh=0.3784, single_only=False, reserve2=True)),
            ("Rule_Res2_010", dict(opp_thresh=0.10, single_only=False, reserve2=True)),
        ]:
            out["reg2"][bk][rtag] = _extract_compact(run_rule_v11(steps, rcpt_mode="ack1", refill_B=B, cap_C=C, steady_start=40, act_cache=cl, **kw))

        out["reg2"][bk]["MoE_Sparse_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                            rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
            for f in range(4)
        ]
        out["reg2"][bk]["MoE_Full_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                            rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    # --- NEW DISCRIMINATOR EXP 1 (Pricing) & EXP 2 (Single-Only vs Dual-Allowed) ON SAME FROZEN MoE WEIGHTS ---
    for (B, C) in CELLS_DISC:
        bk = f"B{B}_C{C}"
        lam_f = float(best_lam1p[bk])
        out["disc_pricing"][bk] = {
            "Greedy0_Full": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=None,
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
            "FixedPrice_Full": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=lam_f, bellman=None,
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
            "CreditOnly_Full": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_co[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
        }
        if bk in ("B14_C52", "B14_C104"):
            out["disc_pricing"][bk]["Greedy0_Sparse"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=None,
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]
            out["disc_pricing"][bk]["FixedPrice_Sparse"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=lam_f, bellman=None,
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]
            out["disc_pricing"][bk]["CreditOnly_Sparse"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_co[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]
        if bk == "B14_C104":
            out["disc_pricing"][bk]["FixedPrice2P_Full"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=best_l1_2p, lam_ctrl_2=best_l2_2p, bellman=None,
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
                for f in range(4)
            ]

        out["disc_single_dual"][bk] = {
            "SingleOnly_OwnBell_Full": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_so[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, single_only=True, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
            "SingleOnly_SameBell_Full": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, single_only=True, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
        }
        if bk in ("B14_C52", "B14_C104", "B20_C104", "B26_C104"):
            out["disc_single_dual"][bk]["SingleOnly_OwnBell_Sparse"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_so[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, single_only=True, steady_start=40, act_cache=cl))
                for f in range(4)
            ]

    # --- P0-5 STRICTLY CONTROLLED FULL-COMPUTE ABLATION FAMILY AT PRIMARY B14_C104 (ALL sparse_gate=False!) ---
    for aname, mlist in [
        ("Dense_Param",   m_dp),
        ("Dense_Compute", m_dc),
        ("Logistic",      m_log),
        ("FL_LocalPriv",  m_priv),
        ("FL_StdFedAvg",  m_fedavg),
        ("FL_HeadFT",     m_headft),
        ("Dual_IndepProd", m_indep),
        ("Dual_Direct",   m_direct),
    ]:
        out["b14_full_abl"][aname] = [
            _extract_compact(run_neural_v11(mlist[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f]["B14_C104"],
                                            rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    # --- P0-4 MATCHED-UNIT RECEIPT ABLATION FAMILY AT PRIMARY B14_C104 (unit=24 / 25 / 26 MATCHED BELLMAN TABLES!) ---
    for rname, rm, frev, bt_src in [
        ("Rcpt_None0_u24",    "none",     False, bts_u24),
        ("Rcpt_Ack1_Fix3_u25", "ack1",    True,  bts_u25),
        ("Rcpt_Status2_u26",  "status2",  False, bts_u26),
        ("Rcpt_Quality2_u26", "quality2", False, bts_u26),
    ]:
        out["b14_rcpt_abl"][rname] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bt_src[f]["B14_C104"],
                                            rcpt_mode=rm, fixed_reveal=frev, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    # --- FADING-INDUCED DEMAND SURGE STRESS TEST (B14 & B20, C=104) ---
    steps_b = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack, burst_load=True)))
    cl_b = [{} for _ in range(len(steps_b))]
    for B in (14, 20):
        bk = f"B{B}_C104"
        out["burst"][bk] = {}
        for rtag, kw in [
            ("Rule_Single_010", dict(opp_thresh=0.10, single_only=True)),
            ("Rule_Res2_010", dict(opp_thresh=0.10, single_only=False, reserve2=True)),
        ]:
            out["burst"][bk][rtag] = _extract_compact(run_rule_v11(steps_b, rcpt_mode="ack1", refill_B=B, cap_C=104, steady_start=40, act_cache=cl_b, **kw))
        out["burst"][bk]["MoE_Sparse_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps_b, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                            rcpt_mode="ack1", refill_B=B, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl_b))
            for f in range(4)
        ]

    # --- EXP 4C: FIXED 4-FOLD UNIFIED-DENOMINATOR STRATIFIED AUDIT (I_tot denominator identical to dev cutoffs!) ---
    def _run_stratified(pol_kind, fold_id: int = 0):
        bus = AsyncFeedbackBusV11(); ad = OnlinePeerAdapterV4(rcpt_mode="ack1")
        bud = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)
        st_acc = {k: [0, 0, 0] for k in ("ishare_low", "ishare_mid", "ishare_hi", "conc_low", "conc_mid", "conc_hi", "rho_low", "rho_mid", "rho_hi", "low_interf_weak")}
        for t_idx, (ls, truth, se_loc) in enumerate(steps):
            bud.start_slot(t_idx)
            arr, _ = bus.pop_arrived(t_idx); ad.ingest_arrived(arr, t_idx)
            gx, ex, mk, nbr_ids, raw = extract_features_v11(ls)
            hb = bud.load_bins(); bud.update_load(mk[:, 1:].any(axis=1))
            emk = bud.can_afford_mask(mk); ps = ad.query(nbr_ids, t_now=t_idx)
            if pol_kind == "local":
                acts = np.zeros(L, dtype=np.int64)
            elif pol_kind == "rule_s":
                acts = choose_rule_actions_v11(ls, mk, ps, opp_thresh=0.3784, single_only=True, budget=bud)
            elif pol_kind == "rule_r2":
                acts = choose_rule_actions_v11(ls, mk, ps, opp_thresh=0.3784, single_only=False, budget=bud, reserve2=True)
            else:
                eh = predict_eta_np(etas[fold_id], gx, ex, ps["p_exec"], ps["rel"], ps["eff_n"], ps["info_age"], truth.zone)
                gxa, ea, pc = build_edge_and_pair_features_np(gx, ex, ps["p_exec"], ps["rel"], ps["eff_n"], ps["info_age"], raw["D_signed"], raw["S"], raw["I_tot"], raw["contributors"], eh)
                rs1 = np.zeros(L, np.int64); rd12 = np.zeros(L, np.int64)
                for a, late in enumerate(ls):
                    a0, a1, _, _, _ = rule_rank_peers(late.preview or late, ps["rel"][a])
                    if a0 >= 0 and emk[a, 1 + a0]: rs1[a] = 1 + a0
                    if a0 >= 0 and a1 >= 0:
                        da = pair_to_action(a0, a1)
                        if emk[a, da]: rd12[a] = da
                c1 = np.zeros(L, np.float32); c2 = np.zeros(L, np.float32)
                for a in range(L):
                    c1[a], c2[a] = bts_u25[fold_id]["B14_C104"].marginal_costs(int(bud.credit[a]), int(hb[a]))
                cn = bud.credit.astype(np.float32) / 104.0
                gf = build_gate_features_np(gxa, ea, pc, emk, rs1, rd12, c1, c2, cn)
                acts, _, _, _ = m_moe[fold_id].infer_sparse_batch(torch.tensor(gxa), torch.tensor(ea), torch.tensor(pc), torch.tensor(gf), torch.tensor(emk), rs1, rd12, c1, c2, tau_coord=tau_c, tau_dual=tau_d, force_full=False)
            bud.charge(acts); ad.register_dual_sent(t_idx, acts, nbr_ids)
            sent = build_cb_frames(ls, acts, mk)
            res = execute_cb(ls, truth, manual=sent, act_cache=cl[t_idx])
            px, rc, _ = extract_causal_feedback_v11(ls, res, acts, rcpt_mode="ack1")
            bus.push_slot(t_idx, truth, rc, px, acts, nbr_ids)
            if t_idx >= 40:
                for a, late in enumerate(ls):
                    l = late.preview or late
                    j = l.target
                    if not l.x.on[j]: continue
                    k = OWN[a, j]
                    # UNIFIED total-interference denominator matching dev cutoffs EXACTLY!
                    i_tot = float(raw["I_tot"][a])
                    ish = i_tot / (1.0 + i_tot)
                    top2 = float(np.sort(raw["contributors"][a])[-2:].sum() / (i_tot + EPS))
                    rv = float(raw["rho"][a])
                    out_flag = int(res.se[k] < R)
                    resc_flag = int((se_loc[k] < R) and (res.se[k] >= R))
                    k_is = "ishare_low" if ish < strata_cuts["ishare"][0] else ("ishare_mid" if ish < strata_cuts["ishare"][1] else "ishare_hi")
                    k_co = "conc_low" if top2 < strata_cuts["conc"][0] else ("conc_mid" if top2 < strata_cuts["conc"][1] else "conc_hi")
                    k_rh = "rho_low" if rv < strata_cuts["rho"][0] else ("rho_mid" if rv < strata_cuts["rho"][1] else "rho_hi")
                    for kk in (k_is, k_co, k_rh):
                        st_acc[kk][0] += 1; st_acc[kk][1] += out_flag; st_acc[kk][2] += resc_flag
                    if ish < strata_cuts["ishare"][0] and float(l.r[j]) < R:
                        st_acc["low_interf_weak"][0] += 1; st_acc["low_interf_weak"][1] += out_flag; st_acc["low_interf_weak"][2] += resc_flag
        return st_acc

    for pk in ("local", "rule_s", "rule_r2"):
        out["strata_4fold"][pk] = _run_stratified(pk)
    moe_st_folds = [_run_stratified("moe_sp", f) for f in range(4)]
    out["strata_4fold"]["moe_sp"] = {
        kk: [moe_st_folds[0][kk][0], float(np.mean([mf[kk][1] for mf in moe_st_folds])), float(np.mean([mf[kk][2] for mf in moe_st_folds]))]
        for kk in moe_st_folds[0]
    }

    b14_sp = np.mean([x["outage_pct"] for x in out["reg2"]["B14_C104"]["MoE_Sparse_Bell"]])
    b14_fp = np.mean([x["outage_pct"] for x in out["disc_pricing"]["B14_C104"]["FixedPrice_Full"]])
    b14_so = np.mean([x["outage_pct"] for x in out["disc_single_dual"]["B14_C104"]["SingleOnly_OwnBell_Full"]])
    b14_m = np.mean([x["active_macs_feas"] for x in out["reg2"]["B14_C104"]["MoE_Sparse_Bell"]])
    print(f"  [V12 Confirm] seed={seed} | B14: SpBell={b14_sp:.3f}% ({b14_m:.0f} MACs) | FixP={b14_fp:.3f}% | SingOwn={b14_so:.3f}%", flush=True)
    return out


def _eval_dynamic_layout(args):
    seed, cfg_pkg = args
    torch.set_num_threads(1)
    ext_slack = cfg_pkg["ext_slack"]
    fc = cfg_pkg["fc"]
    ckpt_dir = Path(cfg_pkg["ckpt_dir"])
    bell_H = int(fc["bellman_H"])
    mkw = dict(dual_struct=fc["dual_struct"], stage_mode=fc["stage_mode"])
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])
    best_g = float(fc["best_dyn_gamma_slot"])

    etas, bts, m_moe = [], [], []
    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        etas.append({"mode": "group_cal", "cal": cal})
        bts.append(_load_bt_dict(ckpt_dir / f"fold{f}_bellman_u25_h{bell_H}.json")["B14_C104"])
        m_moe.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True), require_gate=True))

    steps = precompute_steps_v11(block(seed, Config(block=200, hetero_latent=True, ext_slack=ext_slack, switch_slot=90, guard_switch_slot=140)))
    cl = [{} for _ in range(len(steps))]
    out = {"seed": seed, "runs": {}}
    for tag, gm, dm in [
        ("Stationary", 1.00, "per_slot"),
        ("PerSlot", best_g, "per_slot"),
        ("PerReceipt", 0.90, "per_receipt"),
    ]:
        r_ru = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode="ack1", gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104, steady_start=40, act_cache=cl)
        out["runs"][f"Rule_{tag}"] = {k: r_ru[k] for k in ("per_slot_outage", "per_slot_bits", "per_slot_ok", "per_slot_sent")}
        m_folds = [
            run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts[f], rcpt_mode="ack1",
                           gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl)
            for f in range(4)
        ]
        out["runs"][f"MoE_{tag}"] = {
            k: np.mean([x[k] for x in m_folds], axis=0).tolist()
            for k in ("per_slot_outage", "per_slot_bits", "per_slot_ok", "per_slot_sent")
        }
    print(f"  [V12 Dyn] Done unseen dynamic layout {seed}", flush=True)
    return out


def _per_layout_interp_strict(r_dict, name, target_b):
    """P0-2 Strict interpolation: returns NaN if target_b lies outside measured [min(xs), max(xs)] range!"""
    if name.startswith("Rule_"):
        pts = sorted(r_dict["reg1"][name], key=lambda x: x["bits"])
        xs = np.array([p["bits"] for p in pts], dtype=np.float64)
        ys = np.array([p["outage_pct"] for p in pts], dtype=np.float64)
    else:
        xs_l, ys_l = [], []
        for idx in range(len(LAM_GRID)):
            xs_l.append(float(np.mean([r_dict["reg1"][name][idx][f]["bits"] for f in range(4)])))
            ys_l.append(float(np.mean([r_dict["reg1"][name][idx][f]["outage_pct"] for f in range(4)])))
        order = np.argsort(xs_l)
        xs = np.array(xs_l, dtype=np.float64)[order]
        ys = np.array(ys_l, dtype=np.float64)[order]
    if target_b < float(xs[0]) - 1e-12 or target_b > float(xs[-1]) + 1e-12:
        return float("nan")
    return float(np.interp(target_b, xs, ys))


def main():
    t0 = time.time()
    res_dir = ROOT_V12 / "results"
    ckpt_dir = res_dir / "checkpoints_v12_frozen"
    s1 = json.loads((res_dir / "step1_protocol_and_baselines.json").read_text(encoding="utf-8"))
    d12 = json.loads((res_dir / "step1_v12_dev_prep.json").read_text(encoding="utf-8"))
    fc = d12["frozen_config"]

    # Unified total-interference cutoffs strictly from dev_causal_train_v11.npz!
    tr_raw = np.load(res_dir / "dev_causal_train_v11.npz")
    i_tot_tr = tr_raw["I_tot"]
    ish_tr = i_tot_tr / (1.0 + i_tot_tr)
    top2_tr = np.sort(tr_raw["contributors"], axis=1)[:, -2:].sum(axis=1) / (i_tot_tr + EPS)
    rho_tr = tr_raw["rho"]
    strata_cuts = {
        "ishare": np.quantile(ish_tr, [1 / 3, 2 / 3]).tolist(),
        "conc": np.quantile(top2_tr, [1 / 3, 2 / 3]).tolist(),
        "rho": np.quantile(rho_tr, [1 / 3, 2 / 3]).tolist(),
    }

    cfg_pkg = {
        "ext_slack": float(fc["ext_slack"]),
        "fc": fc,
        "tuned_dc": float(s1["tuned_dual_params"]["dual_d_coeff"]),
        "tuned_ir": float(s1["tuned_dual_params"]["dual_i2_ratio"]),
        "ckpt_dir": str(ckpt_dir),
        "strata_cuts": strata_cuts,
        "best_lam1p": d12["best_lam1p_by_cell"],
        "best_lam2p_B14": (float(d12["dev_fixed_price_2p_B14_C104"]["best_l1"]), float(d12["dev_fixed_price_2p_B14_C104"]["best_l2"])),
    }

    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    primary_seeds = list(range(900000, 900032))
    dyn_seeds = list(range(920000, 920016))

    print(f"[V12 Final Confirm] Launching on 32 primary + 16 dynamic unseen layouts ({workers} workers)...", flush=True)
    with mp.Pool(workers) as pool:
        prim_rows = pool.map(_eval_primary_layout, [(s, cfg_pkg) for s in primary_seeds])
        dyn_rows = pool.map(_eval_dynamic_layout, [(s, cfg_pkg) for s in dyn_seeds])

    def _m4(rows_list, accessor, key="outage_pct"):
        mat = np.array([[accessor(r)[f][key] for f in range(4)] for r in rows_list], dtype=np.float64)
        return mat.mean(axis=1), float(mat.mean(axis=0).std(ddof=1)), mat

    def _summarize_4fold(rows_list, accessor):
        ol, osd, _ = _m4(rows_list, accessor, "outage_pct")
        bl, _, _ = _m4(rows_list, accessor, "bits")
        wl, _, _ = _m4(rows_list, accessor, "wire_bits")
        okl, _, _ = _m4(rows_list, accessor, "ok_pct")
        p5l, _, _ = _m4(rows_list, accessor, "p5_se")
        rl, _, _ = _m4(rows_list, accessor, "rescued")
        nl, _, _ = _m4(rows_list, accessor, "new_out_pct")
        jl, _, _ = _m4(rows_list, accessor, "joint_prot_pct")
        ml, _, _ = _m4(rows_list, accessor, "active_macs_feas")
        mal, _, _ = _m4(rows_list, accessor, "active_macs_all")
        nsl, _, _ = _m4(rows_list, accessor, "n_single")
        ndl, _, _ = _m4(rows_list, accessor, "n_dual")
        by_all, _, _ = _m4(rows_list, accessor, "byst_slot_p90")
        by_vis, _, _ = _m4(rows_list, accessor, "byst_vis_p90")
        by_con, _, _ = _m4(rows_list, accessor, "byst_constr_p90")
        by_vun, _, _ = _m4(rows_list, accessor, "byst_vis_unconstr_p90")
        by_inv, _, _ = _m4(rows_list, accessor, "byst_invis_p90")
        by_pool, _, _ = _m4(rows_list, accessor, "byst_pool_p90")
        don_p, _, _ = _m4(rows_list, accessor, "donor_pool_p90")
        tc_sum = np.sum([[accessor(r)[f]["tier_counts"] for f in range(4)] for r in rows_list], axis=(0, 1))
        tc_pct = (100.0 * tc_sum / max(1, tc_sum.sum())).tolist()
        return ol, okl, {
            "outage_pct": float(ol.mean()), "fold_sd": osd, "p5_se": float(p5l.mean()),
            "bits": float(bl.mean()), "wire_bits": float(wl.mean()),
            "rescued_32": float(rl.sum()), "ok_pct": float(okl.mean()),
            "n_single_32": float(nsl.sum()), "n_dual_32": float(ndl.sum()),
            "new_out_pct": float(nl.mean()), "worst_lay_new_out_pct": float(nl.max()),
            "joint_prot_pct": float(jl.mean()),
            "active_macs_feas": float(ml.mean()), "active_macs_all": float(mal.mean()),
            "tier_pct_feas": tc_pct,
            "byst_slot_p90_mean": float(by_all.mean()), "byst_slot_p90_max": float(by_all.max()),
            "byst_vis_p90_mean": float(by_vis.mean()),
            "byst_constr_p90_mean": float(by_con.mean()),
            "byst_vis_unconstr_p90_mean": float(by_vun.mean()),
            "byst_invis_p90_mean": float(by_inv.mean()),
            "byst_pool_p90_mean": float(by_pool.mean()), "donor_pool_p90_mean": float(don_p.mean()),
            "byst_over_1pct": int(np.sum(by_all > 1.0)),
            "byst_over_1pct_seeds": [int(primary_seeds[i]) for i in range(len(primary_seeds)) if by_all[i] > 1.0],
        }

    raw_npz = {"primary_seeds": np.array(primary_seeds), "dyn_seeds": np.array(dyn_seeds)}
    loc_out = np.array([r["local_opt"]["outage_pct"] for r in prim_rows])
    raw_npz["out_Local_Opt"] = loc_out

    # 1. Regime I Curves & P0-2 Strict NaN-Filtered Matched-Bits Tests
    reg1_curves = {}
    for rname in ("Rule_Single_1b", "Rule_Adapt_1b", "Rule_TunedDual_1b"):
        pts = []
        for idx, thr in enumerate(OPP_GRID):
            sub = [r["reg1"][rname][idx] for r in prim_rows]
            pts.append({
                "param": thr, "bits": float(np.mean([x["bits"] for x in sub])),
                "wire_bits": float(np.mean([x["wire_bits"] for x in sub])),
                "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
                "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
                "rescued_32": float(np.sum([x["rescued"] for x in sub])),
            })
        reg1_curves[rname] = pts
    for mname in ("MoE_Sparse", "MoE_Full", "Dense_Param", "Dense_Compute", "Logistic"):
        pts = []
        for idx, lam in enumerate(LAM_GRID):
            ol, osd, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "outage_pct")
            bl, _, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "bits")
            wl, _, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "wire_bits")
            okl, _, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "ok_pct")
            ml, _, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "active_macs_feas")
            rl, _, _ = _m4(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "rescued")
            pts.append({
                "param": lam, "bits": float(bl.mean()), "wire_bits": float(wl.mean()),
                "outage_pct": float(ol.mean()), "fold_sd": osd,
                "ok_pct": float(okl.mean()), "active_macs_feas": float(ml.mean()), "rescued_32": float(rl.sum()),
            })
        reg1_curves[mname] = pts

    reg1_matched_tests = {}
    for tb in (5.5, 8.0, 10.5):
        moe_v = np.array([_per_layout_interp_strict(r, "MoE_Sparse", tb) for r in prim_rows], dtype=np.float64)
        raw_npz[f"reg1_b{tb}_MoE_Sparse"] = moe_v
        t_grp = {}
        comps = ["Rule_Adapt_1b", "Rule_TunedDual_1b", "Rule_Single_1b", "MoE_Full", "Dense_Compute", "Dense_Param", "Logistic"]
        pvals = []
        for comp in comps:
            cv = np.array([_per_layout_interp_strict(r, comp, tb) for r in prim_rows], dtype=np.float64)
            raw_npz[f"reg1_b{tb}_{comp}"] = cv
            valid = np.isfinite(moe_v) & np.isfinite(cv)
            st = paired_stats(moe_v - cv)
            t_grp[comp] = {
                "moe_out_valid": float(moe_v[valid].mean()),
                "comp_out_valid": float(cv[valid].mean()),
                **st,
            }
            pvals.append(st["p_perm"])
        for comp, pa in zip(comps, holm_adjust(pvals)):
            t_grp[comp]["p_holm"] = pa
        reg1_matched_tests[f"bits_{tb}"] = t_grp

    # 2. Regime II Token-Bucket Summary & Holm Tests vs Pre-Committed Rules
    reg2_summary = {}
    r2_rule_pvals = []
    r2_cell_keys = [f"B{B}_C{C}" for (B, C) in CELLS_REG2]
    for bk in r2_cell_keys:
        pre_r = PRECOMMITTED_RULE_BY_CELL[bk]
        cell = {"precommitted_rule": pre_r, "methods": {}, "tests": {}}
        for rtag in ("Rule_Single_378", "Rule_Single_010", "Rule_Adapt_378", "Rule_Adapt_010", "Rule_Tuned_010", "Rule_Res2_378", "Rule_Res2_010"):
            vo = np.array([r["reg2"][bk][rtag]["outage_pct"] for r in prim_rows])
            raw_npz[f"reg2_{bk}_{rtag}"] = vo
            cell["methods"][rtag] = {
                "outage_pct": float(vo.mean()),
                "bits": float(np.mean([r["reg2"][bk][rtag]["bits"] for r in prim_rows])),
                "wire_bits": float(np.mean([r["reg2"][bk][rtag]["wire_bits"] for r in prim_rows])),
                "rescued_32": float(np.sum([r["reg2"][bk][rtag]["rescued"] for r in prim_rows])),
                "new_out_pct": float(np.mean([r["reg2"][bk][rtag]["new_out_pct"] for r in prim_rows])),
                "ok_pct": float(np.mean([r["reg2"][bk][rtag]["ok_pct"] for r in prim_rows])),
                "byst_slot_p90_mean": float(np.mean([r["reg2"][bk][rtag]["byst_slot_p90"] for r in prim_rows])),
                "byst_constr_p90_mean": float(np.mean([r["reg2"][bk][rtag]["byst_constr_p90"] for r in prim_rows])),
                "byst_vis_unconstr_p90_mean": float(np.mean([r["reg2"][bk][rtag]["byst_vis_unconstr_p90"] for r in prim_rows])),
                "byst_invis_p90_mean": float(np.mean([r["reg2"][bk][rtag]["byst_invis_p90"] for r in prim_rows])),
                "byst_over_1pct": int(sum(r["reg2"][bk][rtag]["byst_slot_p90"] > 1.0 for r in prim_rows)),
            }
        for mtag in ("MoE_Sparse_Bell", "MoE_Full_Bell"):
            ol, okl, md = _summarize_4fold(prim_rows, lambda r, b=bk, m=mtag: r["reg2"][b][m])
            raw_npz[f"reg2_{bk}_{mtag}"] = ol
            raw_npz[f"reg2_{bk}_{mtag}_ok"] = okl
            cell["methods"][mtag] = md

        st_rule = paired_stats(raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"] - raw_npz[f"reg2_{bk}_{pre_r}"])
        cell["tests"]["vs_precommitted_rule"] = st_rule
        r2_rule_pvals.append(st_rule["p_perm"])
        cell["tests"]["Sparse_vs_Full"] = paired_stats(raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"] - raw_npz[f"reg2_{bk}_MoE_Full_Bell"])
        reg2_summary[bk] = cell
    for bk, ph in zip(r2_cell_keys, holm_adjust(r2_rule_pvals)):
        reg2_summary[bk]["tests"]["vs_precommitted_rule"]["p_holm"] = ph

    # 3. NEW Discriminator Experiment 1: Pricing Ablation (Bellman vs Greedy vs FixedPrice vs CreditOnly)
    disc_pricing_summary = {}
    for (B, C) in CELLS_DISC:
        bk = f"B{B}_C{C}"
        ref_full = raw_npz[f"reg2_{bk}_MoE_Full_Bell"]
        ref_sp = raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"]
        entry = {"dev_lam1p": float(d12["best_lam1p_by_cell"][bk]), "methods": {}, "tests_FullBell_minus_x": {}, "tests_SparseBell_minus_x": {}}
        p_full_keys, p_full_ps = [], []
        for pname in list(prim_rows[0]["disc_pricing"][bk].keys()):
            ol, okl, md = _summarize_4fold(prim_rows, lambda r, b=bk, p=pname: r["disc_pricing"][b][p])
            raw_npz[f"disc1_{bk}_{pname}"] = ol
            entry["methods"][pname] = md
            if pname.endswith("_Full"):
                st = paired_stats(ref_full - ol)
                entry["tests_FullBell_minus_x"][pname] = st
                p_full_keys.append(pname); p_full_ps.append(st["p_perm"])
            elif pname.endswith("_Sparse"):
                entry["tests_SparseBell_minus_x"][pname] = paired_stats(ref_sp - ol)
        for pk, ph in zip(p_full_keys, holm_adjust(p_full_ps)):
            entry["tests_FullBell_minus_x"][pk]["p_holm"] = ph
        disc_pricing_summary[bk] = entry

    # 4. NEW Discriminator Experiment 2: Same-MoE Single-Only vs Dual-Allowed
    disc_sd_summary = {}
    sd_own_ps = []
    sd_cells = [f"B{B}_C{C}" for (B, C) in CELLS_DISC]
    for bk in sd_cells:
        ref_full = raw_npz[f"reg2_{bk}_MoE_Full_Bell"]
        ref_sp = raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"]
        entry = {"methods": {}, "tests_DualFull_minus_x": {}, "tests_DualSparse_minus_x": {}}
        for sname in list(prim_rows[0]["disc_single_dual"][bk].keys()):
            ol, okl, md = _summarize_4fold(prim_rows, lambda r, b=bk, s=sname: r["disc_single_dual"][b][s])
            raw_npz[f"disc2_{bk}_{sname}"] = ol
            entry["methods"][sname] = md
            if sname.endswith("_Full"):
                st = paired_stats(ref_full - ol)
                entry["tests_DualFull_minus_x"][sname] = st
                if sname == "SingleOnly_OwnBell_Full":
                    sd_own_ps.append(st["p_perm"])
            else:
                entry["tests_DualSparse_minus_x"][sname] = paired_stats(ref_sp - ol)
        disc_sd_summary[bk] = entry
    for bk, ph in zip(sd_cells, holm_adjust(sd_own_ps)):
        disc_sd_summary[bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]["p_holm"] = ph

    # 5. P0-5 Strictly Controlled Full-MoE Ablation Family at B14_C104 (ALL sparse_gate=False!)
    ref_b14_full = raw_npz["reg2_B14_C104_MoE_Full_Bell"]
    ref_b14_full_ok = raw_npz["reg2_B14_C104_MoE_Full_Bell_ok"]
    b14_full_abl = {}
    full_names = ["Dense_Param", "Dense_Compute", "Logistic", "FL_LocalPriv", "FL_StdFedAvg", "FL_HeadFT", "Dual_IndepProd", "Dual_Direct"]
    full_ps = []
    for an in full_names:
        ol, okl, md = _summarize_4fold(prim_rows, lambda r, a=an: r["b14_full_abl"][a])
        raw_npz[f"b14_full_abl_{an}"] = ol
        raw_npz[f"b14_full_abl_{an}_ok"] = okl
        st_o = paired_stats(ref_b14_full - ol)
        st_ok = paired_stats(ref_b14_full_ok - okl)
        full_ps.append(st_o["p_perm"])
        b14_full_abl[an] = {**md, "MoEFull_minus_x_out": st_o, "MoEFull_minus_x_ok": st_ok}
    for an, ph in zip(full_names, holm_adjust(full_ps)):
        b14_full_abl[an]["MoEFull_minus_x_out"]["p_holm"] = ph

    # Pure FedAvg architecture check (FL_StdFedAvg vs Dense_Param / Dense_Compute / FL_LocalPriv)
    fedavg_ref = raw_npz["b14_full_abl_FL_StdFedAvg"]
    b14_fedavg_pure_tests = {
        f"FedAvgMoE_minus_{c}": paired_stats(fedavg_ref - raw_npz[f"b14_full_abl_{c}"])
        for c in ("Dense_Param", "Dense_Compute", "Logistic", "FL_LocalPriv")
    }

    # 6. P0-4 Matched-Unit Receipt Ablation Family at B14_C104 (ALL sparse_gate=True, MATCHED unit=24/25/26!)
    ref_b14_sp = raw_npz["reg2_B14_C104_MoE_Sparse_Bell"]
    ref_b14_sp_ok = raw_npz["reg2_B14_C104_MoE_Sparse_Bell_ok"]
    b14_rcpt_abl = {}
    rcpt_names = ["Rcpt_None0_u24", "Rcpt_Ack1_Fix3_u25", "Rcpt_Status2_u26", "Rcpt_Quality2_u26"]
    rcpt_ps = []
    for rn in rcpt_names:
        ol, okl, md = _summarize_4fold(prim_rows, lambda r, a=rn: r["b14_rcpt_abl"][a])
        raw_npz[f"b14_rcpt_abl_{rn}"] = ol
        raw_npz[f"b14_rcpt_abl_{rn}_ok"] = okl
        st_o = paired_stats(ref_b14_sp - ol)
        st_ok = paired_stats(ref_b14_sp_ok - okl)
        rcpt_ps.append(st_o["p_perm"])
        b14_rcpt_abl[rn] = {**md, "Ack1u25_minus_x_out": st_o, "Ack1u25_minus_x_ok": st_ok}
    for rn, ph in zip(rcpt_names, holm_adjust(rcpt_ps)):
        b14_rcpt_abl[rn]["Ack1u25_minus_x_out"]["p_holm"] = ph

    # 7. Fading-Induced Demand Surge Summary
    burst_summary = {}
    for bk, pre_r in PRECOMMITTED_BURST_RULE.items():
        rv = np.array([r["burst"][bk][pre_r]["outage_pct"] for r in prim_rows])
        ml, _, md = _summarize_4fold(prim_rows, lambda r, b=bk: r["burst"][b]["MoE_Sparse_Bell"])
        raw_npz[f"burst_{bk}_rule"] = rv
        raw_npz[f"burst_{bk}_moe"] = ml
        burst_summary[bk] = {
            "precommitted_rule": pre_r, "rule_out": float(rv.mean()),
            "rule_bits": float(np.mean([r["burst"][bk][pre_r]["bits"] for r in prim_rows])),
            "moe_out": md["outage_pct"], "moe_fold_sd": md["fold_sd"], "moe_bits": md["bits"],
            "test_vs_rule": paired_stats(ml - rv),
        }

    # 8. Fixed 4-Fold Unified-Denominator Stratification Summary
    strata_summary = {}
    for kk in prim_rows[0]["strata_4fold"]["local"]:
        strata_summary[kk] = {}
        for pk in ("local", "rule_s", "rule_r2", "moe_sp"):
            n_tot = int(sum(r["strata_4fold"][pk][kk][0] for r in prim_rows))
            o_tot = float(sum(r["strata_4fold"][pk][kk][1] for r in prim_rows))
            r_tot = float(sum(r["strata_4fold"][pk][kk][2] for r in prim_rows))
            strata_summary[kk][pk] = {"n": n_tot, "outage_pct": 100.0 * o_tot / max(1, n_tot), "rescued": r_tot}

    # 9. Dynamic Two-Shock Summary (16 Unseen Layouts)
    def _agg_dyn(tag):
        res_t = {}
        for sh_name, t_s in [("shock1_congestion", 90), ("shock2_guard", 140)]:
            pre_o, post_o, post_b, pre_ok, post_ok, rec_slots = [], [], [], [], [], []
            n_rec = 0
            for r in dyn_rows:
                po = np.asarray(r["runs"][tag]["per_slot_outage"], dtype=np.float64)
                pb = np.asarray(r["runs"][tag]["per_slot_bits"], dtype=np.float64)
                pok = np.asarray(r["runs"][tag]["per_slot_ok"], dtype=np.float64)
                psn = np.asarray(r["runs"][tag]["per_slot_sent"], dtype=np.float64)
                pre_o.append(float(po[t_s - 20 : t_s].mean()))
                post_o.append(float(po[t_s : t_s + 25].mean()))
                post_b.append(float(pb[t_s : t_s + 25].mean()))
                pre_rate = float(pok[t_s - 20 : t_s].sum() / max(1.0, psn[t_s - 20 : t_s].sum()))
                post_rate = float(pok[t_s : t_s + 25].sum() / max(1.0, psn[t_s : t_s + 25].sum()))
                pre_ok.append(100.0 * pre_rate); post_ok.append(100.0 * post_rate)
                found = -1
                for dt in range(3, 45):
                    w_s = float(psn[t_s + dt : t_s + dt + 6].sum())
                    if w_s > 0 and float(pok[t_s + dt : t_s + dt + 6].sum() / w_s) >= 0.90 * pre_rate:
                        found = dt; break
                if found >= 0:
                    n_rec += 1; rec_slots.append(found)
            res_t[sh_name] = {
                "pre_out_pct": float(np.mean(pre_o)), "post25_out_pct": float(np.mean(post_o)),
                "post25_bits": float(np.mean(post_b)), "pre_ok_pct": float(np.mean(pre_ok)), "post25_ok_pct": float(np.mean(post_ok)),
                "recovered_layouts": int(n_rec), "unrecovered_layouts": int(len(dyn_rows) - n_rec),
                "median_rec_slots_if_rec": float(np.median(rec_slots)) if rec_slots else None,
                "per_layout_post25_out": post_o,
            }
        res_t["overall_steady_out"] = float(np.mean([np.mean(r["runs"][tag]["per_slot_outage"][40:]) for r in dyn_rows]))
        res_t["overall_steady_bits"] = float(np.mean([np.mean(r["runs"][tag]["per_slot_bits"][40:]) for r in dyn_rows]))
        return res_t

    dyn_summary = {t: _agg_dyn(t) for t in ("Rule_Stationary", "Rule_PerSlot", "Rule_PerReceipt", "MoE_Stationary", "MoE_PerSlot", "MoE_PerReceipt")}
    dyn_tests = {}
    dyn_pkeys, dyn_pvals = [], []
    for sh in ("shock1_congestion", "shock2_guard"):
        a_ps = np.asarray(dyn_summary["MoE_PerSlot"][sh]["per_layout_post25_out"])
        a_st = np.asarray(dyn_summary["MoE_Stationary"][sh]["per_layout_post25_out"])
        a_pr = np.asarray(dyn_summary["MoE_PerReceipt"][sh]["per_layout_post25_out"])
        a_ru = np.asarray(dyn_summary["Rule_PerSlot"][sh]["per_layout_post25_out"])
        raw_npz[f"dyn_{sh}_MoE_PerSlot"] = a_ps
        raw_npz[f"dyn_{sh}_MoE_Stationary"] = a_st
        raw_npz[f"dyn_{sh}_MoE_PerReceipt"] = a_pr
        raw_npz[f"dyn_{sh}_Rule_PerSlot"] = a_ru
        for lbl, dvec in [("PerSlot_vs_Stat", a_ps - a_st), ("PerSlot_vs_PerRcpt", a_ps - a_pr), ("MoE_vs_Rule", a_ps - a_ru)]:
            k = f"{sh}_{lbl}"
            dyn_tests[k] = paired_stats(dvec)
            dyn_pkeys.append(k); dyn_pvals.append(dyn_tests[k]["p_perm"])
    for k, ph in zip(dyn_pkeys, holm_adjust(dyn_pvals)):
        dyn_tests[k]["p_holm_6"] = ph

    # Save raw arrays & complete summary JSON
    np.savez_compressed(res_dir / "confirm_raw_v12.npz", **raw_npz)
    final = {
        "version": "v12_wcl_final",
        "elapsed_sec": time.time() - t0,
        "n_confirm_primary": len(primary_seeds),
        "n_confirm_dynamic": len(dyn_seeds),
        "frozen_config": fc,
        "dev_fixed_price_params": {"best_lam1p_by_cell": d12["best_lam1p_by_cell"], "best_lam2p_B14": cfg_pkg["best_lam2p_B14"]},
        "local_opt_outage_pct": float(loc_out.mean()),
        "total_steady_active_ue_slots": int(sum(r["local_opt"]["active"] for r in prim_rows)),
        "total_steady_base_fail": int(sum(r["local_opt"]["base_fail"] for r in prim_rows)),
        "reg1_curves": reg1_curves,
        "reg1_matched_bits_tests": reg1_matched_tests,
        "reg2_summary": reg2_summary,
        "disc1_pricing_ablation": disc_pricing_summary,
        "disc2_single_vs_dual": disc_sd_summary,
        "b14_full_ablations": b14_full_abl,
        "b14_fedavg_pure_tests": b14_fedavg_pure_tests,
        "b14_rcpt_ablations_matched_unit": b14_rcpt_abl,
        "burst_fading_surge_summary": burst_summary,
        "strata_cuts_dev_unified": strata_cuts,
        "strata_4fold_summary": strata_summary,
        "dynamic_summary": dyn_summary,
        "dynamic_tests": dyn_tests,
    }
    (res_dir / "confirmation_results_v12.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    # Crisp terminal audit printout
    print("\n================ V12 FINAL CONFIRMATION SUMMARY (32 UNSEEN LAYOUTS) ================")
    print(f"Local_Opt: {final['local_opt_outage_pct']:.4f}% | Active UE-slots={final['total_steady_active_ue_slots']}")
    print("\n[P0-2 Regime I Strict-Range Matched Bits (Zero Extrapolation)]")
    for tb in (5.5, 8.0, 10.5):
        g = reg1_matched_tests[f"bits_{tb}"]
        print(f"  @ {tb:4.1f}b: " + " | ".join(f"{c}={g[c]['mean']:+.4f}pp(n={g[c]['n_layouts']},ph={g[c]['p_holm']:.4f})" for c in ("Rule_Adapt_1b", "Rule_TunedDual_1b", "Rule_Single_1b", "Dense_Compute", "Dense_Param", "Logistic")))
    print("\n[Regime II + Exact Hook-Verified MACs]")
    for bk in r2_cell_keys:
        c = reg2_summary[bk]; m = c["methods"]["MoE_Sparse_Bell"]; mf = c["methods"]["MoE_Full_Bell"]; st = c["tests"]["vs_precommitted_rule"]
        print(f"  {bk:<8}: SpBell={m['outage_pct']:.4f}%({m['bits']:.2f}b,{m['active_macs_feas']:.0f} MACs) FullBell={mf['outage_pct']:.4f}%({mf['active_macs_feas']:.0f}) vs {c['precommitted_rule']}: {st['mean']:+.4f}pp ph={st['p_holm']:.5f}")
    print("\n[NEW Discriminator Exp 1: Pricing Ablation (Same Frozen MoE Weights, Full-Compute)]")
    for bk in ("B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"):
        dp = disc_pricing_summary[bk]; mf = reg2_summary[bk]["methods"]["MoE_Full_Bell"]["outage_pct"]
        parts = [f"BellFull={mf:.4f}%"]
        for k in ("Greedy0_Full", "FixedPrice_Full", "FixedPrice2P_Full", "CreditOnly_Full"):
            if k in dp["tests_FullBell_minus_x"]:
                t = dp["tests_FullBell_minus_x"][k]
                parts.append(f"vs {k[:-5]}={t['mean']:+.4f}pp(p={t['p_perm']:.4f},ph={t['p_holm']:.4f})")
        print(f"  {bk:<8}: " + " | ".join(parts))
    print("\n[NEW Discriminator Exp 2: Same-MoE Single-Only vs Dual-Allowed (Full-Compute)]")
    for bk in ("B8_C104", "B14_C52", "B14_C104", "B14_C208", "B20_C104", "B26_C104"):
        sd = disc_sd_summary[bk]; t_own = sd["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]; t_same = sd["tests_DualFull_minus_x"]["SingleOnly_SameBell_Full"]
        print(f"  {bk:<8}: Dual-SingleOwn={t_own['mean']:+.4f}pp(p={t_own['p_perm']:.4f},ph={t_own['p_holm']:.4f}) | Dual-SingleSame={t_same['mean']:+.4f}pp(p={t_same['p_perm']:.4f})")
    print("\n[P0-5 Controlled Full-MoE Ablations @ B14_C104 (ALL sparse_gate=False)]")
    for an in full_names:
        a = b14_full_abl[an]; st = a["MoEFull_minus_x_out"]
        print(f"  {an:<14}: {a['outage_pct']:.4f}% ({a['bits']:.2f}b, MACs={a['active_macs_feas']:.0f}) | FullMoE-X={st['mean']:+.4f}pp p={st['p_perm']:.5f} ph={st['p_holm']:.5f}")
    print("\n[P0-4 Matched-Unit Receipt Ablations @ B14_C104 (ALL sparse_gate=True)]")
    for rn in rcpt_names:
        a = b14_rcpt_abl[rn]; st = a["Ack1u25_minus_x_out"]
        print(f"  {rn:<18}: {a['outage_pct']:.4f}% ({a['bits']:.2f}b, ok={a['ok_pct']:.2f}%) | Ack1-X={st['mean']:+.4f}pp ph={st['p_holm']:.5f}")
    print(f"\nCompleted V12 Final Confirmation in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
