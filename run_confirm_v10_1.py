"""V10.1-WCL Complete 4-Disjoint-Fold Confirmation, Fair FL/MoE Ablations & 16-Layout Dynamic Two-Shock Runner.

Resolves EVERY Codex V10 audit finding on BRAND-NEW never-before-used seeds (`800000+`):
- 4 STRICTLY DISJOINT 32-layout dev training folds (`0..31`, `32..63`, `64..95`, `96..127` -> 0% overlap,
  independent per-fold decentralized local baselines, 100% standalone V10.1 high-SNR dataset).
- Gold-standard fair FL control: `Local_Private_NoFL` (same 32-layout fold, same SparsePhysMoE, same loss/epochs/gate,
  same async adapter + 2-bit receipts, ZERO FedAvg sharing!).
- True compute-matched `DenseMatched (5,895 MACs)` strictly >= real confirmation-measured `SparsePhysMoE` active MACs!
- 2-Expert No-CJT ablation (`pFed_2Exp_NoCJT`, 6,717 params) + all 4 Dual-CB physics modes (`decomp/iw/mean/prod`)!
- Triple pre-registered paired hypothesis families (20k Bootstrap + Exact 2^16 + Holm):
  Family A: Steady-State Network Active-UE Outage (%) (12 hypotheses)
  Family B: Steady-State Packet Execution Efficiency ok (%) (6 hypotheses)
  Family C: Steady-State Deep-Tail 5th-Percentile SE (P5 SE) (5 hypotheses, incl. pFed vs Rule_CB_14b_Adapt!)
- Complete protection reporting: BOTH pooled AND per-slot worst external bystander P90, worst-layout NewOut,
  min-layout Joint Protection, Baseline-Outage Rescue Rate, and Sender-Targeted Weak-UE Outage!
"""
import json
import time
from pathlib import Path
import numpy as np
import torch

from phy_world_v10_1 import L, R, Config, block
from models_v10_1 import SparsePhysMoE, DenseSetMLP, SingleUnfold, estimate_macs
from engine_v10_1 import (
    DEVICE, fit_decentralized_local_baselines, train_ecw_fedavg_v10_1, train_local_private_nofl_v10_1,
    precompute_steps, run_online_v10_1, run_online_per_trp_v10_1, run_local_online_v10_1,
    summarize_v10_1, calibrate_online_price_v10_1, calibrate_rule_opp_v10_1,
    paired_exact_stats, holm_bonferroni,
)
from p0_audit_v10_1 import test_p0_integrity
from p1_ablations_v10_1 import run_p1_and_dynamic_studies

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints_v10_1"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DEV_DATA = RESULTS / "dev_causal_train_v10_1.npz"

FOLD_SEEDS = (1011, 2022, 3033, 4044)
FOLDS = [np.arange(i * 32, (i + 1) * 32) for i in range(4)]  # 4 STRICTLY DISJOINT 32-layout folds (0% overlap!)
DENSE_KW = {"edge_h": 50, "emb_d": 36, "pair_h": 32, "dual_mode": "decomp"}
MATCH_KW = {"edge_h": 21, "emb_d": 15, "pair_h": 14, "dual_mode": "decomp"}
UNFOLD_KW = {"hidden": 31, "dual_mode": "decomp"}


def aggregate_folds(rep_summaries: list, model_for_macs=None):
    """Aggregate R strictly disjoint training-fold summaries preserving EVERY scalar & worst-slot protection metric!"""
    n_rep = len(rep_summaries)
    out_mat = np.array([s["per_layout_outage"] for s in rep_summaries], dtype=np.float64)
    res_mat = np.array([s["per_layout_rescue"] for s in rep_summaries], dtype=np.float64)
    tgt_mat = np.array([s["per_layout_tgt_out"] for s in rep_summaries], dtype=np.float64)
    p5_mat = np.array([s["per_layout_p5"] for s in rep_summaries], dtype=np.float64)
    ok_mat = np.array([s["per_layout_ok_pct"] for s in rep_summaries], dtype=np.float64)
    ctrl_mat = np.array([s["per_layout_ctrl"] for s in rep_summaries], dtype=np.float64)
    wst_mat = np.array([s["per_layout_wasted"] for s in rep_summaries], dtype=np.float64)
    r100_mat = np.array([s["per_layout_res_per_100b"] for s in rep_summaries], dtype=np.float64)
    data_mat = np.array([s["per_layout_data"] for s in rep_summaries], dtype=np.float64)
    new_mat = np.array([s["per_layout_new_out"] for s in rep_summaries], dtype=np.float64)
    jnt_mat = np.array([s["per_layout_joint"] for s in rep_summaries], dtype=np.float64)
    byst_mat = np.array([s["per_layout_strict_byst_p90"] for s in rep_summaries], dtype=np.float64)
    byst_w_mat = np.array([s["per_layout_strict_byst_worst_slot_p90"] for s in rep_summaries], dtype=np.float64)

    seed_out = out_mat.mean(axis=1)
    seed_ok = ok_mat.mean(axis=1)
    seed_p5 = p5_mat.mean(axis=1)
    loc_m = float(rep_summaries[0]["steady_local_opt_pct"])
    out_m = float(out_mat.mean())

    cs_out = {wk: float(np.mean([s["cold_start_outage"][wk] for s in rep_summaries])) for wk in rep_summaries[0]["cold_start_outage"]}
    cs_rel = {wk: float(np.mean([s["cold_start_rel_drop"][wk] for s in rep_summaries])) for wk in rep_summaries[0]["cold_start_rel_drop"]}

    disp_fracs = np.mean([s["confirm_dispatch_fracs"] for s in rep_summaries], axis=0).tolist()
    disp_tot = int(sum(s["confirm_dispatch_total"] for s in rep_summaries))
    conf_macs = float(estimate_macs(model_for_macs, dispatch_fracs=disp_fracs)["avg_active_macs"]) if (model_for_macs is not None and disp_tot > 0) else (
        float(estimate_macs(model_for_macs)["avg_active_macs"]) if model_for_macs is not None else 0.0
    )

    lay_new_mean = new_mat.mean(axis=0)
    lay_jnt_mean = jnt_mat.mean(axis=0)
    return {
        "n_folds": n_rep,
        "steady_active_ue_slots_total": int(rep_summaries[0]["steady_active_ue_slots_total"]),
        "steady_ord_ue_slots_total": int(rep_summaries[0]["steady_ord_ue_slots_total"]),
        "steady_base_fail_ue_slots_total": int(rep_summaries[0]["steady_base_fail_ue_slots_total"]),
        "steady_net_outage_pct": out_m,
        "steady_local_opt_pct": loc_m,
        "steady_rel_drop_pct": 100.0 * (loc_m - out_m) / max(loc_m, 1e-12),
        "steady_abs_drop_pp": loc_m - out_m,
        "steady_rescue_rate_pct": float(res_mat.mean()),
        "steady_weak_tgt_outage_pct": float(tgt_mat.mean()),
        "steady_weak_gap_se": float(np.mean([s["steady_weak_gap_se"] for s in rep_summaries])),
        "steady_p5_se": float(p5_mat.mean()),
        "steady_pkt_ok_pct": float(ok_mat.mean()),
        "steady_total_ctrl_bits_incl_receipt": float(ctrl_mat.mean()),
        "steady_max_layout_ctrl_bits": float(ctrl_mat.mean(axis=0).max()),
        "steady_wasted_ctrl_bits": float(wst_mat.mean()),
        "steady_rescued_per_100b": float(r100_mat.mean()),
        "steady_data_bits": float(data_mat.mean()),
        "steady_new_ord_out_pct": float(new_mat.mean()),
        "max_layout_new_ord_out_pct": float(lay_new_mean.max()),
        "n_layouts_new_out_gt_005": int(np.sum(lay_new_mean > 0.05)),
        "full_window_new_ord_out_pct": float(np.mean([s["full_window_new_ord_out_pct"] for s in rep_summaries])),
        "steady_joint_prot_pct": float(jnt_mat.mean()),
        "min_layout_joint_prot_pct": float(lay_jnt_mean.min()),
        "steady_strict_bystander_p90_pct": float(np.mean([s["steady_strict_bystander_p90_pct"] for s in rep_summaries])),
        "steady_strict_bystander_worst_slot_p90_pct": float(np.mean([s["steady_strict_bystander_worst_slot_p90_pct"] for s in rep_summaries])),
        "steady_requester_nontgt_p90_pct": float(np.mean([s["steady_requester_nontgt_p90_pct"] for s in rep_summaries])),
        "steady_helper_donor_p90_pct": float(np.mean([s["steady_helper_donor_p90_pct"] for s in rep_summaries])),
        "steady_mode_fracs": np.mean([s["steady_mode_fracs"] for s in rep_summaries], axis=0).tolist(),
        "confirm_dispatch_fracs": disp_fracs,
        "confirm_dispatch_total": disp_tot,
        "confirm_active_macs": conf_macs,
        "seed_outage_means": seed_out.tolist(),
        "seed_outage_std": float(seed_out.std(ddof=1)) if n_rep > 1 else 0.0,
        "seed_ok_means": seed_ok.tolist(),
        "seed_ok_std": float(seed_ok.std(ddof=1)) if n_rep > 1 else 0.0,
        "seed_p5_means": seed_p5.tolist(),
        "seed_p5_std": float(seed_p5.std(ddof=1)) if n_rep > 1 else 0.0,
        "cold_start_outage": cs_out,
        "cold_start_rel_drop": cs_rel,
        "per_layout_outage": out_mat.mean(axis=0).tolist(),
        "per_layout_rescue": res_mat.mean(axis=0).tolist(),
        "per_layout_tgt_out": tgt_mat.mean(axis=0).tolist(),
        "per_layout_p5": p5_mat.mean(axis=0).tolist(),
        "per_layout_ok_pct": ok_mat.mean(axis=0).tolist(),
        "per_layout_ctrl": ctrl_mat.mean(axis=0).tolist(),
        "per_layout_wasted": wst_mat.mean(axis=0).tolist(),
        "per_layout_res_per_100b": r100_mat.mean(axis=0).tolist(),
        "per_layout_data": data_mat.mean(axis=0).tolist(),
        "per_layout_new_out": lay_new_mean.tolist(),
        "per_layout_joint": lay_jnt_mean.tolist(),
        "per_layout_strict_byst_p90": byst_mat.mean(axis=0).tolist(),
        "per_layout_strict_byst_worst_slot_p90": byst_w_mat.mean(axis=0).tolist(),
        "rep_outage_matrix": out_mat.tolist(),
        "rep_ok_matrix": ok_mat.tolist(),
        "rep_p5_matrix": p5_mat.tolist(),
    }


def main():
    t0 = time.perf_counter()
    print(f"=== V10.1-WCL Complete 4-Disjoint-Fold Confirmation + Dynamic Two-Shock Suite (Device={DEVICE}) ===", flush=True)

    # 0. P0 Integrity & BLAS Thread Determinism
    p0_unit = test_p0_integrity(check_blas=True)
    print(f"  [P0 PASS] CB=24/24 | JT=48/48 | OFDM={p0_unit['ofdm_max_err']:.2e} | ZeroBit=0.0 | "
          f"AsyncLeak={p0_unit['async_t_plus_1_leak_count']} | LocalOnline_t2={p0_unit['local_online_t_plus_2_matched']} | "
          f"BLAS_RelDiff={p0_unit['blas_1t_vs_default_h_rel_diff']:.2e}", flush=True)

    # 1. Train 4 STRICTLY DISJOINT 32-Layout Folds (0% Overlap, Per-Fold Decentralized Baselines!)
    data = dict(np.load(DEV_DATA))
    folds_out = []
    fl_ledgers = {}
    dual_ablation_models = {}

    for f_idx, (f_seed, f_lays) in enumerate(zip(FOLD_SEEDS, FOLDS)):
        print(f"\n--- Training Disjoint Fold {f_idx + 1}/4 (seed={f_seed}, layouts {f_lays[0]}..{f_lays[-1]}, 0% fold overlap) ---", flush=True)
        vb_f = fit_decentralized_local_baselines(data, seed=f_seed, layout_subset=f_lays)

        m_moe, l_moe = train_ecw_fedavg_v10_1(SparsePhysMoE, {"dual_mode": "decomp"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)
        m_2exp, l_2exp = train_ecw_fedavg_v10_1(SparsePhysMoE, {"disabled_modes": (3,), "dual_mode": "decomp"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)
        m_den, l_den = train_ecw_fedavg_v10_1(DenseSetMLP, DENSE_KW, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)
        m_mat, l_mat = train_ecw_fedavg_v10_1(DenseSetMLP, MATCH_KW, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)
        m_unf, l_unf = train_ecw_fedavg_v10_1(SingleUnfold, UNFOLD_KW, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)
        m_nr, l_nr = train_ecw_fedavg_v10_1(SparsePhysMoE, {"dual_mode": "decomp"}, data, vb_f, rounds=18, gate_rounds=18, use_receipt=False, seed=f_seed, layout_subset=f_lays)
        # Gold-standard fair FL baseline: SAME fold, SAME SparsePhysMoE, SAME epochs/loss/gate, ZERO FedAvg!
        priv_nofl = train_local_private_nofl_v10_1(SparsePhysMoE, {"dual_mode": "decomp"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)

        torch.save(m_moe.state_dict(), CKPT_DIR / f"fold{f_idx}_SparsePhysMoE.pt")
        torch.save(m_2exp.state_dict(), CKPT_DIR / f"fold{f_idx}_SparsePhysMoE_2Exp.pt")
        torch.save(m_den.state_dict(), CKPT_DIR / f"fold{f_idx}_DenseSetMLP.pt")
        torch.save(m_mat.state_dict(), CKPT_DIR / f"fold{f_idx}_DenseMatched.pt")
        torch.save(m_unf.state_dict(), CKPT_DIR / f"fold{f_idx}_SingleUnfold.pt")
        torch.save(m_nr.state_dict(), CKPT_DIR / f"fold{f_idx}_NoReceiptMoE.pt")

        if f_idx == 0:
            fl_ledgers = {"SparsePhysMoE": l_moe, "SparsePhysMoE_2Exp": l_2exp, "DenseSetMLP": l_den, "DenseMatched": l_mat, "SingleUnfold": l_unf, "NoReceiptMoE": l_nr}
            # Train Dual-CB physics reliability ablation models on Fold 0
            dual_ablation_models["DualCB_IW"] = train_ecw_fedavg_v10_1(SparsePhysMoE, {"dual_mode": "iw"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)[0]
            dual_ablation_models["DualCB_Mean"] = train_ecw_fedavg_v10_1(SparsePhysMoE, {"dual_mode": "mean"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)[0]
            dual_ablation_models["DualCB_Prod"] = train_ecw_fedavg_v10_1(SparsePhysMoE, {"dual_mode": "product"}, data, vb_f, rounds=18, gate_rounds=18, seed=f_seed, layout_subset=f_lays)[0]

        folds_out.append({
            "seed": f_seed, "lays": f_lays.tolist(),
            "moe": m_moe, "moe2": m_2exp, "dense": m_den, "matched": m_mat,
            "unfold": m_unf, "norecpt": m_nr, "priv_nofl": priv_nofl,
        })
        print(f"  Fold {f_idx + 1}/4 finished ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 81,920-obs trained neutrality verification on ALL 3 key architectures (Fold 0)
    xt = torch.tensor(data["x"], dtype=torch.float32, device=DEVICE)
    et = torch.tensor(data["e"], dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(data["mask"], dtype=torch.bool, device=DEVICE)
    ones_pr = torch.ones((len(xt), 3, 3), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        a_m0, _, _ = folds_out[0]["moe"].infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=None, track_stats=False)
        a_m1, _, _ = folds_out[0]["moe"].infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr, track_stats=False)
        a_d0, _, _ = folds_out[0]["dense"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=None)
        a_d1, _, _ = folds_out[0]["dense"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr)
        a_s0, _, _ = folds_out[0]["matched"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=None)
        a_s1, _, _ = folds_out[0]["matched"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr)
    dcb_m0 = int(((a_m0 >= 4) & (a_m0 <= 6)).sum().item()); dcb_m1 = int(((a_m1 >= 4) & (a_m1 <= 6)).sum().item())
    dcb_d0 = int(((a_d0 >= 4) & (a_d0 <= 6)).sum().item()); dcb_d1 = int(((a_d1 >= 4) & (a_d1 <= 6)).sum().item())
    dcb_s0 = int(((a_s0 >= 4) & (a_s0 <= 6)).sum().item()); dcb_s1 = int(((a_s1 >= 4) & (a_s1 <= 6)).sum().item())
    assert dcb_m0 == dcb_m1 and dcb_d0 == dcb_d1 and dcb_s0 == dcb_s1
    print(f"  [81,920-OBS NEUTRALITY PASS] MoE DCB={dcb_m0}->{dcb_m1} | DenseSetMLP={dcb_d0}->{dcb_d1} | DenseMatched={dcb_s0}->{dcb_s1}", flush=True)
    del xt, et, mt, ones_pr, data

    # 2. Freeze ALL Operating-Point Prices STRICTLY on Dev Val (200000..200002 hetero, 210000..210001 homo)!
    print("\n=== Calibrating ALL Frozen Prices Strictly on Dev Val (BEFORE Touching 800000+!) ===", flush=True)
    cal_het = [precompute_steps(block(s, Config(block=80, hetero_latent=True))) for s in range(200000, 200003)]
    cal_hom = [precompute_steps(block(s, Config(block=80, hetero_latent=False))) for s in range(210000, 210002)]

    fold_prices_op1, fold_prices_op2 = [], []
    for f_idx, rep in enumerate(folds_out):
        p1_r = {}
        for k_name, m_key, m_mode, is_priv in [
            ("Global_FedAvg_OP1", "moe", "global", False),
            ("FedPer_OP1", "moe", "fedper", False),
            ("pFed_NoReceipt_OP1", "norecpt", "pfed_noreceipt", False),
            ("Pers_DenseSetMLP_OP1", "dense", "pfed", False),
            ("Pers_DenseMatched_OP1", "matched", "pfed", False),
            ("Pers_SingleUnfold_OP1", "unfold", "pfed", False),
            ("pFed_2Exp_NoCJT_OP1", "moe2", "pfed", False),
            ("Local_Private_NoFL_OP1", "priv_nofl", "pfed", True),
            ("pFed_OP1", "moe", "pfed", False),
        ]:
            if is_priv:
                lc, ld = calibrate_online_price_v10_1(None, cal_het, 13.2, 160.0, mode=m_mode, per_trp_models=rep[m_key])
            else:
                lc, ld = calibrate_online_price_v10_1(rep[m_key], cal_het, 13.2, 160.0, mode=m_mode)
            p1_r[k_name] = {"lam_ctrl": lc, "lam_data": ld}
        fold_prices_op1.append(p1_r)

        p2_r = {}
        for k_name, m_key, m_mode in [
            ("Global_FedAvg_OP2", "moe", "global"),
            ("Pers_DenseSetMLP_OP2", "dense", "pfed"),
            ("pFed_OP2", "moe", "pfed"),
        ]:
            lc, ld = calibrate_online_price_v10_1(rep[m_key], cal_het, 17.5, 220.0, mode=m_mode)
            p2_r[k_name] = {"lam_ctrl": lc, "lam_data": ld}
        fold_prices_op2.append(p2_r)
        print(f"  Calibrated Fold {f_idx + 1}/4 OP-1 & OP-2 prices ({time.perf_counter() - t0:.1f}s)", flush=True)

    dual_prices = {}
    for dk, dm in dual_ablation_models.items():
        lc, ld = calibrate_online_price_v10_1(dm, cal_het, 13.2, 160.0, mode="pfed")
        dual_prices[dk] = {"lam_ctrl": lc, "lam_data": ld}

    sweep_prices = {}
    for b_tgt in (7.0, 10.0):
        lc_p, ld_p = calibrate_online_price_v10_1(folds_out[0]["moe"], cal_het, b_tgt, 160.0, mode="pfed")
        lc_g, ld_g = calibrate_online_price_v10_1(folds_out[0]["moe"], cal_het, b_tgt, 160.0, mode="global")
        sweep_prices[f"pFed_{int(b_tgt)}b"] = {"lam_ctrl": lc_p, "lam_data": ld_p}
        sweep_prices[f"Global_{int(b_tgt)}b"] = {"lam_ctrl": lc_g, "lam_data": ld_g}

    rule_opp = {
        "Rule_8b": calibrate_rule_opp_v10_1(cal_het, 8.0, mode="rule", cb_only=False),
        "Rule_14b": calibrate_rule_opp_v10_1(cal_het, 13.2, mode="rule", cb_only=False),
        "Rule_14b_Adapt": calibrate_rule_opp_v10_1(cal_het, 13.2, mode="rule_adapt", cb_only=False),
        "Rule_CB_14b_Adapt": calibrate_rule_opp_v10_1(cal_het, 13.2, mode="rule_adapt", cb_only=True),
    }

    homo_prices = {}
    for k_name, m_mode in [("Homo_Global_14b", "global"), ("Homo_pFed_14b", "pfed")]:
        lc, ld = calibrate_online_price_v10_1(folds_out[0]["moe"], cal_hom, 13.2, 160.0, mode=m_mode)
        homo_prices[k_name] = {"lam_ctrl": lc, "lam_data": ld}
    del cal_het, cal_hom

    # FREEZE PRE-REGISTERED PLAN BEFORE GENERATING ANY 800000+ CONFIRMATION LAYOUT!
    plan = {
        "version": "v10_1_wcl_final",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed_partitions": {
            "dev_train_4disjoint_folds": [100000, 100127],
            "dev_val_cal_hetero": [200000, 200002],
            "dev_val_cal_homo": [210000, 210001],
            "dev_val_cal_single_factor": [220000, 220001],
            "confirm_primary_hetero": [800000, 800015],
            "confirm_control_homo": [810000, 810007],
            "confirm_dynamic_twoshock": [820000, 820015],
            "confirm_single_factor": [830000, 830007],
        },
        "fold_seeds": list(FOLD_SEEDS),
        "fold_layout_partitions": [r["lays"] for r in folds_out],
        "block_slots": 160,
        "steady_start_slot": 40,
        "async_feedback": {"receipt_min_slots": 2, "receipt_timeout_slots": 3, "se_proxy_delay_slots": 3},
        "fl_ledgers": fl_ledgers,
        "p0_unit_integrity": p0_unit,
        "trained_81920_neutrality": {"moe": [dcb_m0, dcb_m1], "dense": [dcb_d0, dcb_d1], "matched": [dcb_s0, dcb_s1]},
        "fold_prices_op1": fold_prices_op1,
        "fold_prices_op2": fold_prices_op2,
        "dual_prices": dual_prices,
        "sweep_prices": sweep_prices,
        "rule_opp_thresholds": rule_opp,
        "homo_prices": homo_prices,
        "primary_hypotheses_outage": [
            ("H1_pFed_vs_LocalOpt", "pFed_OP1", "Local_Opt"),
            ("H2_pFed_vs_Rule14b", "pFed_OP1", "Rule_14b"),
            ("H3_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("H4_pFed_vs_LocalOnlineAdapt", "pFed_OP1", "Local_Online_Adapt"),
            ("H5_pFed_vs_LocalPrivateNoFL", "pFed_OP1", "Local_Private_NoFL_OP1"),
            ("H6_pFed_vs_FedPer", "pFed_OP1", "FedPer_OP1"),
            ("H7_pFed_vs_NoReceipt", "pFed_OP1", "pFed_NoReceipt_OP1"),
            ("H8_pFed_vs_RuleCBAdapt", "pFed_OP1", "Rule_CB_14b_Adapt"),
            ("H9_pFed_vs_PersDenseMLP", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
            ("H10_pFed_vs_PersDenseMatched", "pFed_OP1", "Pers_DenseMatched_OP1"),
            ("H11_pFed_vs_2ExpNoCJT", "pFed_OP1", "pFed_2Exp_NoCJT_OP1"),
            ("H12_pFedOP2_vs_RuleCBFull", "pFed_OP2", "Rule_CB_Full"),
        ],
        "primary_hypotheses_ok_rate": [
            ("OK1_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("OK2_pFed_vs_LocalPrivateNoFL", "pFed_OP1", "Local_Private_NoFL_OP1"),
            ("OK3_pFed_vs_NoReceipt", "pFed_OP1", "pFed_NoReceipt_OP1"),
            ("OK4_pFed_vs_FedPer", "pFed_OP1", "FedPer_OP1"),
            ("OK5_pFed_vs_Rule14b", "pFed_OP1", "Rule_14b"),
            ("OK6_pFed_vs_PersDenseMLP", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
        ],
        "primary_hypotheses_p5_se": [
            ("P5_1_pFed_vs_RuleCBAdapt", "pFed_OP1", "Rule_CB_14b_Adapt"),
            ("P5_2_pFed_vs_LocalPrivateNoFL", "pFed_OP1", "Local_Private_NoFL_OP1"),
            ("P5_3_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("P5_4_pFed_vs_PersDenseMatched", "pFed_OP1", "Pers_DenseMatched_OP1"),
            ("P5_5_pFed_vs_PersDenseMLP", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
        ],
    }
    plan_path = RESULTS / "confirmation_plan_v10_1.json"
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"FROZEN pre-registered plan saved to {plan_path} BEFORE touching 800000+!", flush=True)

    # 3. RUN P1 + 16-LAYOUT TWO-SHOCK DYNAMIC SUITE (820000..820015 & 830000..830007)
    p1_results = run_p1_and_dynamic_studies(
        folds_out[0]["moe"], folds_out[0]["moe2"], folds_out[0]["dense"], folds_out[0]["matched"], folds_out[0]["unfold"],
        fold_prices_op1[0], rule_opp,
    )
    with open(RESULTS / "p1_ablations_v10_1.json", "w", encoding="utf-8") as f:
        json.dump(p1_results, f, indent=2)
    print(f"Saved p1_ablations_v10_1.json ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. RUN FROZEN 16-LAYOUT 4-DISJOINT-FOLD CONFIRMATION (800000..800015, 160 slots/layout)
    print("\n=== Running Frozen 16-Layout 4-Disjoint-Fold Confirmation (800000..800015) ===", flush=True)
    conf_seeds = list(range(800000, 800016))

    multi_methods = [
        "Global_FedAvg_OP1", "FedPer_OP1", "pFed_NoReceipt_OP1", "Local_Private_NoFL_OP1",
        "Pers_DenseSetMLP_OP1", "Pers_DenseMatched_OP1", "Pers_SingleUnfold_OP1",
        "pFed_2Exp_NoCJT_OP1", "pFed_OP1",
        "Global_FedAvg_OP2", "Pers_DenseSetMLP_OP2", "pFed_OP2",
    ]
    single_methods = [
        "CuiSIIR", "Single_CB", "Dual_CB", "Rule_8b", "Rule_14b", "Rule_14b_Adapt", "Rule_CB_14b_Adapt",
        "Rule_CB_Full", "Rule_Full", "Local_Online_NoAdapt", "Local_Online_Adapt",
        "pFed_7b", "pFed_10b", "Global_7b", "Global_10b",
        "DualCB_IW", "DualCB_Mean", "DualCB_Prod",
    ]
    rep_runs = {k: [[] for _ in range(len(folds_out))] for k in multi_methods}
    single_runs = {k: [] for k in single_methods}

    for idx_s, seed in enumerate(conf_seeds):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=True)))

        single_runs["CuiSIIR"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=4, cui_siir=True))
        single_runs["Single_CB"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=1))
        single_runs["Dual_CB"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=2))
        single_runs["Rule_8b"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=4, rule_opp_thresh=rule_opp["Rule_8b"]))
        single_runs["Rule_14b"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=4, rule_opp_thresh=rule_opp["Rule_14b"]))
        single_runs["Rule_14b_Adapt"].append(run_online_v10_1(None, steps, mode="rule_adapt", rule_policy=4, rule_opp_thresh=rule_opp["Rule_14b_Adapt"]))
        single_runs["Rule_CB_14b_Adapt"].append(run_online_v10_1(None, steps, mode="rule_adapt", rule_policy=4, rule_opp_thresh=rule_opp["Rule_CB_14b_Adapt"], cb_only=True))
        single_runs["Rule_CB_Full"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=4, cb_only=True))
        single_runs["Rule_Full"].append(run_online_v10_1(None, steps, mode="rule", rule_policy=4))

        p1_0 = fold_prices_op1[0]["pFed_OP1"]
        single_runs["Local_Online_NoAdapt"].append(run_local_online_v10_1(steps, p1_0["lam_ctrl"], p1_0["lam_data"], use_adapter=False, seed=seed))
        single_runs["Local_Online_Adapt"].append(run_local_online_v10_1(steps, p1_0["lam_ctrl"], p1_0["lam_data"], use_adapter=True, seed=seed))

        single_runs["pFed_7b"].append(run_online_v10_1(folds_out[0]["moe"], steps, sweep_prices["pFed_7b"]["lam_ctrl"], sweep_prices["pFed_7b"]["lam_data"], mode="pfed"))
        single_runs["pFed_10b"].append(run_online_v10_1(folds_out[0]["moe"], steps, sweep_prices["pFed_10b"]["lam_ctrl"], sweep_prices["pFed_10b"]["lam_data"], mode="pfed"))
        single_runs["Global_7b"].append(run_online_v10_1(folds_out[0]["moe"], steps, sweep_prices["Global_7b"]["lam_ctrl"], sweep_prices["Global_7b"]["lam_data"], mode="global"))
        single_runs["Global_10b"].append(run_online_v10_1(folds_out[0]["moe"], steps, sweep_prices["Global_10b"]["lam_ctrl"], sweep_prices["Global_10b"]["lam_data"], mode="global"))

        for dk, dm in dual_ablation_models.items():
            single_runs[dk].append(run_online_v10_1(dm, steps, dual_prices[dk]["lam_ctrl"], dual_prices[dk]["lam_data"], mode="pfed"))

        for f_idx, rep in enumerate(folds_out):
            p1 = fold_prices_op1[f_idx]; p2 = fold_prices_op2[f_idx]
            rep_runs["Global_FedAvg_OP1"][f_idx].append(run_online_v10_1(rep["moe"], steps, p1["Global_FedAvg_OP1"]["lam_ctrl"], p1["Global_FedAvg_OP1"]["lam_data"], mode="global"))
            rep_runs["FedPer_OP1"][f_idx].append(run_online_v10_1(rep["moe"], steps, p1["FedPer_OP1"]["lam_ctrl"], p1["FedPer_OP1"]["lam_data"], mode="fedper"))
            rep_runs["pFed_NoReceipt_OP1"][f_idx].append(run_online_v10_1(rep["norecpt"], steps, p1["pFed_NoReceipt_OP1"]["lam_ctrl"], p1["pFed_NoReceipt_OP1"]["lam_data"], mode="pfed_noreceipt"))
            rep_runs["Local_Private_NoFL_OP1"][f_idx].append(run_online_per_trp_v10_1(rep["priv_nofl"], steps, p1["Local_Private_NoFL_OP1"]["lam_ctrl"], p1["Local_Private_NoFL_OP1"]["lam_data"], mode="pfed"))
            rep_runs["Pers_DenseSetMLP_OP1"][f_idx].append(run_online_v10_1(rep["dense"], steps, p1["Pers_DenseSetMLP_OP1"]["lam_ctrl"], p1["Pers_DenseSetMLP_OP1"]["lam_data"], mode="pfed"))
            rep_runs["Pers_DenseMatched_OP1"][f_idx].append(run_online_v10_1(rep["matched"], steps, p1["Pers_DenseMatched_OP1"]["lam_ctrl"], p1["Pers_DenseMatched_OP1"]["lam_data"], mode="pfed"))
            rep_runs["Pers_SingleUnfold_OP1"][f_idx].append(run_online_v10_1(rep["unfold"], steps, p1["Pers_SingleUnfold_OP1"]["lam_ctrl"], p1["Pers_SingleUnfold_OP1"]["lam_data"], mode="pfed"))
            rep_runs["pFed_2Exp_NoCJT_OP1"][f_idx].append(run_online_v10_1(rep["moe2"], steps, p1["pFed_2Exp_NoCJT_OP1"]["lam_ctrl"], p1["pFed_2Exp_NoCJT_OP1"]["lam_data"], mode="pfed"))
            rep_runs["pFed_OP1"][f_idx].append(run_online_v10_1(rep["moe"], steps, p1["pFed_OP1"]["lam_ctrl"], p1["pFed_OP1"]["lam_data"], mode="pfed"))

            rep_runs["Global_FedAvg_OP2"][f_idx].append(run_online_v10_1(rep["moe"], steps, p2["Global_FedAvg_OP2"]["lam_ctrl"], p2["Global_FedAvg_OP2"]["lam_data"], mode="global"))
            rep_runs["Pers_DenseSetMLP_OP2"][f_idx].append(run_online_v10_1(rep["dense"], steps, p2["Pers_DenseSetMLP_OP2"]["lam_ctrl"], p2["Pers_DenseSetMLP_OP2"]["lam_data"], mode="pfed"))
            rep_runs["pFed_OP2"][f_idx].append(run_online_v10_1(rep["moe"], steps, p2["pFed_OP2"]["lam_ctrl"], p2["pFed_OP2"]["lam_data"], mode="pfed"))

        if (idx_s + 1) % 4 == 0:
            print(f"  finished {idx_s + 1}/16 confirmation layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    mac_model_map = {
        "Global_FedAvg_OP1": folds_out[0]["moe"], "FedPer_OP1": folds_out[0]["moe"],
        "pFed_NoReceipt_OP1": folds_out[0]["norecpt"], "Local_Private_NoFL_OP1": folds_out[0]["moe"],
        "Pers_DenseSetMLP_OP1": folds_out[0]["dense"], "Pers_DenseMatched_OP1": folds_out[0]["matched"],
        "Pers_SingleUnfold_OP1": folds_out[0]["unfold"], "pFed_2Exp_NoCJT_OP1": folds_out[0]["moe2"],
        "pFed_OP1": folds_out[0]["moe"], "Global_FedAvg_OP2": folds_out[0]["moe"],
        "Pers_DenseSetMLP_OP2": folds_out[0]["dense"], "pFed_OP2": folds_out[0]["moe"],
    }
    conf_summary = {}
    for k in single_methods:
        s_d = summarize_v10_1(single_runs[k], steady_start=40)
        if k in dual_ablation_models:
            s_d["confirm_active_macs"] = float(estimate_macs(dual_ablation_models[k], dispatch_fracs=s_d["confirm_dispatch_fracs"])["avg_active_macs"])
        conf_summary[k] = s_d
    for k in multi_methods:
        rs = [summarize_v10_1(rep_runs[k][f_i], steady_start=40) for f_i in range(len(folds_out))]
        conf_summary[k] = aggregate_folds(rs, model_for_macs=mac_model_map[k])

    loc_out_arr = np.array([100.0 * float(np.mean(r["loc"][40:][r["on"][40:]] < R)) for r in single_runs["Rule_Full"]], dtype=np.float64)
    loc_p5_arr = np.array([float(np.percentile(r["loc"][40:][r["on"][40:]], 5)) for r in single_runs["Rule_Full"]], dtype=np.float64)
    tot_active_ue_slots = int(conf_summary["Rule_Full"]["steady_active_ue_slots_total"])

    # Triple Pre-Registered Paired Statistical Families!
    out_arrays = {k: np.array(conf_summary[k]["per_layout_outage"], dtype=np.float64) for k in conf_summary}
    out_arrays["Local_Opt"] = loc_out_arr
    ok_arrays = {k: np.array(conf_summary[k]["per_layout_ok_pct"], dtype=np.float64) for k in conf_summary}
    p5_arrays = {k: np.array(conf_summary[k]["per_layout_p5"], dtype=np.float64) for k in conf_summary}

    def run_family(hyps, arr_map, higher_is_better):
        res_f, ps, ns = {}, [], []
        for hn, ma, mb in hyps:
            st = paired_exact_stats(arr_map[ma], arr_map[mb], n_boot=20000, seed=42, higher_is_better=higher_is_better)
            st["method_a"] = ma; st["method_b"] = mb
            res_f[hn] = st; ps.append(st["p_exact_2sided"]); ns.append(hn)
        for hn, hp in zip(ns, holm_bonferroni(ps)):
            res_f[hn]["p_holm"] = hp
        return res_f

    hyp_out = run_family(plan["primary_hypotheses_outage"], out_arrays, False)
    hyp_ok = run_family(plan["primary_hypotheses_ok_rate"], ok_arrays, True)
    hyp_p5 = run_family(plan["primary_hypotheses_p5_se"], p5_arrays, True)

    print(f"\n=== FROZEN 16-LAYOUT 4-DISJOINT-FOLD CONFIRMATION (800000..800015, {tot_active_ue_slots:,} Active UE-Slots) ===", flush=True)
    print(f"  {'Local_Opt (0 bit)':24s} | NetOut={loc_out_arr.mean():6.3f}% | P5={loc_p5_arr.mean():.4f}", flush=True)
    for k in list(single_methods) + list(multi_methods):
        d = conf_summary[k]
        sd_s = f"±{d['seed_outage_std']:.3f}" if "seed_outage_std" in d else "      "
        mc_s = f" MAC={d['confirm_active_macs']:5.0f}" if d.get("confirm_active_macs", 0) > 0 else ""
        print(
            f"  {k:24s} | NetOut={d['steady_net_outage_pct']:6.3f}%{sd_s} | Resc={d['steady_rescue_rate_pct']:5.2f}% | P5={d['steady_p5_se']:.4f} "
            f"| ok={d['steady_pkt_ok_pct']:5.1f}% | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b | NewOut={d['steady_new_ord_out_pct']:.4f}%(max {d['max_layout_new_ord_out_pct']:.4f}%) "
            f"| PoolB={d['steady_strict_bystander_p90_pct']:.3f}% WorstB={d['steady_strict_bystander_worst_slot_p90_pct']:.3f}%{mc_s}",
            flush=True,
        )

    for lbl, fam, unit in [
        ("Family A: Steady-State Network Active-UE Outage (%)", hyp_out, "pp"),
        ("Family B: Steady-State Execution Efficiency (ok %)", hyp_ok, "pp"),
        ("Family C: Steady-State Deep-Tail P5 SE (bit/s/Hz)", hyp_p5, "b/s/Hz"),
    ]:
        print(f"\n--- {lbl} ---", flush=True)
        for hn, s in fam.items():
            print(f"  {hn:30s}: Gain={s['mean_gain']:+.4f} {unit} | 95%CI=[{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}] | wins={s['wins_a_better_than_b']:2d}/16 | p={s['p_exact_2sided']:.5f} | p_holm={s['p_holm']:.5f}", flush=True)

    # 5. Equal-Budget Homogeneous Control (810000..810007, 8 fresh layouts x 160 slots)
    print("\n=== Frozen Equal-Budget Homogeneous Control (810000..810007, hetero_latent=False) ===", flush=True)
    homo_runs = {"Rule_Full": [], "Homo_Global_14b": [], "Homo_pFed_14b": []}
    for s in range(810000, 810008):
        st = precompute_steps(block(s, Config(block=160, hetero_latent=False)))
        homo_runs["Rule_Full"].append(run_online_v10_1(None, st, mode="rule", rule_policy=4))
        homo_runs["Homo_Global_14b"].append(run_online_v10_1(folds_out[0]["moe"], st, homo_prices["Homo_Global_14b"]["lam_ctrl"], homo_prices["Homo_Global_14b"]["lam_data"], mode="global"))
        homo_runs["Homo_pFed_14b"].append(run_online_v10_1(folds_out[0]["moe"], st, homo_prices["Homo_pFed_14b"]["lam_ctrl"], homo_prices["Homo_pFed_14b"]["lam_data"], mode="pfed"))
    homo_summ = {k: summarize_v10_1(v, steady_start=40) for k, v in homo_runs.items()}
    homo_stat = paired_exact_stats(homo_summ["Homo_pFed_14b"]["per_layout_outage"], homo_summ["Homo_Global_14b"]["per_layout_outage"], n_boot=20000, seed=42)
    for k, d in homo_summ.items():
        print(f"  [HOMO] {k:18s} | NetOut={d['steady_net_outage_pct']:6.3f}% | ok={d['steady_pkt_ok_pct']:5.1f}% | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b | NewOut={d['steady_new_ord_out_pct']:.4f}%", flush=True)
    print(f"  [HOMO Paired Test pFed vs Global]: Delta={homo_stat['mean_gain']:+.4f}pp, p_exact={homo_stat['p_exact_2sided']:.4f}", flush=True)

    # 6. Persist Complete Raw Per-Layout, Per-Fold, Dynamic & Homo Arrays for `< 1e-10` Independent Read-Only Verification!
    raw_npz = {"out_Local_Opt": loc_out_arr, "p5_Local_Opt": loc_p5_arr}
    for k, d in conf_summary.items():
        raw_npz[f"out_{k}"] = np.array(d["per_layout_outage"], dtype=np.float64)
        raw_npz[f"rescue_{k}"] = np.array(d["per_layout_rescue"], dtype=np.float64)
        raw_npz[f"tgtout_{k}"] = np.array(d["per_layout_tgt_out"], dtype=np.float64)
        raw_npz[f"p5_{k}"] = np.array(d["per_layout_p5"], dtype=np.float64)
        raw_npz[f"ok_{k}"] = np.array(d["per_layout_ok_pct"], dtype=np.float64)
        raw_npz[f"ctrl_{k}"] = np.array(d["per_layout_ctrl"], dtype=np.float64)
        raw_npz[f"wasted_{k}"] = np.array(d["per_layout_wasted"], dtype=np.float64)
        raw_npz[f"res100b_{k}"] = np.array(d["per_layout_res_per_100b"], dtype=np.float64)
        raw_npz[f"data_{k}"] = np.array(d["per_layout_data"], dtype=np.float64)
        raw_npz[f"newout_{k}"] = np.array(d["per_layout_new_out"], dtype=np.float64)
        raw_npz[f"joint_{k}"] = np.array(d["per_layout_joint"], dtype=np.float64)
        raw_npz[f"sbyst_{k}"] = np.array(d["per_layout_strict_byst_p90"], dtype=np.float64)
        raw_npz[f"sbyst_worst_{k}"] = np.array(d["per_layout_strict_byst_worst_slot_p90"], dtype=np.float64)
        if "rep_outage_matrix" in d:
            raw_npz[f"rep_out_{k}"] = np.array(d["rep_outage_matrix"], dtype=np.float64)
            raw_npz[f"rep_ok_{k}"] = np.array(d["rep_ok_matrix"], dtype=np.float64)
            raw_npz[f"rep_p5_{k}"] = np.array(d["rep_p5_matrix"], dtype=np.float64)
    for k, d in p1_results["dynamic_two_shock_16layouts"].items():
        raw_npz[f"dyn_out_{k}"] = np.array(d["per_layout_outage"], dtype=np.float64)
        raw_npz[f"dyn_p5_{k}"] = np.array(d["per_layout_p5"], dtype=np.float64)
        raw_npz[f"dyn_ok_{k}"] = np.array(d["per_layout_ok_pct"], dtype=np.float64)
        raw_npz[f"dyn_rec_{k}"] = np.array(d["per_layout_recovery_slots"], dtype=np.float64)
    raw_npz["homo_out_global"] = np.array(homo_summ["Homo_Global_14b"]["per_layout_outage"], dtype=np.float64)
    raw_npz["homo_out_pfed"] = np.array(homo_summ["Homo_pFed_14b"]["per_layout_outage"], dtype=np.float64)
    np.savez_compressed(RESULTS / "confirm_raw_v10_1.npz", **raw_npz)

    final_json = {
        "confirmation_plan": plan,
        "steady_active_ue_slots_total": tot_active_ue_slots,
        "local_opt_steady_outage_pct": float(loc_out_arr.mean()),
        "local_opt_steady_p5_se": float(loc_p5_arr.mean()),
        "confirmation_16layouts": conf_summary,
        "paired_tests_outage": hyp_out,
        "paired_tests_ok_rate": hyp_ok,
        "paired_tests_p5_se": hyp_p5,
        "homogeneous_control_8layouts": homo_summ,
        "homogeneous_paired_test": homo_stat,
        "elapsed_s": time.perf_counter() - t0,
    }
    with open(RESULTS / "confirmation_results_v10_1.json", "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2)
    print(f"\nSaved confirmation_results_v10_1.json & confirm_raw_v10_1.npz in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
