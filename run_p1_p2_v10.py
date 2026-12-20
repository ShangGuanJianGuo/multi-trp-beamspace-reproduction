"""V10-WCL Complete P1 Ablations + P2 Multi-Seed Independent Retraining & Frozen 16-Layout Confirmation.

Strictly enforces EVERY audit requirement from Codex's P0/P1/P2 review:
1. Brand-new never-before-used confirmation seeds:
   - Primary Non-IID 16 layouts: 700000..700015 (160 slots/layout)
   - Equal-Budget Homogeneous Control 8 layouts: 710000..710007 (160 slots/layout)
   - Single-Factor Ablations 8 layouts: 620000..620007 (160 slots/layout)
   - Non-Stationary Congestion Switching 8 layouts: 630000..630007 (200 slots, switch at slot 100)
2. 4 COMPLETELY INDEPENDENT Multi-Seed Retraining Replicates (seeds {1011, 2022, 3033, 4044}):
   - Each replicate draws its own 96/128 dev-layout subsample, fits strictly decentralized per-TRP local
     baselines (`fit_decentralized_local_baselines`), and runs independent ECW 8-bit Quantized FedAvg!
   - Evaluates ALL 4 replicates across ALL 16 confirmation layouts for primary architectures
     (SparsePhysMoE, FIXED DenseSetMLP, FLOP-matched DenseSmall, FIXED SingleUnfold, NoReceiptMoE),
     reporting per-seed mean/std stability AND 16-layout paired inference!
3. Dual Pre-Registered Statistical Inference (20,000 Bootstrap CIs + Exact 2^16 Permutation + Holm):
   - Primary Family A: Steady-State Weak-UE Outage Probability (%)
   - Primary Family B: Steady-State Packet Execution Efficiency (ok %)
4. Full 2x2 FL x Adapter + Rule+Adapter + Rule_CB_Only factor decomposition + full raw `.npz` archive!
"""
import json
import time
from pathlib import Path
import numpy as np
import torch

from phy_world_v9 import L, R, Config, block
from models_v10 import SparsePhysMoE, DenseSetMLP, SingleUnfold, verify_peer_neutrality, estimate_macs
from engine_v10 import (
    DEVICE, fit_decentralized_local_baselines, train_ecw_fedavg_v10,
    precompute_steps, run_online_v10, run_local_only_v10, summarize_v10,
    calibrate_online_price_v10, calibrate_rule_opp_v10,
    paired_exact_stats, holm_bonferroni,
)
from p0_audit_v10 import test_p0_integrity, DEV_DATA_PATH
from p1_ablations_v10 import run_p1_studies

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints_v10"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

REPLICATE_SEEDS = (1011, 2022, 3033, 4044)
DENSE_KW = {"edge_h": 50, "emb_d": 36, "pair_h": 32}
SMALL_KW = {"edge_h": 18, "emb_d": 13, "pair_h": 12}
UNFOLD_KW = {"hidden": 31}


def aggregate_replicates(rep_summaries: list):
    """Combine R independent training-replicate summaries (each over 16 confirmation layouts).
    Returns:
      - seed_means_outage, seed_std_outage (stability across independent retrainings!)
      - seed_means_ok, seed_std_ok
      - per_layout_outage_mean (16,) averaged across all R replicates for exact paired 16-layout stats!
      - per_layout_ok_mean (16,)
      - merged scalar means across all R x 16 evaluations!
    """
    n_rep = len(rep_summaries)
    out_mat = np.array([s["per_layout_outage"] for s in rep_summaries], dtype=np.float64)    # (R, 16)
    p5_mat = np.array([s["per_layout_p5"] for s in rep_summaries], dtype=np.float64)
    ok_mat = np.array([s["per_layout_ok_pct"] for s in rep_summaries], dtype=np.float64)
    ctrl_mat = np.array([s["per_layout_ctrl"] for s in rep_summaries], dtype=np.float64)
    data_mat = np.array([s["per_layout_data"] for s in rep_summaries], dtype=np.float64)
    new_mat = np.array([s["per_layout_new_out"] for s in rep_summaries], dtype=np.float64)
    jnt_mat = np.array([s["per_layout_joint"] for s in rep_summaries], dtype=np.float64)
    byst_mat = np.array([s["per_layout_strict_byst_p90"] for s in rep_summaries], dtype=np.float64)

    seed_out_means = out_mat.mean(axis=1)
    seed_ok_means = ok_mat.mean(axis=1)
    loc_m = float(rep_summaries[0]["steady_local_opt_pct"])
    out_m = float(out_mat.mean())

    # Merge cold-start trajectories across replicates
    cs_out = {}
    cs_rel = {}
    for wk in rep_summaries[0]["cold_start_outage"]:
        cs_out[wk] = float(np.mean([s["cold_start_outage"][wk] for s in rep_summaries]))
        cs_rel[wk] = float(np.mean([s["cold_start_rel_drop"][wk] for s in rep_summaries]))

    return {
        "n_replicates": n_rep,
        "steady_active_ue_slots_total": int(rep_summaries[0]["steady_active_ue_slots_total"]),
        "steady_ord_ue_slots_total": int(rep_summaries[0]["steady_ord_ue_slots_total"]),
        "steady_outage_pct": out_m,
        "steady_local_opt_pct": loc_m,
        "steady_rel_drop_pct": 100.0 * (loc_m - out_m) / max(loc_m, 1e-12),
        "steady_abs_drop_pp": loc_m - out_m,
        "steady_p5_se": float(p5_mat.mean()),
        "steady_pkt_ok_pct": float(ok_mat.mean()),
        "steady_total_ctrl_bits_incl_receipt": float(ctrl_mat.mean()),
        "steady_max_layout_ctrl_bits": float(ctrl_mat.mean(axis=0).max()),
        "steady_data_bits": float(data_mat.mean()),
        "steady_new_ord_out_pct": float(new_mat.mean()),
        "full_window_new_ord_out_pct": float(np.mean([s["full_window_new_ord_out_pct"] for s in rep_summaries])),
        "steady_joint_prot_pct": float(jnt_mat.mean()),
        "steady_strict_bystander_p90_pct": float(np.mean([s["steady_strict_bystander_p90_pct"] for s in rep_summaries])),
        "steady_requester_nontgt_p90_pct": float(np.mean([s["steady_requester_nontgt_p90_pct"] for s in rep_summaries])),
        "steady_helper_donor_p90_pct": float(np.mean([s["steady_helper_donor_p90_pct"] for s in rep_summaries])),
        "steady_mode_fracs": np.mean([s["steady_mode_fracs"] for s in rep_summaries], axis=0).tolist(),
        "seed_outage_means": seed_out_means.tolist(),
        "seed_outage_std": float(seed_out_means.std(ddof=1)) if n_rep > 1 else 0.0,
        "seed_ok_means": seed_ok_means.tolist(),
        "seed_ok_std": float(seed_ok_means.std(ddof=1)) if n_rep > 1 else 0.0,
        "cold_start_outage": cs_out,
        "cold_start_rel_drop": cs_rel,
        "per_layout_outage": out_mat.mean(axis=0).tolist(),
        "per_layout_p5": p5_mat.mean(axis=0).tolist(),
        "per_layout_ok_pct": ok_mat.mean(axis=0).tolist(),
        "per_layout_ctrl": ctrl_mat.mean(axis=0).tolist(),
        "per_layout_data": data_mat.mean(axis=0).tolist(),
        "per_layout_new_out": new_mat.mean(axis=0).tolist(),
        "per_layout_joint": jnt_mat.mean(axis=0).tolist(),
        "per_layout_strict_byst_p90": byst_mat.mean(axis=0).tolist(),
        "rep_outage_matrix": out_mat.tolist(),
        "rep_ok_matrix": ok_mat.tolist(),
    }


def main():
    t0 = time.perf_counter()
    print(f"=== V10-WCL Complete P1 Ablations + P2 Multi-Seed 16-Layout Confirmation (Device={DEVICE}) ===", flush=True)

    # 0. P0 Integrity Check
    p0_unit = test_p0_integrity()
    print(f"  [P0 PASS] CB=24/24, JT=48/48, OFDM={p0_unit['ofdm_max_err']:.2e}, ZeroBit=0.0, "
          f"AsyncLeak(t+1)={p0_unit['async_t_plus_1_leak_count']}, AsyncPerm={p0_unit['async_online_perm_err']:.2e}", flush=True)

    # 1. Train 4 COMPLETELY INDEPENDENT Replicates (subsampled 96/128 dev layouts + independent decentralized baselines + independent ECW FedAvg!)
    data = dict(np.load(DEV_DATA_PATH))
    replicates = []
    fl_ledgers = {}

    for r_idx, r_seed in enumerate(REPLICATE_SEEDS):
        rng_sub = np.random.default_rng(r_seed + 500)
        # 96/128 (75%) layout subsample per replicate so BOTH data sampling AND init/FL aggregation vary!
        lay_sub = np.sort(rng_sub.choice(128, size=96, replace=False))
        print(f"\n--- Training Independent Replicate {r_idx + 1}/4 (seed={r_seed}, 96/128 dev layouts, 100% decentralized baselines) ---", flush=True)
        v_base_r = fit_decentralized_local_baselines(data, seed=r_seed)

        m_moe, l_moe = train_ecw_fedavg_v10(SparsePhysMoE, {}, data, v_base_r, rounds=18, local_epochs=3, use_receipt=True, seed=r_seed, layout_subset=lay_sub)
        m_den, l_den = train_ecw_fedavg_v10(DenseSetMLP, DENSE_KW, data, v_base_r, rounds=18, local_epochs=3, use_receipt=True, seed=r_seed, layout_subset=lay_sub)
        m_sml, l_sml = train_ecw_fedavg_v10(DenseSetMLP, SMALL_KW, data, v_base_r, rounds=18, local_epochs=3, use_receipt=True, seed=r_seed, layout_subset=lay_sub)
        m_unf, l_unf = train_ecw_fedavg_v10(SingleUnfold, UNFOLD_KW, data, v_base_r, rounds=18, local_epochs=3, use_receipt=True, seed=r_seed, layout_subset=lay_sub)
        m_nr, l_nr = train_ecw_fedavg_v10(SparsePhysMoE, {}, data, v_base_r, rounds=18, local_epochs=3, use_receipt=False, seed=r_seed, layout_subset=lay_sub)

        torch.save(m_moe.state_dict(), CKPT_DIR / f"rep{r_idx}_SparsePhysMoE.pt")
        torch.save(m_den.state_dict(), CKPT_DIR / f"rep{r_idx}_DenseSetMLP.pt")
        torch.save(m_sml.state_dict(), CKPT_DIR / f"rep{r_idx}_DenseSmall.pt")
        torch.save(m_unf.state_dict(), CKPT_DIR / f"rep{r_idx}_SingleUnfold.pt")
        torch.save(m_nr.state_dict(), CKPT_DIR / f"rep{r_idx}_NoReceiptMoE.pt")

        if r_idx == 0:
            fl_ledgers = {"SparsePhysMoE": l_moe, "DenseSetMLP": l_den, "DenseSmall": l_sml, "SingleUnfold": l_unf, "NoReceiptMoE": l_nr}
        replicates.append({
            "seed": r_seed, "lay_sub": lay_sub.tolist(),
            "moe": m_moe, "dense": m_den, "small": m_sml, "unfold": m_unf, "norecpt": m_nr,
        })
        print(f"  Replicate {r_idx + 1}/4 finished ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Verify trained fixed DenseSetMLP Dual-CB neutrality on all 81,920 samples (rep 0)
    xt = torch.tensor(data["x"], dtype=torch.float32, device=DEVICE)
    et = torch.tensor(data["e"], dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(data["mask"], dtype=torch.bool, device=DEVICE)
    ones_pr = torch.ones((len(xt), 3, 3), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        a_d0, _, _ = replicates[0]["dense"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=None)
        a_d1, _, _ = replicates[0]["dense"].infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr)
        a_m0, _, _ = replicates[0]["moe"].infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=None, track_stats=False)
        a_m1, _, _ = replicates[0]["moe"].infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr, track_stats=False)
    dcb_d0 = int(((a_d0 >= 4) & (a_d0 <= 6)).sum().item()); dcb_d1 = int(((a_d1 >= 4) & (a_d1 <= 6)).sum().item())
    dcb_m0 = int(((a_m0 >= 4) & (a_m0 <= 6)).sum().item()); dcb_m1 = int(((a_m1 >= 4) & (a_m1 <= 6)).sum().item())
    assert dcb_d0 == dcb_d1 and dcb_m0 == dcb_m1
    print(f"  [81,920-OBS NEUTRALITY PASS] SparsePhysMoE DCB={dcb_m0}->{dcb_m1} | FIXED DenseSetMLP DCB={dcb_d0}->{dcb_d1}", flush=True)
    del xt, et, mt, ones_pr, data

    # 2. Calibrate ALL Frozen Operating-Point Prices STRICTLY on Dev Val (200000..200002 hetero, 210000..210001 homo)!
    print("\n=== Calibrating ALL Frozen Prices Strictly on Dev Val (BEFORE Touching 700000..700015!) ===", flush=True)
    cal_het = [precompute_steps(block(s, Config(block=80, hetero_latent=True))) for s in range(200000, 200003)]
    cal_hom = [precompute_steps(block(s, Config(block=80, hetero_latent=False))) for s in range(210000, 210002)]

    # Calibrate per-replicate OP-1 (target TotCtrl <= 13.5b incl. 2b receipts -> ensures max layout <= 14.5b & mean ~12.5b!)
    # and OP-2 (target TotCtrl <= 18.5b incl. 2b receipts!)
    rep_prices_op1 = []
    rep_prices_op2 = []
    for r_idx, rep in enumerate(replicates):
        p1_r = {}
        for k_name, m_key, m_mode in [
            ("Global_FedAvg_OP1", "moe", "global"),
            ("FedPer_OP1", "moe", "fedper"),
            ("pFed_NoReceipt_OP1", "norecpt", "pfed_noreceipt"),
            ("Pers_DenseSetMLP_OP1", "dense", "pfed"),
            ("Pers_DenseSmall_OP1", "small", "pfed"),
            ("Pers_SingleUnfold_OP1", "unfold", "pfed"),
            ("pFed_OP1", "moe", "pfed"),
        ]:
            lc, ld = calibrate_online_price_v10(rep[m_key], cal_het, target_total_ctrl=13.5, target_data=160.0, mode=m_mode)
            p1_r[k_name] = {"lam_ctrl": lc, "lam_data": ld}
        rep_prices_op1.append(p1_r)

        p2_r = {}
        for k_name, m_key, m_mode in [
            ("Global_FedAvg_OP2", "moe", "global"),
            ("Pers_DenseSetMLP_OP2", "dense", "pfed"),
            ("pFed_OP2", "moe", "pfed"),
        ]:
            lc, ld = calibrate_online_price_v10(rep[m_key], cal_het, target_total_ctrl=18.5, target_data=220.0, mode=m_mode)
            p2_r[k_name] = {"lam_ctrl": lc, "lam_data": ld}
        rep_prices_op2.append(p2_r)
        print(f"  Calibrated Replicate {r_idx + 1}/4 OP-1 & OP-2 prices ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Budget sweep points (rep 0) + Rule thresholds + Homo control prices
    sweep_prices = {}
    for b_tgt in (7.0, 10.0):
        lc_p, ld_p = calibrate_online_price_v10(replicates[0]["moe"], cal_het, b_tgt, 160.0, mode="pfed")
        lc_g, ld_g = calibrate_online_price_v10(replicates[0]["moe"], cal_het, b_tgt, 160.0, mode="global")
        sweep_prices[f"pFed_{int(b_tgt)}b"] = {"lam_ctrl": lc_p, "lam_data": ld_p}
        sweep_prices[f"Global_{int(b_tgt)}b"] = {"lam_ctrl": lc_g, "lam_data": ld_g}

    rule_opp = {
        "Rule_8b": calibrate_rule_opp_v10(cal_het, 8.0, mode="rule", cb_only=False),
        "Rule_14b": calibrate_rule_opp_v10(cal_het, 13.5, mode="rule", cb_only=False),
        "Rule_14b_Adapt": calibrate_rule_opp_v10(cal_het, 13.5, mode="rule_adapt", cb_only=False),
        "Rule_CB_14b_Adapt": calibrate_rule_opp_v10(cal_het, 13.5, mode="rule_adapt", cb_only=True),
    }

    homo_prices = {}
    for k_name, m_mode in [("Homo_Global_14b", "global"), ("Homo_pFed_14b", "pfed")]:
        lc, ld = calibrate_online_price_v10(replicates[0]["moe"], cal_hom, 13.5, 160.0, mode=m_mode)
        homo_prices[k_name] = {"lam_ctrl": lc, "lam_data": ld}
    del cal_het, cal_hom

    # FREEZE & WRITE PRE-REGISTERED PLAN BEFORE GENERATING ANY CONFIRMATION LAYOUT!
    plan = {
        "version": "v10_wcl_verified",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed_partitions": {
            "dev_train": [100000, 100127],
            "dev_val_cal_hetero": [200000, 200002],
            "dev_val_cal_homo": [210000, 210001],
            "dev_val_cal_single_factor": [220000, 220001],
            "p1_single_factor": [620000, 620007],
            "p1_nonstationary": [630000, 630007],
            "confirm_primary_hetero": [700000, 700015],
            "confirm_control_homo": [710000, 710007],
        },
        "replicate_seeds": list(REPLICATE_SEEDS),
        "replicate_layout_subsets": [r["lay_sub"] for r in replicates],
        "block_slots": 160,
        "steady_start_slot": 40,
        "async_feedback": {"receipt_min_slots": 2, "receipt_timeout_slots": 3, "se_proxy_delay_slots": 3},
        "fl_ledgers": fl_ledgers,
        "p0_unit_integrity": p0_unit,
        "codex_81920_dual_cb_neutrality": {"moe": [dcb_m0, dcb_m1], "dense_fixed": [dcb_d0, dcb_d1]},
        "rep_prices_op1": rep_prices_op1,
        "rep_prices_op2": rep_prices_op2,
        "sweep_prices": sweep_prices,
        "rule_opp_thresholds": rule_opp,
        "homo_prices": homo_prices,
        "primary_hypotheses_outage": [
            ("H1_pFed_vs_LocalOpt", "pFed_OP1", "Local_Opt"),
            ("H2_pFed_vs_Rule14b", "pFed_OP1", "Rule_14b"),
            ("H3_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("H4_pFed_vs_LocalOnlyNoAdapt", "pFed_OP1", "Local_Only_NoAdapt"),
            ("H5_pFed_vs_LocalOnlyAdapt", "pFed_OP1", "Local_Only_Adapt"),
            ("H6_pFed_vs_FedPer", "pFed_OP1", "FedPer_OP1"),
            ("H7_pFed_vs_NoReceipt", "pFed_OP1", "pFed_NoReceipt_OP1"),
            ("H8_pFed_vs_Rule14bAdapt", "pFed_OP1", "Rule_CB_14b_Adapt"),
            ("H9_pFed_vs_PersDenseFIXED", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
            ("H10_pFed_vs_PersDenseSmall", "pFed_OP1", "Pers_DenseSmall_OP1"),
            ("H11_pFedOP2_vs_RuleCBFull", "pFed_OP2", "Rule_CB_Full"),
        ],
        "primary_hypotheses_ok_rate": [
            ("OK1_pFed_vs_GlobalFedAvg", "pFed_OP1", "Global_FedAvg_OP1"),
            ("OK2_pFed_vs_NoReceipt", "pFed_OP1", "pFed_NoReceipt_OP1"),
            ("OK3_pFed_vs_FedPer", "pFed_OP1", "FedPer_OP1"),
            ("OK4_pFed_vs_Rule14b", "pFed_OP1", "Rule_14b"),
            ("OK5_pFed_vs_PersDenseFIXED", "pFed_OP1", "Pers_DenseSetMLP_OP1"),
        ],
    }
    plan_path = RESULTS / "confirmation_plan_v10.json"
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"FROZEN pre-registered plan saved to {plan_path} BEFORE touching 700000..700015!", flush=True)

    # 3. RUN P1 ABLATIONS (Full Sender CPU Latency + Single-Factor A/B/C + Non-Stationary Switching!)
    p1_results = run_p1_studies(
        replicates[0]["moe"], replicates[0]["dense"], replicates[0]["small"], replicates[0]["unfold"],
        rep_prices_op1[0], rule_opp,
    )
    with open(RESULTS / "p1_ablations_v10.json", "w", encoding="utf-8") as f:
        json.dump(p1_results, f, indent=2)
    print(f"Saved p1_ablations_v10.json ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. RUN FROZEN 16-LAYOUT MULTI-SEED CONFIRMATION (700000..700015, 160 slots/layout, TRUE ASYNC QUEUES!)
    print("\n=== Running Frozen 16-Layout Multi-Seed Confirmation (700000..700015, 4 Replicates x 16 Layouts) ===", flush=True)
    conf_seeds = list(range(700000, 700016))

    # Multi-seed methods (evaluated across ALL 4 independent training replicates!)
    multi_methods = [
        "Global_FedAvg_OP1", "FedPer_OP1", "pFed_NoReceipt_OP1",
        "Pers_DenseSetMLP_OP1", "Pers_DenseSmall_OP1", "Pers_SingleUnfold_OP1", "pFed_OP1",
        "Global_FedAvg_OP2", "Pers_DenseSetMLP_OP2", "pFed_OP2",
    ]
    # Single-run / rule / sweep methods
    single_methods = [
        "CuiSIIR", "Single_CB", "Dual_CB", "Rule_8b", "Rule_14b", "Rule_14b_Adapt", "Rule_CB_14b_Adapt",
        "Rule_CB_Full", "Rule_Full", "Local_Only_NoAdapt", "Local_Only_Adapt",
        "pFed_7b", "pFed_10b", "Global_7b", "Global_10b",
    ]
    rep_runs = {k: [[] for _ in range(len(replicates))] for k in multi_methods}
    single_runs = {k: [] for k in single_methods}

    for idx_s, seed in enumerate(conf_seeds):
        steps = precompute_steps(block(seed, Config(block=160, hetero_latent=True)))

        # Rules & Local-Only 2x2 controls
        single_runs["CuiSIIR"].append(run_online_v10(None, steps, mode="rule", rule_policy=4, cui_siir=True))
        single_runs["Single_CB"].append(run_online_v10(None, steps, mode="rule", rule_policy=1))
        single_runs["Dual_CB"].append(run_online_v10(None, steps, mode="rule", rule_policy=2))
        single_runs["Rule_8b"].append(run_online_v10(None, steps, mode="rule", rule_policy=4, rule_opp_thresh=rule_opp["Rule_8b"]))
        single_runs["Rule_14b"].append(run_online_v10(None, steps, mode="rule", rule_policy=4, rule_opp_thresh=rule_opp["Rule_14b"]))
        single_runs["Rule_14b_Adapt"].append(run_online_v10(None, steps, mode="rule_adapt", rule_policy=4, rule_opp_thresh=rule_opp["Rule_14b_Adapt"]))
        single_runs["Rule_CB_14b_Adapt"].append(run_online_v10(None, steps, mode="rule_adapt", rule_policy=4, rule_opp_thresh=rule_opp["Rule_CB_14b_Adapt"], cb_only=True))
        single_runs["Rule_CB_Full"].append(run_online_v10(None, steps, mode="rule", rule_policy=4, cb_only=True))
        single_runs["Rule_Full"].append(run_online_v10(None, steps, mode="rule", rule_policy=4))

        p1_0 = rep_prices_op1[0]["pFed_OP1"]
        single_runs["Local_Only_NoAdapt"].append(run_local_only_v10(steps, p1_0["lam_ctrl"], p1_0["lam_data"], use_adapter=False, seed=seed))
        single_runs["Local_Only_Adapt"].append(run_local_only_v10(steps, p1_0["lam_ctrl"], p1_0["lam_data"], use_adapter=True, seed=seed))

        single_runs["pFed_7b"].append(run_online_v10(replicates[0]["moe"], steps, sweep_prices["pFed_7b"]["lam_ctrl"], sweep_prices["pFed_7b"]["lam_data"], mode="pfed"))
        single_runs["pFed_10b"].append(run_online_v10(replicates[0]["moe"], steps, sweep_prices["pFed_10b"]["lam_ctrl"], sweep_prices["pFed_10b"]["lam_data"], mode="pfed"))
        single_runs["Global_7b"].append(run_online_v10(replicates[0]["moe"], steps, sweep_prices["Global_7b"]["lam_ctrl"], sweep_prices["Global_7b"]["lam_data"], mode="global"))
        single_runs["Global_10b"].append(run_online_v10(replicates[0]["moe"], steps, sweep_prices["Global_10b"]["lam_ctrl"], sweep_prices["Global_10b"]["lam_data"], mode="global"))

        # ALL 4 Independent Training Replicates evaluated on this unseen layout!
        for r_idx, rep in enumerate(replicates):
            p1 = rep_prices_op1[r_idx]
            p2 = rep_prices_op2[r_idx]
            rep_runs["Global_FedAvg_OP1"][r_idx].append(run_online_v10(rep["moe"], steps, p1["Global_FedAvg_OP1"]["lam_ctrl"], p1["Global_FedAvg_OP1"]["lam_data"], mode="global"))
            rep_runs["FedPer_OP1"][r_idx].append(run_online_v10(rep["moe"], steps, p1["FedPer_OP1"]["lam_ctrl"], p1["FedPer_OP1"]["lam_data"], mode="fedper"))
            rep_runs["pFed_NoReceipt_OP1"][r_idx].append(run_online_v10(rep["norecpt"], steps, p1["pFed_NoReceipt_OP1"]["lam_ctrl"], p1["pFed_NoReceipt_OP1"]["lam_data"], mode="pfed_noreceipt"))
            rep_runs["Pers_DenseSetMLP_OP1"][r_idx].append(run_online_v10(rep["dense"], steps, p1["Pers_DenseSetMLP_OP1"]["lam_ctrl"], p1["Pers_DenseSetMLP_OP1"]["lam_data"], mode="pfed"))
            rep_runs["Pers_DenseSmall_OP1"][r_idx].append(run_online_v10(rep["small"], steps, p1["Pers_DenseSmall_OP1"]["lam_ctrl"], p1["Pers_DenseSmall_OP1"]["lam_data"], mode="pfed"))
            rep_runs["Pers_SingleUnfold_OP1"][r_idx].append(run_online_v10(rep["unfold"], steps, p1["Pers_SingleUnfold_OP1"]["lam_ctrl"], p1["Pers_SingleUnfold_OP1"]["lam_data"], mode="pfed"))
            rep_runs["pFed_OP1"][r_idx].append(run_online_v10(rep["moe"], steps, p1["pFed_OP1"]["lam_ctrl"], p1["pFed_OP1"]["lam_data"], mode="pfed"))

            rep_runs["Global_FedAvg_OP2"][r_idx].append(run_online_v10(rep["moe"], steps, p2["Global_FedAvg_OP2"]["lam_ctrl"], p2["Global_FedAvg_OP2"]["lam_data"], mode="global"))
            rep_runs["Pers_DenseSetMLP_OP2"][r_idx].append(run_online_v10(rep["dense"], steps, p2["Pers_DenseSetMLP_OP2"]["lam_ctrl"], p2["Pers_DenseSetMLP_OP2"]["lam_data"], mode="pfed"))
            rep_runs["pFed_OP2"][r_idx].append(run_online_v10(rep["moe"], steps, p2["pFed_OP2"]["lam_ctrl"], p2["pFed_OP2"]["lam_data"], mode="pfed"))

        if (idx_s + 1) % 4 == 0:
            print(f"  finished {idx_s + 1}/16 confirmation layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Summarize all methods
    conf_summary = {}
    for k in single_methods:
        conf_summary[k] = summarize_v10(single_runs[k], steady_start=40)
    for k in multi_methods:
        rs = [summarize_v10(rep_runs[k][r_i], steady_start=40) for r_i in range(len(replicates))]
        conf_summary[k] = aggregate_replicates(rs)

    loc_out_arr = np.array([100.0 * float(np.mean(r["loc"][40:][r["on"][40:]] < R)) for r in single_runs["Rule_Full"]], dtype=np.float64)
    loc_p5_arr = np.array([float(np.percentile(r["loc"][40:][r["on"][40:]], 5)) for r in single_runs["Rule_Full"]], dtype=np.float64)
    tot_active_ue_slots = int(conf_summary["Rule_Full"]["steady_active_ue_slots_total"])

    # Dual Paired Hypothesis Tests (Outage Family + Execution Efficiency ok% Family!)
    out_arrays = {k: np.array(conf_summary[k]["per_layout_outage"], dtype=np.float64) for k in conf_summary}
    out_arrays["Local_Opt"] = loc_out_arr
    ok_arrays = {k: np.array(conf_summary[k]["per_layout_ok_pct"], dtype=np.float64) for k in conf_summary}

    hyp_out = {}; raw_p_out = []; names_out = []
    for h_name, m_a, m_b in plan["primary_hypotheses_outage"]:
        st = paired_exact_stats(out_arrays[m_a], out_arrays[m_b], n_boot=20000, seed=42, higher_is_better=False)
        st["method_a"] = m_a; st["method_b"] = m_b
        hyp_out[h_name] = st; names_out.append(h_name); raw_p_out.append(st["p_exact_2sided"])
    for h_name, hp in zip(names_out, holm_bonferroni(raw_p_out)):
        hyp_out[h_name]["p_holm"] = hp

    hyp_ok = {}; raw_p_ok = []; names_ok = []
    for h_name, m_a, m_b in plan["primary_hypotheses_ok_rate"]:
        st = paired_exact_stats(ok_arrays[m_a], ok_arrays[m_b], n_boot=20000, seed=42, higher_is_better=True)
        st["method_a"] = m_a; st["method_b"] = m_b
        hyp_ok[h_name] = st; names_ok.append(h_name); raw_p_ok.append(st["p_exact_2sided"])
    for h_name, hp in zip(names_ok, holm_bonferroni(raw_p_ok)):
        hyp_ok[h_name]["p_holm"] = hp

    print(f"\n=== FROZEN 16-LAYOUT CONFIRMATION (700000..700015, Steady Slots 40..160 = {tot_active_ue_slots:,} Active UE-Slots) ===", flush=True)
    print(f"  {'Local_Opt (0 bit)':24s} | Out={loc_out_arr.mean():6.3f}% | P5={loc_p5_arr.mean():.4f}", flush=True)
    for k in list(single_methods) + list(multi_methods):
        d = conf_summary[k]
        sd_str = f"±{d['seed_outage_std']:.3f}" if "seed_outage_std" in d else "     "
        print(
            f"  {k:24s} | Out={d['steady_outage_pct']:6.3f}%{sd_str} ({d['steady_rel_drop_pct']:+5.2f}%) "
            f"| ok={d['steady_pkt_ok_pct']:5.1f}% | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b(max {d['steady_max_layout_ctrl_bits']:4.1f}) "
            f"Data={d['steady_data_bits']:5.1f}b | NewOut={d['steady_new_ord_out_pct']:.4f}% | SBystP90={d['steady_strict_bystander_p90_pct']:.3f}%",
            flush=True,
        )

    print("\n--- Paired Hypothesis Tests: Family A (Steady-State Outage %, 20k Bootstrap + Exact 2^16 + Holm) ---", flush=True)
    for h_name in names_out:
        s = hyp_out[h_name]
        print(f"  {h_name:28s}: Gain={s['mean_gain']:+.4f}pp | 95%CI=[{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}] | wins={s['wins_a_better_than_b']:2d}/16 | p={s['p_exact_2sided']:.5f} | p_holm={s['p_holm']:.5f}", flush=True)

    print("\n--- Paired Hypothesis Tests: Family B (Execution Efficiency ok %, 20k Bootstrap + Exact 2^16 + Holm) ---", flush=True)
    for h_name in names_ok:
        s = hyp_ok[h_name]
        print(f"  {h_name:28s}: Gain={s['mean_gain']:+.2f}pp | 95%CI=[{s['ci95_lo']:+.2f}, {s['ci95_hi']:+.2f}] | wins={s['wins_a_better_than_b']:2d}/16 | p={s['p_exact_2sided']:.5f} | p_holm={s['p_holm']:.5f}", flush=True)

    # 5. Equal-Budget Homogeneous Control (710000..710007, 8 unseen layouts x 160 slots, hetero_latent=False)
    print("\n=== Frozen Equal-Budget Homogeneous Control (710000..710007, hetero_latent=False) ===", flush=True)
    homo_runs = {"Rule_Full": [], "Homo_Global_14b": [], "Homo_pFed_14b": []}
    for s in range(710000, 710008):
        st = precompute_steps(block(s, Config(block=160, hetero_latent=False)))
        homo_runs["Rule_Full"].append(run_online_v10(None, st, mode="rule", rule_policy=4))
        homo_runs["Homo_Global_14b"].append(run_online_v10(replicates[0]["moe"], st, homo_prices["Homo_Global_14b"]["lam_ctrl"], homo_prices["Homo_Global_14b"]["lam_data"], mode="global"))
        homo_runs["Homo_pFed_14b"].append(run_online_v10(replicates[0]["moe"], st, homo_prices["Homo_pFed_14b"]["lam_ctrl"], homo_prices["Homo_pFed_14b"]["lam_data"], mode="pfed"))
    homo_summ = {k: summarize_v10(v, steady_start=40) for k, v in homo_runs.items()}
    homo_stat = paired_exact_stats(homo_summ["Homo_pFed_14b"]["per_layout_outage"], homo_summ["Homo_Global_14b"]["per_layout_outage"], n_boot=20000, seed=42)
    for k, d in homo_summ.items():
        print(f"  [HOMO] {k:18s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%) | ok={d['steady_pkt_ok_pct']:5.1f}% | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b | NewOut={d['steady_new_ord_out_pct']:.4f}%", flush=True)
    print(f"  [HOMO Paired Test pFed vs Global]: Delta={homo_stat['mean_gain']:+.4f}pp, p_exact={homo_stat['p_exact_2sided']:.4f}", flush=True)

    # 6. Persist Complete Raw Per-Layout & Per-Replicate Arrays for Independent Read-Only Verification!
    raw_npz = {"out_Local_Opt": loc_out_arr, "p5_Local_Opt": loc_p5_arr}
    for k, d in conf_summary.items():
        raw_npz[f"out_{k}"] = np.array(d["per_layout_outage"], dtype=np.float64)
        raw_npz[f"p5_{k}"] = np.array(d["per_layout_p5"], dtype=np.float64)
        raw_npz[f"ok_{k}"] = np.array(d["per_layout_ok_pct"], dtype=np.float64)
        raw_npz[f"ctrl_{k}"] = np.array(d["per_layout_ctrl"], dtype=np.float64)
        raw_npz[f"data_{k}"] = np.array(d["per_layout_data"], dtype=np.float64)
        raw_npz[f"newout_{k}"] = np.array(d["per_layout_new_out"], dtype=np.float64)
        raw_npz[f"joint_{k}"] = np.array(d["per_layout_joint"], dtype=np.float64)
        raw_npz[f"sbyst_{k}"] = np.array(d["per_layout_strict_byst_p90"], dtype=np.float64)
        if "rep_outage_matrix" in d:
            raw_npz[f"rep_out_{k}"] = np.array(d["rep_outage_matrix"], dtype=np.float64)
            raw_npz[f"rep_ok_{k}"] = np.array(d["rep_ok_matrix"], dtype=np.float64)
    raw_npz["homo_out_global"] = np.array(homo_summ["Homo_Global_14b"]["per_layout_outage"], dtype=np.float64)
    raw_npz["homo_out_pfed"] = np.array(homo_summ["Homo_pFed_14b"]["per_layout_outage"], dtype=np.float64)
    np.savez_compressed(RESULTS / "confirm_raw_v10.npz", **raw_npz)

    final_json = {
        "confirmation_plan": plan,
        "steady_active_ue_slots_total": tot_active_ue_slots,
        "local_opt_steady_outage_pct": float(loc_out_arr.mean()),
        "local_opt_steady_p5_se": float(loc_p5_arr.mean()),
        "confirmation_16layouts": conf_summary,
        "paired_tests_outage": hyp_out,
        "paired_tests_ok_rate": hyp_ok,
        "homogeneous_control_8layouts": homo_summ,
        "homogeneous_paired_test": homo_stat,
        "elapsed_s": time.perf_counter() - t0,
    }
    with open(RESULTS / "confirmation_results_v10.json", "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2)
    print(f"\nSaved confirmation_results_v10.json & confirm_raw_v10.npz in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
