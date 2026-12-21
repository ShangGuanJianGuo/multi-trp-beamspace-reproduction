"""Step 2 (Final V11.2 LoTP): 4-Fold Calibration Gate, Feature/Loss/Structure Selection, and B1/B2/B3 Stage Gates.

Uses the upgraded Physics-Factored Law-of-Total-Probability (LoTP) architecture + Z-score cues + IPW-BCE.
Strictly DEV ONLY:
  - Train: 4 strictly disjoint 32-layout folds from `dev_causal_train_v11.npz` (100000..100127)
  - Val  : 16 dev-val layouts (220000..220015) -- ZERO contact with unseen confirmation pool (900000..900031)!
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

ROOT_V11 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V11))

from phy_world_v11 import Config, block
from rules_v11 import precompute_steps_v11, run_rule_v11
from models_v11 import BudgetPhysMoE
from train_and_eval_v11 import (
    fit_eta_estimator, prepare_fold_features, compute_crossfit_aipw_in_fold,
    train_federated_model_v11, audit_calibration_5bins, fit_bellman_tables_from_fold,
    run_neural_v11,
)

FOLD_SEEDS = [1011, 2022, 3033, 4044]
LAM_GRID = [0.0005, 0.0010, 0.0015, 0.0020, 0.0028, 0.0038, 0.0050]

_G_STEPS_CACHE = {}


def bootstrap_ci(diff: np.ndarray, n_boot: int = 20000, seed: int = 42):
    arr = np.asarray(diff, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(arr.mean()), float(lo), float(hi)]


def interp_outage_at_bits(curve_pts: list, target_bits: float):
    pts = sorted(curve_pts, key=lambda d: d["bits"])
    xs = np.array([p["bits"] for p in pts], dtype=np.float64)
    ys = np.array([p["outage_pct"] for p in pts], dtype=np.float64)
    if target_bits < xs[0] or target_bits > xs[-1]:
        return None
    return float(np.interp(target_bits, xs, ys))


def _get_val_steps(seed: int, ext_slack: float, burst: bool = False):
    key = (seed, ext_slack, burst)
    if key not in _G_STEPS_CACHE:
        st = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack, burst_load=burst)))
        _G_STEPS_CACHE[key] = (st, [{} for _ in range(len(st))])
    return _G_STEPS_CACHE[key]


def _eval_batch_on_layout(args):
    seed, ext_slack, burst, tasks = args
    torch.set_num_threads(1)
    steps, cache_list = _get_val_steps(seed, ext_slack, burst=burst)
    out = {"seed": seed, "results": {}}
    for (tag, model_sd, model_kw, eta_est, eval_kw) in tasks:
        if model_sd is None:
            r = run_rule_v11(steps, act_cache=cache_list, **eval_kw)
        else:
            m = BudgetPhysMoE(**model_kw)
            m.load_state_dict(model_sd, strict=True)
            m.eval()
            r = run_neural_v11(m, eta_est, steps, act_cache=cache_list, **eval_kw)
        out["results"][tag] = {
            "outage_pct": r["outage_pct"],
            "bits": r["bits_per_trp_slot"],
            "rescued": r["rescued"],
            "new_out": r["new_out"],
            "p5_se": r["p5_se"],
            "ok_pct": r["ok_pct"],
            "n_single": r["n_single"],
            "n_dual": r["n_dual"],
            "byst_slot_p90": r["byst_slot_p90_pct"],
            "joint_prot_pct": r["joint_prot_pct"],
        }
    return out


def eval_parallel(pool, seeds, ext_slack, tasks, burst=False):
    rows = pool.map(_eval_batch_on_layout, [(s, ext_slack, burst, tasks) for s in seeds])
    agg = {}
    for (tag, *_r) in tasks:
        sub = [r["results"][tag] for r in rows]
        agg[tag] = {
            "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
            "bits": float(np.mean([x["bits"] for x in sub])),
            "rescued_16": float(np.sum([x["rescued"] for x in sub])),
            "new_out_16": float(np.sum([x["new_out"] for x in sub])),
            "p5_se": float(np.mean([x["p5_se"] for x in sub])),
            "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
            "n_single_16": float(np.sum([x["n_single"] for x in sub])),
            "n_dual_16": float(np.sum([x["n_dual"] for x in sub])),
            "byst_max_p90": float(np.max([x["byst_slot_p90"] for x in sub])),
            "byst_over_1pct": int(sum(x["byst_slot_p90"] > 1.0 for x in sub)),
            "per_layout_out": [x["outage_pct"] for x in sub],
            "per_layout_bits": [x["bits"] for x in sub],
        }
    return agg


def main():
    t0 = time.time()
    res_dir = ROOT_V11 / "results"
    step1 = json.loads((res_dir / "step1_protocol_and_baselines.json").read_text(encoding="utf-8"))
    ext_slack = float(step1["chosen_ext_slack"])
    tuned_dc = float(step1["tuned_dual_params"]["dual_d_coeff"])
    tuned_ir = float(step1["tuned_dual_params"]["dual_i2_ratio"])

    raw = np.load(res_dir / "dev_causal_train_v11.npz")
    data = {k: raw[k] for k in raw.files}
    lay_idx = data["lay_idx"]
    fold_indices = [np.flatnonzero((lay_idx >= 32 * f) & (lay_idx < 32 * (f + 1))) for f in range(4)]
    val_seeds = list(range(220000, 220016))
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    # -------------------------------------------------------------------------
    # 1. Screen eta_mode {fixed88, group_cal, cond_pred}, IPW-BCE vs +AIPW,
    #    dual_struct {four_state, indep_prod, direct} on Fold 0
    # -------------------------------------------------------------------------
    print("[Step 2 Final] Screening LoTP variants (eta / AIPW / dual_struct) on Fold 0...", flush=True)
    eta_f0 = {em: fit_eta_estimator(data, fold_indices[0], eta_mode=em, seed=FOLD_SEEDS[0]) for em in ("fixed88", "group_cal", "cond_pred")}
    tr_f0 = {em: prepare_fold_features(data, fold_indices[0], eta_f0[em]) for em in ("fixed88", "group_cal", "cond_pred")}
    va_f1 = {em: prepare_fold_features(data, fold_indices[1], eta_f0[em]) for em in ("fixed88", "group_cal", "cond_pred")}
    q_oof_gc0, aq3_gc0, aact_gc0, ess_gc0 = compute_crossfit_aipw_in_fold(data, fold_indices[0], *tr_f0["group_cal"], dual_struct="four_state", seed=FOLD_SEEDS[0])
    print(f"  [AIPW Fold 0] min_pi={ess_gc0['min_pi_chosen']:.4f}, ESS(0/S/D)={ess_gc0['ess_0']:.0f}/{ess_gc0['ess_S']:.0f}/{ess_gc0['ess_D']:.0f}")

    var_specs = [
        ("four_state_fixed88_ipw",  "fixed88",   "four_state", 0.0),
        ("four_state_groupcal_ipw", "group_cal", "four_state", 0.0),
        ("four_state_condpred_ipw", "cond_pred", "four_state", 0.0),
        ("four_state_groupcal_aipw","group_cal", "four_state", 0.15),
        ("indep_prod_groupcal_ipw", "group_cal", "indep_prod", 0.0),
        ("direct_groupcal_ipw",     "group_cal", "direct",     0.0),
    ]
    v_models = {}
    for vn, em, ds, aa in var_specs:
        m, _ = train_federated_model_v11(
            lambda ds=ds: BudgetPhysMoE(dual_struct=ds, stage_mode="B1"),
            data, fold_indices[0], *tr_f0[em],
            fl_mode="expert_weighted", rounds=16, local_epochs=2, lr=3.0e-3, bs=128,
            seed=FOLD_SEEDS[0], use_ipw=True,
            aipw_q3=aq3_gc0 if aa > 0 else None, aipw_acts=aact_gc0 if aa > 0 else None, aipw_alpha=aa,
        )
        cal = audit_calibration_5bins(m, data, fold_indices[1], *va_f1[em])
        v_models[vn] = (m, em, ds, aa, cal)
        print(f"  {vn:<27} | Brier={cal['brier']:.4f} | bias_all={cal['overall_bias']:+.4f} | at_risk={cal['bins']['at_risk']['bias_all']:+.4f}")

    # -------------------------------------------------------------------------
    # 2. Train FULL 4 disjoint folds for `four_state + group_cal + IPW-BCE`
    #    (plus exact Bellman H=2, 4, 6 tables & 4-fold 5-bin calibration audit!)
    # -------------------------------------------------------------------------
    pool = mp.Pool(workers)
    try:
        # Closed-loop screening of the 6 variants at 3 matched prices
        scr_tasks = []
        for vn, (m, em, ds, aa, _) in v_models.items():
            sd = m.state_dict()
            for lam in (0.0012, 0.0020, 0.0030):
                scr_tasks.append((f"{vn}_l{lam}", sd, dict(dual_struct=ds, stage_mode="B1"), eta_f0[em],
                                  dict(stage_mode="B1", lam_ctrl=lam, rcpt_mode="ack1", sparse_gate=False)))
        scr_res = eval_parallel(pool, val_seeds, ext_slack, scr_tasks)

        r_ad = step1["regime1"]["Rule_Adapt_1b"]
        r_tu = step1["regime1"]["Rule_TunedDual_1b"]
        r_si = step1["regime1"]["Rule_Single_1b"]
        print("\n=== VARIANT SCREENING AT MATCHED REALIZED BITS (7.0b & 11.0b, 220000..220015) ===")
        print(f"  Rules @ 7.0b: Adapt={interp_outage_at_bits(r_ad,7.0):.4f}%, Tuned={interp_outage_at_bits(r_tu,7.0):.4f}%, Single={interp_outage_at_bits(r_si,7.0):.4f}%")
        print(f"  Rules @11.0b: Adapt={interp_outage_at_bits(r_ad,11.0):.4f}%, Tuned={interp_outage_at_bits(r_tu,11.0):.4f}%")
        scr_summary = {}
        for vn, em, ds, aa in var_specs:
            pts = [scr_res[f"{vn}_l{lam}"] for lam in (0.0012, 0.0020, 0.0030)]
            o7 = interp_outage_at_bits(pts, 7.0)
            o11 = interp_outage_at_bits(pts, 11.0)
            sc = 0.5 * ((o7 if o7 else 99.0) + (o11 if o11 else 99.0))
            scr_summary[vn] = {"pts": [(round(p["bits"], 3), round(p["outage_pct"], 4)) for p in pts], "o7": o7, "o11": o11, "score": sc}
            print(f"  {vn:<27} | @7.0b={o7:.4f}% | @11.0b={o11:.4f}% | pts={scr_summary[vn]['pts']}")

        best_vn = min(scr_summary, key=lambda k: scr_summary[k]["score"])
        _, best_em, best_ds, best_aa = [x for x in var_specs if x[0] == best_vn][0]
        print(f"--> WINNER selected strictly on dev val: {best_vn} (eta={best_em}, dual_struct={best_ds}, aipw={best_aa})")

        # Train all 4 disjoint folds of winning configuration + 4-fold 5-bin calibration + Bellman H in {2, 4, 6}
        print(f"\n[Step 2.3] Training all 4 disjoint folds of {best_vn} + Bellman H in {{2,4,6}}...", flush=True)
        fold_models, fold_etas, fold_q_oof, cal_4fold = [], [], [], []
        fold_bt = {2: [], 4: [], 6: []}
        fold_ledgers = []
        for f in range(4):
            fn = (f + 1) % 4
            ef = fit_eta_estimator(data, fold_indices[f], eta_mode=best_em, seed=FOLD_SEEDS[f])
            tr_f = prepare_fold_features(data, fold_indices[f], ef)
            va_f = prepare_fold_features(data, fold_indices[fn], ef)
            q_oof, aq3, aact, _ = compute_crossfit_aipw_in_fold(data, fold_indices[f], *tr_f, dual_struct=best_ds, seed=FOLD_SEEDS[f])
            mf, led = train_federated_model_v11(
                lambda: BudgetPhysMoE(dual_struct=best_ds, stage_mode="B1"),
                data, fold_indices[f], *tr_f,
                fl_mode="expert_weighted", rounds=16, local_epochs=2, lr=3.0e-3, bs=128,
                seed=FOLD_SEEDS[f], use_ipw=True,
                aipw_q3=aq3 if best_aa > 0 else None, aipw_acts=aact if best_aa > 0 else None, aipw_alpha=best_aa,
            )
            cf = audit_calibration_5bins(mf, data, fold_indices[fn], *va_f)
            cal_4fold.append(cf)
            fold_models.append(mf); fold_etas.append(ef); fold_q_oof.append(q_oof); fold_ledgers.append(led)
            for H in (2, 4, 6):
                fold_bt[H].append(fit_bellman_tables_from_fold(data, fold_indices[f], q_oof, refills=(8, 14, 20, 26), caps=(52, 104, 208), unit=25, horizon=H))

        print("  4-Fold Mean Held-Out 5-Bin Calibration:")
        for bn in ("deep", "below", "weak", "at_risk", "whole"):
            ba = np.mean([c["bins"][bn]["bias_all"] for c in cal_4fold])
            bl = np.mean([c["bins"][bn]["bias_local"] for c in cal_4fold])
            bs_ = np.mean([c["bins"][bn]["bias_single"] for c in cal_4fold])
            bd = np.mean([c["bins"][bn]["bias_dual"] for c in cal_4fold])
            print(f"    {bn:<8}: all={ba:+.4f} | local={bl:+.4f} | single={bs_:+.4f} | dual={bd:+.4f}")

        # ---------------------------------------------------------------------
        # 3. GATE 1A (Regime I Matched Realized Bits Curve, 4-fold mean)
        # ---------------------------------------------------------------------
        reg1_tasks = []
        for f in range(4):
            sd = fold_models[f].state_dict()
            for lam in LAM_GRID:
                reg1_tasks.append((f"B1_f{f}_l{lam}", sd, dict(dual_struct=best_ds, stage_mode="B1"), fold_etas[f],
                                   dict(stage_mode="B1", lam_ctrl=lam, rcpt_mode="ack1", sparse_gate=False)))
        reg1_res = eval_parallel(pool, val_seeds, ext_slack, reg1_tasks)
        print("\n=== GATE 1A (4-FOLD MEAN): REGIME I MATCHED REALIZED BITS CURVE (220000..220015) ===")
        reg1_curve = []
        for lam in LAM_GRID:
            bm = float(np.mean([reg1_res[f"B1_f{f}_l{lam}"]["bits"] for f in range(4)]))
            om = float(np.mean([reg1_res[f"B1_f{f}_l{lam}"]["outage_pct"] for f in range(4)]))
            rm = float(np.mean([reg1_res[f"B1_f{f}_l{lam}"]["rescued_16"] for f in range(4)]))
            okm = float(np.mean([reg1_res[f"B1_f{f}_l{lam}"]["ok_pct"] for f in range(4)]))
            oa = interp_outage_at_bits(r_ad, bm); ot = interp_outage_at_bits(r_tu, bm); os_ = interp_outage_at_bits(r_si, bm)
            reg1_curve.append({
                "lam": lam, "bits": bm, "outage_pct": om, "rescued_16": rm, "ok_pct": okm,
                "vs_adapt": (om - oa) if oa is not None else None,
                "vs_tuned": (om - ot) if ot is not None else None,
                "vs_single": (om - os_) if os_ is not None else None,
            })
            print(
                f"  lam={lam:.4f} | bits={bm:6.3f} | out={om:7.4f}% (resc={rm:6.1f}, ok={okm:5.1f}%) | "
                f"vs Ad={f'{om-oa:+.4f}' if oa else '   N/A'} | vs Tu={f'{om-ot:+.4f}' if ot else '   N/A'} | vs Si={f'{om-os_:+.4f}' if os_ else '   N/A'}"
            )

        # ---------------------------------------------------------------------
        # 4. GATE 1B (Honest Regime II vs BEST opp_thresh Rule, H=2,4,6 & C=52,104,208) + Burst
        # ---------------------------------------------------------------------
        bucket_list = [(8, 104), (14, 104), (20, 104), (26, 104), (14, 52), (20, 52), (14, 208)]
        reg2_tasks = []
        for B, C in bucket_list:
            bk = f"B{B}_C{C}"
            for rtag, kw in [
                ("Rule_Single_378", dict(opp_thresh=0.3784, single_only=True)),
                ("Rule_Single_010", dict(opp_thresh=0.10,   single_only=True)),
                ("Rule_Adapt_378",  dict(opp_thresh=0.3784, single_only=False)),
                ("Rule_Adapt_010",  dict(opp_thresh=0.10,   single_only=False)),
                ("Rule_Tuned_010",  dict(opp_thresh=0.10,   single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
                ("Rule_Res2_378",   dict(opp_thresh=0.3784, single_only=False, reserve2=True)),
                ("Rule_Res2_010",   dict(opp_thresh=0.10,   single_only=False, reserve2=True)),
            ]:
                reg2_tasks.append((f"{bk}_{rtag}", None, None, None, dict(rcpt_mode="ack1", refill_B=B, cap_C=C, **kw)))
            for f in range(4):
                sd = fold_models[f].state_dict()
                for H in (2, 4, 6):
                    if C != 104 and H != 6:
                        continue
                    reg2_tasks.append((
                        f"{bk}_BellH{H}_f{f}", sd, dict(dual_struct=best_ds, stage_mode="B1"), fold_etas[f],
                        dict(stage_mode="B1", lam_ctrl=0.0, bellman=fold_bt[H][f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False),
                    ))
                if C == 104:
                    reg2_tasks.append((
                        f"{bk}_Greedy0_f{f}", sd, dict(dual_struct=best_ds, stage_mode="B1"), fold_etas[f],
                        dict(stage_mode="B1", lam_ctrl=0.0, bellman=None, rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False),
                    ))
        reg2_res = eval_parallel(pool, val_seeds, ext_slack, reg2_tasks)
        print("\n=== GATE 1B (4-FOLD MEAN): HONEST REGIME II vs BEST TUNED RULE (220000..220015) ===")
        reg2_summary = {}
        rtags = ["Rule_Single_378", "Rule_Single_010", "Rule_Adapt_378", "Rule_Adapt_010", "Rule_Tuned_010", "Rule_Res2_378", "Rule_Res2_010"]
        for B, C in bucket_list:
            bk = f"B{B}_C{C}"
            best_r = min(rtags, key=lambda t: reg2_res[f"{bk}_{t}"]["outage_pct"])
            best_v = np.array(reg2_res[f"{bk}_{best_r}"]["per_layout_out"])
            reg2_summary[bk] = {"best_rule": best_r, "best_rule_out": reg2_res[f"{bk}_{best_r}"]["outage_pct"], "best_rule_bits": reg2_res[f"{bk}_{best_r}"]["bits"]}
            print(f"  [{bk}] BestRule={best_r:<16} out={reg2_summary[bk]['best_rule_out']:7.4f}% (bits={reg2_summary[bk]['best_rule_bits']:6.3f})")
            mtags = (["BellH2", "BellH4", "BellH6", "Greedy0"] if C == 104 else ["BellH6"])
            for mt in mtags:
                lo = np.mean([reg2_res[f"{bk}_{mt}_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
                bm = float(np.mean([reg2_res[f"{bk}_{mt}_f{f}"]["bits"] for f in range(4)]))
                rm = float(np.mean([reg2_res[f"{bk}_{mt}_f{f}"]["rescued_16"] for f in range(4)]))
                dm = float(np.mean([reg2_res[f"{bk}_{mt}_f{f}"]["n_dual_16"] for f in range(4)]))
                ci = bootstrap_ci(lo - best_v)
                reg2_summary[bk][mt] = {"outage_pct": float(lo.mean()), "bits": bm, "rescued_16": rm, "n_dual_16": dm, "ci_vs_best_rule": ci}
                print(f"    {mt:<10} | out={lo.mean():7.4f}% | bits={bm:6.3f} | resc={rm:6.1f} | dual={dm:5.0f} | vs BestRule={ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]")

        # Choose best Bellman horizon H in {2, 4, 6} by mean outage across B8,B14,B20,B26 (C=104)
        best_H = min([2, 4, 6], key=lambda H: np.mean([reg2_summary[f"B{B}_C104"][f"BellH{H}"]["outage_pct"] for B in (8, 14, 20, 26)]))
        print(f"--> Selected optimal finite-horizon Bellman H = {best_H}")

        # Burst load test (4-fold mean vs Best Tuned Rule)
        burst_tasks = []
        for B in (14, 20):
            bk = f"B{B}_C104"
            for rtag, kw in [
                ("Rule_Single_010", dict(opp_thresh=0.10, single_only=True)),
                ("Rule_Adapt_010",  dict(opp_thresh=0.10, single_only=False)),
                ("Rule_Res2_010",   dict(opp_thresh=0.10, single_only=False, reserve2=True)),
                ("Rule_Res2_378",   dict(opp_thresh=0.3784, single_only=False, reserve2=True)),
            ]:
                burst_tasks.append((f"{bk}_{rtag}", None, None, None, dict(rcpt_mode="ack1", refill_B=B, cap_C=104, **kw)))
            for f in range(4):
                sd = fold_models[f].state_dict()
                burst_tasks.append((f"{bk}_Bell_f{f}", sd, dict(dual_struct=best_ds, stage_mode="B1"), fold_etas[f],
                                    dict(stage_mode="B1", lam_ctrl=0.0, bellman=fold_bt[best_H][f][bk], rcpt_mode="ack1", refill_B=B, cap_C=104, sparse_gate=False)))
        burst_res = eval_parallel(pool, val_seeds, ext_slack, burst_tasks, burst=True)
        print("\n=== GATE 1C (4-FOLD MEAN): BURST LOAD STRESS TEST ===")
        burst_summary = {}
        for B in (14, 20):
            bk = f"B{B}_C104"
            br_tags = ["Rule_Single_010", "Rule_Adapt_010", "Rule_Res2_010", "Rule_Res2_378"]
            br = min(br_tags, key=lambda t: burst_res[f"{bk}_{t}"]["outage_pct"])
            bv = np.array(burst_res[f"{bk}_{br}"]["per_layout_out"])
            lo = np.mean([burst_res[f"{bk}_Bell_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
            bm = float(np.mean([burst_res[f"{bk}_Bell_f{f}"]["bits"] for f in range(4)]))
            ci = bootstrap_ci(lo - bv)
            burst_summary[bk] = {"best_rule": br, "best_rule_out": float(bv.mean()), "bell_out": float(lo.mean()), "bell_bits": bm, "ci_vs_best_rule": ci}
            print(f"  {bk} BestRule={br} ({bv.mean():.4f}%) vs BellH{best_H} ({lo.mean():.4f}%, {bm:.3f}b) -> {ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]")

        # ---------------------------------------------------------------------
        # 5. GATE 2 (B1 vs B2 7-Action) & GATE 3 (f_rule vs f=0.85) on NEW LoTP!
        # ---------------------------------------------------------------------
        g23_tasks = []
        for f in range(4):
            sd = fold_models[f].state_dict()
            for tag, kw in [
                ("B1_Reg1",      dict(stage_mode="B1", lam_ctrl=0.0020, rcpt_mode="ack1", sparse_gate=False)),
                ("B2_Free_Reg1", dict(stage_mode="B2", lam_ctrl=0.0020, b2_phys_bonus=0.0, rcpt_mode="ack1", sparse_gate=False)),
                ("B2_Prior_Reg1",dict(stage_mode="B2", lam_ctrl=0.0020, b2_phys_bonus=0.015, rcpt_mode="ack1", sparse_gate=False)),
                ("B3_f850_Reg1", dict(stage_mode="B1", lam_ctrl=0.0020, f_override=0.85, rcpt_mode="ack1", sparse_gate=False)),
                ("B1_B14",       dict(stage_mode="B1", lam_ctrl=0.0, bellman=fold_bt[best_H][f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)),
                ("B2_Free_B14",  dict(stage_mode="B2", lam_ctrl=0.0, bellman=fold_bt[best_H][f]["B14_C104"], b2_phys_bonus=0.0, rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)),
                ("B2_Prior_B14", dict(stage_mode="B2", lam_ctrl=0.0, bellman=fold_bt[best_H][f]["B14_C104"], b2_phys_bonus=0.015, rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)),
                ("B3_f850_B14",  dict(stage_mode="B1", lam_ctrl=0.0, bellman=fold_bt[best_H][f]["B14_C104"], f_override=0.85, rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)),
            ]:
                g23_tasks.append((f"{tag}_f{f}", sd, dict(dual_struct=best_ds, stage_mode=kw["stage_mode"]), fold_etas[f], kw))
        g23_res = eval_parallel(pool, val_seeds, ext_slack, g23_tasks)
        print("\n=== GATE 2 (B1 vs B2) & GATE 3 (f_rule vs f=0.85) ON NEW LoTP (4-fold mean) ===")
        g23_summary = {}
        for rk, grp in [
            ("B1_Reg1", ["B1_Reg1", "B2_Free_Reg1", "B2_Prior_Reg1", "B3_f850_Reg1"]),
            ("B1_B14",  ["B1_B14",  "B2_Free_B14",  "B2_Prior_B14",  "B3_f850_B14"]),
        ]:
            rv = np.mean([g23_res[f"{rk}_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
            for tg in grp:
                vv = np.mean([g23_res[f"{tg}_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
                bm = float(np.mean([g23_res[f"{tg}_f{f}"]["bits"] for f in range(4)]))
                rm = float(np.mean([g23_res[f"{tg}_f{f}"]["rescued_16"] for f in range(4)]))
                okm = float(np.mean([g23_res[f"{tg}_f{f}"]["ok_pct"] for f in range(4)]))
                ci = bootstrap_ci(vv - rv)
                g23_summary[tg] = {"outage_pct": float(vv.mean()), "bits": bm, "rescued_16": rm, "ok_pct": okm, "ci_vs_ref": ci}
                print(f"  {tg:<15} | out={vv.mean():7.4f}% | bits={bm:6.3f} | resc={rm:6.1f} | ok={okm:5.1f}% | vs Ref={ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]")
    finally:
        pool.close()
        pool.join()

    # Decide B1 vs B2 & f_rule vs f850 objectively from Gate 2 & Gate 3!
    chosen_stage = "B1"
    chosen_b2_bonus = 0.0
    if g23_summary["B2_Prior_Reg1"]["ci_vs_ref"][2] < 0 and g23_summary["B2_Prior_B14"]["ci_vs_ref"][2] < 0:
        chosen_stage = "B2"; chosen_b2_bonus = 0.015
    elif g23_summary["B2_Free_Reg1"]["ci_vs_ref"][2] < 0 and g23_summary["B2_Free_B14"]["ci_vs_ref"][2] < 0:
        chosen_stage = "B2"; chosen_b2_bonus = 0.0
    chosen_f = 0.85 if (g23_summary["B3_f850_Reg1"]["ci_vs_ref"][2] < 0 and g23_summary["B3_f850_B14"]["ci_vs_ref"][2] < 0) else -1.0
    print(f"\n--> FROZEN STAGE 2 DECISIONS: winner={best_vn}, bellman_H={best_H}, stage_mode={chosen_stage} (bonus={chosen_b2_bonus}), f_override={chosen_f}")

    # Save checkpoints, eta tables, Bellman tables, q_oof for Step 3!
    ckpt_dir = res_dir / "checkpoints_v11_frozen"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for f in range(4):
        torch.save(fold_models[f].state_dict(), ckpt_dir / f"fold{f}_moe_full.pt")
        if best_em == "group_cal":
            np.save(ckpt_dir / f"fold{f}_eta_table.npy", fold_etas[f]["cal"].table)
        elif best_em == "cond_pred":
            torch.save(fold_etas[f]["net"].state_dict(), ckpt_dir / f"fold{f}_eta_net.pt")
        (ckpt_dir / f"fold{f}_bellman_h{best_H}.json").write_text(
            json.dumps({k: v.to_dict() for k, v in fold_bt[best_H][f].items()}), encoding="utf-8"
        )
        np.save(ckpt_dir / f"fold{f}_q_oof.npy", fold_q_oof[f])

    report = {
        "elapsed_sec": time.time() - t0,
        "ext_slack": ext_slack,
        "frozen_config": {
            "winner_name": best_vn, "eta_mode": best_em, "dual_struct": best_ds, "aipw_alpha": best_aa,
            "bellman_H": best_H, "stage_mode": chosen_stage, "b2_phys_bonus": chosen_b2_bonus,
            "f_override": chosen_f, "rcpt_mode": "ack1",
        },
        "calibration_4fold_mean": {
            bn: {k: float(np.mean([c["bins"][bn][k] for c in cal_4fold])) for k in ("bias_all", "bias_local", "bias_single", "bias_dual")}
            for bn in ("deep", "below", "weak", "at_risk", "whole")
        },
        "variant_screening": scr_summary,
        "gate1_regime1_curve": reg1_curve,
        "gate1_regime2_summary": reg2_summary,
        "gate1_burst_summary": burst_summary,
        "gate2_gate3_summary": g23_summary,
        "fl_ledger_fold0": fold_ledgers[0],
    }
    out_p = res_dir / "step2_final_gates_v11.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved final Step 2 report to {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
