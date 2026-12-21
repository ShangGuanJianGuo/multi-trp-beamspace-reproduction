"""V12 Step 1 (Strictly DEV Only): Fit Matched unit=24/25/26, CreditOnly & SingleOnly Bellman Tables,
Tune Optimal Fixed-Price Controls on Dev-Val (220000..220015), Recompute Exact Final `group_cal`
Full-Interval [0, 1.78) 4-Fold Calibration, and Verify Unified Step-3 NumPy==PyTorch Latency Benchmark.

ZERO contact with unseen confirmation seeds (900000..900031, 920000..920015)!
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

from phy_world_v11 import Config, block
from adapter_budget_v11 import LocalBellmanTable
from rules_v11 import precompute_steps_v11
from models_v11 import BudgetPhysMoE, DenseCrossingNet, GroupEtaCalibrator
from train_and_eval_v11 import (
    prepare_fold_features, fit_bellman_tables_from_fold,
    audit_calibration_5bins, run_neural_v11,
)
from step3_distill_and_ablations import run_end_to_end_latency_benchmark

_DEV_CACHE = {}


def _get_dev_steps(seed: int, ext_slack: float):
    if seed not in _DEV_CACHE:
        st = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack)))
        _DEV_CACHE[seed] = (st, [{} for _ in range(len(st))])
    return _DEV_CACHE[seed]


def _dev_fixed_price_worker(args):
    seed, ext_slack, ckpt_dir_str, fc, lam_grid_1p, lam_grid_2p, cells = args
    torch.set_num_threads(1)
    ckpt_dir = Path(ckpt_dir_str)
    steps, cl = _get_dev_steps(seed, ext_slack)
    mkw = dict(dual_struct=fc["dual_struct"], stage_mode=fc["stage_mode"])
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])
    bell_H = int(fc["bellman_H"])

    etas, m_moe, bts_full, bts_co, bts_so = [], [], [], [], []
    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        etas.append({"mode": "group_cal", "cal": cal})
        m = BudgetPhysMoE(**mkw)
        m.load_state_dict(torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True), strict=True)
        m.eval()
        m_moe.append(m)
        bts_full.append({k: LocalBellmanTable.from_dict(v) for k, v in json.loads((ckpt_dir / f"fold{f}_bellman_u25_h{bell_H}.json").read_text(encoding="utf-8")).items()})
        bts_co.append({k: LocalBellmanTable.from_dict(v) for k, v in json.loads((ckpt_dir / f"fold{f}_bellman_creditonly_u25_h{bell_H}.json").read_text(encoding="utf-8")).items()})
        bts_so.append({k: LocalBellmanTable.from_dict(v) for k, v in json.loads((ckpt_dir / f"fold{f}_bellman_singleonly_u25_h{bell_H}.json").read_text(encoding="utf-8")).items()})

    out = {"seed": seed, "lam1p": {}, "lam2p_B14_C104": {}, "ref": {}}
    for (B, C) in cells:
        bk = f"B{B}_C{C}"
        out["lam1p"][bk] = {}
        for lam in lam_grid_1p:
            # Evaluate Full MoE (zero gate confounding!) across all 4 folds
            outs = [
                run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=lam, bellman=None,
                               rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl)["outage_pct"]
                for f in range(4)
            ]
            out["lam1p"][bk][f"{lam:.4f}"] = float(np.mean(outs))

        # Reference dev performance of Bellman, CreditOnly, SingleOnly (Full & Sparse)
        out["ref"][bk] = {
            "Bell_Full": float(np.mean([run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts_full[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl)["outage_pct"] for f in range(4)])),
            "Bell_Sparse": float(np.mean([run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts_full[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl)["outage_pct"] for f in range(4)])),
            "CreditOnly_Full": float(np.mean([run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts_co[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl)["outage_pct"] for f in range(4)])),
            "SingleOnly_OwnBell_Full": float(np.mean([run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts_so[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, single_only=True, steady_start=40, act_cache=cl)["outage_pct"] for f in range(4)])),
        }

    # Also tune 2-parameter (lam1, lam2) FixedPrice strictly on dev at primary B14_C104!
    for (l1, l2) in lam_grid_2p:
        outs = [
            run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=l1, lam_ctrl_2=l2, bellman=None,
                           rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False, steady_start=40, act_cache=cl)["outage_pct"]
            for f in range(4)
        ]
        out["lam2p_B14_C104"][f"{l1:.4f}_{l2:.4f}"] = float(np.mean(outs))
    return out


def main():
    t0 = time.time()
    res_dir = ROOT_V12 / "results"
    ckpt_dir = res_dir / "checkpoints_v12_frozen"
    s3 = json.loads((res_dir / "step3_ablations_and_frozen_manifest.json").read_text(encoding="utf-8"))
    fc = s3["frozen_config"]
    ext_slack = float(fc["ext_slack"])
    bell_H = int(fc["bellman_H"])
    mkw = dict(dual_struct=fc["dual_struct"], stage_mode=fc["stage_mode"])
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])

    raw = np.load(res_dir / "dev_causal_train_v11.npz")
    data = {k: raw[k] for k in raw.files}
    lay_idx = data["lay_idx"]
    fold_indices = [np.flatnonzero((lay_idx >= 32 * f) & (lay_idx < 32 * (f + 1))) for f in range(4)]

    # 1. Fit & save ALL matched Bellman tables (unit=24, 25, 26, CreditOnly, SingleOnly) strictly from dev folds!
    print("[V12 Dev Prep 1/4] Fitting exact Bellman tables (unit=24/25/26, CreditOnly, SingleOnly; H=6, discount=0.96)...", flush=True)
    for f in range(4):
        qo = np.load(ckpt_dir / f"fold{f}_q_oof.npy")
        for tag, kw in [
            (f"fold{f}_bellman_u24_h{bell_H}.json", dict(unit=24, horizon=bell_H, single_only=False, credit_only=False, discount=0.96)),
            (f"fold{f}_bellman_u25_h{bell_H}.json", dict(unit=25, horizon=bell_H, single_only=False, credit_only=False, discount=0.96)),
            (f"fold{f}_bellman_u26_h{bell_H}.json", dict(unit=26, horizon=bell_H, single_only=False, credit_only=False, discount=0.96)),
            (f"fold{f}_bellman_creditonly_u25_h{bell_H}.json", dict(unit=25, horizon=bell_H, single_only=False, credit_only=True, discount=0.96)),
            (f"fold{f}_bellman_singleonly_u25_h{bell_H}.json", dict(unit=25, horizon=bell_H, single_only=True, credit_only=False, discount=0.96)),
        ]:
            bts = fit_bellman_tables_from_fold(data, fold_indices[f], qo, **kw)
            (ckpt_dir / tag).write_text(json.dumps({k: v.to_dict() for k, v in bts.items()}, indent=2), encoding="utf-8")

    # 2. Exact 4-fold held-out calibration of FINAL frozen group_cal MoE across full [0, 1.78) range!
    print("[V12 Dev Prep 2/4] Recomputing 4-fold held-out calibration for FINAL group_cal MoE over full [0, 1.78)...", flush=True)
    cal_folds = []
    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        ef = {"mode": "group_cal", "cal": cal}
        m = BudgetPhysMoE(**mkw)
        m.load_state_dict(torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True), strict=True)
        m.eval()
        ho_idx = np.flatnonzero((lay_idx < 32 * f) | (lay_idx >= 32 * (f + 1)))
        gx_v, ea_v, pc_v = prepare_fold_features(data, ho_idx, ef)
        cal_folds.append(audit_calibration_5bins(m, data, ho_idx, gx_v, ea_v, pc_v))

    cal_summary = {
        "brier_4fold_mean": float(np.mean([c["brier"] for c in cal_folds])),
        "overall_bias_4fold_mean": float(np.mean([c["overall_bias"] for c in cal_folds])),
        "bins": {},
    }
    for bk in ("deep", "below", "weak", "at_risk", "marginal_135_178", "whole_actionable"):
        cal_summary["bins"][bk] = {
            "n_all_per_fold_mean": float(np.mean([c["bins"][bk]["n_all"] for c in cal_folds])),
            "bias_all": float(np.mean([c["bins"][bk]["bias_all"] for c in cal_folds])),
            "bias_local": float(np.mean([c["bins"][bk]["bias_local"] for c in cal_folds])),
            "bias_single": float(np.mean([c["bins"][bk]["bias_single"] for c in cal_folds])),
            "bias_dual": float(np.mean([c["bins"][bk]["bias_dual"] for c in cal_folds])),
        }
        b = cal_summary["bins"][bk]
        print(f"  Cal [{bk:<16}]: n={b['n_all_per_fold_mean']:.0f} | all={b['bias_all']:+.4f} loc={b['bias_local']:+.4f} s={b['bias_single']:+.4f} d={b['bias_dual']:+.4f}")

    # 3. Tune FixedPrice controls strictly on Dev-Val (220000..220015)!
    print("[V12 Dev Prep 3/4] Tuning dev-optimal FixedPrice (1-param & 2-param) on 16 dev-val layouts (220000..220015)...", flush=True)
    cells = [(8, 104), (14, 52), (14, 104), (14, 208), (20, 52), (20, 104), (26, 104)]
    lam_grid_1p = [0.0, 0.0004, 0.0008, 0.0012, 0.0016, 0.0020, 0.0024, 0.0028, 0.0034, 0.0040]
    lam_grid_2p = [(l1, l2) for l1 in (0.0008, 0.0014, 0.0020, 0.0026) for l2 in (0.0012, 0.0020, 0.0028, 0.0036, 0.0048)]
    val_seeds = list(range(220000, 220016))
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    with mp.Pool(workers) as pool:
        rows = pool.map(
            _dev_fixed_price_worker,
            [(s, ext_slack, str(ckpt_dir), fc, lam_grid_1p, lam_grid_2p, cells) for s in val_seeds],
        )

    fixed_price_dev = {}
    best_lam1p = {}
    for (B, C) in cells:
        bk = f"B{B}_C{C}"
        grid_res = {f"{lam:.4f}": float(np.mean([r["lam1p"][bk][f"{lam:.4f}"] for r in rows])) for lam in lam_grid_1p}
        best_k = min(grid_res, key=grid_res.get)
        best_lam1p[bk] = float(best_k)
        ref_avg = {rk: float(np.mean([r["ref"][bk][rk] for r in rows])) for rk in rows[0]["ref"][bk]}
        fixed_price_dev[bk] = {"grid": grid_res, "best_lam": float(best_k), "best_out": grid_res[best_k], "dev_ref": ref_avg}
        print(f"  Dev {bk:<8}: best_lam1p={best_k} -> Fixed={grid_res[best_k]:.4f}% | BellFull={ref_avg['Bell_Full']:.4f}% | BellSp={ref_avg['Bell_Sparse']:.4f}% | CredOnly={ref_avg['CreditOnly_Full']:.4f}% | SingOwn={ref_avg['SingleOnly_OwnBell_Full']:.4f}%")

    grid_2p_res = {f"{l1:.4f}_{l2:.4f}": float(np.mean([r["lam2p_B14_C104"][f"{l1:.4f}_{l2:.4f}"] for r in rows])) for (l1, l2) in lam_grid_2p}
    best_2p_k = min(grid_2p_res, key=grid_2p_res.get)
    best_l1, best_l2 = [float(x) for x in best_2p_k.split("_")]
    print(f"  Dev B14_C104 2-param FixedPrice: best=({best_l1:.4f}, {best_l2:.4f}) -> {grid_2p_res[best_2p_k]:.4f}% (vs BellFull={fixed_price_dev['B14_C104']['dev_ref']['Bell_Full']:.4f}%)")

    # 4. Run unified fixed Step-3 latency & parity benchmark (P0-1 proof!)
    print("[V12 Dev Prep 4/4] Running fixed Step-3 unified latency & NumPy==PyTorch parity benchmark...", flush=True)
    m0 = BudgetPhysMoE(**mkw)
    m0.load_state_dict(torch.load(ckpt_dir / "fold0_moe_sparse.pt", map_location="cpu", weights_only=True), strict=True)
    dp0 = DenseCrossingNet(**fc["dense_param_kw"])
    dp0.load_state_dict(torch.load(ckpt_dir / "fold0_dense_param.pt", map_location="cpu", weights_only=True), strict=True)
    dc0 = DenseCrossingNet(**fc["dense_compute_kw"])
    dc0.load_state_dict(torch.load(ckpt_dir / "fold0_dense_compute.pt", map_location="cpu", weights_only=True), strict=True)
    cal0 = GroupEtaCalibrator(); cal0.table = np.load(ckpt_dir / "fold0_eta_table.npy")
    bt0 = LocalBellmanTable.from_dict(json.loads((ckpt_dir / f"fold0_bellman_u25_h{bell_H}.json").read_text(encoding="utf-8"))["B14_C104"])
    lat = run_end_to_end_latency_benchmark(m0, dp0, dc0, {"mode": "group_cal", "cal": cal0}, bt0, ext_slack, tau_c, tau_d)
    print(f"  [Latency P0-1 Verified] Parity={lat['numpy_pytorch_parity']} | MoE-NumPy P50/P95={lat['moe_sparse_numpy_us']['p50']:.1f}/{lat['moe_sparse_numpy_us']['p95']:.1f}us | SenderTotal P50/P95={lat['sender_total_numpy_us']['p50']:.1f}/{lat['sender_total_numpy_us']['p95']:.1f}us | RxLP(tx-only) P50/P95={lat['rx_spatial_lp_tx_only_us']['p50']:.1f}/{lat['rx_spatial_lp_tx_only_us']['p95']:.1f}us")

    out = {
        "version": "v12_wcl_final",
        "elapsed_sec": time.time() - t0,
        "frozen_config": fc,
        "final_groupcal_calibration_4fold": cal_summary,
        "dev_fixed_price_1p_by_cell": fixed_price_dev,
        "best_lam1p_by_cell": best_lam1p,
        "dev_fixed_price_2p_B14_C104": {"grid": grid_2p_res, "best_l1": best_l1, "best_l2": best_l2, "best_out": grid_2p_res[best_2p_k]},
        "latency_benchmark_v12": lat,
    }
    out_p = res_dir / "step1_v12_dev_prep.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
