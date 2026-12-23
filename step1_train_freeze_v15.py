"""Step 1: Self-Contained Dev Data Collection, 4-Seed Dual-Ended Pure-Local Bandit FL Training & Manifest Freeze.

Strictly Dev-Only Seeds:
  - Helper training pool:       100000..100031 (32 layouts, strictly local LP outcomes)
  - Sender bandit pool:         100032..100079 (48 layouts, strictly local executed-action bandit outcomes)
  - Dev hyperparameter tuning:  220000..220007 (8 layouts, tuning FixedPrice lambdas & tau_ee ONLY)
ZERO blind seeds (980000..980031, 990000..990015) are touched here!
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

from phy_world_v15 import Config, block
from rules_v15 import precompute_steps_v11
from train_eval_v15 import (
    collect_helper_layout_v15, collect_sender_bandit_layout_v15,
    train_helper_fl_v15, train_sender_fl_v15, train_self_ee_screener_v15,
    train_flat_dense_fl_v15, mask_old24_bandit_data, mask_norcpt_bandit_data,
    fit_bellman_tables_v15, eval_closed_loop_v15,
)
from models_v15 import HelperResponseNet, SenderCandidateNet, SelfEarlyExitSetDense

SEEDS_4 = [1011, 2022, 3033, 4044]
CELLS_6 = ((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104))
CKPT_DIR = ROOT / "results" / "checkpoints_v15_frozen"
RES_DIR = ROOT / "results"


def _train_one_seed_bundle(args):
    """Train ALL Helper & Sender architectures for one independent random seed (runs 4 seeds in parallel!)."""
    seed, h_data, s_data, h_tot, h_act = args
    torch.set_num_threads(1)
    t0 = time.time()
    s_old = mask_old24_bandit_data(s_data)
    s_no = mask_norcpt_bandit_data(s_data)
    comm = {}

    # 1. Helper-side models (strictly helper-local LP supervision, 8-bit FL)
    h_moe, comm["helper_moe"] = train_helper_fl_v15(h_data, 3, 8, seed=seed)
    h_d8, comm["helper_d8"] = train_helper_fl_v15(h_data, 1, 8, seed=seed)
    h_d24, comm["helper_d24"] = train_helper_fl_v15(h_data, 1, 24, seed=seed)
    torch.save({
        "h_moe": h_moe.state_dict(), "h_d8": h_d8.state_dict(), "h_d24": h_d24.state_dict(),
    }, CKPT_DIR / f"helper_seed{seed}.pt")

    # 2. Sender-side models (100% pure-local causal bandit supervision, 8-bit FL)
    s_moe, comm["sender_moe_100"] = train_sender_fl_v15(s_data, 3, 8, frac=1.0, lr=8e-3, seed=seed)
    s_sd8, comm["sender_sd8_100"] = train_sender_fl_v15(s_data, 1, 8, frac=1.0, lr=8e-3, seed=seed)
    s_sd24, comm["sender_sd24_100"] = train_sender_fl_v15(s_data, 1, 24, frac=1.0, lr=6e-3, seed=seed)
    s_ee = train_self_ee_screener_v15(s_sd24, s_data, h_lite=3, seed=seed)
    s_flat = train_flat_dense_fl_v15(s_data, h1=12, h2=10, lr=5e-3, seed=seed)
    s_old24, _ = train_sender_fl_v15(s_old, 1, 16, frac=1.0, lr=6e-3, seed=seed)
    s_norcpt, _ = train_sender_fl_v15(s_no, 1, 16, frac=1.0, lr=6e-3, seed=seed)
    s_stdavg, comm["sender_stdavg_100"] = train_sender_fl_v15(s_data, 3, 8, frac=1.0, lr=8e-3, seed=seed, std_fedavg=True)
    s_priv100, _ = train_sender_fl_v15(s_data, 3, 8, frac=1.0, lr=8e-3, seed=seed, local_private=True)

    # 3. Pure-Local Bandit FL Data-Scarcity Curve (10%, 25%, 50%)
    scarcity_sd = {}
    for frac_tag, fv in [("10", 0.10), ("25", 0.25), ("50", 0.50)]:
        fm, comm[f"sender_moe_{frac_tag}"] = train_sender_fl_v15(s_data, 3, 8, frac=fv, lr=8e-3, seed=seed)
        fd, comm[f"sender_sd24_{frac_tag}"] = train_sender_fl_v15(s_data, 1, 24, frac=fv, lr=6e-3, seed=seed)
        fp, _ = train_sender_fl_v15(s_data, 3, 8, frac=fv, lr=8e-3, seed=seed, local_private=True)
        scarcity_sd[f"fed_moe_{frac_tag}"] = fm.state_dict()
        scarcity_sd[f"fed_sd24_{frac_tag}"] = fd.state_dict()
        scarcity_sd[f"priv_moe_{frac_tag}"] = [m.state_dict() for m in fp]

    # 4. Matched-Unit Empirical Bellman DP Tables (strictly from dev distribution!)
    bt = {
        "moe": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_moe, s_data, h_tot, h_act, cells=CELLS_6, unit=25).items()},
        "moe_co": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_moe, s_data, h_tot, h_act, cells=CELLS_6, unit=25, credit_only=True).items()},
        "moe_s": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_moe, s_data, h_tot, h_act, cells=CELLS_6, unit=25, single_only=True).items()},
        "sd8": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_sd8, s_data, h_tot, h_act, cells=CELLS_6, unit=25).items()},
        "sd24": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_sd24, s_data, h_tot, h_act, cells=CELLS_6, unit=25).items()},
        "flat": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_flat, s_data, h_tot, h_act, cells=CELLS_6, unit=25, is_flat=True).items()},
        "old24": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_old24, s_old, h_tot, h_act, cells=CELLS_6, unit=25).items()},
        "norcpt": {k: v.to_dict() for k, v in fit_bellman_tables_v15(s_norcpt, s_no, h_tot, h_act, cells=((14, 104),), unit=24).items()},
    }

    torch.save({
        "s_moe": s_moe.state_dict(), "s_sd8": s_sd8.state_dict(), "s_sd24": s_sd24.state_dict(),
        "s_ee_screener": s_ee.screener.state_dict(), "s_flat": s_flat.state_dict(),
        "s_old24": s_old24.state_dict(), "s_norcpt": s_norcpt.state_dict(),
        "s_stdavg": s_stdavg.state_dict(), "s_priv100": [m.state_dict() for m in s_priv100],
        "scarcity": scarcity_sd, "bellman": bt,
    }, CKPT_DIR / f"sender_seed{seed}.pt")
    print(f"  [Seed {seed}] Completed helper + sender + scarcity + Bellman in {time.time()-t0:.1f}s!", flush=True)
    return seed, comm


def _tune_dev_worker(args):
    seed, h_sd, s_sd, ee_sd, sd24_sd, bt_d = args
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    caches = [({}, {}, {}) for _ in range(len(steps))]
    h_moe = HelperResponseNet(3, 8); h_moe.load_state_dict(h_sd); h_moe.eval()
    s_moe = SenderCandidateNet(3, 8); s_moe.load_state_dict(s_sd); s_moe.eval()
    sd24 = SenderCandidateNet(1, 24); sd24.load_state_dict(sd24_sd); sd24.eval()
    ee = SelfEarlyExitSetDense(sd24, h_lite=3); ee.screener.load_state_dict(ee_sd); ee.eval()
    from adapter_budget_v15 import LocalBellmanTable
    bt = LocalBellmanTable.from_dict(bt_d)

    out = {"fp1": {}, "fp2": {}, "tau_ee": {}, "slack": {}}
    for l1 in (0.012, 0.020, 0.028, 0.038, 0.050):
        out["fp1"][l1] = eval_closed_loop_v15(steps, proto_mode="new", kind="sender_cand", helper_predict_fn=h_moe.predict_raw32, slot_caches=caches, sender_model=s_moe, pricing_mode="fixed", fixed_lam=(l1, l1))["outage_pct"]
    for l1, l2 in [(0.018, 0.032), (0.024, 0.042), (0.028, 0.055), (0.034, 0.065)]:
        out["fp2"][f"{l1}_{l2}"] = eval_closed_loop_v15(steps, proto_mode="new", kind="sender_cand", helper_predict_fn=h_moe.predict_raw32, slot_caches=caches, sender_model=s_moe, pricing_mode="fixed", fixed_lam=(l1, l2))["outage_pct"]
    for te in (0.015, 0.025, 0.040):
        r = eval_closed_loop_v15(steps, proto_mode="new", kind="sender_ee", helper_predict_fn=h_moe.predict_raw32, slot_caches=caches, sender_model=ee, bellman=bt, tau_ee=te)
        out["tau_ee"][te] = (r["outage_pct"], r["sender_macs_feas"])
    for sl in (0.02, 0.04, 0.06):
        r = eval_closed_loop_v15(steps, proto_mode="new", kind="sender_cand", helper_predict_fn=h_moe.predict_raw32, slot_caches=caches, sender_model=s_moe, bellman=bt, sparse_dual_prune=True, dual_prune_slack=sl)
        out["slack"][sl] = (r["outage_pct"], r["sender_macs_feas"])
    return out


def main():
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    # 1A. Collect 32 dev layouts for helper-local LP supervision
    h_cache = RES_DIR / "dev_helper_v15.npz"
    if h_cache.exists():
        z = np.load(h_cache); h_data = {k: z[k] for k in z.files}
        print(f"[Step 1A] Loaded cached helper dev dataset: N={len(h_data['b']):,}", flush=True)
    else:
        print(f"[Step 1A] Collecting 32 dev helper layouts (100000..100031, {workers} workers)...", flush=True)
        with mp.Pool(workers) as pool:
            parts = pool.map(collect_helper_layout_v15, list(range(100000, 100032)))
        h_data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
        np.savez_compressed(h_cache, **h_data)
        print(f"  Saved helper dev dataset N={len(h_data['b']):,} in {time.time()-t0:.1f}s!", flush=True)

    # Train bootstrap Seed-1011 helper to collect pure-local causal bandit dataset (no future/test leakage!)
    h_boot, _ = train_helper_fl_v15(h_data, 3, 8, seed=1011)

    # 1B. Collect 48 dev layouts for sender pure-local causal bandit supervision (100032..100079)
    s_cache = RES_DIR / "dev_sender_bandit_v15.npz"
    if s_cache.exists():
        z = np.load(s_cache)
        s_data = {k: z[k] for k in z.files if k not in ("h_tot", "h_act")}
        h_tot, h_act = z["h_tot"], z["h_act"]
        print(f"[Step 1B] Loaded cached sender bandit dataset: N={len(s_data['b']):,}, roles={np.bincount(s_data['role']).tolist()}", flush=True)
    else:
        t1 = time.time()
        print(f"[Step 1B] Collecting 48 dev pure-local bandit layouts (100032..100079, {workers} workers)...", flush=True)
        h_sd = h_boot.state_dict(); h_mu = h_boot.mu.numpy(); h_sdn = h_boot.sd.numpy()
        with mp.Pool(workers) as pool:
            parts = pool.map(collect_sender_bandit_layout_v15, [(i, 100032 + i, h_sd, h_mu, h_sdn) for i in range(48)])
        s_data = {k: np.concatenate([p[0][k] for p in parts], axis=0) for k in parts[0][0]}
        h_tot = sum(p[1] for p in parts); h_act = sum(p[2] for p in parts)
        np.savez_compressed(s_cache, **s_data, h_tot=h_tot, h_act=h_act)
        print(f"  Saved sender bandit dataset N={len(s_data['b']):,} (roles={np.bincount(s_data['role']).tolist()}) in {time.time()-t1:.1f}s!", flush=True)

    # 1C. Train all 4 independent seeds in parallel!
    t2 = time.time()
    print(f"[Step 1C] Training 4 independent seeds {SEEDS_4} in parallel (8-bit quantized FL)...", flush=True)
    with mp.Pool(4) as pool:
        res_seeds = pool.map(_train_one_seed_bundle, [(s, h_data, s_data, h_tot, h_act) for s in SEEDS_4])
    comm_log = dict(res_seeds)[1011]
    print(f"  All 4 seeds trained & saved in {time.time()-t2:.1f}s!", flush=True)

    # 1D. Tune FixedPrice lambdas, SelfEE tau, and Sparse Dual-Prune slack STRICTLY on Dev 220000..220007
    t3 = time.time()
    print("[Step 1D] Tuning FixedPrice, SelfEE & Dual-Prune strictly on Dev 220000..220007...", flush=True)
    h1011 = torch.load(CKPT_DIR / "helper_seed1011.pt", weights_only=False)
    s1011 = torch.load(CKPT_DIR / "sender_seed1011.pt", weights_only=False)
    with mp.Pool(min(8, workers)) as pool:
        trows = pool.map(_tune_dev_worker, [
            (220000 + i, h1011["h_moe"], s1011["s_moe"], s1011["s_ee_screener"], s1011["s_sd24"], s1011["bellman"]["moe"]["B14_C104"])
            for i in range(8)
        ])

    fp1_means = {k: float(np.mean([r["fp1"][k] for r in trows])) for k in trows[0]["fp1"]}
    best_fp1 = min(fp1_means, key=fp1_means.get)
    fp2_means = {k: float(np.mean([r["fp2"][k] for r in trows])) for k in trows[0]["fp2"]}
    best_fp2_str = min(fp2_means, key=fp2_means.get)
    best_fp2 = [float(v) for v in best_fp2_str.split("_")]
    te_means = {k: (float(np.mean([r["tau_ee"][k][0] for r in trows])), float(np.mean([r["tau_ee"][k][1] for r in trows]))) for k in trows[0]["tau_ee"]}
    best_te = min(te_means, key=lambda k: te_means[k][0])
    sl_means = {k: (float(np.mean([r["slack"][k][0] for r in trows])), float(np.mean([r["slack"][k][1] for r in trows]))) for k in trows[0]["slack"]}
    best_sl = min(sl_means, key=lambda k: sl_means[k][0])

    manifest = {
        "version": "v15_wcl_final",
        "train_seeds": SEEDS_4,
        "dev_helper_seeds": [100000, 100031],
        "dev_sender_bandit_seeds": [100032, 100079],
        "dev_tune_seeds": [220000, 220007],
        "locked_blind_primary_seeds": [980000, 980031],
        "locked_blind_dynamic_seeds": [990000, 990015],
        "n_helper_rows": int(len(h_data["b"])),
        "n_sender_bandit_rows": int(len(s_data["b"])),
        "sender_role_counts": np.bincount(s_data["role"]).tolist(),
        "pooled_arrival_rate": float(h_act.sum() / max(1, h_tot.sum())),
        "p_active_by_h": (h_act / np.maximum(1, h_tot)).tolist(),
        "best_fixed_price_1p": float(best_fp1),
        "best_fixed_price_2p": best_fp2,
        "best_tau_ee": float(best_te),
        "best_dual_prune_slack": float(best_sl),
        "dev_tune_summary": {"fp1": fp1_means, "fp2": fp2_means, "tau_ee": te_means, "slack": sl_means},
        "fl_comm_bytes_per_seed": comm_log,
    }
    (RES_DIR / "frozen_manifest_v15.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"  Frozen manifest written in {time.time()-t3:.1f}s! Best FP1={best_fp1}, FP2={best_fp2}, tau_ee={best_te}, slack={best_sl}")
    print(f"Total Step 1 elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
