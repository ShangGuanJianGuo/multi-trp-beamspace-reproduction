"""V16-WCL Step 0 (Stage 1): Collect Dev Datasets, Calibrate Physics Router & Run Controlled Dev Screening.

Strictly DEV pools ONLY (ZERO blind pool leakage!):
  - Helper dev pool: 100000..100031 (32 layouts)
  - Sender counterfactual + bandit dev pool: 100032..100079 (48 layouts)
  - Stage 1 dev screening & hyperparameter selection pool: 220000..220015 (16 layouts)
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
from protocol_v16 import compute_physics_role_from_features, COST13
from models_v16 import HelperResponseNet, SenderCandidateNet
import train_eval_v16 as te

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def _load_dev_steps(seed: int):
    torch.set_num_threads(1)
    return seed, precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))


def _train_one_screen_model(args):
    name, kind_tr, n_exp, h, rmode, w_rk, w_mg, use_soft, use_legacy_bt, prune, sweep, router_cfg = args
    torch.set_num_threads(1)
    cf_data = dict(np.load(RES / "dev_sender_cf_v16.npz"))
    bd_data = dict(np.load(RES / "dev_sender_bandit_v16.npz"))
    h_tot, h_act = cf_data["h_tot"], cf_data["h_act"]
    if kind_tr == "bandit":
        mod, _ = te.train_sender_bandit_fl_v16(bd_data, n_exp, h, routing_mode=rmode, router_cfg=router_cfg, use_soft_g=use_soft, seed=1011)
        if use_legacy_bt:
            bt14 = te.fit_random_legacy_bellman_v16(mod, bd_data, h_tot, h_act, routing_mode=rmode, router_cfg=router_cfg)["B14_C104"]
            oof_m = float("nan")
        else:
            oof = te.predict_oof_cf_gains_v16(cf_data, n_exp, h, routing_mode=rmode, router_cfg=router_cfg, seed=1011, use_bandit_data=bd_data, use_soft_g=use_soft)
            bt14 = te.fit_sameslot_bellman_v16(oof, cf_data, h_tot, h_act, cells=((14, 104),))["B14_C104"]
            oof_m = float(oof.mean())
    else:
        mod, _ = te.train_sender_cf_fl_v16(cf_data, n_exp, h, routing_mode=rmode, router_cfg=router_cfg, w_rank=w_rk, w_marg=w_mg, seed=1011)
        oof = te.predict_oof_cf_gains_v16(cf_data, n_exp, h, routing_mode=rmode, router_cfg=router_cfg, w_rank=w_rk, w_marg=w_mg, seed=1011)
        bt14 = te.fit_sameslot_bellman_v16(oof, cf_data, h_tot, h_act, cells=((14, 104),))["B14_C104"]
        oof_m = float(oof.mean())
    return name, {
        "n_exp": mod.n_exp, "h": mod.h, "routing_mode": mod.routing_mode,
        "sd": {k: v.cpu() for k, v in mod.state_dict().items()},
        "bt14": bt14, "prune": prune, "slack": 0.035, "sweep_reg1": sweep, "oof_mean": oof_m,
    }


def _eval_screening_layout(args):
    """Evaluate all Stage 1 screening configs on one held-out dev-validation layout (`220000..220015`)."""
    seed, h_sd, h_mu, h_sdn, models_pack, router_cfg = args
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=0.0)))
    hnet = HelperResponseNet(3, 8); hnet.load_state_dict(h_sd); hnet.set_norm(h_mu, h_sdn); hnet.eval()

    caches = [({}, {}, {}) for _ in range(len(steps))]
    out = {}

    # Local_Opt & Rule_V12
    r_loc = run_rule_v11(steps, opp_thresh=99.0, refill_B=14, cap_C=104, rcpt_mode="ack1")
    r_v12 = run_rule_v11(steps, opp_thresh=0.3784, refill_B=14, cap_C=104, rcpt_mode="ack1")
    out["Local_Opt"] = {"outage_pct": r_loc["outage_pct"], "net_resc": 0, "wire_bits": 0.0, "total_macs_slot": 0.0}
    out["Rule_V12_24+1b"] = {"outage_pct": r_v12["outage_pct"], "net_resc": int(r_v12["rescued"] - r_v12["new_out"]),
                             "wire_bits": r_v12["actual_bh_bits_slot"], "ok_pct": r_v12["ok_pct"], "total_macs_slot": 0.0}

    # Rule_MultiUE_16+9b (B14 C104 + sweep thresholds for Regime I matched wire bits!)
    for th in (0.16, 0.24, 0.28, 0.36, 0.45):
        r_m = te.eval_closed_loop_v16(steps, proto_mode="new", kind="rule_multiue",
                                      helper_predict_fn=hnet.predict_raw32, slot_caches=caches,
                                      B_ref=14, C_cap=104, opp_thresh=th)
        out[f"Rule_MultiUE_th{th:.2f}"] = r_m

    # Evaluate each learned screening model at B14_C104 + Regime I sweep (B=6, 8, 10, 14, 20)
    for name, cfg_m in models_pack.items():
        net = SenderCandidateNet(cfg_m["n_exp"], cfg_m["h"], routing_mode=cfg_m["routing_mode"])
        net.load_state_dict(cfg_m["sd"]); net.eval()
        bt14 = cfg_m["bt14"]
        r14 = te.eval_closed_loop_v16(
            steps, proto_mode="new", kind="sender_cand", helper_predict_fn=hnet.predict_raw32,
            slot_caches=caches, sender_model=net, bellman=bt14, B_ref=14, C_cap=104,
            sparse_dual_prune=cfg_m["prune"], dual_prune_slack=cfg_m["slack"], router_cfg=router_cfg,
        )
        out[name] = r14
        if cfg_m.get("sweep_reg1", False):
            # Sweep FixedPrice lambda to get clean Regime I wire-bit frontier (zero bucket distortion!)
            pts_w, pts_o = [], []
            for lam in (0.015, 0.035, 0.060, 0.095, 0.140, 0.195):
                rl = te.eval_closed_loop_v16(
                    steps, proto_mode="new", kind="sender_cand", helper_predict_fn=hnet.predict_raw32,
                    slot_caches=caches, sender_model=net, B_ref=26, C_cap=156,
                    pricing_mode="fixed", fixed_lam=(lam, lam),
                    sparse_dual_prune=cfg_m["prune"], dual_prune_slack=cfg_m["slack"], router_cfg=router_cfg,
                )
                pts_w.append(rl["wire_bits"]); pts_o.append(rl["outage_pct"])
            out[f"{name}_reg1_curve"] = {"wire": pts_w, "out": pts_o}

    return seed, out


def main():
    t0 = time.time()
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    print(f"[V16 Stage 1] Using {n_workers} worker processes.")

    # 1. Collect or load Helper Dev Dataset (100000..100031, 32 layouts)
    hp_path = RES / "dev_helper_v16.npz"
    if not hp_path.exists():
        print("[1/4] Collecting Helper dev dataset (100000..100031, 32 layouts)...")
        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            h_parts = list(ex_pool.map(te.collect_helper_layout_v16, range(100000, 100032)))
        h_data = {k: np.concatenate([p[k] for p in h_parts], axis=0) for k in ("raw32", "b", "y9")}
        np.savez_compressed(hp_path, **h_data)
        print(f"  Saved {hp_path.name}: N={len(h_data['b'])} ({time.time()-t0:.1f}s)")
    else:
        h_data = dict(np.load(hp_path))
        print(f"[1/4] Loaded cached {hp_path.name}: N={len(h_data['b'])}")

    # Train dev helper seed-1011 for sender data collection
    hnet_dev, h_comm = te.train_helper_fl_v16(h_data, n_exp=3, h=8, seed=1011)
    h_sd = {k: v.cpu() for k, v in hnet_dev.state_dict().items()}
    h_mu = hnet_dev.mu.cpu().numpy(); h_sdn = hnet_dev.sd.cpu().numpy()

    # 2. Collect or load Sender Counterfactual + Bandit Dev Datasets (100032..100079, 48 layouts)
    cf_path = RES / "dev_sender_cf_v16.npz"
    bd_path = RES / "dev_sender_bandit_v16.npz"
    if (not cf_path.exists()) or (not bd_path.exists()):
        print("[2/4] Collecting Sender Same-Slot Counterfactual + Bandit datasets (100032..100079, 48 layouts)...")
        t_c = time.time()
        jobs = [(i, 100032 + i, h_sd, h_mu, h_sdn) for i in range(48)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            res_list = list(ex_pool.map(te.collect_sender_cf_and_bandit_layout_v16, jobs))
        cf_parts = [r[0] for r in res_list]
        bd_parts = [r[1] for r in res_list]
        h_tot = sum(r[2] for r in res_list)
        h_act = sum(r[3] for r in res_list)
        cf_data = {k: np.concatenate([p[k] for p in cf_parts], axis=0) for k in cf_parts[0].keys()}
        cf_data["h_tot"] = h_tot; cf_data["h_act"] = h_act
        bd_data = {k: np.concatenate([p[k] for p in bd_parts], axis=0) for k in bd_parts[0].keys()}
        bd_data["h_tot"] = h_tot; bd_data["h_act"] = h_act
        np.savez_compressed(cf_path, **cf_data)
        np.savez_compressed(bd_path, **bd_data)
        print(f"  Saved {cf_path.name}: N_cf={len(cf_data['b'])} (groups={len(np.unique(cf_data['gid']))}), "
              f"N_bandit={len(bd_data['b'])} in {time.time()-t_c:.1f}s")
    else:
        cf_data = dict(np.load(cf_path))
        bd_data = dict(np.load(bd_path))
        print(f"[2/4] Loaded cached CF (N={len(cf_data['b'])}) & Bandit (N={len(bd_data['b'])})")

    # 2b. Collect 100% online-exact legacy protocol CF datasets (`old` 24+1b & `none` 24+0b, zero masking!)
    for p_mode, p_fname in (("old", "dev_sender_cf_old_v16.npz"), ("none", "dev_sender_cf_none_v16.npz")):
        pp = RES / p_fname
        if not pp.exists():
            print(f"[2b/4] Collecting online-exact `{p_mode}` protocol CF dataset (100032..100079, 48 layouts)...")
            t_p = time.time()
            jobs_p = [(i, 100032 + i, p_mode, h_sd, h_mu, h_sdn) for i in range(48)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
                rp = list(ex_pool.map(te.collect_sender_cf_protocol_layout_v16, jobs_p))
            p_parts = [r[0] for r in rp]
            p_data = {k: np.concatenate([q[k] for q in p_parts], axis=0) for k in p_parts[0].keys()}
            p_data["h_tot"] = sum(r[1] for r in rp)
            p_data["h_act"] = sum(r[2] for r in rp)
            np.savez_compressed(pp, **p_data)
            print(f"  Saved {pp.name}: N_cf={len(p_data['b'])} in {time.time()-t_p:.1f}s")
        else:
            print(f"[2b/4] Loaded cached {pp.name}")

    # 3. Calibrate Multi-Dimensional Physics Hard Router strictly on dev pool (100032..100079)!
    print("[3/4] Calibrating Multi-Dimensional Physics Hard Router on dev pool...")
    router_cfg = te.calibrate_phy_router_v16(cf_data["x"], cf_data["y_resc"])
    phy_r = compute_physics_role_from_features(cf_data["x"], router_cfg=router_cfg)
    ep_r = cf_data["ep_role"]
    cnt_phy = np.bincount(phy_r, minlength=3)
    frac_phy = cnt_phy / cnt_phy.sum()
    print(f"  Calibrated router_cfg = {router_cfg}")
    print(f"  Phy-Router shares: Role0(SingleRescue)={frac_phy[0]*100:.1f}%, "
          f"Role1(JointMultiSrc)={frac_phy[1]*100:.1f}%, Role2(RobustUnc)={frac_phy[2]*100:.1f}%")
    for r_i, r_nm in enumerate(("SingleRescue", "JointMultiSrc", "RobustUnc")):
        m_r = (phy_r == r_i)
        is_d = (COST13[cf_data["act"]] == 2)
        print(f"    {r_nm:14s}: n={m_r.sum():6d}  resc_rate={cf_data['y_resc'][m_r].mean():.4f}  dual_frac={is_d[m_r].mean():.3f}")
    print("  Per-Zone Phy-Router Activation on Dev Pool:")
    zones_cf = ZONE[cf_data["b"]]
    for z_i in range(4):
        mz = (zones_cf == z_i)
        zc = np.bincount(phy_r[mz], minlength=3) / max(1, mz.sum())
        print(f"    Zone {z_i} ({ZONE_NAMES[z_i]:16s}): R0={zc[0]*100:5.1f}%  R1={zc[1]*100:5.1f}%  R2={zc[2]*100:5.1f}%")

    # 4. Train all 8 Stage 1 Screening Models + Out-of-Fold SameSlotMax Bellman IN PARALLEL!
    print("[4/4] Training 8 Stage 1 Screening Models + Out-of-Fold CV SameSlotMax Bellman in parallel...", flush=True)
    t_tr = time.time()
    specs = [
        ("V15_Bandit_RandBell",  "bandit", 3, 8,  "epistemic", 0.0,  0.0,  True,  True,  True, True,  router_cfg),
        ("Bandit_Phy_SameSlot",  "bandit", 3, 8,  "physics",   0.0,  0.0,  False, False, True, True,  router_cfg),
        ("CF_PureBCE_PhyMoE",    "cf",     3, 8,  "physics",   0.0,  0.0,  False, False, True, True,  router_cfg),
        ("CF_GentleRk_PhyMoE",   "cf",     3, 8,  "physics",   0.05, 0.15, False, False, True, True,  router_cfg),
        ("CF_Rank15_PhyMoE",     "cf",     3, 8,  "physics",   0.15, 0.25, False, False, True, True,  router_cfg),
        ("CF_Rank15_EpistMoE",   "cf",     3, 8,  "epistemic", 0.15, 0.25, False, False, True, False, router_cfg),
        ("CF_Rank15_Dense8_Pr",  "cf",     1, 8,  "physics",   0.15, 0.25, False, False, True, True,  router_cfg),
        ("CF_Rank15_Dense24_Pr", "cf",     1, 24, "physics",   0.15, 0.25, False, False, True, False, router_cfg),
    ]
    cache_mp = RES / "stage1_screen_models_cache.pt"
    if cache_mp.exists():
        models_pack = torch.load(cache_mp, map_location="cpu", weights_only=False)
        print(f"  Loaded cached Stage 1 screening models from {cache_mp.name}.", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            trained_list = list(ex_pool.map(_train_one_screen_model, specs))
        models_pack = dict(trained_list)
        torch.save(models_pack, cache_mp)
        print(f"  Trained & cached all 8 Stage 1 screening models + OOF Bellman tables in {time.time()-t_tr:.1f}s.", flush=True)
    print(f"  Calibration check on CF dev (true mean net_y={(cf_data['y_resc']-cf_data['y_harm']).mean():.5f}): "
          + ", ".join(f"{k}={models_pack[k]['oof_mean']:.5f}" for k in ("CF_PureBCE_PhyMoE", "CF_GentleRk_PhyMoE", "CF_Rank15_PhyMoE", "Bandit_Phy_SameSlot")),
          flush=True)

    print("  Evaluating on 16 held-out dev-validation layouts (220000..220015)...")
    t_ev = time.time()
    ev_jobs = [(s, h_sd, h_mu, h_sdn, models_pack, router_cfg) for s in range(220000, 220016)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
        ev_res = list(ex_pool.map(_eval_screening_layout, ev_jobs))
    print(f"  Dev screening completed in {time.time()-t_ev:.1f}s (total {time.time()-t0:.1f}s).\n")

    # Summarize B14_C104 results across 16 dev layouts
    print("=== STAGE 1 DEV SCREENING SUMMARY (16 Held-Out Dev Layouts 220000..220015, B14 C=104) ===")
    summary = {"router_cfg": router_cfg, "b14_c104": {}, "reg1_matched_wire": {}}
    keys_show = [
        "Local_Opt", "Rule_V12_24+1b", "Rule_MultiUE_th0.28",
        "V15_Bandit_RandBell", "Bandit_Phy_SameSlot",
        "CF_PureBCE_PhyMoE", "CF_GentleRk_PhyMoE", "CF_Rank15_PhyMoE",
        "CF_Rank15_EpistMoE", "CF_Rank15_Dense8_Pr", "CF_Rank15_Dense24_Pr",
    ]
    for k in keys_show:
        outs = np.array([r[1][k]["outage_pct"] for r in ev_res])
        rescs = np.array([r[1][k]["net_resc"] for r in ev_res])
        wires = np.array([r[1][k]["wire_bits"] for r in ev_res])
        oks = np.array([r[1][k].get("ok_pct", 0.0) for r in ev_res])
        macs = np.array([r[1][k]["total_macs_slot"] for r in ev_res])
        duals = np.array([r[1][k].get("n_dual", 0) for r in ev_res])
        summary["b14_c104"][k] = {
            "out_pct": float(outs.mean()), "net_resc_sum": int(rescs.sum()),
            "wire_bits": float(wires.mean()), "ok_pct": float(oks.mean()),
            "total_macs_slot": float(macs.mean()), "n_dual_sum": int(duals.sum()),
        }
        print(f"  {k:24s}: out={outs.mean():.4f}%  resc={rescs.sum():4d}  wire={wires.mean():5.2f}b  "
              f"ok={oks.mean():5.1f}%  dual={duals.sum():4d}  tot_MACs/TRP-slot={macs.mean():6.1f}")

    # Summarize Regime I (STRICT Matched Realized Wire Bits at 6.5b, 7.5b, 8.5b!)
    print("\n=== STAGE 1 REGIME I STRICT MATCHED-WIRE-BIT CHECK (16 Dev Layouts, ZERO Extrapolation) ===")
    for target_b in (6.5, 7.5, 8.5):
        rule_vals = []
        for _, d in ev_res:
            rw = [d[f"Rule_MultiUE_th{th:.2f}"]["wire_bits"] for th in (0.16, 0.24, 0.28, 0.36, 0.45)]
            ro = [d[f"Rule_MultiUE_th{th:.2f}"]["outage_pct"] for th in (0.16, 0.24, 0.28, 0.36, 0.45)]
            rule_vals.append(te.interp_strict_v16(rw, ro, target_b))
        rule_vals = np.asarray(rule_vals)
        print(f"  Target wire = {target_b:.1f} bit/TRP/slot:")
        summary["reg1_matched_wire"][f"b{target_b:.1f}"] = {}
        for nm in ("V15_Bandit_RandBell", "Bandit_Phy_SameSlot", "CF_PureBCE_PhyMoE", "CF_GentleRk_PhyMoE", "CF_Rank15_PhyMoE", "CF_Rank15_Dense8_Pr"):
            mvals = np.array([te.interp_strict_v16(d[f"{nm}_reg1_curve"]["wire"], d[f"{nm}_reg1_curve"]["out"], target_b) for _, d in ev_res])
            valid = np.isfinite(rule_vals) & np.isfinite(mvals)
            if valid.sum() > 0:
                diff = mvals[valid] - rule_vals[valid]
                wins = int((diff < 0).sum())
                print(f"    {nm:22s} - Rule_MultiUE: {diff.mean():+.4f} pp  (model={mvals[valid].mean():.4f}%, rule={rule_vals[valid].mean():.4f}%, wins={wins}/{valid.sum()})")
                summary["reg1_matched_wire"][f"b{target_b:.1f}"][nm] = {
                    "diff_pp": float(diff.mean()), "model_out": float(mvals[valid].mean()),
                    "rule_out": float(rule_vals[valid].mean()), "wins": wins, "n_valid": int(valid.sum()),
                }

    (RES / "stage1_dev_screening_v16.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved Stage 1 dev screening report to {RES / 'stage1_dev_screening_v16.json'}")


if __name__ == "__main__":
    main()
