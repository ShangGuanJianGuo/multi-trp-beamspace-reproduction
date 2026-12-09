"""4-Fold Stratified CV Training & Real Noisy-DMRS Closed-Loop Evaluation for Pre-WMMSE Deep-pFedMoE.

Supports two stages:
  --stage train      : Trains Deep-pFedMoE + 6 fair neural/FL baselines on RTX 4060 Ti across
                       strict 4-fold stratified CV (96 windows, 24 train/client/fold). Reports
                       exact OOF Grid-13 results AND saves dense continuous Pre-WMMSE controls
                       (mode*, rp*, rm*) + Top-2 controls for Stage B real physical evaluation.
  --stage real-eval  : Runs ACTUAL single-shot (1x WMMSE) and Top-2 (2x WMMSE) Beamspace WMMSE
                       at the exact continuous neural-predicted (mode*, rp*, rm*) on all 96 held-out
                       windows, evaluates on the untouched real noisy-DMRS receiver, and computes
                       8,000-draw stratified paired Bootstrap 95% CIs across all baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

THIS_DIR = Path(__file__).resolve().parent
NS_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(NS_DIR))
sys.path.insert(0, str(NS_DIR.parent))

import numpy as np
import torch
import deep_pre_wmmse_pfedmoe as dm

DATASET_DIR = THIS_DIR / "dataset_8x12"
RESULTS_DIR = THIS_DIR / "results_8x12"
GROUPS = ("regular_central", "regular_uniform", "shift_uniform")

# Clean, well-regularized federated training configuration (tuned strictly via theory/inner logic)
DEFAULT_CFG = {
    "cv_folds": 4,
    "fold_seed": 20261127,
    "train_seeds": (77, 101, 2026),
    "rounds": 32,
    "local_epochs": 2,
    "batch_windows": 12,
    "lr": 0.0035,
    "weight_decay": 0.04,
    "prox": 0.15,
    "eta": 0.30,
    "beta_dec": 4.0,
    "w_dec": 1.6,
    "w_bce": 0.9,
    "w_reg": 0.45,
    "w_bal": 0.06,
    "d_model": 20,
    "expert_hidden": 20,
    "mlp_hidden": 64,
    "dropout": 0.15,
    "gate_temp": 1.8,
}


def make_stratified_folds(records, n_folds=4, seed=20261127):
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(n_folds)]
    for g in GROUPS:
        seeds = [r["seed"] for r in records if r["group"] == g]
        perm = list(rng.permutation(seeds))
        for i, s in enumerate(perm):
            folds[i % n_folds].add(int(s))
    return folds


def load_records():
    files = sorted(DATASET_DIR.glob("*.json"))
    assert len(files) == 96, f"Expected 96 dataset files in {DATASET_DIR}, found {len(files)}"
    return [json.loads(p.read_text(encoding="utf8")) for p in files]


def stratified_bootstrap_ci(diff_arr: np.ndarray, groups_arr: List[str], n_draws: int = 8000, seed: int = 20261209):
    rng = np.random.default_rng(seed)
    ids = [np.array([i for i, g in enumerate(groups_arr) if g == grp]) for grp in GROUPS]
    draws = np.concatenate([rng.choice(ix, (n_draws, len(ix))) for ix in ids], axis=1)
    boot = diff_arr[draws].mean(axis=1)
    return {
        "delta": float(diff_arr.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "p_gt0": float((boot > 0).mean()),
        "by_group": {grp: float(diff_arr[ix].mean()) for grp, ix in zip(GROUPS, ids)},
    }


def summarize_metrics(rows_eval: List[dict]):
    Js = np.array([r["J"] for r in rows_eval], dtype=np.float64)
    ps = np.array([1.0 if r["protected"] else 0.0 for r in rows_eval], dtype=np.float64)
    ws = np.array([r["weak_se"] for r in rows_eval], dtype=np.float64)
    ns = np.array([r["net_se"] for r in rows_eval], dtype=np.float64)
    ms = np.array([r["min_ue_se"] for r in rows_eval], dtype=np.float64)
    rw = np.array([r["ref_weak_se"] for r in rows_eval], dtype=np.float64)
    rn = np.array([r["ref_net_se"] for r in rows_eval], dtype=np.float64)
    q25_w = float(np.sort(ws)[: len(ws) // 4].mean())
    q25_rw = float(np.sort(rw)[: len(rw) // 4].mean())
    by_grp = {}
    for g in GROUPS:
        sub = [r for r in rows_eval if r["group"] == g]
        by_grp[g] = {
            "n_pass": int(sum(r["protected"] for r in sub)),
            "J": float(np.mean([r["J"] for r in sub])),
            "weak_se": float(np.mean([r["weak_se"] for r in sub])),
            "net_se": float(np.mean([r["net_se"] for r in sub])),
        }
    return {
        "n": len(rows_eval),
        "n_pass": int(ps.sum()),
        "pass_rate_pct": float(ps.mean() * 100.0),
        "J": float(Js.mean()),
        "weak_se": float(ws.mean()),
        "weak_se_gain_pct": float((ws.mean() - rw.mean()) / rw.mean() * 100.0),
        "weak_q25": q25_w,
        "weak_q25_gain_pct": float((q25_w - q25_rw) / q25_rw * 100.0),
        "net_se": float(ns.mean()),
        "net_se_gain_pct": float((ns.mean() - rn.mean()) / rn.mean() * 100.0),
        "min_ue_se": float(ms.mean()),
        "mode_hist": dict(Counter(r["mode"] for r in rows_eval)),
        "by_group": by_grp,
    }


def run_train_stage(cfg: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Deep-pFedMoE & baselines on {device}...", flush=True)
    t0 = time.perf_counter()

    records = load_records()
    rec_by_seed = {r["seed"]: r for r in records}
    folds = make_stratified_folds(records, cfg["cv_folds"], cfg["fold_seed"])
    grid_keys = sorted(records[0]["grid"].keys())

    def make_moe():
        return dm.DeepPreWMMSEPFedMoE(
            d_model=cfg["d_model"], expert_hidden=cfg["expert_hidden"],
            cond_dim=16, gate_temp=cfg["gate_temp"], dropout=cfg["dropout"],
        )

    def make_mlp():
        return dm.DeepPreWMMSEResMLP(
            hidden=cfg["mlp_hidden"], cond_dim=16, dropout=cfg["dropout"],
        )

    ledgers = {
        "deep_pfedmoe": dm.parameter_ledger(make_moe(), "pfedmoe"),
        "global_fed_moe": dm.parameter_ledger(make_moe(), "global"),
        "fedper_resmlp": dm.parameter_ledger(make_mlp(), "fedper"),
        "global_resmlp": dm.parameter_ledger(make_mlp(), "global"),
    }
    print("Parameter Ledgers:", json.dumps(ledgers, indent=2), flush=True)

    model_specs = {
        "local_moe":      (make_moe, "local"),
        "global_resmlp":  (make_mlp, "global"),
        "fedper_resmlp":  (make_mlp, "fedper"),
        "global_fed_moe": (make_moe, "global"),
        "deep_pfedmoe":   (make_moe, "pfedmoe"),
    }

    # Store OOF Grid-13 predictions and continuous control predictions
    oof_grid_scores = {r["seed"]: {} for r in records}
    oof_cont_controls = {r["seed"]: {} for r in records}
    oof_gates = {g: [] for g in GROUPS}

    for f_idx, held_seeds in enumerate(folds):
        tf = time.perf_counter()
        train_recs = [r for r in records if r["seed"] not in held_seeds]
        val_recs = [r for r in records if r["seed"] in held_seeds]
        mean, std = dm.compute_norm_stats(train_recs)

        by_client = {
            g: dm.build_window_tensors([r for r in train_recs if r["group"] == g], mean, std, device)
            for g in GROUPS
        }

        for mname, (ctor, fl_mode) in model_specs.items():
            # Train seed ensemble for this fold
            fold_states_list = []
            for s in cfg["train_seeds"]:
                st = dm.train_federated_fold(by_client, ctor, fl_mode, cfg, int(s + 100 * f_idx), device)
                fold_states_list.append(st)

            # Evaluate on each deployment group in val_recs
            for g in GROUPS:
                val_g = [r for r in val_recs if r["group"] == g]
                vt = dm.build_window_tensors(val_g, mean, std, device)

                variants = [(mname, g, False)]
                if mname == "deep_pfedmoe":
                    variants.append(("uniform_moe", g, True))
                    variants.append(("swapped_pfedmoe", "SWAP", False))

                for vname, client_src, use_unif in variants:
                    # Build ensemble nets
                    ens_nets = []
                    for st in fold_states_list:
                        if client_src == "SWAP":
                            for other in GROUPS:
                                if other != g:
                                    net = ctor().to(device)
                                    net.load_state_dict(st[other])
                                    net.eval()
                                    ens_nets.append(net)
                        else:
                            net = ctor().to(device)
                            net.load_state_dict(st[client_src])
                            net.eval()
                            ens_nets.append(net)

                    # 1. Exact OOF evaluation on Grid-13
                    with torch.no_grad():
                        outs = []
                        gs_list = []
                        for net in ens_nets:
                            o, gw = net(vt["x_modes"], vt["mode_idx"], vt["guard"], uniform=use_unif)
                            outs.append(o)
                            if gw is not None:
                                gs_list.append(gw)
                        mean_out = torch.stack(outs, dim=0).mean(dim=0)  # (B, 13, 4)
                        u_grid = dm.expected_utility(mean_out, eta=cfg["eta"])  # (B, 13)
                        p_grid = torch.sigmoid(mean_out[..., 0])

                        for i, r in enumerate(val_g):
                            best_idx = int(torch.argmax(u_grid[i]).item())
                            oof_grid_scores[r["seed"]][vname] = {
                                "grid_key": grid_keys[best_idx],
                                "pred_u": float(u_grid[i, best_idx].item()),
                                "pred_p_pass": float(p_grid[i, best_idx].item()),
                                "pred_wk_gain": float(mean_out[i, best_idx, 1].item()),
                            }

                    # 2. Dense continuous Pre-WMMSE search (144 continuous points, <1 ms/window!)
                    cont_list, gate_arr = dm.predict_continuous_control(
                        ens_nets, vt["x_modes"], eta=cfg["eta"], uniform=use_unif
                    )
                    for i, r in enumerate(val_g):
                        oof_cont_controls[r["seed"]][vname] = cont_list[i]
                    if vname == "deep_pfedmoe":
                        oof_gates[g].append(gate_arr)

        print(f"  Fold {f_idx + 1}/{cfg['cv_folds']} done in {time.perf_counter() - tf:.1f}s", flush=True)

    # Summarize Grid-13 exact OOF results across all fixed + neural methods
    all_vnames = ["local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                  "uniform_moe", "swapped_pfedmoe", "deep_pfedmoe"]

    grid_summary = {}
    grid_rows_by_method = {}

    # Fixed baselines from grid
    fixed_map = {
        "fixed_D_role_strong": "ro_std_55_67",
        "fixed_A_energy_strong": "en_std_55_67",
        "fixed_Efull_std": "ia_std_55_67",
        "fixed_ia_decoupled_48_22": "ia_g2_48_22",
        "fixed_ia_decoupled_68_30": "ia_g3_68_30",
    }
    for fname, gkey in fixed_map.items():
        rows_m = []
        for r in records:
            g = r["grid"][gkey]
            rows_m.append({**g, "seed": r["seed"], "group": r["group"],
                           "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        grid_rows_by_method[fname] = rows_m
        grid_summary[fname] = summarize_metrics(rows_m)

    # Neural OOF methods on Grid-13
    for vname in all_vnames:
        rows_m = []
        for r in records:
            gkey = oof_grid_scores[r["seed"]][vname]["grid_key"]
            g = r["grid"][gkey]
            rows_m.append({**g, "seed": r["seed"], "group": r["group"],
                           "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        grid_rows_by_method[vname] = rows_m
        grid_summary[vname] = summarize_metrics(rows_m)

    # Oracle on Grid-13
    oracle_rows = []
    for r in records:
        cands = list(r["grid"].values())
        feas = [v for v in cands if v["protected"]]
        bv = max(feas, key=lambda v: v["J"]) if feas else max(cands, key=lambda v: min(v["actual_peer_m"], v["actual_net_m"]))
        oracle_rows.append({**bv, "seed": r["seed"], "group": r["group"],
                            "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    grid_rows_by_method["oracle_grid13"] = oracle_rows
    grid_summary["oracle_grid13"] = summarize_metrics(oracle_rows)

    # Paired bootstrap contrasts on Grid-13
    groups_arr = [r["group"] for r in records]
    contrasts = {}
    target_J = np.array([x["J"] for x in grid_rows_by_method["deep_pfedmoe"]])
    target_wk = np.array([x["weak_se"] for x in grid_rows_by_method["deep_pfedmoe"]])
    for base_name in ["fixed_Efull_std", "fixed_D_role_strong", "fixed_A_energy_strong",
                      "local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                      "uniform_moe", "swapped_pfedmoe"]:
        bJ = np.array([x["J"] for x in grid_rows_by_method[base_name]])
        bwk = np.array([x["weak_se"] for x in grid_rows_by_method[base_name]])
        contrasts[f"deep_pfedmoe_vs_{base_name}"] = {
            "J": stratified_bootstrap_ci(target_J - bJ, groups_arr),
            "weak_se": stratified_bootstrap_ci(target_wk - bwk, groups_arr),
        }

    # Expert specialization table by deployment
    gate_by_group = {
        g: np.concatenate(oof_gates[g], axis=0).mean(axis=0).tolist()
        for g in GROUPS
    }

    print(f"\n=== STAGE A: 8x12 (96 WINDOWS) OOF GRID-13 SUMMARY (elapsed {time.perf_counter()-t0:.1f}s) ===")
    print(f"{'Method':26s} | {'Pass':6s} | {'J':7s} | {'WeakSE':7s} ({'Gain%':7s}) | {'Q25':6s} | {'NetSE':6s} | {'Modes'}")
    for m in [*fixed_map.keys(), *all_vnames, "oracle_grid13"]:
        s = grid_summary[m]
        print(f"{m:26s} | {s['n_pass']:2d}/96  | {s['J']:7.4f} | {s['weak_se']:7.3f} ({s['weak_se_gain_pct']:+6.1f}%) | {s['weak_q25']:6.3f} | {s['net_se']:6.3f} | {s['mode_hist']}")

    print("\n=== PAIRED BOOTSTRAP CONTRASTS (Deep-pFedMoE vs Baselines on Grid-13) ===")
    for ck, cv in contrasts.items():
        j = cv["J"]; wk = cv["weak_se"]
        print(f"  {ck:42s} | dJ={j['delta']:+.4f} CI95=[{j['ci95'][0]:+.4f},{j['ci95'][1]:+.4f}] (p>0={j['p_gt0']:.3f}) | dWk={wk['delta']:+.4f}")

    print("\n=== EXPERT ROUTING WEIGHTS BY DEPLOYMENT ===")
    for g, gw in gate_by_group.items():
        print(f"  {g:18s}: {[round(x, 3) for x in gw]}")

    # Save artifacts for Stage B real continuous WMMSE evaluation
    (RESULTS_DIR / "stageA_grid13_summary.json").write_text(
        json.dumps({"cfg": cfg, "ledgers": ledgers, "summary": grid_summary,
                    "contrasts": contrasts, "gate_by_group": gate_by_group}, indent=2),
        encoding="utf8",
    )
    (RESULTS_DIR / "oof_continuous_controls.json").write_text(
        json.dumps({"cfg": cfg, "controls": {str(k): v for k, v in oof_cont_controls.items()}}, indent=2),
        encoding="utf8",
    )
    print(f"\nSaved Stage A outputs to {RESULTS_DIR}", flush=True)


# =====================================================================
# STAGE B: REAL CONTINUOUS-GUARD NOISY-DMRS EVALUATION (1x / 2x WMMSE!)
# =====================================================================
_W_STATE = None
_STUDY_MOD = None


def _init_real_worker():
    global _W_STATE, _STUDY_MOD
    from scale_entry import study
    _STUDY_MOD = study
    _W_STATE = study.initialize(*study.SCALES["8x12"])


def _eval_one_real_window(seed: int, group: str, method_controls: dict):
    """Run REAL Beamspace Two-Stage WMMSE at the EXACT continuous neural-predicted (mode*, rp*, rm*)."""
    study = _STUDY_MOD
    view, rx, channels, prefix, refs, ctrl, prior, risk, feedback, positions = study.setup(*_W_STATE, seed, group)
    roles = view.ctx.online.roles
    weak = view.ctx.weak
    users, sites = roles.shape
    rank = np.full((2, 12, users), 2, dtype=np.uint8)
    pilots = study.bw.rx.pilot_draws(seed, 8, 48, 3, 842189)
    budget = study.cb.beamspace_packet_bits(roles, rank, 8, 7)
    raw_target = study.bw.restore.floors(refs, weak)
    true_target = study.bw.restore.floors(ctrl[None], weak)
    fields = np.asarray(channels)
    guarded_std = study.bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs, weak, (0.55, 0.67))

    # Cache bases/models/banks per mode within this window AND deduplicate identical (mode, rp, rm) solves!
    mode_cache = {}
    solve_cache = {}

    def run_single_shot(mode: str, rp: float, rm: float):
        ckey = (mode, round(rp, 4), round(rm, 4))
        if ckey in solve_cache:
            return solve_cache[ckey]
        if mode not in mode_cache:
            tb = time.perf_counter()
            if mode == "ia_full":
                basis, ids = study.ia_basis(fields[:, 2:], roles, view.cap)
            else:
                basis, ids, _ = study.cb.select_trp_bases(
                    study.BOOK, fields, roles, weak, 8,
                    mode=mode, prior_wave=prior, weak_boost=1.6, prior_weight=0.45
                )
            models = study.small_models(fields, basis, pilots)
            bank = study.bw.make_beamspace_bank(view, models, channels, basis, prior, rank, prefix, guarded_std, arm="locked")
            mode_cache[mode] = (basis, ids, models, bank, time.perf_counter() - tb)
        basis, ids, models, bank, dt_basis = mode_cache[mode]
        ts = time.perf_counter()
        coeff, estimate, status, fallback, target = study.solve(
            view, models, prior, basis, rank, prefix, refs, (rp, rm), bank, budget
        )
        dt_solve = time.perf_counter() - ts
        rates, bits, sent = study.bw.send_beamspace_packet(rx, study.BOOK, ids, coeff, rank, budget)
        assert bits == budget
        actual = study.bw.restore.margins(rates[None], true_target)[0]
        m_pred = study.bw.restore.margins(estimate, raw_target)
        prot = bool(actual.min() >= -4e-7)
        wk_gain = float(rates[weak] - ctrl[2, weak])
        res = {
            "seed": seed, "group": group,
            "mode": mode, "rp": float(rp), "rm": float(rm),
            "protected": prot, "J": wk_gain if prot else 0.0,
            "weak_se": float(rates[weak]), "net_se": float(rates.mean()),
            "min_ue_se": float(rates.min()),
            "ref_weak_se": float(ctrl[2, weak]), "ref_net_se": float(ctrl[2].mean()),
            "actual_peer_m": float(actual[:-1].min()), "actual_net_m": float(actual[-1]),
            "pred_wk_gain": float((estimate[:, weak] - refs[:, 2, weak]).mean()),
            "pred_peer_m": float(m_pred[:, :-1].min()), "pred_net_m": float(m_pred[:, -1].min()),
            "fallback": bool(fallback),
            "basis_bank_s": float(dt_basis), "solve_s": float(dt_solve),
        }
        solve_cache[ckey] = res
        return res

    out = {"seed": seed, "group": group, "results": {}}
    for mname, ctrl_dict in method_controls.items():
        # Single-shot (1x WMMSE)
        r1 = run_single_shot(ctrl_dict["mode"], ctrl_dict["rp"], ctrl_dict["rm"])
        out["results"][mname] = r1

        # Also evaluate Top-2 Adaptive Guarded (2x WMMSE) for deep_pfedmoe!
        if mname == "deep_pfedmoe" and "top2" in ctrl_dict:
            t2 = ctrl_dict["top2"]
            r2 = run_single_shot(t2["mode"], t2["rp"], t2["rm"])
            # Strictly causal post-2-solve choice using WMMSE-verified predicted margins & fallback!
            # Prefer non-fallback with non-negative predicted margins and higher predicted utility
            def score_post(r, pred_u):
                m_min = min(r["pred_peer_m"], r["pred_net_m"])
                feas_bonus = 1.0 if (m_min >= 0.05 and not r["fallback"]) else 0.0
                return (feas_bonus, pred_u + 0.35 * min(m_min, 0.3))
            pick = r1 if score_post(r1, ctrl_dict["pred_u"]) >= score_post(r2, t2["pred_u"]) else r2
            pick = dict(pick)
            pick["solve_s"] = r1["solve_s"] + r2["solve_s"]
            out["results"]["deep_pfedmoe_top2"] = pick

    return out


def run_real_eval_stage(workers: int):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RESULTS_DIR / "real_eval_windows"
    cache_dir.mkdir(exist_ok=True)

    oof_data = json.loads((RESULTS_DIR / "oof_continuous_controls.json").read_text(encoding="utf8"))
    controls_by_seed = oof_data["controls"]
    records = load_records()

    # Methods to verify with ACTUAL continuous single-shot WMMSE on untouched real noisy-DMRS receiver
    eval_methods = ["deep_pfedmoe", "fedper_resmlp", "global_resmlp", "global_fed_moe",
                    "local_moe", "uniform_moe", "swapped_pfedmoe"]

    pending = []
    for r in records:
        fp = cache_dir / f"{r['seed']}.json"
        if not fp.exists():
            mc = {m: controls_by_seed[str(r["seed"])][m] for m in eval_methods}
            pending.append((r["seed"], r["group"], mc))

    print(f"Stage B Real Continuous-WMMSE Eval: total=96, cached={96 - len(pending)}, pending={len(pending)}", flush=True)
    t0 = time.perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)), initializer=_init_real_worker) as pool:
            futs = [pool.submit(_eval_one_real_window, s, g, mc) for s, g, mc in pending]
            done = 0
            for f in as_completed(futs):
                res = f.result()
                done += 1
                fp = cache_dir / f"{res['seed']}.json"
                tmp = fp.with_suffix(".tmp")
                tmp.write_text(json.dumps(res, allow_nan=False), encoding="utf8")
                tmp.replace(fp)
                p1 = res["results"]["deep_pfedmoe"]
                print(f"  [{done:2d}/{len(pending)}] seed={res['seed']} ({res['group']}) pFedMoE: mode={p1['mode']} ({p1['rp']:.2f},{p1['rm']:.2f}) pass={int(p1['protected'])} J={p1['J']:.3f} wk={p1['weak_se']:.2f}", flush=True)

    # Aggregate ALL 96 real continuous-WMMSE results + fixed & old 6-cand baselines!
    real_wins = [json.loads((cache_dir / f"{r['seed']}.json").read_text(encoding="utf8")) for r in records]
    all_methods = [*eval_methods, "deep_pfedmoe_top2"]

    rows_by_m = {}
    summary = {}
    for m in all_methods:
        rows_m = [w["results"][m] for w in real_wins]
        rows_by_m[m] = rows_m
        s = summarize_metrics(rows_m)
        s["median_wmmse_s"] = float(np.median([x["solve_s"] for x in rows_m]))
        s["mean_rp"] = float(np.mean([x["rp"] for x in rows_m]))
        s["mean_rm"] = float(np.mean([x["rm"] for x in rows_m]))
        summary[m] = s

    # Add fixed physical baselines & old 6-candidate post-solve pFedMoE (from results/8x12.json)
    old_res = json.loads((NS_DIR / "results" / "8x12.json").read_text(encoding="utf8"))
    old_wins = {r["seed"]: json.loads((NS_DIR / "windows" / "8x12" / f"{r['seed']}.json").read_text(encoding="utf8")) for r in records}
    for label, gkey in [("fixed_D_role_strong", "ro_std_55_67"), ("fixed_A_energy_strong", "en_std_55_67"), ("fixed_Efull_std", "ia_std_55_67")]:
        rows_m = [{**r["grid"][gkey], "seed": r["seed"], "group": r["group"],
                   "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]} for r in records]
        rows_by_m[label] = rows_m
        summary[label] = summarize_metrics(rows_m)

    # Reconstruct exact per-window rows for old 6-cand post-solve pFedMoE
    old_moe_rows = []
    for r in records:
        act_name = old_res["decisions"][str(r["seed"])]["pfedmoe"]["action"]
        a = old_wins[r["seed"]]["methods"][act_name]
        rates = np.asarray(a["rate"])
        prot = bool(a["protected"])
        wk_gain = float(a["actual"][0])
        old_moe_rows.append({
            "seed": r["seed"], "group": r["group"], "mode": act_name,
            "protected": prot, "J": wk_gain if prot else 0.0,
            "weak_se": float(rates[r["weak"]]), "net_se": float(rates.mean()),
            "min_ue_se": float(rates.min()),
            "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"],
        })
    rows_by_m["old_6cand_post_pfedmoe"] = old_moe_rows
    summary["old_6cand_post_pfedmoe"] = summarize_metrics(old_moe_rows)

    groups_arr = [r["group"] for r in records]
    contrasts = {}
    for tgt in ("deep_pfedmoe", "deep_pfedmoe_top2"):
        tJ = np.array([x["J"] for x in rows_by_m[tgt]])
        tW = np.array([x["weak_se"] for x in rows_by_m[tgt]])
        tP = np.array([1.0 if x["protected"] else 0.0 for x in rows_by_m[tgt]])
        for bname in ["fixed_Efull_std", "fixed_D_role_strong", "fixed_A_energy_strong",
                      "old_6cand_post_pfedmoe", "fedper_resmlp", "global_resmlp",
                      "global_fed_moe", "local_moe", "uniform_moe", "swapped_pfedmoe"]:
            bJ = np.array([x["J"] for x in rows_by_m[bname]])
            bW = np.array([x["weak_se"] for x in rows_by_m[bname]])
            bP = np.array([1.0 if x["protected"] else 0.0 for x in rows_by_m[bname]])
            contrasts[f"{tgt}_vs_{bname}"] = {
                "J": stratified_bootstrap_ci(tJ - bJ, groups_arr),
                "weak_se": stratified_bootstrap_ci(tW - bW, groups_arr),
                "pass": stratified_bootstrap_ci(tP - bP, groups_arr),
            }

    print(f"\n=== STAGE B: REAL CONTINUOUS-GUARD NOISY-DMRS SUMMARY (96 windows, wall={time.perf_counter()-t0:.1f}s) ===")
    print(f"{'Method':24s} | {'Pass':6s} | {'J':7s} | {'WeakSE':7s} ({'Gain%':7s}) | {'Q25':6s} ({'Q25%':7s}) | {'NetSE':6s} | {'MinUE':6s} | {'Modes'}")
    for m in ["fixed_D_role_strong", "fixed_A_energy_strong", "old_6cand_post_pfedmoe", "fixed_Efull_std",
              "local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe", "uniform_moe", "swapped_pfedmoe",
              "deep_pfedmoe", "deep_pfedmoe_top2"]:
        s = summary[m]
        print(f"{m:24s} | {s['n_pass']:2d}/96  | {s['J']:7.4f} | {s['weak_se']:7.3f} ({s['weak_se_gain_pct']:+6.1f}%) | {s['weak_q25']:6.3f} ({s['weak_q25_gain_pct']:+6.1f}%) | {s['net_se']:6.3f} | {s['min_ue_se']:6.3f} | {s['mode_hist']}")

    print("\n=== REAL CONTINUOUS PAIRED BOOTSTRAP CONTRASTS ===")
    for ck, cv in contrasts.items():
        if ck.startswith("deep_pfedmoe_vs_") or ck.endswith("fixed_Efull_std"):
            j = cv["J"]; w = cv["weak_se"]; p = cv["pass"]
            print(f"  {ck:44s} | dJ={j['delta']:+.4f} CI=[{j['ci95'][0]:+.4f},{j['ci95'][1]:+.4f}] (p>0={j['p_gt0']:.3f}) | dWk={w['delta']:+.3f} | dPass={p['delta']*100:+.1f}pp")

    (RESULTS_DIR / "stageB_real_continuous_results.json").write_text(
        json.dumps({"summary": summary, "contrasts": contrasts}, indent=2),
        encoding="utf8",
    )
    print(f"\nSaved Stage B final real-receiver results to {RESULTS_DIR / 'stageB_real_continuous_results.json'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["train", "real-eval"], required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.stage == "train":
        run_train_stage(DEFAULT_CFG)
    else:
        run_real_eval_stage(args.workers)


if __name__ == "__main__":
    main()
