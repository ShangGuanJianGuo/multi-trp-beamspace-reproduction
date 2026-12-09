"""Full 4-Fold Stratified CV Evaluation of Two-Stage Conditional-Compute Cascade-Deep-pFedMoE.

Evaluates on ALL 96 real noisy-DMRS 8x12 windows (3 heterogeneous deployment clients x 32 windows):
  - Fixed physical baselines: Dual-TRP RZF, Fixed D (Role-Aware), Fixed A (Energy), Fixed E-full (Interf.-Aware)
  - Unlearned Physics Direct Selector on Het-7
  - Legacy 6-Candidate Post-Solve pFedMoE (6.0x WMMSE)
  - Fair 2x-larger Deep FiLM-ResMLP baselines: Global-ResMLP & FedPer-ResMLP
  - MoE & FL ablations: Local-MoE, Global-FedMoE, Uniform-MoE, Swapped-pFedMoE
  - Proposed Cascade-Deep-pFedMoE (Early-Exit ~2.1x WMMSE AND Full Het-7 7.0x WMMSE)
  - Compute-Performance Pareto Sweep (Early-Exit budget from 1.0x to 7.0x WMMSE)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

THIS_DIR = Path(__file__).resolve().parent
NS_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
import cascade_deep_pfedmoe as cm

DATASET_DIR = THIS_DIR / "dataset_8x12"
RESULTS_DIR = THIS_DIR / "results_cascade_8x12"
GROUPS = ("regular_central", "regular_uniform", "shift_uniform")

CFG = {
    "cv_folds": 4,
    "fold_seed": 20261127,
    "train_seeds": (77, 101, 2026),
    "rounds": 34,
    "local_epochs": 2,
    "batch_windows": 12,
    "lr": 0.004,
    "weight_decay": 0.035,
    "prox": 0.18,
    "eta": 0.55,
    "beta_dec": 4.5,
    "w_dec": 1.8,
    "w_bce": 1.15,
    "w_reg": 0.55,
    "w_s1": 0.65,
    "w_bal": 0.09,
    "d_model": 16,
    "expert_hidden": 16,
    "mlp_hidden": 56,
    "dropout": 0.12,
    "gate_temp": 2.2,
    "top_k": 0,
}


def make_stratified_folds(records, n_folds=4, seed=20261127):
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(n_folds)]
    for g in GROUPS:
        seeds = [r["seed"] for r in records if r["group"] == g]
        for i, s in enumerate(rng.permutation(seeds)):
            folds[i % n_folds].add(int(s))
    return folds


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


def summarize_rows(rows: List[dict], avg_solves: float):
    Js = np.array([r["J"] for r in rows], float)
    ps = np.array([1.0 if r["protected"] else 0.0 for r in rows], float)
    ws = np.array([r["weak_se"] for r in rows], float)
    ns = np.array([r["net_se"] for r in rows], float)
    ms = np.array([r["min_ue_se"] for r in rows], float)
    rw = np.array([r["ref_weak_se"] for r in rows], float)
    rn = np.array([r["ref_net_se"] for r in rows], float)
    q25_w = float(np.sort(ws)[: len(ws) // 4].mean())
    q25_rw = float(np.sort(rw)[: len(rw) // 4].mean())
    by_grp = {}
    for g in GROUPS:
        sub = [r for r in rows if r["group"] == g]
        by_grp[g] = {
            "n_pass": int(sum(r["protected"] for r in sub)),
            "J": float(np.mean([r["J"] for r in sub])),
            "weak_se": float(np.mean([r["weak_se"] for r in sub])),
            "net_se": float(np.mean([r["net_se"] for r in sub])),
            "avg_solves": float(np.mean([r.get("solves", avg_solves) for r in sub])),
        }
    return {
        "n": len(rows),
        "avg_wmmse_solves": float(avg_solves),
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
        "action_hist": dict(Counter(r["action"] for r in rows)),
        "by_group": by_grp,
    }


def apply_early_exit(s1_prob: np.ndarray, anchor_pm: float, anchor_p_pass: float,
                     u_vec: np.ndarray, p_vec: np.ndarray,
                     tau_rescue_p: float, tau_boost_p: float, boost_p_floor: float = 0.78,
                     boost_k: int = 2, rescue_k: int = 2) -> tuple[int, int]:
    """Unified Self-Diagnostic Stage-1 Early-Exit Router -> Stage-2 Risk-Guarded Verifier.

    Always solves 1x Anchor (`ia_std_55_67`) first (obtaining AUC=0.900 self-diagnostic!).
    Branching is purely causal (uses ONLY anchor's own calibrated pass prob & Stage-1 trigger):
      - Danger / Rescue branch: if anchor_p_pass < tau_rescue_p or s1_prob[1] >= 0.62
        -> trigger heterogeneous rescue modes (`en_g0_32_15`, `en_std_55_67`[, `ro_g1_40_18`]).
      - Safe Headroom Boost branch: else if anchor_p_pass >= tau_boost_p and anchor_pm >= 0.45 and s1_prob[0] >= 0.35
        -> trigger loose-guard IA boost (`ia_g1_32_15`[, `ia_g2_48_22`]), accepted only if p_pass >= boost_p_floor!
      - Early-Exit (1.0x WMMSE): otherwise transmit Anchor directly!
    """
    avail = [cm.ANCHOR_IDX]
    p_boost_s1, p_rescue_s1 = float(s1_prob[0]), float(s1_prob[1])
    if anchor_p_pass < tau_rescue_p or p_rescue_s1 >= 0.62:
        avail.extend([5, 4, 6][:rescue_k])
    elif anchor_p_pass >= tau_boost_p and anchor_pm >= 0.45 and p_boost_s1 >= 0.35:
        avail.extend([1, 2][:boost_k])

    # Stage-2 risk-guarded selection: do not leave safe anchor for a loose boost unless boost p_pass >= floor
    best_a = cm.ANCHOR_IDX
    best_u = float(u_vec[cm.ANCHOR_IDX])
    for a in avail[1:]:
        if a in cm.BOOST_IDXS and float(p_vec[a]) < boost_p_floor:
            continue
        if float(u_vec[a]) > best_u:
            best_u = float(u_vec[a])
            best_a = a
    return int(best_a), len(avail)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cascade-Deep-pFedMoE 4-Fold Stratified CV on {device}...", flush=True)
    t0 = time.perf_counter()

    records = [json.loads(p.read_text(encoding="utf8")) for p in sorted(DATASET_DIR.glob("*.json"))]
    assert len(records) == 96
    folds = make_stratified_folds(records, CFG["cv_folds"], CFG["fold_seed"])

    def make_moe():
        return cm.CascadeDeepPFedMoE(
            d_model=CFG["d_model"], expert_hidden=CFG["expert_hidden"],
            cond_dim=12, gate_temp=CFG["gate_temp"], top_k=CFG["top_k"], dropout=CFG["dropout"],
        )

    def make_mlp():
        return cm.CascadeDeepResMLP(
            hidden=CFG["mlp_hidden"], cond_dim=12, dropout=CFG["dropout"],
        )

    ledgers = {
        "cascade_pfedmoe": cm.parameter_ledger(make_moe(), "pfedmoe"),
        "global_fed_moe":  cm.parameter_ledger(make_moe(), "global"),
        "fedper_resmlp":   cm.parameter_ledger(make_mlp(), "fedper"),
        "global_resmlp":   cm.parameter_ledger(make_mlp(), "global"),
    }
    print("Parameter Ledgers:", json.dumps(ledgers, indent=2), flush=True)

    specs = {
        "local_moe":      (make_moe, "local"),
        "global_resmlp":  (make_mlp, "global"),
        "fedper_resmlp":  (make_mlp, "fedper"),
        "global_fed_moe": (make_moe, "global"),
        "cascade_pfedmoe": (make_moe, "pfedmoe"),
    }

    oof_out = {r["seed"]: {} for r in records}   # method -> (K, 4) mean out
    oof_s1 = {r["seed"]: {} for r in records}    # method -> (2,) mean stage1 probs
    oof_gates = {g: [] for g in GROUPS}
    inference_ms = None

    for f_idx, held in enumerate(folds):
        tf = time.perf_counter()
        tr_recs = [r for r in records if r["seed"] not in held]
        va_recs = [r for r in records if r["seed"] in held]
        mx, sx, ms1, ss1 = cm.compute_cascade_norm(tr_recs)

        by_client = {
            g: cm.build_cascade_tensors([r for r in tr_recs if r["group"] == g], mx, sx, ms1, ss1, device)
            for g in GROUPS
        }

        for mname, (ctor, fl_mode) in specs.items():
            fold_states = [
                cm.train_cascade_fold(by_client, ctor, fl_mode, CFG, int(s + 100 * f_idx), device)
                for s in CFG["train_seeds"]
            ]

            for g in GROUPS:
                va_g = [r for r in va_recs if r["group"] == g]
                vt = cm.build_cascade_tensors(va_g, mx, sx, ms1, ss1, device)

                variants = [(mname, g, False)]
                if mname == "cascade_pfedmoe":
                    variants.append(("uniform_moe", g, True))
                    variants.append(("swapped_pfedmoe", "SWAP", False))

                for vname, c_src, use_u in variants:
                    outs, s1ps, gws = [], [], []
                    for st in fold_states:
                        clients_to_use = [o for o in GROUPS if o != g] if c_src == "SWAP" else [c_src]
                        for cu in clients_to_use:
                            net = ctor().to(device)
                            net.load_state_dict(st[cu])
                            net.eval()
                            with torch.no_grad():
                                o, gw, _ = net(vt["x"], vt["base"], vt["raw_cond"], vt["mode_ids"], uniform=use_u)
                                s1p = torch.sigmoid(net.stage1_net(vt["s1_x"]))
                            outs.append(o.cpu().numpy())
                            s1ps.append(s1p.cpu().numpy())
                            if gw is not None:
                                gws.append(gw.cpu().numpy())

                            # Time single-window GPU neural inference once
                            if inference_ms is None and vname == "cascade_pfedmoe":
                                x1, b1, rc1, m1, s11 = vt["x"][:1], vt["base"][:1], vt["raw_cond"][:1], vt["mode_ids"][:1], vt["s1_x"][:1]
                                for _ in range(10):
                                    net(x1, b1, rc1, m1); net.stage1_net(s11)
                                if device.type == "cuda": torch.cuda.synchronize()
                                ti = time.perf_counter()
                                for _ in range(100):
                                    net(x1, b1, rc1, m1); net.stage1_net(s11)
                                if device.type == "cuda": torch.cuda.synchronize()
                                inference_ms = (time.perf_counter() - ti) / 100.0 * 1000.0

                    mean_o = np.mean(outs, axis=0)      # (B, K, 4)
                    mean_s1 = np.mean(s1ps, axis=0)     # (B, 2)
                    mean_g = np.mean(gws, axis=0) if gws else None  # (B, K, 4)

                    for i, r in enumerate(va_g):
                        oof_out[r["seed"]][vname] = mean_o[i]
                        oof_s1[r["seed"]][vname] = mean_s1[i]
                        if vname == "cascade_pfedmoe" and mean_g is not None:
                            # Record gate weights of the chosen action
                            u_t = cm.decision_utility(torch.tensor(mean_o[i]).unsqueeze(0), eta=CFG["eta"]).squeeze(0).numpy()
                            oof_gates[g].append(mean_g[i, int(np.argmax(u_t))])

        print(f"  Fold {f_idx + 1}/4 done in {time.perf_counter() - tf:.1f}s", flush=True)

    # Save raw OOF predictions right away so any sensitivity/Pareto analysis needs 0s retraining!
    np.savez(
        RESULTS_DIR / "oof_predictions_8x12.npz",
        seeds=np.array([r["seed"] for r in records]),
        **{f"out_{v}": np.stack([oof_out[r["seed"]][v] for r in records], axis=0)
           for v in ["local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                     "uniform_moe", "swapped_pfedmoe", "cascade_pfedmoe"]},
        **{f"s1_{v}": np.stack([oof_s1[r["seed"]][v] for r in records], axis=0)
           for v in ["local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                     "uniform_moe", "swapped_pfedmoe", "cascade_pfedmoe"]},
    )

    # ---- Helper to score a policy across all 96 windows ----
    def eval_neural_full(vname: str, eta: float = CFG["eta"], boost_p_floor: float = 0.72):
        rows = []
        for r in records:
            o = torch.tensor(oof_out[r["seed"]][vname]).unsqueeze(0)
            u = cm.decision_utility(o, eta=eta).squeeze(0).numpy()
            p_vec = torch.sigmoid(o[0, :, 0]).numpy()
            # Apply same risk floor to boost actions when anchor is safe
            if p_vec[cm.ANCHOR_IDX] >= 0.80:
                for bi in cm.BOOST_IDXS:
                    if p_vec[bi] < boost_p_floor:
                        u[bi] = -1e9
            idx = int(np.argmax(u))
            k = cm.HET_POOL[idx]
            g = r["grid"][k]
            rows.append({**g, "action": k, "solves": float(len(cm.HET_POOL)),
                         "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        return rows

    def eval_neural_early_exit(vname: str, tau_r: float, tau_b: float, eta: float = CFG["eta"],
                               boost_p_floor: float = 0.78, boost_k: int = 2, rescue_k: int = 2):
        rows = []
        for r in records:
            o = torch.tensor(oof_out[r["seed"]][vname]).unsqueeze(0)
            u = cm.decision_utility(o, eta=eta).squeeze(0).numpy()
            p_vec = torch.sigmoid(o[0, :, 0]).numpy()
            s1p = oof_s1[r["seed"]][vname]
            anc_pm = float(r["grid"]["ia_std_55_67"]["pred_peer_m"])
            idx, n_sol = apply_early_exit(
                s1p, anc_pm, float(p_vec[cm.ANCHOR_IDX]), u, p_vec,
                tau_rescue_p=tau_r, tau_boost_p=tau_b, boost_p_floor=boost_p_floor,
                boost_k=boost_k, rescue_k=rescue_k,
            )
            k = cm.HET_POOL[idx]
            g = r["grid"][k]
            rows.append({**g, "action": k, "solves": float(n_sol),
                         "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        return rows

    # ---- Compute-Performance Pareto Sweep for Cascade-Deep-pFedMoE Early-Exit ----
    print("\n=== COMPUTE vs PERFORMANCE PARETO SWEEP (Cascade-Deep-pFedMoE Early-Exit, OOF) ===")
    pareto_pts = []
    sweep_cfgs = [
        ("Anchor-Only (Fixed Efull)", 0.00, 1.01, 1, 2),
        ("Ultra-Fast (~1.4x)",        0.65, 0.94, 1, 2),
        ("Fast (~1.8x)",              0.75, 0.91, 1, 2),
        ("Balanced (~2.2x)",          0.80, 0.87, 2, 2),
        ("High-Gain (~2.8x)",         0.84, 0.84, 2, 3),
        ("Full Het-7 (7.0x)",         1.01, 0.00, 2, 3),
    ]
    for lbl, tr_t, tb, bk, rk in sweep_cfgs:
        if lbl.startswith("Full"):
            rows = eval_neural_full("cascade_pfedmoe")
            avg_s = 7.0
        elif lbl.startswith("Anchor"):
            rows = [{**r["grid"]["ia_std_55_67"], "action": "ia_std_55_67", "solves": 1.0,
                     "seed": r["seed"], "group": r["group"],
                     "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]} for r in records]
            avg_s = 1.0
        else:
            rows = eval_neural_early_exit("cascade_pfedmoe", tau_r=tr_t, tau_b=tb, boost_k=bk, rescue_k=rk)
            avg_s = float(np.mean([x["solves"] for x in rows]))
        s = summarize_rows(rows, avg_s)
        pareto_pts.append({"label": lbl, "tau_r": tr_t, "tau_b": tb, **s})
        print(f"  {lbl:28s} | solves={avg_s:.2f}x | pass={s['n_pass']:2d}/96 | J={s['J']:.4f} | wk={s['weak_se']:.3f} ({s['weak_se_gain_pct']:+6.1f}%) | q25={s['weak_q25']:.3f} ({s['weak_q25_gain_pct']:+6.1f}%) | net={s['net_se']:.3f}")

    # ---- Full Comparison Table (All Fixed + Legacy + Neural + Early-Exit + Oracle) ----
    rows_map: Dict[str, List[dict]] = {}
    summary: Dict[str, dict] = {}

    # 1. Fixed baselines
    for name, k in [("fixed_D_role_strong", "ro_std_55_67"),
                    ("fixed_A_energy_strong", "en_std_55_67"),
                    ("fixed_Efull_std", "ia_std_55_67")]:
        rm = [{**r["grid"][k], "action": k, "solves": 1.0, "seed": r["seed"], "group": r["group"],
               "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]} for r in records]
        rows_map[name] = rm; summary[name] = summarize_rows(rm, 1.0)

    # 2. Unlearned Physics Direct Selector on Het-7
    phys_rows = []
    for r in records:
        cands = [r["grid"][k] for k in cm.HET_POOL]
        adm = [i for i, c in enumerate(cands) if min(c["pred_peer_m"], c["pred_net_m"]) >= 0.02]
        idx = max(adm, key=lambda i: cands[i]["pred_wk_gain"]) if adm else max(range(len(cands)), key=lambda i: min(cands[i]["pred_peer_m"], cands[i]["pred_net_m"]))
        k = cm.HET_POOL[idx]; g = r["grid"][k]
        phys_rows.append({**g, "action": k, "solves": 7.0, "seed": r["seed"], "group": r["group"],
                          "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    rows_map["physics_direct_het7"] = phys_rows; summary["physics_direct_het7"] = summarize_rows(phys_rows, 7.0)

    # 3. Legacy Old 6-Cand Post-Solve pFedMoE (6.0x WMMSE)
    old_res = json.loads((NS_DIR / "results" / "8x12.json").read_text(encoding="utf8"))
    old_wins = {r["seed"]: json.loads((NS_DIR / "windows" / "8x12" / f"{r['seed']}.json").read_text(encoding="utf8")) for r in records}
    old_rows = []
    for r in records:
        aname = old_res["decisions"][str(r["seed"])]["pfedmoe"]["action"]
        a = old_wins[r["seed"]]["methods"][aname]
        rates = np.asarray(a["rate"]); prot = bool(a["protected"]); wkg = float(a["actual"][0])
        old_rows.append({"action": aname, "solves": 6.0, "protected": prot, "J": wkg if prot else 0.0,
                         "weak_se": float(rates[r["weak"]]), "net_se": float(rates.mean()),
                         "min_ue_se": float(rates.min()), "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    rows_map["old_6cand_post_pfedmoe"] = old_rows; summary["old_6cand_post_pfedmoe"] = summarize_rows(old_rows, 6.0)

    # 4. All Neural Baselines + Proposed (Both Early-Exit Balanced AND Full Het-7!)
    all_vnames = ["local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                  "uniform_moe", "swapped_pfedmoe", "cascade_pfedmoe"]
    for vname in all_vnames:
        rm_full = eval_neural_full(vname)
        rows_map[vname] = rm_full
        summary[vname] = summarize_rows(rm_full, 7.0)

        rm_ee = eval_neural_early_exit(vname, tau_r=0.80, tau_b=0.87, boost_k=2, rescue_k=2)
        avg_s_ee = float(np.mean([x["solves"] for x in rm_ee]))
        rows_map[f"{vname}_ee"] = rm_ee
        summary[f"{vname}_ee"] = summarize_rows(rm_ee, avg_s_ee)

    # 5. Oracle Het-7
    orc_rows = []
    for r in records:
        cands = [(k, r["grid"][k]) for k in cm.HET_POOL]
        feas = [(k, v) for k, v in cands if v["protected"]]
        bk, bv = max(feas, key=lambda t: t[1]["J"]) if feas else max(cands, key=lambda t: min(t[1]["actual_peer_m"], t[1]["actual_net_m"]))
        orc_rows.append({**bv, "action": bk, "solves": 7.0, "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    rows_map["oracle_het7"] = orc_rows; summary["oracle_het7"] = summarize_rows(orc_rows, 7.0)

    # ---- Stratified Paired Bootstrap 95% CIs ----
    groups_arr = [r["group"] for r in records]
    contrasts = {}
    for tgt in ("cascade_pfedmoe_ee", "cascade_pfedmoe"):
        tJ = np.array([x["J"] for x in rows_map[tgt]])
        tW = np.array([x["weak_se"] for x in rows_map[tgt]])
        tP = np.array([1.0 if x["protected"] else 0.0 for x in rows_map[tgt]])
        for bname in ["fixed_Efull_std", "fixed_D_role_strong", "fixed_A_energy_strong",
                      "old_6cand_post_pfedmoe", "physics_direct_het7",
                      "local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe",
                      "uniform_moe", "swapped_pfedmoe",
                      "fedper_resmlp_ee", "global_fed_moe_ee", "local_moe_ee", "uniform_moe_ee"]:
            bJ = np.array([x["J"] for x in rows_map[bname]])
            bW = np.array([x["weak_se"] for x in rows_map[bname]])
            bP = np.array([1.0 if x["protected"] else 0.0 for x in rows_map[bname]])
            contrasts[f"{tgt}_vs_{bname}"] = {
                "J": stratified_bootstrap_ci(tJ - bJ, groups_arr),
                "weak_se": stratified_bootstrap_ci(tW - bW, groups_arr),
                "pass": stratified_bootstrap_ci(tP - bP, groups_arr),
            }

    gate_by_group = {g: np.asarray(oof_gates[g]).mean(axis=0).tolist() for g in GROUPS}

    print(f"\n=== FINAL 8x12 (96 WINDOWS, REAL NOISY-DMRS) COMPARISON (elapsed {time.perf_counter()-t0:.1f}s, GPU inf={inference_ms:.2f}ms) ===")
    print(f"{'Method':25s} | {'Solves':6s} | {'Pass':6s} | {'J':7s} | {'WeakSE':6s} ({'Gain%':7s}) | {'Q25':5s} ({'Q25%':7s}) | {'NetSE':5s} | {'MinUE':5s}")
    order = [
        "fixed_D_role_strong", "fixed_A_energy_strong", "old_6cand_post_pfedmoe",
        "physics_direct_het7", "fixed_Efull_std",
        "local_moe_ee", "global_resmlp_ee", "fedper_resmlp_ee", "global_fed_moe_ee", "uniform_moe_ee", "cascade_pfedmoe_ee",
        "local_moe", "global_resmlp", "fedper_resmlp", "global_fed_moe", "uniform_moe", "swapped_pfedmoe", "cascade_pfedmoe",
        "oracle_het7",
    ]
    for m in order:
        s = summary[m]
        print(f"{m:25s} | {s['avg_wmmse_solves']:5.2f}x | {s['n_pass']:2d}/96  | {s['J']:7.4f} | {s['weak_se']:6.3f} ({s['weak_se_gain_pct']:+6.1f}%) | {s['weak_q25']:5.3f} ({s['weak_q25_gain_pct']:+6.1f}%) | {s['net_se']:5.3f} | {s['min_ue_se']:5.3f}")

    print("\n=== KEY PAIRED BOOTSTRAP CONTRASTS ===")
    key_cs = [
        "cascade_pfedmoe_ee_vs_fixed_Efull_std",
        "cascade_pfedmoe_ee_vs_old_6cand_post_pfedmoe",
        "cascade_pfedmoe_ee_vs_fedper_resmlp_ee",
        "cascade_pfedmoe_ee_vs_global_fed_moe_ee",
        "cascade_pfedmoe_ee_vs_local_moe_ee",
        "cascade_pfedmoe_vs_fixed_Efull_std",
        "cascade_pfedmoe_vs_old_6cand_post_pfedmoe",
        "cascade_pfedmoe_vs_physics_direct_het7",
        "cascade_pfedmoe_vs_fedper_resmlp",
        "cascade_pfedmoe_vs_global_resmlp",
        "cascade_pfedmoe_vs_global_fed_moe",
        "cascade_pfedmoe_vs_local_moe",
        "cascade_pfedmoe_vs_uniform_moe",
        "cascade_pfedmoe_vs_swapped_pfedmoe",
    ]
    for ck in key_cs:
        cv = contrasts[ck]
        j, w, p = cv["J"], cv["weak_se"], cv["pass"]
        print(f"  {ck:46s} | dJ={j['delta']:+.4f} [{j['ci95'][0]:+.4f},{j['ci95'][1]:+.4f}] (p>0={j['p_gt0']:.3f}) | dWk={w['delta']:+.3f} | dPass={p['delta']*100:+.1f}pp")

    print("\n=== EXPERT ROUTING WEIGHTS BY DEPLOYMENT (Cascade-Deep-pFedMoE) ===")
    for g, gw in gate_by_group.items():
        print(f"  {g:18s}: {[round(x, 3) for x in gw]}")

    payload = {
        "cfg": CFG,
        "inference_ms": inference_ms,
        "ledgers": ledgers,
        "pareto": pareto_pts,
        "summary": summary,
        "contrasts": contrasts,
        "gate_by_group": gate_by_group,
    }
    (RESULTS_DIR / "cascade_8x12_results.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    print(f"\nSaved complete Cascade results to {RESULTS_DIR / 'cascade_8x12_results.json'}", flush=True)


if __name__ == "__main__":
    main()
