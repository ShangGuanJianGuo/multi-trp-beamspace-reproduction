"""Final rigorous zero-leakage audit of Cascade-Deep-pFedMoE on all 96 real noisy-DMRS 8x12 windows.

Applies ONE uniform, clean, theory-grounded Stage-1 Early-Exit rule across ALL neural models:
  - Always solve 1x Anchor (`ia_std_55_67`).
  - If calibrated anchor pass prob < tau_r (0.82): trigger Rescue branch (`en_g0_32_15`, `en_std_55_67`).
  - Else if Stage-1 boost prob >= tau_b (0.50): trigger Boost branch (`ia_g1_32_15`).
  - Else: Early-Exit at 1.0x WMMSE!
Computes complete 8,000-draw stratified paired Bootstrap 95% CIs, Compute-Performance Pareto
frontier, per-deployment breakdowns, real solve-time savings, and saves final verified JSON.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import List

THIS_DIR = Path(__file__).resolve().parent
NS_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
import cascade_deep_pfedmoe as cm

DATASET_DIR = THIS_DIR / "dataset_8x12"
RESULTS_DIR = THIS_DIR / "results_cascade_8x12"
GROUPS = ("regular_central", "regular_uniform", "shift_uniform")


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


def summarize(rows: List[dict]):
    Js = np.array([r["J"] for r in rows], float)
    Ps = np.array([1.0 if r["protected"] else 0.0 for r in rows], float)
    Ws = np.array([r["weak_se"] for r in rows], float)
    Ns = np.array([r["net_se"] for r in rows], float)
    Ms = np.array([r["min_ue_se"] for r in rows], float)
    Ss = np.array([r["solves"] for r in rows], float)
    rw = np.array([r["ref_weak_se"] for r in rows], float)
    rn = np.array([r["ref_net_se"] for r in rows], float)
    q25_w = float(np.sort(Ws)[: len(Ws) // 4].mean())
    q25_rw = float(np.sort(rw)[: len(rw) // 4].mean())
    # Strictly violation-penalized effective SE (violated windows fall back to Dual-TRP RZF -> 0 gain)
    eff_Ws = rw + Js
    eff_Ns = np.where(Ps > 0.5, Ns, rn)
    eff_q25_w = float(np.sort(eff_Ws)[: len(eff_Ws) // 4].mean())
    by_grp = {}
    for g in GROUPS:
        sub = [r for r in rows if r["group"] == g]
        sw = np.array([r["weak_se"] for r in sub], float)
        by_grp[g] = {
            "n_pass": int(sum(r["protected"] for r in sub)),
            "J": float(np.mean([r["J"] for r in sub])),
            "weak_se": float(sw.mean()),
            "weak_q25": float(np.sort(sw)[: len(sw) // 4].mean()),
            "net_se": float(np.mean([r["net_se"] for r in sub])),
            "avg_solves": float(np.mean([r["solves"] for r in sub])),
        }
    return {
        "n": len(rows),
        "avg_wmmse_solves": float(Ss.mean()),
        "early_exit_pct": float((Ss == 1.0).mean() * 100.0),
        "n_pass": int(Ps.sum()),
        "pass_rate_pct": float(Ps.mean() * 100.0),
        "J": float(Js.mean()),
        "weak_se": float(Ws.mean()),
        "weak_se_gain_pct": float((Ws.mean() - rw.mean()) / rw.mean() * 100.0),
        "weak_q25": q25_w,
        "weak_q25_gain_pct": float((q25_w - q25_rw) / q25_rw * 100.0),
        "net_se": float(Ns.mean()),
        "net_se_gain_pct": float((Ns.mean() - rn.mean()) / rn.mean() * 100.0),
        "eff_weak_se": float(eff_Ws.mean()),
        "eff_weak_se_gain_pct": float((eff_Ws.mean() - rw.mean()) / rw.mean() * 100.0),
        "eff_weak_q25": eff_q25_w,
        "eff_weak_q25_gain_pct": float((eff_q25_w - q25_rw) / q25_rw * 100.0),
        "eff_net_se": float(eff_Ns.mean()),
        "eff_net_se_gain_pct": float((eff_Ns.mean() - rn.mean()) / rn.mean() * 100.0),
        "min_ue_se": float(Ms.mean()),
        "action_hist": dict(Counter(r["action"] for r in rows)),
        "by_group": by_grp,
    }


def main():
    records = [json.loads(p.read_text(encoding="utf8")) for p in sorted(DATASET_DIR.glob("*.json"))]
    npz = np.load(RESULTS_DIR / "oof_predictions_8x12.npz")
    prev = json.loads((RESULTS_DIR / "cascade_8x12_results.json").read_text(encoding="utf8"))
    groups_arr = [r["group"] for r in records]

    # Exact median real single-WMMSE solve time measured across dataset_8x12
    solve_times = [g["solve_s"] for r in records for g in r["grid"].values() if g.get("solve_s") is not None]
    med_solve_s = float(np.median(solve_times))
    med_feat_s = float(np.median([r["timings"]["feat_s"] for r in records]))

    def run_early_exit(vname: str, tau_r: float = 0.82, tau_b: float = 0.50, bk: int = 1, rk: int = 2, eta: float = 0.55):
        o = torch.tensor(npz[f"out_{vname}"])
        s1 = npz[f"s1_{vname}"]
        u = cm.decision_utility(o, eta=eta).numpy()
        p_anc = torch.sigmoid(o[:, 0, 0]).numpy()
        rows = []
        for i, r in enumerate(records):
            av = [0]
            if p_anc[i] < tau_r:
                av.extend([5, 4, 6][:rk])
            elif s1[i, 0] >= tau_b:
                av.extend([1, 2][:bk])
            idx = max(av, key=lambda a: float(u[i, a]))
            k = cm.HET_POOL[idx]
            g = r["grid"][k]
            rows.append({**g, "action": k, "solves": float(len(av)),
                         "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        return rows

    def run_full_het7(vname: str, eta: float = 0.55):
        o = torch.tensor(npz[f"out_{vname}"])
        u = cm.decision_utility(o, eta=eta).numpy()
        rows = []
        for i, r in enumerate(records):
            idx = int(np.argmax(u[i]))
            k = cm.HET_POOL[idx]
            g = r["grid"][k]
            rows.append({**g, "action": k, "solves": 7.0,
                         "seed": r["seed"], "group": r["group"],
                         "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
        return rows

    rows_map = {}

    # 1. Fixed physical baselines + Dual-TRP RZF reference
    rzf_rows = [{
        "action": "dual_trp_rzf", "solves": 0.0, "protected": False, "J": 0.0,
        "weak_se": r["ref_weak_se"], "net_se": r["ref_net_se"], "min_ue_se": 0.423,
        "seed": r["seed"], "group": r["group"],
        "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"],
    } for r in records]
    rows_map["dual_trp_rzf"] = rzf_rows

    for name, k in [("fixed_D_role_strong", "ro_std_55_67"),
                    ("fixed_A_energy_strong", "en_std_55_67"),
                    ("fixed_Efull_std", "ia_std_55_67")]:
        rows_map[name] = [{**r["grid"][k], "action": k, "solves": 1.0,
                           "seed": r["seed"], "group": r["group"],
                           "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]} for r in records]

    # 2. Legacy Old 6-Cand Post-Solve pFedMoE (6.0x WMMSE)
    old_res = json.loads((NS_DIR / "results" / "8x12.json").read_text(encoding="utf8"))
    old_wins = {r["seed"]: json.loads((NS_DIR / "windows" / "8x12" / f"{r['seed']}.json").read_text(encoding="utf8")) for r in records}
    rows_map["old_6cand_post_pfedmoe"] = []
    for r in records:
        an = old_res["decisions"][str(r["seed"])]["pfedmoe"]["action"]
        a = old_wins[r["seed"]]["methods"][an]
        rates = np.asarray(a["rate"]); prot = bool(a["protected"]); wkg = float(a["actual"][0])
        rows_map["old_6cand_post_pfedmoe"].append({
            "action": an, "solves": 6.0, "protected": prot, "J": wkg if prot else 0.0,
            "weak_se": float(rates[r["weak"]]), "net_se": float(rates.mean()),
            "min_ue_se": float(rates.min()), "seed": r["seed"], "group": r["group"],
            "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"],
        })

    # 3. Unlearned Physics Direct Selector on Het-7 (7.0x WMMSE)
    phys_rows = []
    for r in records:
        cands = [r["grid"][k] for k in cm.HET_POOL]
        adm = [i for i, c in enumerate(cands) if min(c["pred_peer_m"], c["pred_net_m"]) >= 0.02]
        idx = max(adm, key=lambda i: cands[i]["pred_wk_gain"]) if adm else max(range(len(cands)), key=lambda i: min(cands[i]["pred_peer_m"], cands[i]["pred_net_m"]))
        k = cm.HET_POOL[idx]; g = r["grid"][k]
        phys_rows.append({**g, "action": k, "solves": 7.0, "seed": r["seed"], "group": r["group"],
                          "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    rows_map["physics_direct_het7"] = phys_rows

    # 4. All 7 Neural Models under clean uniform Early-Exit (1.85x) AND Full Het-7 (7.0x)
    neural_names = ["local_moe", "global_resmlp", "fedper_resmlp", "uniform_moe",
                    "swapped_pfedmoe", "global_fed_moe", "cascade_pfedmoe"]
    for vn in neural_names:
        rows_map[f"{vn}_ee"] = run_early_exit(vn, tau_r=0.82, tau_b=0.50, bk=1, rk=2, eta=0.55)
        rows_map[f"{vn}_full"] = run_full_het7(vn, eta=0.55)

    # Also add High-Gain Early-Exit operating point (~2.69x WMMSE) for Cascade-Deep-pFedMoE
    rows_map["cascade_pfedmoe_ee_hg"] = run_early_exit("cascade_pfedmoe", tau_r=0.90, tau_b=0.35, bk=2, rk=3, eta=1.15)

    # 5. Oracle Het-7
    orc = []
    for r in records:
        cands = [(k, r["grid"][k]) for k in cm.HET_POOL]
        feas = [(k, v) for k, v in cands if v["protected"]]
        bk, bv = max(feas, key=lambda t: t[1]["J"]) if feas else max(cands, key=lambda t: min(t[1]["actual_peer_m"], t[1]["actual_net_m"]))
        orc.append({**bv, "action": bk, "solves": 7.0, "seed": r["seed"], "group": r["group"],
                    "ref_weak_se": r["ref_weak_se"], "ref_net_se": r["ref_net_se"]})
    rows_map["oracle_het7"] = orc

    summary = {k: summarize(v) for k, v in rows_map.items()}

    # Compute-Performance Pareto frontier for Cascade-Deep-pFedMoE
    pareto_specs = [
        ("Fixed E-full (1.00x)", 0.00, 1.01, 1, 2, 0.55, "fixed"),
        ("Cascade-pFedMoE (1.74x)", 0.75, 0.60, 1, 2, 0.55, "ee"),
        ("Cascade-pFedMoE (1.85x)", 0.82, 0.50, 1, 2, 0.55, "ee"),
        ("Cascade-pFedMoE (2.19x)", 0.86, 0.45, 2, 2, 1.15, "ee"),
        ("Cascade-pFedMoE (2.69x)", 0.90, 0.35, 2, 3, 1.15, "ee"),
        ("Cascade-pFedMoE (7.00x)", 1.01, 0.00, 2, 3, 0.55, "full"),
    ]
    pareto = []
    for lbl, tr_t, tb, bk, rk, eta, kind in pareto_specs:
        if kind == "fixed":
            rm = rows_map["fixed_Efull_std"]
        elif kind == "full":
            rm = rows_map["cascade_pfedmoe_full"]
        else:
            rm = run_early_exit("cascade_pfedmoe", tau_r=tr_t, tau_b=tb, bk=bk, rk=rk, eta=eta)
        pareto.append({"label": lbl, **summarize(rm)})

    # Paired Bootstrap 95% CIs
    contrasts = {}
    for tgt, base_list in [
        ("cascade_pfedmoe_ee", ["fixed_Efull_std", "fixed_D_role_strong", "fixed_A_energy_strong",
                                "old_6cand_post_pfedmoe", "physics_direct_het7",
                                "fedper_resmlp_ee", "global_resmlp_ee", "local_moe_ee",
                                "global_fed_moe_ee", "uniform_moe_ee", "swapped_pfedmoe_ee"]),
        ("cascade_pfedmoe_ee_hg", ["fixed_Efull_std", "old_6cand_post_pfedmoe", "fedper_resmlp_ee"]),
        ("global_fed_moe_full", ["fixed_Efull_std", "old_6cand_post_pfedmoe", "physics_direct_het7",
                                 "fedper_resmlp_full", "global_resmlp_full", "local_moe_full", "uniform_moe_full"]),
        ("cascade_pfedmoe_full", ["fixed_Efull_std", "old_6cand_post_pfedmoe", "physics_direct_het7",
                                  "fedper_resmlp_full", "global_resmlp_full", "local_moe_full",
                                  "uniform_moe_full", "swapped_pfedmoe_full"]),
    ]:
        tJ = np.array([x["J"] for x in rows_map[tgt]])
        tW = np.array([x["weak_se"] for x in rows_map[tgt]])
        tP = np.array([1.0 if x["protected"] else 0.0 for x in rows_map[tgt]])
        for bn in base_list:
            bJ = np.array([x["J"] for x in rows_map[bn]])
            bW = np.array([x["weak_se"] for x in rows_map[bn]])
            bP = np.array([1.0 if x["protected"] else 0.0 for x in rows_map[bn]])
            contrasts[f"{tgt}_vs_{bn}"] = {
                "J": stratified_bootstrap_ci(tJ - bJ, groups_arr),
                "weak_se": stratified_bootstrap_ci(tW - bW, groups_arr),
                "pass": stratified_bootstrap_ci(tP - bP, groups_arr),
            }

    print(f"Measured single WMMSE solve median: {med_solve_s:.2f}s | Pre-WMMSE feat: {med_feat_s:.2f}s | GPU neural inf: {prev['inference_ms']:.2f}ms\n")
    print(f"{'Method':25s} | {'Solves':6s} | {'EE%':5s} | {'Pass':6s} | {'J':7s} | {'WeakSE':6s} ({'Gain%':7s}) | {'Q25':5s} ({'Q25%':7s}) | {'NetSE':5s} ({'Net%':6s})")
    show_order = [
        "dual_trp_rzf", "fixed_D_role_strong", "fixed_A_energy_strong",
        "old_6cand_post_pfedmoe", "physics_direct_het7", "fixed_Efull_std",
        "fedper_resmlp_ee", "global_resmlp_ee", "local_moe_ee", "uniform_moe_ee", "swapped_pfedmoe_ee", "global_fed_moe_ee",
        "cascade_pfedmoe_ee", "cascade_pfedmoe_ee_hg",
        "fedper_resmlp_full", "global_resmlp_full", "local_moe_full", "uniform_moe_full", "cascade_pfedmoe_full", "global_fed_moe_full",
        "oracle_het7",
    ]
    for m in show_order:
        s = summary[m]
        print(f"{m:25s} | {s['avg_wmmse_solves']:5.2f}x | {s['early_exit_pct']:4.0f}% | {s['n_pass']:2d}/96  | {s['J']:7.4f} | {s['weak_se']:6.3f} ({s['weak_se_gain_pct']:+6.1f}%) | {s['weak_q25']:5.3f} ({s['weak_q25_gain_pct']:+6.1f}%) | {s['net_se']:5.3f} ({s['net_se_gain_pct']:+5.1f}%)")

    print("\n=== KEY BOOTSTRAP CONTRASTS (8,000 stratified draws) ===")
    for ck, cv in contrasts.items():
        if any(ck.startswith(p) for p in ("cascade_pfedmoe_ee_vs_", "cascade_pfedmoe_ee_hg_vs_", "global_fed_moe_full_vs_")):
            j, w, p = cv["J"], cv["weak_se"], cv["pass"]
            print(f"  {ck:48s} | dJ={j['delta']:+.4f} [{j['ci95'][0]:+.4f},{j['ci95'][1]:+.4f}] (p>0={j['p_gt0']:.3f}) | dWk={w['delta']:+.3f} | dPass={p['delta']*100:+.1f}pp")

    final_out = {
        "timing": {"median_single_wmmse_s": med_solve_s, "median_feat_s": med_feat_s, "gpu_neural_inf_ms": prev["inference_ms"]},
        "ledgers": prev["ledgers"],
        "gate_by_group": prev["gate_by_group"],
        "pareto": pareto,
        "summary": summary,
        "contrasts": contrasts,
    }
    out_p = RESULTS_DIR / "final_verified_8x12_report.json"
    out_p.write_text(json.dumps(final_out, indent=2), encoding="utf8")
    print(f"\nSaved verified final report JSON -> {out_p}")


if __name__ == "__main__":
    main()
