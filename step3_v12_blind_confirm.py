"""V12 True One-Shot Locked Independent Blind Confirmation (32 Brand-New Layouts: 950000..950031).

Protocol Guarantee:
  - All model weights, sparse gate thresholds (tau_coord=0.45, tau_dual=0.55), pre-committed rule selections,
    dev-tuned FixedPrice lambdas, and matched-unit / pooled-CreditOnly / Single-Only Bellman tables are
    100% FROZEN before touching seeds 950000..950031.
  - Seeds 950000..950031 are strictly disjoint from EVERY prior training, dev, historical, and V11/V12 held-out
    test pool (100000..100127, 200000..270031, 800000..800015, 900000..900031, 920000..920015).
  - Evaluates all core paper claims in ONE shot with ZERO post-hoc hyperparameter tuning:
      1. Regime II Main Policer Table across all 6 core cells (B8_C104, B14_C52, B14_C104, B14_C208, B20_C104, B26_C104)
         vs. pre-committed strong 1-bit rules.
      2. Discriminator Exp 1 (Pricing Controls): Bellman vs. Greedy(0), Dev-Optimal FixedPrice (1P & 2P), and
         exact pooled-arrival-rate CreditOnly DP on identical frozen MoE weights.
      3. Discriminator Exp 2 (Same-MoE Single-Only vs. Dual-Allowed) across all 6 core cells.
      4. Strictly Controlled Full-Compute Ablation Family (Dense_Param, Dense_Compute, Logistic, FL_LocalPriv,
         FL_StdFedAvg, FL_HeadFT, Dual_IndepProd, Dual_Direct) & Isolated Sparse vs. Full gate test at B14_C104.
      5. Matched-Unit Receipt Ablations (None0 u=24, Status2 u=26, Quality2 u=26 vs. Ack1 u=25) at B14_C104.
      6. Full 3-way bystander protection decomposition and exact hook-verified MACs.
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
from rules_v11 import precompute_steps_v11, run_rule_v11
from models_v11 import GroupEtaCalibrator
from train_and_eval_v11 import run_neural_v11
from stats_v12 import paired_stats, holm_adjust
from step2_v12_confirm_final import (
    _extract_compact, _rebuild, _load_bt_dict,
    CELLS_DISC, PRECOMMITTED_RULE_BY_CELL,
)

BLIND_SEEDS = list(range(950000, 950032))

RULE_KWARGS = {
    "Rule_Single_378": dict(opp_thresh=0.3784, single_only=True),
    "Rule_Single_010": dict(opp_thresh=0.10, single_only=True),
    "Rule_Adapt_010":  dict(opp_thresh=0.10, single_only=False),
}


def _eval_blind_layout(args):
    seed, cfg_pkg = args
    torch.set_num_threads(1)
    ext_slack = cfg_pkg["ext_slack"]
    fc = cfg_pkg["fc"]
    ckpt_dir = Path(cfg_pkg["ckpt_dir"])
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
        "seed": seed,
        "local_opt": _extract_compact(run_rule_v11(steps, opp_thresh=999.0, rcpt_mode="ack1", steady_start=40, act_cache=cl)),
        "reg2": {}, "disc_pricing": {}, "disc_single_dual": {},
        "b14_full_abl": {}, "b14_rcpt_abl": {},
    }

    for (B, C) in CELLS_DISC:
        bk = f"B{B}_C{C}"
        pre_r = PRECOMMITTED_RULE_BY_CELL[bk]
        out["reg2"][bk] = {
            pre_r: _extract_compact(run_rule_v11(steps, rcpt_mode="ack1", refill_B=B, cap_C=C, steady_start=40, act_cache=cl, **RULE_KWARGS[pre_r])),
            "MoE_Sparse_Bell": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
            "MoE_Full_Bell": [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f][bk],
                                                rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
                for f in range(4)
            ],
        }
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
        }

    # Strictly Controlled Full-Compute Ablation Family at Primary B14_C104 (ALL sparse_gate=False!)
    for aname, mlist in [
        ("Dense_Param",    m_dp),
        ("Dense_Compute",  m_dc),
        ("Logistic",       m_log),
        ("FL_LocalPriv",   m_priv),
        ("FL_StdFedAvg",   m_fedavg),
        ("FL_HeadFT",      m_headft),
        ("Dual_IndepProd", m_indep),
        ("Dual_Direct",    m_direct),
    ]:
        out["b14_full_abl"][aname] = [
            _extract_compact(run_neural_v11(mlist[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts_u25[f]["B14_C104"],
                                            rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    # Matched-Unit Receipt Ablation Family at Primary B14_C104 (unit=24 / 26 matched tables!)
    for rname, rm, bt_src in [
        ("Rcpt_None0_u24",    "none",     bts_u24),
        ("Rcpt_Status2_u26",  "status2",  bts_u26),
        ("Rcpt_Quality2_u26", "quality2", bts_u26),
    ]:
        out["b14_rcpt_abl"][rname] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bt_src[f]["B14_C104"],
                                            rcpt_mode=rm, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    b14_sp = np.mean([x["outage_pct"] for x in out["reg2"]["B14_C104"]["MoE_Sparse_Bell"]])
    b14_ru = out["reg2"]["B14_C104"]["Rule_Single_378"]["outage_pct"]
    print(f"  [V12 Blind] seed={seed} | B14: SpBell={b14_sp:.3f}% vs Rule={b14_ru:.3f}% (diff={b14_sp - b14_ru:+.3f} pp)", flush=True)
    return out


def main():
    t0 = time.time()
    res_dir = ROOT_V12 / "results"
    ckpt_dir = res_dir / "checkpoints_v12_frozen"
    d12 = json.loads((res_dir / "step1_v12_dev_prep.json").read_text(encoding="utf-8"))
    fc = d12["frozen_config"]

    cfg_pkg = {
        "ext_slack": float(fc["ext_slack"]),
        "fc": fc,
        "ckpt_dir": str(ckpt_dir),
        "best_lam1p": d12["best_lam1p_by_cell"],
        "best_lam2p_B14": (float(d12["dev_fixed_price_2p_B14_C104"]["best_l1"]), float(d12["dev_fixed_price_2p_B14_C104"]["best_l2"])),
    }

    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    print(f"[V12 True One-Shot Blind Confirm] Launching on 32 brand-new layouts 950000..950031 ({workers} workers)...", flush=True)
    with mp.Pool(workers) as pool:
        rows = pool.map(_eval_blind_layout, [(s, cfg_pkg) for s in BLIND_SEEDS])

    def _m4(accessor, key="outage_pct"):
        mat = np.array([[accessor(r)[f][key] for f in range(4)] for r in rows], dtype=np.float64)
        return mat.mean(axis=1), float(mat.mean(axis=0).std(ddof=1))

    def _summarize_4fold(accessor):
        ol, osd = _m4(accessor, "outage_pct")
        bl, _ = _m4(accessor, "bits")
        wl, _ = _m4(accessor, "wire_bits")
        okl, _ = _m4(accessor, "ok_pct")
        p5l, _ = _m4(accessor, "p5_se")
        rl, _ = _m4(accessor, "rescued")
        nl, _ = _m4(accessor, "new_out_pct")
        jl, _ = _m4(accessor, "joint_prot_pct")
        ml, _ = _m4(accessor, "active_macs_feas")
        mal, _ = _m4(accessor, "active_macs_all")
        nsl, _ = _m4(accessor, "n_single")
        ndl, _ = _m4(accessor, "n_dual")
        by_all, _ = _m4(accessor, "byst_slot_p90")
        by_con, _ = _m4(accessor, "byst_constr_p90")
        by_vun, _ = _m4(accessor, "byst_vis_unconstr_p90")
        by_inv, _ = _m4(accessor, "byst_invis_p90")
        by_pool, _ = _m4(accessor, "byst_pool_p90")
        don_p, _ = _m4(accessor, "donor_pool_p90")
        tc_sum = np.sum([[accessor(r)[f]["tier_counts"] for f in range(4)] for r in rows], axis=(0, 1))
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
            "byst_constr_p90_mean": float(by_con.mean()),
            "byst_vis_unconstr_p90_mean": float(by_vun.mean()),
            "byst_invis_p90_mean": float(by_inv.mean()),
            "byst_pool_p90_mean": float(by_pool.mean()), "donor_pool_p90_mean": float(don_p.mean()),
            "byst_over_1pct": int(np.sum(by_all > 1.0)),
            "byst_over_1pct_seeds": [int(BLIND_SEEDS[i]) for i in range(len(BLIND_SEEDS)) if by_all[i] > 1.0],
        }

    raw_npz = {"blind_seeds": np.array(BLIND_SEEDS)}
    loc_out = np.array([r["local_opt"]["outage_pct"] for r in rows])
    raw_npz["out_Local_Opt"] = loc_out

    # 1. Regime II Main Policer Table (6 core cells)
    reg2_summary = {}
    r2_keys = [f"B{B}_C{C}" for (B, C) in CELLS_DISC]
    r2_ps = []
    for bk in r2_keys:
        pre_r = PRECOMMITTED_RULE_BY_CELL[bk]
        vo = np.array([r["reg2"][bk][pre_r]["outage_pct"] for r in rows])
        raw_npz[f"reg2_{bk}_{pre_r}"] = vo
        cell = {
            "precommitted_rule": pre_r,
            "methods": {
                pre_r: {
                    "outage_pct": float(vo.mean()),
                    "bits": float(np.mean([r["reg2"][bk][pre_r]["bits"] for r in rows])),
                    "wire_bits": float(np.mean([r["reg2"][bk][pre_r]["wire_bits"] for r in rows])),
                    "rescued_32": float(np.sum([r["reg2"][bk][pre_r]["rescued"] for r in rows])),
                    "new_out_pct": float(np.mean([r["reg2"][bk][pre_r]["new_out_pct"] for r in rows])),
                    "ok_pct": float(np.mean([r["reg2"][bk][pre_r]["ok_pct"] for r in rows])),
                    "byst_slot_p90_mean": float(np.mean([r["reg2"][bk][pre_r]["byst_slot_p90"] for r in rows])),
                    "byst_over_1pct": int(sum(r["reg2"][bk][pre_r]["byst_slot_p90"] > 1.0 for r in rows)),
                }
            },
            "tests": {},
        }
        for mtag in ("MoE_Sparse_Bell", "MoE_Full_Bell"):
            ol, okl, md = _summarize_4fold(lambda r, b=bk, m=mtag: r["reg2"][b][m])
            raw_npz[f"reg2_{bk}_{mtag}"] = ol
            raw_npz[f"reg2_{bk}_{mtag}_ok"] = okl
            cell["methods"][mtag] = md
        st_rule = paired_stats(raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"] - vo)
        cell["tests"]["vs_precommitted_rule"] = st_rule
        cell["tests"]["Sparse_vs_Full"] = paired_stats(raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"] - raw_npz[f"reg2_{bk}_MoE_Full_Bell"])
        r2_ps.append(st_rule["p_perm"])
        reg2_summary[bk] = cell
    for bk, ph in zip(r2_keys, holm_adjust(r2_ps)):
        reg2_summary[bk]["tests"]["vs_precommitted_rule"]["p_holm"] = ph

    # 2. Discriminator Exp 1: Pricing Ablation
    disc1_summary = {}
    for bk in r2_keys:
        ref_full = raw_npz[f"reg2_{bk}_MoE_Full_Bell"]
        entry = {"dev_lam1p": float(d12["best_lam1p_by_cell"][bk]), "methods": {}, "tests_FullBell_minus_x": {}}
        pks, pvs = [], []
        for pname in list(rows[0]["disc_pricing"][bk].keys()):
            ol, _, md = _summarize_4fold(lambda r, b=bk, p=pname: r["disc_pricing"][b][p])
            raw_npz[f"disc1_{bk}_{pname}"] = ol
            entry["methods"][pname] = md
            st = paired_stats(ref_full - ol)
            entry["tests_FullBell_minus_x"][pname] = st
            pks.append(pname); pvs.append(st["p_perm"])
        for pk, ph in zip(pks, holm_adjust(pvs)):
            entry["tests_FullBell_minus_x"][pk]["p_holm"] = ph
        disc1_summary[bk] = entry

    # 3. Discriminator Exp 2: Same-MoE Single-Only vs Dual-Allowed
    disc2_summary = {}
    sd_ps = []
    for bk in r2_keys:
        ref_full = raw_npz[f"reg2_{bk}_MoE_Full_Bell"]
        ol, _, md = _summarize_4fold(lambda r, b=bk: r["disc_single_dual"][b]["SingleOnly_OwnBell_Full"])
        raw_npz[f"disc2_{bk}_SingleOnly_OwnBell_Full"] = ol
        st = paired_stats(ref_full - ol)
        disc2_summary[bk] = {"methods": {"SingleOnly_OwnBell_Full": md}, "tests_DualFull_minus_x": {"SingleOnly_OwnBell_Full": st}}
        sd_ps.append(st["p_perm"])
    for bk, ph in zip(r2_keys, holm_adjust(sd_ps)):
        disc2_summary[bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]["p_holm"] = ph

    # 4. Controlled Full-Compute Ablation Family at B14_C104
    ref_b14_full = raw_npz["reg2_B14_C104_MoE_Full_Bell"]
    b14_full_abl = {}
    f_names = list(rows[0]["b14_full_abl"].keys())
    f_ps = []
    for aname in f_names:
        ol, _, md = _summarize_4fold(lambda r, a=aname: r["b14_full_abl"][a])
        raw_npz[f"b14_full_abl_{aname}"] = ol
        st = paired_stats(ref_b14_full - ol)
        b14_full_abl[aname] = {"metrics": md, "MoEFull_minus_x_out": st}
        f_ps.append(st["p_perm"])
    for aname, ph in zip(f_names, holm_adjust(f_ps)):
        b14_full_abl[aname]["MoEFull_minus_x_out"]["p_holm"] = ph

    # 5. Matched-Unit Receipt Ablation Family at B14_C104
    ref_b14_sp = raw_npz["reg2_B14_C104_MoE_Sparse_Bell"]
    b14_rcpt_abl = {}
    r_names = list(rows[0]["b14_rcpt_abl"].keys())
    r_ps = []
    for rname in r_names:
        ol, _, md = _summarize_4fold(lambda r, rn=rname: r["b14_rcpt_abl"][rn])
        raw_npz[f"b14_rcpt_abl_{rname}"] = ol
        st = paired_stats(ref_b14_sp - ol)
        b14_rcpt_abl[rname] = {"metrics": md, "Ack1u25_minus_x_out": st}
        r_ps.append(st["p_perm"])
    for rname, ph in zip(r_names, holm_adjust(r_ps)):
        b14_rcpt_abl[rname]["Ack1u25_minus_x_out"]["p_holm"] = ph

    out_json = {
        "version": "v12_wcl_final_blind_confirm",
        "elapsed_sec": time.time() - t0,
        "blind_seeds": [BLIND_SEEDS[0], BLIND_SEEDS[-1]],
        "total_steady_active_ue_slots": int(sum(r["local_opt"]["active"] for r in rows)),
        "total_local_opt_failures": int(sum(r["local_opt"]["base_fail"] for r in rows)),
        "local_opt_outage_pct": float(loc_out.mean()),
        "reg2_summary": reg2_summary,
        "disc1_pricing_ablation": disc1_summary,
        "disc2_single_vs_dual": disc2_summary,
        "b14_full_ablations": b14_full_abl,
        "b14_rcpt_ablations_matched_unit": b14_rcpt_abl,
    }

    np.savez_compressed(res_dir / "blind_confirm_raw_v12.npz", **raw_npz)
    (res_dir / "blind_confirmation_results_v12.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print("\n================ V12 TRUE ONE-SHOT BLIND CONFIRMATION (950000..950031, 32 BRAND-NEW LAYOUTS) ================")
    print(f"Local_Opt: {loc_out.mean():.4f}% | active={out_json['total_steady_active_ue_slots']:,} | failures={out_json['total_local_opt_failures']:,}")
    for bk in r2_keys:
        c = reg2_summary[bk]; pr = c["precommitted_rule"]
        ms = c["methods"]["MoE_Sparse_Bell"]; mr = c["methods"][pr]; st = c["tests"]["vs_precommitted_rule"]
        print(f"  {bk:<8}: SpBell={ms['outage_pct']:.4f}% ({ms['bits']:.2f}b, {ms['active_macs_feas']:.0f}M) vs {pr}={mr['outage_pct']:.4f}% ({mr['bits']:.2f}b) | diff={st['mean']:+.4f} pp | ph={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print("\n  [Blind B14_C104 Pricing (Full)]:")
    for pk, st in disc1_summary["B14_C104"]["tests_FullBell_minus_x"].items():
        print(f"    BellFull - {pk:<18} = {st['mean']:+.4f} pp | ph={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print("\n  [Blind Single-Only vs Dual (Full)]:")
    for bk in r2_keys:
        st = disc2_summary[bk]["tests_DualFull_minus_x"]["SingleOnly_OwnBell_Full"]
        print(f"    {bk:<8}: Dual - SingOwn = {st['mean']:+.4f} pp | p={st['p_perm']:.5f} | ph={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print("\n  [Blind B14_C104 Controlled Full Ablations]:")
    for an in f_names:
        st = b14_full_abl[an]["MoEFull_minus_x_out"]
        print(f"    MoEFull - {an:<15} = {st['mean']:+.4f} pp | ph={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print("\n  [Blind B14_C104 Matched-Unit Receipt Ablations]:")
    for rn in r_names:
        st = b14_rcpt_abl[rn]["Ack1u25_minus_x_out"]
        print(f"    Ack1u25 - {rn:<18} = {st['mean']:+.4f} pp | ph={st['p_holm']:.5f} | wins={st['wins_neg']}/32")
    print(f"\nCompleted true one-shot blind confirmation in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
