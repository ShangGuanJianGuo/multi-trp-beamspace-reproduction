"""Step 4: Frozen Unseen 32-Layout Primary Confirmation (900000..900031) & 16-Layout Dynamic Confirmation (920000..920015).

STRICT SCIENTIFIC PROTOCOL:
  - ZERO hyperparameter, threshold, or model tuning on confirmation seeds!
  - All frozen parameters loaded strictly from `step1_protocol_and_baselines.json`,
    `step2_final_gates_v11.json`, and `step3_ablations_and_frozen_manifest.json`.
  - Pre-committed primary strong rule per (B, C) taken STRICTLY from Step 2 dev validation
    (NEVER picked post-hoc on test layouts!), while also reporting every single rule transparently.
  - 4 disjoint training folds averaged within each layout first, reporting both cross-layout
    paired 95% bootstrap CIs + exact sign-flip/Wilcoxon tests + Holm family-wise adjusted p-values
    AND seed-to-seed standard deviation across the 4 folds.
  - Saves complete per-layout arrays to `results/confirm_raw_v11.npz` and JSON summary to
    `results/confirmation_results_v11.json` for 100% independent verification!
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
from scipy.stats import wilcoxon
import torch

ROOT_V11 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V11))

from phy_world_v11 import Config, block, L, K, R, OWN, EPS
from frontend_v11 import extract_features_v11, build_cb_frames, extract_causal_feedback_v11, pair_to_action
from exchange_v11 import execute_cb
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable
from rules_v11 import precompute_steps_v11, run_rule_v11, choose_rule_actions_v11, rule_rank_peers
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, LogisticCrossingModel, GroupEtaCalibrator,
    build_edge_and_pair_features_np, build_gate_features_np,
)
from train_and_eval_v11 import run_neural_v11, predict_eta_np
from step3_distill_and_ablations import analyze_two_shock_dynamics

OPP_GRID = [-99.0, 0.10, 0.25, 0.3784, 0.55, 0.75, 0.95, 1.25]
LAM_GRID = [0.0005, 0.0010, 0.0015, 0.0020, 0.0028, 0.0038, 0.0052]


def paired_stats(diff_arr: np.ndarray, n_boot: int = 20000, seed: int = 42):
    """Paired layout statistics: mean, 95% bootstrap CI, two-sided exact/sign-flip & Wilcoxon p-values, wins/losses."""
    d = np.asarray(diff_arr, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    draws = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Exact/Monte-Carlo two-sided paired sign-flip permutation p-value
    obs = abs(float(d.mean()))
    signs = rng.choice([-1.0, 1.0], size=(50000, n))
    perm_means = np.abs((signs * d[None, :]).mean(axis=1))
    p_perm = float((np.sum(perm_means >= obs - 1e-12) + 1) / (len(perm_means) + 1))
    try:
        nz = d[np.abs(d) > 1e-12]
        p_wil = float(wilcoxon(nz).pvalue) if len(nz) >= 4 else 1.0
    except Exception:
        p_wil = p_perm
    return {
        "mean": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "p_perm": p_perm,
        "p_wilcoxon": p_wil,
        "wins_neg": int(np.sum(d < -1e-9)),
        "losses_pos": int(np.sum(d > 1e-9)),
        "n_layouts": n,
    }


def holm_adjust(pvals: list) -> list:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _rebuild(mtype: str, mkw: dict, sd):
    if mtype == "moe":
        m = BudgetPhysMoE(**mkw); m.load_state_dict(sd, strict=False); return m.eval()
    elif mtype == "dense":
        m = DenseCrossingNet(**mkw); m.load_state_dict(sd, strict=True); return m.eval()
    elif mtype == "logistic":
        m = LogisticCrossingModel(); m.load_state_dict(sd, strict=True); return m.eval()
    elif mtype == "moe_list":
        out = []
        for s in sd:
            m = BudgetPhysMoE(**mkw); m.load_state_dict(s, strict=False); out.append(m.eval())
        return out
    elif mtype == "fedper_list":
        out = []
        for s in sd:
            m = BudgetPhysMoE(**mkw); m.priv_head = torch.nn.Linear(20, 7); m.load_state_dict(s, strict=False); out.append(m.eval())
        return out
    raise ValueError(mtype)


def _extract_compact(r: dict):
    return {
        "outage_pct": r["outage_pct"],
        "p5_se": r["p5_se"],
        "bits": r["bits_per_trp_slot"],
        "max_trp_bits": r["max_trp_bits_slot"],
        "actual_bh_bits": r["actual_bh_bits_slot"],
        "active": r["active"],
        "base_fail": r["base_fail"],
        "rescued": r["rescued"],
        "rescue_rate_pct": r["rescue_rate_pct"],
        "ord": r["ord"],
        "new_out": r["new_out"],
        "new_out_pct": r["new_out_pct"],
        "joint_prot_pct": r["joint_prot_pct"],
        "ok_pct": r["ok_pct"],
        "sent_pkts": r["sent_pkts"],
        "n_local": r["n_local"],
        "n_single": r["n_single"],
        "n_dual": r["n_dual"],
        "byst_slot_p90": r["byst_slot_p90_pct"],
        "byst_vis_p90": r["byst_slot_vis_p90_pct"],
        "byst_invis_p90": r["byst_slot_invis_p90_pct"],
        "byst_pool_p90": r["byst_pool_p90_pct"],
        "donor_pool_p90": r["donor_pool_p90_pct"],
        "active_macs_all": r.get("active_macs_all_slots", 0.0),
        "active_macs_feas": r.get("active_macs_feasible_slots", 0.0),
        "tier_counts": r.get("tier_counts_feasible", [0, 0, 0]),
    }


def _eval_primary_layout(args):
    """Run ALL Regime I, Regime II, Burst, and Stratified evaluations for ONE unseen layout (900000..900031)."""
    seed, cfg_pkg = args
    torch.set_num_threads(1)
    ext_slack = cfg_pkg["ext_slack"]
    fc = cfg_pkg["fc"]
    tuned_dc = cfg_pkg["tuned_dc"]
    tuned_ir = cfg_pkg["tuned_ir"]
    ckpt_dir = Path(cfg_pkg["ckpt_dir"])
    strata_cuts = cfg_pkg["strata_cuts"]

    bell_H = int(fc["bellman_H"])
    dual_struct = fc["dual_struct"]
    stage_mode = fc["stage_mode"]
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])
    dp_kw, dc_kw = fc["dense_param_kw"], fc["dense_compute_kw"]
    mkw = dict(dual_struct=dual_struct, stage_mode=stage_mode)

    # Load 4-fold checkpoints once inside worker
    etas, bts = [], []
    m_moe, m_dp, m_dc, m_log = [], [], [], []
    m_priv, m_fedavg, m_fedper, m_indep, m_direct = [], [], [], [], []
    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        etas.append({"mode": "group_cal", "cal": cal})
        bts.append({k: LocalBellmanTable.from_dict(v) for k, v in json.loads((ckpt_dir / f"fold{f}_bellman_h{bell_H}.json").read_text(encoding="utf-8")).items()})
        m_moe.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True)))
        m_dp.append(_rebuild("dense", dp_kw, torch.load(ckpt_dir / f"fold{f}_dense_param.pt", map_location="cpu", weights_only=True)))
        m_dc.append(_rebuild("dense", dc_kw, torch.load(ckpt_dir / f"fold{f}_dense_compute.pt", map_location="cpu", weights_only=True)))
        m_log.append(_rebuild("logistic", {}, torch.load(ckpt_dir / f"fold{f}_logistic.pt", map_location="cpu", weights_only=True)))
        m_priv.append(_rebuild("moe_list", mkw, torch.load(ckpt_dir / f"fold{f}_fl_local_priv.pt", map_location="cpu", weights_only=True)))
        m_fedavg.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_fl_fedavg.pt", map_location="cpu", weights_only=True)))
        m_fedper.append(_rebuild("fedper_list", mkw, torch.load(ckpt_dir / f"fold{f}_fl_fedper.pt", map_location="cpu", weights_only=True)))
        m_indep.append(_rebuild("moe", dict(dual_struct="indep_prod", stage_mode=stage_mode), torch.load(ckpt_dir / f"fold{f}_dual_indep.pt", map_location="cpu", weights_only=True)))
        m_direct.append(_rebuild("moe", dict(dual_struct="direct", stage_mode=stage_mode), torch.load(ckpt_dir / f"fold{f}_dual_direct.pt", map_location="cpu", weights_only=True)))

    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack)))
    cl = [{} for _ in range(len(steps))]

    out = {"seed": seed, "local_opt": None, "reg1": {}, "reg2": {}, "b14_abl": {}, "burst": {}, "strata": {}}
    out["local_opt"] = _extract_compact(run_rule_v11(steps, opp_thresh=99.0, rcpt_mode="none", steady_start=40, act_cache=cl))

    # --- EXP 4A: REGIME I REALIZED BITS CURVES ---
    for rname, kw in [
        ("Rule_Single_1b", dict(single_only=True)),
        ("Rule_Adapt_1b", dict(single_only=False)),
        ("Rule_TunedDual_1b", dict(single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
    ]:
        out["reg1"][rname] = [_extract_compact(run_rule_v11(steps, opp_thresh=thr, rcpt_mode="ack1", steady_start=40, act_cache=cl, **kw)) for thr in OPP_GRID]

    for mname, mlist, sp_flag in [
        ("MoE_Sparse", m_moe, True),
        ("MoE_Full", m_moe, False),
        ("Dense_Param", m_dp, False),
        ("Dense_Compute", m_dc, False),
        ("Logistic", m_log, False),
    ]:
        out["reg1"][mname] = []
        for lam in LAM_GRID:
            f_recs = [
                _extract_compact(run_neural_v11(mlist[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=lam, rcpt_mode="ack1", sparse_gate=sp_flag, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]
            out["reg1"][mname].append(f_recs)

    # --- EXP 4B: REGIME II PER-TRP TOKEN BUCKETS ---
    buckets = [(8, 104), (14, 104), (20, 104), (26, 104), (14, 52), (20, 52), (14, 208)]
    for B, C in buckets:
        bk = f"B{B}_C{C}"
        out["reg2"][bk] = {}
        for rtag, kw in [
            ("Rule_Single_378", dict(opp_thresh=0.3784, single_only=True)),
            ("Rule_Single_010", dict(opp_thresh=0.10,   single_only=True)),
            ("Rule_Adapt_378",  dict(opp_thresh=0.3784, single_only=False)),
            ("Rule_Adapt_010",  dict(opp_thresh=0.10,   single_only=False)),
            ("Rule_Tuned_010",  dict(opp_thresh=0.10,   single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
            ("Rule_Res2_378",   dict(opp_thresh=0.3784, single_only=False, reserve2=True)),
            ("Rule_Res2_010",   dict(opp_thresh=0.10,   single_only=False, reserve2=True)),
        ]:
            out["reg2"][bk][rtag] = _extract_compact(run_rule_v11(steps, rcpt_mode="ack1", refill_B=B, cap_C=C, steady_start=40, act_cache=cl, **kw))

        out["reg2"][bk]["MoE_Sparse_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
            for f in range(4)
        ]
        out["reg2"][bk]["MoE_Full_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=False, steady_start=40, act_cache=cl))
            for f in range(4)
        ]
        if C == 104:
            out["reg2"][bk]["MoE_Greedy0"] = [
                _extract_compact(run_neural_v11(m_moe[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=None, rcpt_mode="ack1", refill_B=B, cap_C=C, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
                for f in range(4)
            ]

    # Full component/FL/Dual/Receipt ablation suite at primary Regime II operating point B14_C104!
    for aname, mlist, sp_f, rm, frev in [
        ("Dense_Param",     m_dp,     False, "ack1",     False),
        ("Dense_Compute",   m_dc,     False, "ack1",     False),
        ("Logistic",        m_log,    False, "ack1",     False),
        ("FL_LocalPriv",    m_priv,   False, "ack1",     False),
        ("FL_StdFedAvg",    m_fedavg, False, "ack1",     False),
        ("FL_NeuralFedPer", m_fedper, False, "ack1",     False),
        ("Dual_IndepProd",  m_indep,  False, "ack1",     False),
        ("Dual_Direct",     m_direct, False, "ack1",     False),
        ("Rcpt_None0",      m_moe,    True,  "none",     False),
        ("Rcpt_Ack1_Fix3",  m_moe,    True,  "ack1",     True),
        ("Rcpt_Status2",    m_moe,    True,  "status2",  False),
        ("Rcpt_Quality2",   m_moe,    True,  "quality2", False),
    ]:
        out["b14_abl"][aname] = [
            _extract_compact(run_neural_v11(mlist[f], etas[f], steps, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts[f]["B14_C104"], rcpt_mode=rm, fixed_reveal=frev, refill_B=14, cap_C=104, sparse_gate=sp_f, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl))
            for f in range(4)
        ]

    # --- BURST LOAD STRESS TEST (B14 & B20, C=104) ---
    steps_b = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack, burst_load=True)))
    cl_b = [{} for _ in range(len(steps_b))]
    for B in (14, 20):
        bk = f"B{B}_C104"
        out["burst"][bk] = {}
        for rtag, kw in [
            ("Rule_Single_010", dict(opp_thresh=0.10, single_only=True)),
            ("Rule_Adapt_010",  dict(opp_thresh=0.10, single_only=False)),
            ("Rule_Res2_010",   dict(opp_thresh=0.10, single_only=False, reserve2=True)),
            ("Rule_Res2_378",   dict(opp_thresh=0.3784, single_only=False, reserve2=True)),
        ]:
            out["burst"][bk][rtag] = _extract_compact(run_rule_v11(steps_b, rcpt_mode="ack1", refill_B=B, cap_C=104, steady_start=40, act_cache=cl_b, **kw))
        out["burst"][bk]["MoE_Sparse_Bell"] = [
            _extract_compact(run_neural_v11(m_moe[f], etas[f], steps_b, stage_mode=stage_mode, lam_ctrl=0.0, bellman=bts[f][bk], rcpt_mode="ack1", refill_B=B, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl_b))
            for f in range(4)
        ]

    # --- EXP 4C: STRATIFIED INTERFERENCE / CONCENTRATION / CORRELATION APPLICABILITY AUDIT (at B14_C104, Fold 0 MoE vs Rules) ---
    # Track per-TRP-target steady-state outcome across pre-decision strata cutoffs frozen from dev_causal_train_v11.npz!
    def _run_stratified(pol_kind):
        bus = AsyncFeedbackBusV11(); ad = OnlinePeerAdapterV4(rcpt_mode="ack1")
        bud = PerTRPBudgetTracker(refill_B=14, cap_C=104, rcpt_bits=1, warm_slots=40)
        # Strata keys: ishare_{0,1,2}, conc_{0,1,2}, rho_{0,1,2}, low_interf_weak
        st_acc = {k: [0, 0, 0] for k in ("ishare_low", "ishare_mid", "ishare_hi", "conc_low", "conc_mid", "conc_hi", "rho_low", "rho_mid", "rho_hi", "low_interf_weak")}
        for t_idx, (ls, truth, se_loc) in enumerate(steps):
            bud.start_slot(t_idx)
            arr, _ = bus.pop_arrived(t_idx); ad.ingest_arrived(arr, t_idx)
            gx, ex, mk, nbr_ids, raw = extract_features_v11(ls)
            hb = bud.load_bins(); bud.update_load(mk[:, 1:].any(axis=1))
            emk = bud.can_afford_mask(mk); ps = ad.query(nbr_ids, t_now=t_idx)
            if pol_kind == "local":
                acts = np.zeros(L, dtype=np.int64)
            elif pol_kind == "rule_s":
                acts = choose_rule_actions_v11(ls, mk, ps, opp_thresh=0.3784, single_only=True, budget=bud)
            elif pol_kind == "rule_r2":
                acts = choose_rule_actions_v11(ls, mk, ps, opp_thresh=0.3784, single_only=False, budget=bud, reserve2=True)
            else:
                eh = predict_eta_np(etas[0], gx, ex, ps["p_exec"], ps["rel"], ps["eff_n"], ps["info_age"], truth.zone)
                gxa, ea, pc = build_edge_and_pair_features_np(gx, ex, ps["p_exec"], ps["rel"], ps["eff_n"], ps["info_age"], raw["D_signed"], raw["S"], raw["I_tot"], raw["contributors"], eh)
                rs1 = np.zeros(L, np.int64); rd12 = np.zeros(L, np.int64)
                for a, late in enumerate(ls):
                    a0, a1, _, _, _ = rule_rank_peers(late.preview or late, ps["rel"][a])
                    if a0 >= 0 and emk[a, 1 + a0]: rs1[a] = 1 + a0
                    if a0 >= 0 and a1 >= 0:
                        da = pair_to_action(a0, a1)
                        if emk[a, da]: rd12[a] = da
                c1 = np.zeros(L, np.float32); c2 = np.zeros(L, np.float32)
                for a in range(L):
                    c1[a], c2[a] = bts[0]["B14_C104"].marginal_costs(int(bud.credit[a]), int(hb[a]))
                cn = bud.credit.astype(np.float32) / 104.0
                gf = build_gate_features_np(gxa, ea, pc, emk, rs1, rd12, c1, c2, cn)
                acts, _, _, _ = m_moe[0].infer_sparse_batch(torch.tensor(gxa), torch.tensor(ea), torch.tensor(pc), torch.tensor(gf), torch.tensor(emk), rs1, rd12, c1, c2, tau_coord=tau_c, tau_dual=tau_d, force_full=False)
            bud.charge(acts)
            sent = build_cb_frames(ls, acts, mk)
            res = execute_cb(ls, truth, manual=sent, act_cache=cl[t_idx])
            px, rc, _ = extract_causal_feedback_v11(ls, res, acts, rcpt_mode="ack1")
            bus.push_slot(t_idx, truth, rc, px, acts, nbr_ids)
            if t_idx >= 40:
                for a, late in enumerate(ls):
                    l = late.preview or late
                    j = l.target
                    if not l.x.on[j]: continue
                    k = OWN[a, j]
                    ish = float(l.x.i_ext[j] / (1.0 + raw["I_tot"][a]))
                    top2 = float(np.sort(l.x.contributors[j])[-2:].sum() / (l.x.i_ext[j] + EPS))
                    rv = float(raw["rho"][a])
                    out_flag = int(res.se[k] < R)
                    bf_flag = int(se_loc[k] < R)
                    resc_flag = int((se_loc[k] < R) and (res.se[k] >= R))
                    k_is = "ishare_low" if ish < strata_cuts["ishare"][0] else ("ishare_mid" if ish < strata_cuts["ishare"][1] else "ishare_hi")
                    k_co = "conc_low" if top2 < strata_cuts["conc"][0] else ("conc_mid" if top2 < strata_cuts["conc"][1] else "conc_hi")
                    k_rh = "rho_low" if rv < strata_cuts["rho"][0] else ("rho_mid" if rv < strata_cuts["rho"][1] else "rho_hi")
                    for kk in (k_is, k_co, k_rh):
                        st_acc[kk][0] += 1; st_acc[kk][1] += out_flag; st_acc[kk][2] += resc_flag
                    if ish < strata_cuts["ishare"][0] and float(l.r[j]) < R:
                        st_acc["low_interf_weak"][0] += 1; st_acc["low_interf_weak"][1] += out_flag; st_acc["low_interf_weak"][2] += resc_flag
        return st_acc

    for pk in ("local", "rule_s", "rule_r2", "moe_sp"):
        out["strata"][pk] = _run_stratified(pk)

    print(f"  [Confirm 4] Done unseen layout {seed} (B14: Single={out['reg2']['B14_C104']['Rule_Single_378']['outage_pct']:.3f}%, MoE_Sp={np.mean([x['outage_pct'] for x in out['reg2']['B14_C104']['MoE_Sparse_Bell']]):.3f}%)", flush=True)
    return out


def _eval_dynamic_layout(args):
    seed, cfg_pkg = args
    torch.set_num_threads(1)
    ext_slack = cfg_pkg["ext_slack"]
    fc = cfg_pkg["fc"]
    ckpt_dir = Path(cfg_pkg["ckpt_dir"])
    bell_H = int(fc["bellman_H"])
    mkw = dict(dual_struct=fc["dual_struct"], stage_mode=fc["stage_mode"])
    tau_c, tau_d = float(fc["tau_coord"]), float(fc["tau_dual"])
    best_g = float(fc["best_dyn_gamma_slot"])

    etas, bts, m_moe = [], [], []
    for f in range(4):
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        etas.append({"mode": "group_cal", "cal": cal})
        bts.append(LocalBellmanTable.from_dict(json.loads((ckpt_dir / f"fold{f}_bellman_h{bell_H}.json").read_text(encoding="utf-8"))["B14_C104"]))
        m_moe.append(_rebuild("moe", mkw, torch.load(ckpt_dir / f"fold{f}_moe_sparse.pt", map_location="cpu", weights_only=True)))

    steps = precompute_steps_v11(block(seed, Config(block=200, hetero_latent=True, ext_slack=ext_slack, switch_slot=90, guard_switch_slot=140)))
    cl = [{} for _ in range(len(steps))]
    out = {"seed": seed, "runs": {}}
    for tag, gm, dm in [
        ("Stationary", 1.00, "per_slot"),
        ("PerSlot", best_g, "per_slot"),
        ("PerReceipt", 0.90, "per_receipt"),
    ]:
        r_ru = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode="ack1", gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104, steady_start=40, act_cache=cl)
        out["runs"][f"Rule_{tag}"] = {k: r_ru[k] for k in ("per_slot_outage", "per_slot_bits", "per_slot_ok", "per_slot_sent")}
        m_folds = [
            run_neural_v11(m_moe[f], etas[f], steps, stage_mode=fc["stage_mode"], lam_ctrl=0.0, bellman=bts[f], rcpt_mode="ack1", gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, steady_start=40, act_cache=cl)
            for f in range(4)
        ]
        out["runs"][f"MoE_{tag}"] = {
            k: np.mean([x[k] for x in m_folds], axis=0).tolist()
            for k in ("per_slot_outage", "per_slot_bits", "per_slot_ok", "per_slot_sent")
        }
    print(f"  [Confirm Dyn] Done unseen dynamic layout {seed}", flush=True)
    return out


def main():
    t0 = time.time()
    res_dir = ROOT_V11 / "results"
    ckpt_dir = res_dir / "checkpoints_v11_frozen"
    s1 = json.loads((res_dir / "step1_protocol_and_baselines.json").read_text(encoding="utf-8"))
    s2 = json.loads((res_dir / "step2_final_gates_v11.json").read_text(encoding="utf-8"))
    s3 = json.loads((res_dir / "step3_ablations_and_frozen_manifest.json").read_text(encoding="utf-8"))
    fc = s3["frozen_config"]

    # Dev-frozen stratification cutoffs strictly from dev_causal_train_v11.npz!
    tr_raw = np.load(res_dir / "dev_causal_train_v11.npz")
    i_ext_tr = tr_raw["I_tot"]  # approximate share using contributors sum / (1+I_tot) vs I_tot
    ish_tr = np.expm1(tr_raw["gx"][:, 1]) / (1.0 + np.expm1(tr_raw["gx"][:, 1]))
    top2_tr = np.sort(tr_raw["contributors"], axis=1)[:, -2:].sum(axis=1) / (tr_raw["I_tot"] + EPS)
    rho_tr = tr_raw["rho"]
    strata_cuts = {
        "ishare": np.quantile(ish_tr, [1/3, 2/3]).tolist(),
        "conc": np.quantile(top2_tr, [1/3, 2/3]).tolist(),
        "rho": np.quantile(rho_tr, [1/3, 2/3]).tolist(),
    }

    cfg_pkg = {
        "ext_slack": float(fc["ext_slack"]),
        "fc": fc,
        "tuned_dc": float(s1["tuned_dual_params"]["dual_d_coeff"]),
        "tuned_ir": float(s1["tuned_dual_params"]["dual_i2_ratio"]),
        "ckpt_dir": str(ckpt_dir),
        "strata_cuts": strata_cuts,
    }

    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    primary_seeds = list(range(900000, 900032))   # 32 BRAND-NEW UNSEEN CONFIRMATION LAYOUTS!
    dyn_seeds = list(range(920000, 920016))       # 16 BRAND-NEW UNSEEN DYNAMIC LAYOUTS!

    print(f"[Step 4] Launching FROZEN confirmation on {len(primary_seeds)} unseen layouts (900000..900031) + {len(dyn_seeds)} unseen dynamic layouts (920000..920015) on {workers} workers...", flush=True)
    with mp.Pool(workers) as pool:
        prim_rows = pool.map(_eval_primary_layout, [(s, cfg_pkg) for s in primary_seeds])
        dyn_rows = pool.map(_eval_dynamic_layout, [(s, cfg_pkg) for s in dyn_seeds])

    # =========================================================================
    # Aggregate & Compute Rigorous Paired Statistics (with Holm Family-Wise Correction!)
    # =========================================================================
    def _mean_4fold_metric(rows_list, accessor, key="outage_pct"):
        """Return (32,) per-layout 4-fold mean AND scalar fold-to-fold SD."""
        mat = np.array([[accessor(r)[f][key] for f in range(4)] for r in rows_list], dtype=np.float64)  # (32, 4)
        lay_mean = mat.mean(axis=1)
        fold_means = mat.mean(axis=0)
        return lay_mean, float(fold_means.std(ddof=1)), mat

    raw_npz = {"primary_seeds": np.array(primary_seeds), "dyn_seeds": np.array(dyn_seeds)}
    loc_out = np.array([r["local_opt"]["outage_pct"] for r in prim_rows])
    raw_npz["out_Local_Opt"] = loc_out

    # 1. Regime I Matched-Realized-Bits Analysis
    reg1_curves = {}
    for rname in ("Rule_Single_1b", "Rule_Adapt_1b", "Rule_TunedDual_1b"):
        pts = []
        for idx, thr in enumerate(OPP_GRID):
            sub = [r["reg1"][rname][idx] for r in prim_rows]
            pts.append({
                "param": thr,
                "bits": float(np.mean([x["bits"] for x in sub])),
                "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
                "p5_se": float(np.mean([x["p5_se"] for x in sub])),
                "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
                "rescued_32": float(np.sum([x["rescued"] for x in sub])),
                "new_out_pct": float(np.mean([x["new_out_pct"] for x in sub])),
                "byst_slot_p90_mean": float(np.mean([x["byst_slot_p90"] for x in sub])),
                "byst_over_1pct": int(sum(x["byst_slot_p90"] > 1.0 for x in sub)),
            })
        reg1_curves[rname] = pts

    for mname in ("MoE_Sparse", "MoE_Full", "Dense_Param", "Dense_Compute", "Logistic"):
        pts = []
        for idx, lam in enumerate(LAM_GRID):
            o_l, o_sd, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "outage_pct")
            b_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "bits")
            ok_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "ok_pct")
            m_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "active_macs_feas")
            r_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "rescued")
            by_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, mn=mname, i=idx: r["reg1"][mn][i], "byst_slot_p90")
            pts.append({
                "param": lam, "bits": float(b_l.mean()), "outage_pct": float(o_l.mean()), "fold_sd": o_sd,
                "ok_pct": float(ok_l.mean()), "active_macs_feas": float(m_l.mean()),
                "rescued_32": float(r_l.sum()), "byst_slot_p90_mean": float(by_l.mean()),
                "byst_over_1pct": int(np.sum(by_l > 1.0)),
            })
        reg1_curves[mname] = pts

    # Per-layout interpolated matched-bits paired comparisons at b in {5.5, 8.0, 10.5} bits!
    def _per_layout_interp(r_dict, name, target_b):
        if name.startswith("Rule_"):
            pts = sorted(r_dict["reg1"][name], key=lambda x: x["bits"])
            xs = [p["bits"] for p in pts]; ys = [p["outage_pct"] for p in pts]
            return float(np.interp(target_b, xs, ys))
        else:
            # Average the 4 folds at each lambda first, then interpolate monotonically on realized bits
            xs, ys = [], []
            for idx in range(len(LAM_GRID)):
                xs.append(float(np.mean([r_dict["reg1"][name][idx][f]["bits"] for f in range(4)])))
                ys.append(float(np.mean([r_dict["reg1"][name][idx][f]["outage_pct"] for f in range(4)])))
            order = np.argsort(xs)
            return float(np.interp(target_b, np.array(xs)[order], np.array(ys)[order]))

    reg1_matched_tests = {}
    for tb in (5.5, 8.0, 10.5):
        moe_v = np.array([_per_layout_interp(r, "MoE_Sparse", tb) for r in prim_rows])
        raw_npz[f"reg1_b{tb}_MoE_Sparse"] = moe_v
        t_grp = {}
        comps = ["Rule_Adapt_1b", "Rule_TunedDual_1b", "Rule_Single_1b", "MoE_Full", "Dense_Compute", "Dense_Param", "Logistic"]
        pvals = []
        for comp in comps:
            cv = np.array([_per_layout_interp(r, comp, tb) for r in prim_rows])
            raw_npz[f"reg1_b{tb}_{comp}"] = cv
            st = paired_stats(moe_v - cv)
            t_grp[comp] = {"moe_out": float(moe_v.mean()), "comp_out": float(cv.mean()), **st}
            pvals.append(st["p_perm"])
        padj = holm_adjust(pvals)
        for comp, pa in zip(comps, padj):
            t_grp[comp]["p_holm"] = pa
        reg1_matched_tests[f"bits_{tb}"] = t_grp

    # 2. Regime II Per-TRP Token Bucket Summary (Using Pre-Committed Dev BestRule from Step 2!)
    dev_precommitted_best_rule = {bk: s2["gate1_regime2_summary"][bk]["best_rule"] for bk in s2["gate1_regime2_summary"]}
    reg2_summary = {}
    fam_reg2_p = []
    fam_reg2_keys = []
    for bk in ("B8_C104", "B14_C104", "B20_C104", "B26_C104", "B14_C52", "B20_C52", "B14_C208"):
        reg2_summary[bk] = {"precommitted_rule": dev_precommitted_best_rule[bk], "methods": {}, "tests": {}}
        for rtag in ("Rule_Single_378", "Rule_Single_010", "Rule_Adapt_378", "Rule_Adapt_010", "Rule_Tuned_010", "Rule_Res2_378", "Rule_Res2_010"):
            sub = [r["reg2"][bk][rtag] for r in prim_rows]
            ov = np.array([x["outage_pct"] for x in sub])
            raw_npz[f"reg2_{bk}_{rtag}"] = ov
            reg2_summary[bk]["methods"][rtag] = {
                "outage_pct": float(ov.mean()),
                "bits": float(np.mean([x["bits"] for x in sub])),
                "rescued_32": float(np.sum([x["rescued"] for x in sub])),
                "new_out_pct": float(np.mean([x["new_out_pct"] for x in sub])),
                "joint_prot_pct": float(np.mean([x["joint_prot_pct"] for x in sub])),
                "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
                "byst_slot_p90_mean": float(np.mean([x["byst_slot_p90"] for x in sub])),
                "byst_vis_p90_mean": float(np.mean([x["byst_vis_p90"] for x in sub])),
                "byst_invis_p90_mean": float(np.mean([x["byst_invis_p90"] for x in sub])),
                "byst_over_1pct": int(sum(x["byst_slot_p90"] > 1.0 for x in sub)),
            }

        m_list_k = ["MoE_Sparse_Bell", "MoE_Full_Bell"] + (["MoE_Greedy0"] if bk.endswith("C104") else [])
        for mk_name in m_list_k:
            o_l, o_sd, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "outage_pct")
            b_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "bits")
            ok_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "ok_pct")
            r_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "rescued")
            p5_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "p5_se")
            no_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "new_out_pct")
            jp_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "joint_prot_pct")
            mf_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "active_macs_feas")
            ma_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "active_macs_all")
            by_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "byst_slot_p90")
            bv_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "byst_vis_p90")
            bi_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "byst_invis_p90")
            bp_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "byst_pool_p90")
            do_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk, m=mk_name: r["reg2"][b][m], "donor_pool_p90")
            raw_npz[f"reg2_{bk}_{mk_name}"] = o_l
            raw_npz[f"reg2_{bk}_{mk_name}_ok"] = ok_l
            raw_npz[f"reg2_{bk}_{mk_name}_byst"] = by_l
            reg2_summary[bk]["methods"][mk_name] = {
                "outage_pct": float(o_l.mean()), "fold_sd": o_sd, "p5_se": float(p5_l.mean()),
                "bits": float(b_l.mean()), "rescued_32": float(r_l.sum()), "ok_pct": float(ok_l.mean()),
                "new_out_pct": float(no_l.mean()), "worst_lay_new_out_pct": float(no_l.max()),
                "joint_prot_pct": float(jp_l.mean()),
                "active_macs_feas": float(mf_l.mean()), "active_macs_all": float(ma_l.mean()),
                "byst_slot_p90_mean": float(by_l.mean()), "byst_slot_p90_max": float(by_l.max()),
                "byst_vis_p90_mean": float(bv_l.mean()), "byst_invis_p90_mean": float(bi_l.mean()),
                "byst_pool_p90_mean": float(bp_l.mean()), "donor_pool_p90_mean": float(do_l.mean()),
                "byst_over_1pct": int(np.sum(by_l > 1.0)),
            }

        moe_v = raw_npz[f"reg2_{bk}_MoE_Sparse_Bell"]
        pre_r = dev_precommitted_best_rule[bk]
        st_pre = paired_stats(moe_v - raw_npz[f"reg2_{bk}_{pre_r}"])
        reg2_summary[bk]["tests"]["vs_precommitted_rule"] = st_pre
        fam_reg2_p.append(st_pre["p_perm"]); fam_reg2_keys.append(bk)
        reg2_summary[bk]["tests"]["vs_MoE_Full"] = paired_stats(moe_v - raw_npz[f"reg2_{bk}_MoE_Full_Bell"])
        if bk.endswith("C104"):
            reg2_summary[bk]["tests"]["vs_MoE_Greedy0"] = paired_stats(moe_v - raw_npz[f"reg2_{bk}_MoE_Greedy0"])

    for bk, pa in zip(fam_reg2_keys, holm_adjust(fam_reg2_p)):
        reg2_summary[bk]["tests"]["vs_precommitted_rule"]["p_holm"] = pa

    # 3. Full B14_C104 Component / FL / Dual / Receipt Ablation Family with Holm Correction!
    b14_abl_summary = {}
    moe_b14 = raw_npz["reg2_B14_C104_MoE_Sparse_Bell"]
    moe_b14_ok = raw_npz["reg2_B14_C104_MoE_Sparse_Bell_ok"]
    abl_names = ["Dense_Param", "Dense_Compute", "Logistic", "FL_LocalPriv", "FL_StdFedAvg", "FL_NeuralFedPer", "Dual_IndepProd", "Dual_Direct", "Rcpt_None0", "Rcpt_Ack1_Fix3", "Rcpt_Status2", "Rcpt_Quality2"]
    abl_pvals = []
    for aname in abl_names:
        o_l, o_sd, _ = _mean_4fold_metric(prim_rows, lambda r, a=aname: r["b14_abl"][a], "outage_pct")
        b_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, a=aname: r["b14_abl"][a], "bits")
        ok_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, a=aname: r["b14_abl"][a], "ok_pct")
        mf_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, a=aname: r["b14_abl"][a], "active_macs_feas")
        r_l, _, _ = _mean_4fold_metric(prim_rows, lambda r, a=aname: r["b14_abl"][a], "rescued")
        raw_npz[f"b14_abl_{aname}"] = o_l
        st_out = paired_stats(moe_b14 - o_l)
        st_ok = paired_stats(moe_b14_ok - ok_l)
        abl_pvals.append(st_out["p_perm"])
        b14_abl_summary[aname] = {
            "outage_pct": float(o_l.mean()), "fold_sd": o_sd, "bits": float(b_l.mean()),
            "rescued_32": float(r_l.sum()), "ok_pct": float(ok_l.mean()), "active_macs_feas": float(mf_l.mean()),
            "moe_minus_x_out": st_out, "moe_minus_x_ok": st_ok,
        }
    for aname, pa in zip(abl_names, holm_adjust(abl_pvals)):
        b14_abl_summary[aname]["moe_minus_x_out"]["p_holm"] = pa

    # 4. Burst Stress Summary
    burst_summary = {}
    for bk in ("B14_C104", "B20_C104"):
        pre_br = s2["gate1_burst_summary"][bk]["best_rule"]
        o_m, o_sd, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk: r["burst"][b]["MoE_Sparse_Bell"], "outage_pct")
        b_m, _, _ = _mean_4fold_metric(prim_rows, lambda r, b=bk: r["burst"][b]["MoE_Sparse_Bell"], "bits")
        o_r = np.array([r["burst"][bk][pre_br]["outage_pct"] for r in prim_rows])
        raw_npz[f"burst_{bk}_MoE"] = o_m
        raw_npz[f"burst_{bk}_{pre_br}"] = o_r
        burst_summary[bk] = {
            "precommitted_rule": pre_br,
            "rule_out": float(o_r.mean()),
            "rule_bits": float(np.mean([r["burst"][bk][pre_br]["bits"] for r in prim_rows])),
            "moe_out": float(o_m.mean()), "moe_fold_sd": o_sd, "moe_bits": float(b_m.mean()),
            "test_vs_rule": paired_stats(o_m - o_r),
        }

    # 5. Stratified Applicability Summary
    strata_summary = {}
    for sk in ("ishare_low", "ishare_mid", "ishare_hi", "conc_low", "conc_mid", "conc_hi", "rho_low", "rho_mid", "rho_hi", "low_interf_weak"):
        strata_summary[sk] = {}
        for pk in ("local", "rule_s", "rule_r2", "moe_sp"):
            n_tot = sum(r["strata"][pk][sk][0] for r in prim_rows)
            n_out = sum(r["strata"][pk][sk][1] for r in prim_rows)
            n_res = sum(r["strata"][pk][sk][2] for r in prim_rows)
            strata_summary[sk][pk] = {"n": n_tot, "outage_pct": 100.0 * n_out / max(1, n_tot), "rescued": n_res}

    # 6. Unseen 16-Layout Dynamic Two-Shock Confirmation
    dyn_summary = {}
    for tag in ("Rule_Stationary", "Rule_PerSlot", "Rule_PerReceipt", "MoE_Stationary", "MoE_PerSlot", "MoE_PerReceipt"):
        pack = {
            "per_layout_slot_out": [r["runs"][tag]["per_slot_outage"] for r in dyn_rows],
            "per_layout_slot_bits": [r["runs"][tag]["per_slot_bits"] for r in dyn_rows],
            "per_layout_slot_ok": [r["runs"][tag]["per_slot_ok"] for r in dyn_rows],
            "per_layout_slot_sent": [r["runs"][tag]["per_slot_sent"] for r in dyn_rows],
        }
        dyn_summary[tag] = analyze_two_shock_dynamics(pack, 90, 140)
    # Paired dynamic shock tests: MoE_PerSlot vs MoE_Stationary & vs MoE_PerReceipt & vs Rule_PerSlot
    dyn_tests = {}
    for skey in ("shock1_congestion", "shock2_guard"):
        ms = np.array(dyn_summary["MoE_PerSlot"][skey]["per_layout_post25_out"])
        dyn_tests[f"{skey}_PerSlot_vs_Stat"] = paired_stats(ms - np.array(dyn_summary["MoE_Stationary"][skey]["per_layout_post25_out"]))
        dyn_tests[f"{skey}_PerSlot_vs_PerRcpt"] = paired_stats(ms - np.array(dyn_summary["MoE_PerReceipt"][skey]["per_layout_post25_out"]))
        dyn_tests[f"{skey}_MoE_vs_Rule"] = paired_stats(ms - np.array(dyn_summary["Rule_PerSlot"][skey]["per_layout_post25_out"]))

    np.savez_compressed(res_dir / "confirm_raw_v11.npz", **raw_npz)
    final_json = {
        "version": "v11_wcl_budget_moe",
        "elapsed_sec": time.time() - t0,
        "n_confirm_primary": len(primary_seeds),
        "n_confirm_dynamic": len(dyn_seeds),
        "frozen_config": fc,
        "local_opt_outage_pct": float(loc_out.mean()),
        "total_steady_active_ue_slots": int(sum(r["local_opt"]["active"] for r in prim_rows)),
        "total_steady_base_fail": int(sum(r["local_opt"]["base_fail"] for r in prim_rows)),
        "reg1_curves": reg1_curves,
        "reg1_matched_bits_tests": reg1_matched_tests,
        "reg2_summary": reg2_summary,
        "b14_ablations": b14_abl_summary,
        "burst_summary": burst_summary,
        "strata_cuts_dev": strata_cuts,
        "strata_summary": strata_summary,
        "dynamic_summary": dyn_summary,
        "dynamic_tests": dyn_tests,
    }
    out_p = res_dir / "confirmation_results_v11.json"
    out_p.write_text(json.dumps(final_json, indent=2), encoding="utf-8")

    # Clean executive printout
    print("\n" + "=" * 92)
    print(f"V11 FROZEN 32-LAYOUT UNSEEN CONFIRMATION (900000..900031, {final_json['total_steady_active_ue_slots']} steady UE-slots)")
    print(f"Local_Opt (0 bit): Outage = {loc_out.mean():.4f}% | BaseFail = {final_json['total_steady_base_fail']}")
    print("=" * 92)
    print("\n--- EXP 4A: REGIME I MATCHED REALIZED BITS (32 unseen layouts, Holm-adjusted) ---")
    for tb in (5.5, 8.0, 10.5):
        print(f"  [Realized = {tb:.1f} bit/TRP/slot]")
        for comp, st in reg1_matched_tests[f"bits_{tb}"].items():
            print(f"    MoE_Sparse ({st['moe_out']:.4f}%) vs {comp:<18} ({st['comp_out']:.4f}%): diff={st['mean']:+.4f} [{st['ci95'][0]:+.4f},{st['ci95'][1]:+.4f}] p_holm={st['p_holm']:.5f} ({st['wins_neg']}/32 wins)")

    print("\n--- EXP 4B: REGIME II PER-TRP TOKEN BUCKET (32 unseen layouts, pre-committed dev rule) ---")
    for bk, d in reg2_summary.items():
        pr = d["precommitted_rule"]
        ms = d["methods"]["MoE_Sparse_Bell"]
        mf = d["methods"]["MoE_Full_Bell"]
        rm = d["methods"][pr]
        t_r = d["tests"]["vs_precommitted_rule"]
        t_f = d["tests"]["vs_MoE_Full"]
        print(
            f"  {bk:<8} | PreRule={pr:<15} {rm['outage_pct']:.4f}% ({rm['bits']:.2f}b) | "
            f"MoE_Sp={ms['outage_pct']:.4f}%±{ms['fold_sd']:.4f} ({ms['bits']:.2f}b, {ms['active_macs_feas']:.0f} MACs) | "
            f"vsRule={t_r['mean']:+.4f} [{t_r['ci95'][0]:+.4f},{t_r['ci95'][1]:+.4f}] p_holm={t_r['p_holm']:.5f} | "
            f"vsFull={t_f['mean']:+.4f}"
        )

    print("\n--- EXP 4B-ABL: B14_C104 COMPONENT / FL / DUAL / RECEIPT ABLATIONS (32 unseen layouts) ---")
    m14 = reg2_summary["B14_C104"]["methods"]["MoE_Sparse_Bell"]
    print(f"  {'MoE_Sparse_Bell':<18} | out={m14['outage_pct']:.4f}%±{m14['fold_sd']:.4f} | bits={m14['bits']:.2f} | ok={m14['ok_pct']:.2f}% | MACs={m14['active_macs_feas']:.0f} | bystP90={m14['byst_slot_p90_mean']:.3f}% ({m14['byst_over_1pct']}/32 >1%)")
    for aname, d in b14_abl_summary.items():
        st = d["moe_minus_x_out"]
        print(f"  {aname:<18} | out={d['outage_pct']:.4f}%±{d['fold_sd']:.4f} | bits={d['bits']:.2f} | ok={d['ok_pct']:.2f}% | MACs={d['active_macs_feas']:.0f} | MoE-X={st['mean']:+.4f} [{st['ci95'][0]:+.4f},{st['ci95'][1]:+.4f}] p_holm={st['p_holm']:.5f}")

    print("\n--- EXP 4D: UNSEEN 16-LAYOUT TWO-SHOCK DYNAMIC CONFIRMATION (920000..920015) ---")
    for tg in ("MoE_PerSlot", "MoE_PerReceipt", "MoE_Stationary", "Rule_PerSlot"):
        s1d, s2d = dyn_summary[tg]["shock1_congestion"], dyn_summary[tg]["shock2_guard"]
        print(f"  {tg:<16} | S1 post25={s1d['post25_out_pct']:.4f}% (rec {s1d['recovered_layouts']}/16) | S2 post25={s2d['post25_out_pct']:.4f}% (rec {s2d['recovered_layouts']}/16)")

    print(f"\nSaved complete confirmation results to {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
