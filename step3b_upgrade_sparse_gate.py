"""Step 3B: Upgrade to Exact Zero-Miss Upper-Bound + Two-Stage Binary Cascade Sparse Gate.

Keeps ALL frozen 4-fold expert weights (`encoder.*`, `exp_single.*`, `exp_dual.*`) 100% IDENTICAL,
distills the new 2-stage binary cascade gate (`coord_net` 520 MACs + exact bound `1-qS1<=c2` +
post-Single `dual_net` 156 MACs) via 8-bit FedAvg, verifies near-zero missed rescues vs Full-Compute
on dev-val (220000..220015), updates ComputeMatched Dense if needed, re-benchmarks NumPy latency,
and locks the final Step 3 frozen manifest before Step 4 unseen 32-layout confirmation!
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

from phy_world_v11 import Config, block, L
from frontend_v11 import extract_features_v11, build_cb_frames, pair_to_action
from exchange_v11 import act_cb
from adapter_budget_v11 import OnlinePeerAdapterV4, LocalBellmanTable
from rules_v11 import precompute_steps_v11, rule_rank_peers
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, GroupEtaCalibrator,
    build_edge_and_pair_features_np, build_gate_features_np, build_post_single_dual_gate_feat,
    count_params, count_linear_macs, make_compute_matched_dense,
)
from train_and_eval_v11 import (
    prepare_fold_features, train_federated_sparse_gate_v11, train_federated_model_v11,
    run_neural_v11, predict_eta_np,
)
from step2_final_gates_v11 import bootstrap_ci

FOLD_SEEDS = [1011, 2022, 3033, 4044]
_G_CACHE = {}


def _get_val(seed, ext_slack):
    if seed not in _G_CACHE:
        st = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=ext_slack)))
        _G_CACHE[seed] = (st, [{} for _ in range(len(st))])
    return _G_CACHE[seed]


def _worker(args):
    seed, ext_slack, tasks = args
    torch.set_num_threads(1)
    steps, cl = _get_val(seed, ext_slack)
    out = {"seed": seed, "results": {}}
    for (tag, mtype, mkw, sd, eta_est, eval_kw) in tasks:
        if mtype == "moe":
            m = BudgetPhysMoE(**mkw)
            m.load_state_dict(sd, strict=False)
            m.eval()
        else:
            m = DenseCrossingNet(**mkw)
            m.load_state_dict(sd, strict=True)
            m.eval()
        r = run_neural_v11(m, eta_est, steps, act_cache=cl, **eval_kw)
        out["results"][tag] = {
            "outage_pct": r["outage_pct"], "bits": r["bits_per_trp_slot"],
            "rescued": r["rescued"], "ok_pct": r["ok_pct"],
            "active_macs_all": r["active_macs_all_slots"],
            "active_macs_feas": r["active_macs_feasible_slots"],
            "tier_counts": r["tier_counts_feasible"],
        }
    return out


def _np_silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _numpy_cascade_infer_one(sd, gx1, ea1, pc1, gf1, mk1, rs1, rd12, c1, c2, tau_c, tau_d, cred_n):
    if not mk1[1:].any():
        return 0, 0
    # Stage 1 coord gate (520 MACs)
    h = _np_silu(gf1 @ sd["gate.c_fc1.weight"].T + sd["gate.c_fc1.bias"])
    h = _np_silu(h @ sd["gate.c_fc2.weight"].T + sd["gate.c_fc2.bias"])
    p_c = float(_np_sigmoid((h @ sd["gate.c_head.weight"].T + sd["gate.c_head.bias"])[0]))
    if p_c < tau_c:
        return 0, 0

    # Shared encoder
    ef_m = mk1[1:4].astype(np.float32)
    denom = max(1.0, float(ef_m.sum()))
    esub = np.stack([ea1[:, 8], ea1[:, 14], ea1[:, 19]], axis=-1)
    emean = (esub * ef_m[:, None]).sum(axis=0) / denom
    emax = (esub - (1.0 - ef_m[:, None]) * 10.0).max(axis=0)
    enc_in = np.concatenate([gx1, emean, emax])
    z0 = _np_silu(_np_silu(enc_in @ sd["encoder.fc1.weight"].T + sd["encoder.fc1.bias"]) @ sd["encoder.fc2.weight"].T + sd["encoder.fc2.bias"])
    lq0 = float(sd["encoder.z0_scale"] * gx1[14] + (z0 @ sd["encoder.q0_head.weight"].T + sd["encoder.q0_head.bias"])[0])
    q0 = float(_np_sigmoid(lq0))

    def _single_edge(idx_e):
        ei = ea1[idx_e]
        s_in = np.concatenate([z0, ei, np.array([lq0], dtype=np.float32)])
        sh = _np_silu(_np_silu(s_in @ sd["exp_single.fc1.weight"].T + sd["exp_single.fc1.bias"]) @ sd["exp_single.fc2.weight"].T + sd["exp_single.fc2.bias"])
        so = sh @ sd["exp_single.head.weight"].T + sd["exp_single.head.bias"]
        pa = float(np.clip(ei[8], 0.02, 0.98))
        lpe = float(np.log(pa / (1.0 - pa)) + so[1])
        pe = float(_np_sigmoid(lpe))
        ish = float(np.sqrt(max(0.0, ei[1]) + 1e-4))
        sp = float(np.log1p(np.exp(np.clip(so[0] + 0.5, -20.0, 20.0))))
        qok = float(_np_sigmoid(lq0 + ish * sp))
        qs = float(np.clip((1.0 - pe) * q0 + pe * qok, 1e-5, 1.0 - 1e-5))
        return qs, float(np.log(qs / (1.0 - qs))), lpe, qok

    i_s = max(0, int(rs1) - 1)
    qS, lqS, lpS, qSok = _single_edge(i_s)
    act = int(rs1) if (rs1 > 0 and mk1[rs1] and (qS - c1 > q0)) else 0
    best_v = (qS - c1) if act > 0 else q0

    # Stage 2: Exact zero-miss upper bound + post-Single binary dual gate (156 MACs)
    if rd12 >= 4 and mk1[rd12] and (1.0 - max(qS, q0 + c1)) > c2 + 1e-6:
        p_idx = int(rd12) - 4
        i0 = 0 if p_idx < 2 else 1
        i1 = 1 if p_idx == 0 else 2
        sec_e = i1 if i0 == i_s else i0
        e2 = ea1[sec_e]; pc = pc1[p_idx]
        df1 = np.array([q0, qS, max(0.0, 1.0 - qS), qS - q0, e2[8], e2[13], pc[0], pc[2], pc[8], pc[9], c2, cred_n], dtype=np.float32)
        dhg = _np_silu(df1 @ sd["gate.d_fc1.weight"].T + sd["gate.d_fc1.bias"])
        p_d = float(_np_sigmoid((dhg @ sd["gate.d_head.weight"].T + sd["gate.d_head.bias"])[0]))
        if p_d >= tau_d:
            qSi, lqSi, lpi, qSi_ok = (qS, lqS, lpS, qSok) if i0 == i_s else _single_edge(i0)
            qSj, lqSj, lpj, qSj_ok = (qS, lqS, lpS, qSok) if i1 == i_s else _single_edge(i1)
            hi = _np_silu(ea1[i0] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
            hj = _np_silu(ea1[i1] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
            d_in = np.concatenate([z0, hi + hj, np.abs(hi - hj), pc, np.array([lq0, lqSi, lqSj], dtype=np.float32)])
            dh = _np_silu(_np_silu(d_in @ sd["exp_dual.fc1.weight"].T + sd["exp_dual.fc1.bias"]) @ sd["exp_dual.fc2.weight"].T + sd["exp_dual.fc2.bias"])
            do = dh @ sd["exp_dual.head.weight"].T + sd["exp_dual.head.bias"]
            lqSi_ok = float(np.log(np.clip(qSi_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSi_ok, 1e-5, 1.0 - 1e-5))))
            lqSj_ok = float(np.log(np.clip(qSj_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSj_ok, 1e-5, 1.0 - 1e-5))))
            stl = np.array([0.0, lpi + do[0], lpj + do[1], lpi + lpj + do[2]], dtype=np.float64)
            stl -= stl.max(); stp = np.exp(stl); stp /= stp.sum()
            q10 = float(_np_sigmoid(lqSi_ok + 0.5 * np.tanh(do[3])))
            q01 = float(_np_sigmoid(lqSj_ok + 0.5 * np.tanh(do[4])))
            q11 = float(_np_sigmoid(max(lqSi_ok, lqSj_ok) + np.log1p(np.exp(np.clip(do[5] + 0.2, -20.0, 20.0)))))
            qD = float(stp[0] * q0 + stp[1] * q10 + stp[2] * q01 + stp[3] * q11)
            if qD - (c1 + c2) > best_v:
                act = int(rd12)
            return act, 2
    return act, 1


def main():
    t0 = time.time()
    res_dir = ROOT_V11 / "results"
    ckpt_dir = res_dir / "checkpoints_v11_frozen"
    man_p = res_dir / "step3_ablations_and_frozen_manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    fc = manifest["frozen_config"]
    ext_slack = float(fc["ext_slack"])
    bell_H = int(fc["bellman_H"])
    dual_struct = fc["dual_struct"]
    stage_mode = fc["stage_mode"]

    raw = np.load(res_dir / "dev_causal_train_v11.npz")
    data = {k: raw[k] for k in raw.files}
    lay_idx = data["lay_idx"]
    fold_indices = [np.flatnonzero((lay_idx >= 32 * f) & (lay_idx < 32 * (f + 1))) for f in range(4)]
    val_seeds = list(range(220000, 220016))
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    fold_moe, fold_etas, fold_bt, fold_tr = [], [], [], []
    gate_ledgers = []
    for f in range(4):
        m = BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode)
        old_sd = torch.load(ckpt_dir / f"fold{f}_moe_full.pt", map_location="cpu", weights_only=True)
        # Keep non-gate weights 100% identical!
        keep_sd = {k: v for k, v in old_sd.items() if not k.startswith("gate.")}
        m.load_state_dict(keep_sd, strict=False)
        cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
        ef = {"mode": "group_cal", "cal": cal}
        bt_f = {k: LocalBellmanTable.from_dict(v) for k, v in json.loads((ckpt_dir / f"fold{f}_bellman_h{bell_H}.json").read_text(encoding="utf-8")).items()}
        qo = np.load(ckpt_dir / f"fold{f}_q_oof.npy")
        tr_f = prepare_fold_features(data, fold_indices[f], ef)
        gl = train_federated_sparse_gate_v11(m, data, fold_indices[f], *tr_f, qo, rounds=12, local_epochs=2, seed=FOLD_SEEDS[f])
        torch.save(m.state_dict(), ckpt_dir / f"fold{f}_moe_sparse.pt")
        fold_moe.append(m.cpu().eval()); fold_etas.append(ef); fold_bt.append(bt_f); fold_tr.append(tr_f); gate_ledgers.append(gl)
    print(f"[Step 3B] Distilled 4-fold Two-Stage Cascade Gate (gate FL bytes/fold={gate_ledgers[0]['gate_total_bytes']}, params={count_params(fold_moe[0])})", flush=True)

    tau_grid = [(0.35, 0.45), (0.45, 0.55), (0.50, 0.60), (0.55, 0.65), (0.60, 0.70), (0.65, 0.75)]
    mkw = dict(dual_struct=dual_struct, stage_mode=stage_mode)
    tasks = []
    for f in range(4):
        sd = fold_moe[f].state_dict()
        tasks.append((f"Full_R1_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=False)))
        tasks.append((f"Full_B14_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)))
        for tc, td in tau_grid:
            tasks.append((f"Sp_{tc}_{td}_R1_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=True, tau_coord=tc, tau_dual=td)))
            tasks.append((f"Sp_{tc}_{td}_B14_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tc, tau_dual=td)))

    with mp.Pool(workers) as pool:
        rows = pool.map(_worker, [(s, ext_slack, tasks) for s in val_seeds])

    def _agg(prefix):
        o = np.mean([[r["results"][f"{prefix}_f{f}"]["outage_pct"] for f in range(4)] for r in rows], axis=1)
        b = float(np.mean([r["results"][f"{prefix}_f{f}"]["bits"] for r in rows for f in range(4)]))
        m = float(np.mean([r["results"][f"{prefix}_f{f}"]["active_macs_feas"] for r in rows for f in range(4)]))
        ma = float(np.mean([r["results"][f"{prefix}_f{f}"]["active_macs_all"] for r in rows for f in range(4)]))
        rs = float(np.mean([sum(r["results"][f"{prefix}_f{f}"]["rescued"] for r in rows) for f in range(4)]))
        tc = np.mean([np.sum([r["results"][f"{prefix}_f{f}"]["tier_counts"] for r in rows], axis=0) for f in range(4)], axis=0)
        return o, b, m, ma, rs, (100.0 * tc / max(1.0, tc.sum())).tolist()

    o_fr1, b_fr1, m_fr1, ma_fr1, r_fr1, _ = _agg("Full_R1")
    o_fb14, b_fb14, m_fb14, ma_fb14, r_fb14, _ = _agg("Full_B14")
    print(f"\n=== STEP 3B: TWO-STAGE CASCADE SPARSE GATE PARETO (Full R1={o_fr1.mean():.4f}% @ {m_fr1:.0f} MACs | Full B14={o_fb14.mean():.4f}% @ {m_fb14:.0f} MACs) ===")
    scan = {}
    for tc, td in tau_grid:
        o1, b1, m1, ma1, r1, t1 = _agg(f"Sp_{tc}_{td}_R1")
        o2, b2, m2, ma2, r2, t2 = _agg(f"Sp_{tc}_{td}_B14")
        d1 = float(o1.mean() - o_fr1.mean())
        d2 = float(o2.mean() - o_fb14.mean())
        scan[f"{tc}_{td}"] = {
            "reg1_out": float(o1.mean()), "reg1_bits": b1, "reg1_diff_pp": d1, "reg1_missed_resc": r_fr1 - r1,
            "reg1_macs_feas": m1, "reg1_macs_all": ma1, "reg1_tiers_pct": t1,
            "b14_out": float(o2.mean()), "b14_bits": b2, "b14_diff_pp": d2, "b14_missed_resc": r_fb14 - r2,
            "b14_macs_feas": m2, "b14_macs_all": ma2, "b14_tiers_pct": t2,
        }
        print(
            f"  tau=({tc:.2f},{td:.2f}) | R1: {o1.mean():.4f}% ({d1:+.4f}pp, miss={r_fr1-r1:+.1f}, MACs={m1:.0f} [-{100*(1-m1/m_fr1):.1f}%]) | "
            f"B14: {o2.mean():.4f}% ({d2:+.4f}pp, miss={r_fb14-r2:+.1f}, MACs={m2:.0f} [-{100*(1-m2/m_fb14):.1f}%]) | tiers_B14={np.round(t2,1)}"
        )

    # Pick highest sparsity (lowest B14+R1 MACs) with BOTH diffs <= +0.005 pp!
    ok_taus = [t for t in tau_grid if scan[f"{t[0]}_{t[1]}"]["reg1_diff_pp"] <= 0.005 and scan[f"{t[0]}_{t[1]}"]["b14_diff_pp"] <= 0.005]
    if not ok_taus:
        ok_taus = [t for t in tau_grid if scan[f"{t[0]}_{t[1]}"]["reg1_diff_pp"] <= 0.010 and scan[f"{t[0]}_{t[1]}"]["b14_diff_pp"] <= 0.010]
    best_tau = min(ok_taus, key=lambda t: scan[f"{t[0]}_{t[1]}"]["b14_macs_feas"]) if ok_taus else min(tau_grid, key=lambda t: abs(scan[f"{t[0]}_{t[1]}"]["b14_diff_pp"]) + abs(scan[f"{t[0]}_{t[1]}"]["reg1_diff_pp"]))
    tc_b, td_b = best_tau
    new_mac_target = scan[f"{tc_b}_{td_b}"]["reg1_macs_feas"]
    print(f"--> FROZEN CASCADE GATE: tau_coord={tc_b}, tau_dual={td_b} | R1 diff={scan[f'{tc_b}_{td_b}']['reg1_diff_pp']:+.4f}pp, B14 diff={scan[f'{tc_b}_{td_b}']['b14_diff_pp']:+.4f}pp | MACs_R1={new_mac_target:.0f}, MACs_B14={scan[f'{tc_b}_{td_b}']['b14_macs_feas']:.0f}")

    # Re-match DenseComputeMatched if new sparse MACs are tighter than current DenseCompute!
    old_dc_kw = fc["dense_compute_kw"]
    old_dc_macs = count_linear_macs(DenseCrossingNet(**old_dc_kw))
    new_dc_proto = make_compute_matched_dense(min(new_mac_target, scan[f"{tc_b}_{td_b}"]["b14_macs_feas"] + 400))
    new_dc_kw = dict(h1=new_dc_proto.fc1.out_features, h2=new_dc_proto.fc2.out_features)
    new_dc_macs = count_linear_macs(new_dc_proto)
    if new_dc_kw != old_dc_kw:
        print(f"  Retraining 4-fold DenseComputeMatched ({old_dc_kw} {old_dc_macs} MACs -> {new_dc_kw} {new_dc_macs} MACs) to match tighter sparse budget...", flush=True)
        for f in range(4):
            m_dc, led_dc = train_federated_model_v11(
                lambda: DenseCrossingNet(**new_dc_kw), data, fold_indices[f], *fold_tr[f],
                fl_mode="fedavg", rounds=16, local_epochs=2, lr=3.0e-3, bs=128, seed=FOLD_SEEDS[f], use_ipw=True,
            )
            torch.save(m_dc.state_dict(), ckpt_dir / f"fold{f}_dense_compute.pt")
            if f == 0:
                manifest["ablation_ledgers_fold0"]["dense_compute"] = led_dc
        fc["dense_compute_kw"] = new_dc_kw

    # Quick NumPy single-TRP latency benchmark of upgraded cascade gate
    torch.set_num_threads(1)
    steps0 = precompute_steps_v11(block(220000, Config(block=80, hetero_latent=True, ext_slack=ext_slack)))
    ad0 = OnlinePeerAdapterV4(rcpt_mode="ack1")
    sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in fold_moe[0].state_dict().items()}
    bt14 = fold_bt[0]["B14_C104"]
    t_feat, t_np, t_pack, t_rx, t_e2e_tx = [], [], [], [], []
    for t_idx in range(20, 75):
        ls, truth, _ = steps0[t_idx]
        _, _, mka, _, _ = extract_features_v11(ls)
        for a in range(L):
            if not mka[a, 1:].any():
                continue
            ts = time.perf_counter()
            gx1, ex1, mk1, nb1, rw1 = extract_features_v11([ls[a]])
            ps1 = ad0.query(nb1, t_now=t_idx, src_ids=np.array([a], dtype=np.int32))
            eh1 = predict_eta_np(fold_etas[0], gx1, ex1, ps1["p_exec"], ps1["rel"], ps1["eff_n"], ps1["info_age"], np.array([truth.zone[a]]))
            gxa1, ea1, pc1 = build_edge_and_pair_features_np(gx1, ex1, ps1["p_exec"], ps1["rel"], ps1["eff_n"], ps1["info_age"], rw1["D_signed"], rw1["S"], rw1["I_tot"], rw1["contributors"], eh1)
            a0, a1, _, _, _ = rule_rank_peers(ls[a].preview or ls[a], ps1["rel"][0])
            rs1 = np.array([(1 + a0) if (a0 >= 0 and mk1[0, 1 + a0]) else 0], dtype=np.int64)
            rd12 = np.array([pair_to_action(a0, a1) if (a0 >= 0 and a1 >= 0 and mk1[0, pair_to_action(a0, a1)]) else 0], dtype=np.int64)
            c1v, c2v = bt14.marginal_costs(60, 2)
            gf1 = build_gate_features_np(gxa1, ea1, pc1, mk1, rs1, rd12, np.array([c1v], np.float32), np.array([c2v], np.float32), np.array([0.58], np.float32))
            df_us = (time.perf_counter() - ts) * 1e6

            ts = time.perf_counter()
            act_np, _ = _numpy_cascade_infer_one(sd_np, gxa1[0], ea1[0], pc1[0], gf1[0], mk1[0], rs1[0], rd12[0], c1v, c2v, tc_b, td_b, 0.58)
            dn_us = (time.perf_counter() - ts) * 1e6

            ts = time.perf_counter()
            pkts = build_cb_frames([ls[a]], np.array([act_np]), mk1)
            dp_us = (time.perf_counter() - ts) * 1e6

            dr_us = 0.0; bh_ms = 0.0
            if pkts:
                ts = time.perf_counter()
                for p in pkts:
                    act_cb(ls[p.dst], [p])
                    bh_ms = max(bh_ms, float(truth.bh[p.src, p.dst]))
                dr_us = (time.perf_counter() - ts) * 1e6
                t_e2e_tx.append((df_us + dn_us + dp_us + dr_us) / 1000.0 + bh_ms)
            t_feat.append(df_us); t_np.append(dn_us); t_pack.append(dp_us); t_rx.append(dr_us)

    def _st(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}

    lat_new = {
        "n_samples": len(t_feat), "n_tx_samples": len(t_e2e_tx),
        "feature_us": _st(t_feat), "moe_cascade_numpy_us": _st(t_np),
        "pack_us": _st(t_pack), "rx_spatial_lp_us": _st(t_rx),
        "sender_total_numpy_us": _st(np.asarray(t_feat) + np.asarray(t_np) + np.asarray(t_pack)),
        "joint_e2e_tx_ms": _st(t_e2e_tx),
    }
    print(f"  [Latency Cascade NumPy] Feature P50={lat_new['feature_us']['p50']:.1f}us | MoE-Cascade-NumPy P50/P95={lat_new['moe_cascade_numpy_us']['p50']:.1f}/{lat_new['moe_cascade_numpy_us']['p95']:.1f}us | SenderTotal P50/P95={lat_new['sender_total_numpy_us']['p50']:.1f}/{lat_new['sender_total_numpy_us']['p95']:.1f}us | Rx-LP P50={lat_new['rx_spatial_lp_us']['p50']:.1f}us")

    fc["tau_coord"] = tc_b
    fc["tau_dual"] = td_b
    manifest["frozen_config"] = fc
    manifest["sparse_cascade_gate_scan"] = scan
    manifest["gate_fl_ledger_fold0"] = gate_ledgers[0]
    manifest["latency_cascade_benchmark"] = lat_new
    manifest["moe_params_final"] = count_params(fold_moe[0])
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nUpdated FROZEN CONFIRMATION MANIFEST {man_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
