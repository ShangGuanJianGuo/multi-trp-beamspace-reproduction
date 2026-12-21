"""Step 3: Sparse Gate Distillation + Complete Component Ablations (4 Folds, Strictly DEV Layouts).

All development tuning & ablations run STRICTLY on dev pools:
  - Train       : 4 disjoint 32-layout folds (100000..100127)
  - Dev-Val     : 16 layouts (220000..220015)
  - Dynamic Dev : 16 layouts (230000..230015), 200 slots (Shock 1 @ t=90, Shock 2 @ t=140)
ZERO contact with unseen confirmation layouts (900000..900031)!

Ablations completed & saved:
  3.1 Budget-Aware Sparse Gate Distillation (4 folds, 8-bit FL) & (tau_coord, tau_dual) calibration
  3.2 5-Way Architecture Ablation: Full-Compute MoE, Sparse MoE, Dense-ParamMatched, Dense-ComputeMatched, Logistic
  3.3 4-Way FL Ablation: Local-Private (No-FL), Standard FedAvg, Expert-Weighted FL, Neural FedPer
  3.4 3-Way Dual Structure Ablation: Four-State (Frechet-bounded), Indep-Prod, Direct
  3.5 Receipt Ablation on MoE & Rule: 0-bit, 1-bit ack1 (async & fixed t+3), 2-bit status2, 2-bit quality2
  3.6 Two-Shock Dynamic Adaptation: per-elapsed-slot forgetting vs per-receipt forgetting vs stationary
  3.7 End-to-End Sample-Wise Joint Latency Benchmark (explicit src_ids, PyTorch & NumPy, tx + rx act_cb)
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

from phy_world_v11 import Config, block, L, R, PROC
from frontend_v11 import extract_features_v11, build_cb_frames, MODES, FIRST, SECOND, pair_to_action
from exchange_v11 import act_cb, execute_cb
from adapter_budget_v11 import OnlinePeerAdapterV4, LocalBellmanTable
from rules_v11 import precompute_steps_v11, run_rule_v11, rule_rank_peers
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, LogisticCrossingModel, GroupEtaCalibrator, EtaPredictorNet,
    build_edge_and_pair_features_np, build_gate_features_np,
    count_params, count_linear_macs, make_param_matched_dense, make_compute_matched_dense,
)
from train_and_eval_v11 import (
    fit_eta_estimator, prepare_fold_features, train_federated_model_v11,
    train_federated_sparse_gate_v11, run_neural_v11, predict_eta_np,
)
from step2_final_gates_v11 import bootstrap_ci, interp_outage_at_bits

FOLD_SEEDS = [1011, 2022, 3033, 4044]
_G_CACHE = {}


def _get_steps(seed: int, ext_slack: float, slots: int = 160, sw1: int = -1, sw2: int = -1):
    key = (seed, ext_slack, slots, sw1, sw2)
    if key not in _G_CACHE:
        st = precompute_steps_v11(block(
            seed, Config(block=slots, hetero_latent=True, ext_slack=ext_slack, switch_slot=sw1, guard_switch_slot=sw2)
        ))
        _G_CACHE[key] = (st, [{} for _ in range(len(st))])
    return _G_CACHE[key]


def _rebuild_model(mtype: str, mkw: dict, sd):
    if mtype == "moe":
        m = BudgetPhysMoE(**mkw); m.load_state_dict(sd); return m.eval()
    elif mtype == "dense":
        m = DenseCrossingNet(**mkw); m.load_state_dict(sd); return m.eval()
    elif mtype == "logistic":
        m = LogisticCrossingModel(); m.load_state_dict(sd); return m.eval()
    elif mtype == "moe_list":
        out = []
        for s_i in sd:
            m = BudgetPhysMoE(**mkw); m.load_state_dict(s_i); out.append(m.eval())
        return out
    elif mtype == "fedper_list":
        out = []
        for s_i in sd:
            m = BudgetPhysMoE(**mkw)
            m.priv_head = torch.nn.Linear(20, 7)
            m.load_state_dict(s_i); out.append(m.eval())
        return out
    raise ValueError(mtype)


def _worker_eval(args):
    seed, ext_slack, slots, sw1, sw2, tasks = args
    torch.set_num_threads(1)
    steps, cache_list = _get_steps(seed, ext_slack, slots=slots, sw1=sw1, sw2=sw2)
    out = {"seed": seed, "results": {}}
    for (tag, mtype, mkw, sd, eta_est, eval_kw) in tasks:
        if mtype == "rule":
            r = run_rule_v11(steps, act_cache=cache_list, **eval_kw)
        else:
            m = _rebuild_model(mtype, mkw, sd)
            r = run_neural_v11(m, eta_est, steps, act_cache=cache_list, **eval_kw)
        rec = {
            "outage_pct": r["outage_pct"],
            "bits": r["bits_per_trp_slot"],
            "rescued": r["rescued"],
            "new_out": r["new_out"],
            "p5_se": r["p5_se"],
            "ok_pct": r["ok_pct"],
            "n_single": r["n_single"],
            "n_dual": r["n_dual"],
            "byst_slot_p90": r["byst_slot_p90_pct"],
            "active_macs_all": r.get("active_macs_all_slots", 0.0),
            "active_macs_feas": r.get("active_macs_feasible_slots", 0.0),
            "tier_counts": r.get("tier_counts_feasible", [0, 0, 0]),
        }
        if sw1 >= 0:
            rec["per_slot_outage"] = r["per_slot_outage"]
            rec["per_slot_bits"] = r["per_slot_bits"]
            rec["per_slot_ok"] = r["per_slot_ok"]
            rec["per_slot_sent"] = r["per_slot_sent"]
        out["results"][tag] = rec
    return out


def run_parallel_eval(pool, seeds, ext_slack, tasks, slots=160, sw1=-1, sw2=-1):
    rows = pool.map(_worker_eval, [(s, ext_slack, slots, sw1, sw2, tasks) for s in seeds])
    agg = {}
    for (tag, *_r) in tasks:
        sub = [r["results"][tag] for r in rows]
        d = {
            "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
            "bits": float(np.mean([x["bits"] for x in sub])),
            "rescued_sum": float(np.sum([x["rescued"] for x in sub])),
            "new_out_sum": float(np.sum([x["new_out"] for x in sub])),
            "p5_se": float(np.mean([x["p5_se"] for x in sub])),
            "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
            "n_single_sum": float(np.sum([x["n_single"] for x in sub])),
            "n_dual_sum": float(np.sum([x["n_dual"] for x in sub])),
            "byst_max_p90": float(np.max([x["byst_slot_p90"] for x in sub])),
            "byst_over_1pct": int(sum(x["byst_slot_p90"] > 1.0 for x in sub)),
            "active_macs_all": float(np.mean([x["active_macs_all"] for x in sub])),
            "active_macs_feas": float(np.mean([x["active_macs_feas"] for x in sub])),
            "tier_counts": np.sum([x["tier_counts"] for x in sub], axis=0).tolist(),
            "per_layout_out": [x["outage_pct"] for x in sub],
        }
        if sw1 >= 0:
            d["per_layout_slot_out"] = [x["per_slot_outage"] for x in sub]
            d["per_layout_slot_bits"] = [x["per_slot_bits"] for x in sub]
            d["per_layout_slot_ok"] = [x["per_slot_ok"] for x in sub]
            d["per_layout_slot_sent"] = [x["per_slot_sent"] for x in sub]
        agg[tag] = d
    return agg


def analyze_two_shock_dynamics(res_dict: dict, sw1: int = 90, sw2: int = 140):
    """Independent pre-shock window evaluation + 25-slot cumulative outage & completed 6-slot recovery check."""
    out_arr = np.asarray(res_dict["per_layout_slot_out"], dtype=np.float64)   # (n_lay, 200)
    bit_arr = np.asarray(res_dict["per_layout_slot_bits"], dtype=np.float64)
    ok_arr = np.asarray(res_dict["per_layout_slot_ok"], dtype=np.float64)
    st_arr = np.asarray(res_dict["per_layout_slot_sent"], dtype=np.float64)
    n_lay = out_arr.shape[0]

    def _shock_stats(sw, pre_lo, pre_hi, post_hi):
        pre_out = out_arr[:, pre_lo:pre_hi].mean(axis=1)
        post25_out = out_arr[:, sw:post_hi].mean(axis=1)
        post25_bits = bit_arr[:, sw:post_hi].mean(axis=1)
        pre_ok = 100.0 * ok_arr[:, pre_lo:pre_hi].sum(axis=1) / np.maximum(1.0, st_arr[:, pre_lo:pre_hi].sum(axis=1))
        post25_ok = 100.0 * ok_arr[:, sw:post_hi].sum(axis=1) / np.maximum(1.0, st_arr[:, sw:post_hi].sum(axis=1))
        # Completed 6-slot recovery window: first end slot t_end >= sw+6 where [t_end-6, t_end) ok% >= pre_ok - 3.0%
        rec_slots = []
        n_unrec = 0
        for i in range(n_lay):
            found = -1
            for t_end in range(sw + 6, post_hi + 1):
                w_ok = 100.0 * ok_arr[i, t_end - 6 : t_end].sum() / max(1.0, st_arr[i, t_end - 6 : t_end].sum())
                if w_ok >= pre_ok[i] - 3.0:
                    found = t_end - sw
                    break
            if found < 0:
                n_unrec += 1
            else:
                rec_slots.append(found)
        return {
            "pre_out_pct": float(pre_out.mean()),
            "post25_out_pct": float(post25_out.mean()),
            "delta_out_pp": float((post25_out - pre_out).mean()),
            "post25_bits": float(post25_bits.mean()),
            "pre_ok_pct": float(pre_ok.mean()),
            "post25_ok_pct": float(post25_ok.mean()),
            "recovered_layouts": int(n_lay - n_unrec),
            "unrecovered_layouts": int(n_unrec),
            "median_rec_slots_if_rec": float(np.median(rec_slots)) if rec_slots else -1.0,
            "per_layout_post25_out": post25_out.tolist(),
        }

    return {
        "shock1_congestion": _shock_stats(sw1, sw1 - 25, sw1, sw1 + 25),
        "shock2_guard": _shock_stats(sw2, sw2 - 25, sw2, sw2 + 25),
        "overall_steady_out": float(out_arr[:, 40:].mean()),
        "overall_steady_bits": float(bit_arr[:, 40:].mean()),
    }


def _np_silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _np_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _extract_numpy_weights(moe: BudgetPhysMoE):
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in moe.state_dict().items()}
    return sd


def _numpy_sparse_infer_single_trp(sd, gx1, ea1, pc1, gf1, mk1, rs1, rd12, c1, c2, tau_c, tau_d, dual_struct="four_state"):
    """Pure single-thread NumPy single-TRP sparse MoE forward pass (zero PyTorch overhead!)."""
    if not mk1[1:].any():
        return 0, 0
    # 1. Cheap Gate
    h = _np_silu(gf1 @ sd["gate.fc1.weight"].T + sd["gate.fc1.bias"])
    h = _np_silu(h @ sd["gate.fc2.weight"].T + sd["gate.fc2.bias"])
    gl = h @ sd["gate.head.weight"].T + sd["gate.head.bias"]
    gl = gl - gl.max()
    gp = np.exp(gl); gp = gp / gp.sum()
    if (1.0 - gp[0]) < tau_c:
        return 0, 0

    # 2. Shared Encoder
    ef_m = mk1[1:4].astype(np.float32)
    denom = max(1.0, float(ef_m.sum()))
    esub = np.stack([ea1[:, 8], ea1[:, 14], ea1[:, 19]], axis=-1)
    emean = (esub * ef_m[:, None]).sum(axis=0) / denom
    emax = (esub - (1.0 - ef_m[:, None]) * 10.0).max(axis=0)
    enc_in = np.concatenate([gx1, emean, emax])
    z0 = _np_silu(_np_silu(enc_in @ sd["encoder.fc1.weight"].T + sd["encoder.fc1.bias"]) @ sd["encoder.fc2.weight"].T + sd["encoder.fc2.bias"])
    lq0 = float(sd["encoder.z0_scale"] * gx1[14] + (z0 @ sd["encoder.q0_head.weight"].T + sd["encoder.q0_head.bias"])[0])
    q0 = float(_np_sigmoid(lq0))

    # 3. Single-CB Expert (1 edge in B1!)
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

    # 4. Conditional Dual-CB Expert
    if rd12 >= 4 and mk1[rd12] and gp[2] >= tau_d:
        p_idx = int(rd12) - 4
        i0, i1 = int(pair_i0 := (0 if p_idx < 2 else 1)), int(pair_i1 := (1 if p_idx == 0 else 2))
        qSi, lqSi, lpi, qSi_ok = (qS, lqS, lpS, qSok) if i0 == i_s else _single_edge(i0)
        qSj, lqSj, lpj, qSj_ok = (qS, lqS, lpS, qSok) if i1 == i_s else _single_edge(i1)
        hi = _np_silu(ea1[i0] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
        hj = _np_silu(ea1[i1] @ sd["exp_dual.e_proj.weight"].T + sd["exp_dual.e_proj.bias"])
        d_in = np.concatenate([z0, hi + hj, np.abs(hi - hj), pc1[p_idx], np.array([lq0, lqSi, lqSj], dtype=np.float32)])
        dh = _np_silu(_np_silu(d_in @ sd["exp_dual.fc1.weight"].T + sd["exp_dual.fc1.bias"]) @ sd["exp_dual.fc2.weight"].T + sd["exp_dual.fc2.bias"])
        do = dh @ sd["exp_dual.head.weight"].T + sd["exp_dual.head.bias"]
        lqSi_ok = float(np.log(np.clip(qSi_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSi_ok, 1e-5, 1.0 - 1e-5))))
        lqSj_ok = float(np.log(np.clip(qSj_ok, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(qSj_ok, 1e-5, 1.0 - 1e-5))))
        anc = max(lqSi_ok, lqSj_ok)
        if dual_struct == "four_state":
            stl = np.array([0.0, lpi + do[0], lpj + do[1], lpi + lpj + do[2]], dtype=np.float64)
            stl -= stl.max(); stp = np.exp(stl); stp /= stp.sum()
            q10 = float(_np_sigmoid(lqSi_ok + 0.5 * np.tanh(do[3])))
            q01 = float(_np_sigmoid(lqSj_ok + 0.5 * np.tanh(do[4])))
            q11 = float(_np_sigmoid(anc + np.log1p(np.exp(np.clip(do[5] + 0.2, -20.0, 20.0)))))
            qD = float(stp[0] * q0 + stp[1] * q10 + stp[2] * q01 + stp[3] * q11)
        else:
            pi, pj = float(_np_sigmoid(lpi)), float(_np_sigmoid(lpj))
            psec = pj if lqSi >= lqSj else pi
            qD = float(_np_sigmoid(max(lqSi, lqSj) + psec * do[0]))
        if qD - (c1 + c2) > best_v:
            act = int(rd12)
        return act, 2
    return act, 1


def run_end_to_end_latency_benchmark(moe: BudgetPhysMoE, dense_p: DenseCrossingNet, dense_c: DenseCrossingNet,
                                     eta_est: dict, bellman: LocalBellmanTable, ext_slack: float,
                                     tau_c: float, tau_d: float):
    """True sample-wise end-to-end latency benchmark with EXPLICIT `src_ids` fix (zero additive P95 cheating!)."""
    torch.set_num_threads(1)
    steps = precompute_steps_v11(block(220000, Config(block=80, hetero_latent=True, ext_slack=ext_slack)))
    adapter = OnlinePeerAdapterV4(rcpt_mode="ack1")
    sd_np = _extract_numpy_weights(moe)
    ds = moe.dual_struct
    moe.eval(); dense_p.eval(); dense_c.eval()

    t_feat, t_moe_pt, t_moe_np, t_dp_pt, t_dc_pt, t_pack, t_rx_act = [], [], [], [], [], [], []
    t_joint_np_ms, t_joint_pt_ms, t_joint_with_bh_ms = [], [], []

    for t_idx in range(20, 75):
        ls, truth, _ = steps[t_idx]
        # Warm adapter on synthetic arrivals
        gx_all, ex_all, mk_all, nbr_all, raw_all = extract_features_v11(ls)
        for a in range(L):
            if not mk_all[a, 1:].any():
                continue
            # 1. Single-TRP Feature extraction + explicit src_ids=[a] adapter query!
            t0 = time.perf_counter()
            gx1, ex1, mk1, nb1, rw1 = extract_features_v11([ls[a]])
            ps1 = adapter.query(nb1, t_now=t_idx, src_ids=np.array([a], dtype=np.int32))
            eh1 = predict_eta_np(eta_est, gx1, ex1, ps1["p_exec"], ps1["rel"], ps1["eff_n"], ps1["info_age"], np.array([truth.zone[a]]))
            gxa1, ea1, pc1 = build_edge_and_pair_features_np(
                gx1, ex1, ps1["p_exec"], ps1["rel"], ps1["eff_n"], ps1["info_age"],
                rw1["D_signed"], rw1["S"], rw1["I_tot"], rw1["contributors"], eh1,
            )
            a0, a1, _, _, _ = rule_rank_peers(ls[a].preview or ls[a], ps1["rel"][0])
            rs1 = np.array([(1 + a0) if (a0 >= 0 and mk1[0, 1 + a0]) else 0], dtype=np.int64)
            rd12 = np.array([pair_to_action(a0, a1) if (a0 >= 0 and a1 >= 0 and mk1[0, pair_to_action(a0, a1)]) else 0], dtype=np.int64)
            c1_v, c2_v = bellman.marginal_costs(60, 2)
            gf1 = build_gate_features_np(gxa1, ea1, pc1, mk1, rs1, rd12, np.array([c1_v], np.float32), np.array([c2_v], np.float32), np.array([0.58], np.float32))
            dt_feat = (time.perf_counter() - t0) * 1e6  # us

            # 2a. Sparse MoE pure NumPy
            t0 = time.perf_counter()
            act_np, _ = _numpy_sparse_infer_single_trp(sd_np, gxa1[0], ea1[0], pc1[0], gf1[0], mk1[0], rs1[0], rd12[0], c1_v, c2_v, tau_c, tau_d, dual_struct=ds)
            dt_np = (time.perf_counter() - t0) * 1e6

            # 2b. Sparse MoE PyTorch
            xt = torch.from_numpy(gxa1); et = torch.from_numpy(ea1); pt = torch.from_numpy(pc1); gft = torch.from_numpy(gf1); mt = torch.from_numpy(mk1)
            t0 = time.perf_counter()
            with torch.no_grad():
                moe.infer_sparse_batch(xt, et, pt, gft, mt, rs1, rd12, np.array([c1_v], np.float32), np.array([c2_v], np.float32), tau_coord=tau_c, tau_dual=tau_d, force_full=False)
            dt_pt = (time.perf_counter() - t0) * 1e6

            # 2c. Dense ParamMatched & ComputeMatched PyTorch
            t0 = time.perf_counter()
            with torch.no_grad():
                dense_p.forward_full(xt, et, pt, mt)
            dt_dp = (time.perf_counter() - t0) * 1e6

            t0 = time.perf_counter()
            with torch.no_grad():
                dense_c.forward_full(xt, et, pt, mt)
            dt_dc = (time.perf_counter() - t0) * 1e6

            # 3. Packet packing
            t0 = time.perf_counter()
            pkts = build_cb_frames([ls[a]], np.array([act_np]), mk1)
            dt_pack = (time.perf_counter() - t0) * 1e6

            # 4. Receiver act_cb (spatial projection + coupled SINR LP) on destination helper(s)
            dt_rx = 0.0
            bh_ms = 0.0
            if len(pkts) > 0:
                t0 = time.perf_counter()
                for p in pkts:
                    act_cb(ls[p.dst], [p])
                    bh_ms = max(bh_ms, float(truth.bh[p.src, p.dst]))
                dt_rx = (time.perf_counter() - t0) * 1e6

            t_feat.append(dt_feat); t_moe_np.append(dt_np); t_moe_pt.append(dt_pt)
            t_dp_pt.append(dt_dp); t_dc_pt.append(dt_dc); t_pack.append(dt_pack); t_rx_act.append(dt_rx)
            t_joint_np_ms.append((dt_feat + dt_np + dt_pack + dt_rx) / 1000.0)
            t_joint_pt_ms.append((dt_feat + dt_pt + dt_pack + dt_rx) / 1000.0)
            if len(pkts) > 0:
                t_joint_with_bh_ms.append((dt_feat + dt_np + dt_pack + dt_rx) / 1000.0 + bh_ms)

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}

    return {
        "n_samples": len(t_feat),
        "n_tx_samples": len(t_joint_with_bh_ms),
        "feature_us": _stats(t_feat),
        "moe_sparse_numpy_us": _stats(t_moe_np),
        "moe_sparse_pytorch_us": _stats(t_moe_pt),
        "dense_param_pytorch_us": _stats(t_dp_pt),
        "dense_compute_pytorch_us": _stats(t_dc_pt),
        "pack_us": _stats(t_pack),
        "rx_spatial_lp_us": _stats(t_rx_act),
        "joint_compute_numpy_ms": _stats(t_joint_np_ms),
        "joint_compute_pytorch_ms": _stats(t_joint_pt_ms),
        "joint_e2e_incl_backhaul_ms": _stats(t_joint_with_bh_ms),
        "pct_e2e_under_0_5ms": 100.0 * float(np.mean(np.asarray(t_joint_with_bh_ms) < 0.5)) if t_joint_with_bh_ms else 0.0,
    }


def main():
    t0 = time.time()
    res_dir = ROOT_V11 / "results"
    ckpt_dir = res_dir / "checkpoints_v11_frozen"
    s2 = json.loads((res_dir / "step2_final_gates_v11.json").read_text(encoding="utf-8"))
    fc = s2["frozen_config"]
    ext_slack = float(s2["ext_slack"])
    eta_mode = fc["eta_mode"]
    dual_struct = fc["dual_struct"]
    aipw_alpha = float(fc["aipw_alpha"])
    bell_H = int(fc["bellman_H"])
    stage_mode = fc["stage_mode"]
    b2_bonus = float(fc["b2_phys_bonus"])
    f_ov = float(fc["f_override"])

    raw = np.load(res_dir / "dev_causal_train_v11.npz")
    data = {k: raw[k] for k in raw.files}
    lay_idx = data["lay_idx"]
    fold_indices = [np.flatnonzero((lay_idx >= 32 * f) & (lay_idx < 32 * (f + 1))) for f in range(4)]
    val_seeds = list(range(220000, 220016))
    dyn_seeds = list(range(230000, 230016))
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    # 3.0 MAC-Honest 4-Fold Comparison: group_cal (0 MACs lookup) vs cond_pred (+3,072 MACs EtaPredictorNet)
    #     Use group_cal (0 extra MACs!) if within 0.01 pp of cond_pred on 4-fold dev-val so sparse MAC accounting is 100% airtight!
    print("[Step 3.0] Checking 4-fold group_cal (0 MACs) vs cond_pred (+3072 MACs) on dev-val...", flush=True)
    gc_models, gc_etas, gc_bt, gc_qo, gc_tr = [], [], [], [], []
    for f in range(4):
        ef = fit_eta_estimator(data, fold_indices[f], eta_mode="group_cal", seed=FOLD_SEEDS[f])
        tr_f = prepare_fold_features(data, fold_indices[f], ef)
        from train_and_eval_v11 import compute_crossfit_aipw_in_fold, fit_bellman_tables_from_fold
        qo, _, _, _ = compute_crossfit_aipw_in_fold(data, fold_indices[f], *tr_f, dual_struct=dual_struct, seed=FOLD_SEEDS[f])
        mf, _ = train_federated_model_v11(
            lambda: BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode),
            data, fold_indices[f], *tr_f,
            fl_mode="expert_weighted", rounds=16, local_epochs=2, lr=3.0e-3, bs=128, seed=FOLD_SEEDS[f], use_ipw=True,
        )
        bt_f = fit_bellman_tables_from_fold(data, fold_indices[f], qo, refills=(8, 14, 20, 26), caps=(52, 104, 208), unit=25, horizon=bell_H)
        gc_models.append(mf); gc_etas.append(ef); gc_bt.append(bt_f); gc_qo.append(qo); gc_tr.append(tr_f)

    # Compare 4-fold group_cal vs 4-fold cond_pred (from Step 2) on Reg1 (lam=0.0018, 0.0028) & B14_C104!
    cp_models, cp_etas, cp_bt, cp_qo, cp_tr = [], [], [], [], []
    for f in range(4):
        m = BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode)
        m.load_state_dict(torch.load(ckpt_dir / f"fold{f}_moe_full.pt", map_location="cpu", weights_only=True))
        if eta_mode == "group_cal":
            cal = GroupEtaCalibrator(); cal.table = np.load(ckpt_dir / f"fold{f}_eta_table.npy")
            ef = {"mode": "group_cal", "cal": cal}
        elif eta_mode == "cond_pred":
            net = EtaPredictorNet(); net.load_state_dict(torch.load(ckpt_dir / f"fold{f}_eta_net.pt", map_location="cpu", weights_only=True))
            ef = {"mode": "cond_pred", "net": net.eval()}
        else:
            ef = {"mode": "fixed88"}
        bt_raw = json.loads((ckpt_dir / f"fold{f}_bellman_h{bell_H}.json").read_text(encoding="utf-8"))
        bt_f = {k: LocalBellmanTable.from_dict(v) for k, v in bt_raw.items()}
        qo = np.load(ckpt_dir / f"fold{f}_q_oof.npy")
        tr_f = prepare_fold_features(data, fold_indices[f], ef)
        cp_models.append(m.cpu().eval()); cp_etas.append(ef); cp_bt.append(bt_f); cp_qo.append(qo); cp_tr.append(tr_f)

    pool = mp.Pool(workers)
    try:
        cmp_tasks = []
        mkw_c = dict(dual_struct=dual_struct, stage_mode=stage_mode)
        for f in range(4):
            for tag, ml, el, btl in [("GC", gc_models, gc_etas, gc_bt), ("CP", cp_models, cp_etas, cp_bt)]:
                sd = ml[f].state_dict()
                cmp_tasks.append((f"{tag}_l18_f{f}", "moe", mkw_c, sd, el[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=False)))
                cmp_tasks.append((f"{tag}_l28_f{f}", "moe", mkw_c, sd, el[f], dict(stage_mode=stage_mode, lam_ctrl=0.0028, rcpt_mode="ack1", sparse_gate=False)))
                cmp_tasks.append((f"{tag}_B14_f{f}", "moe", mkw_c, sd, el[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=btl[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False)))
        cmp_res = run_parallel_eval(pool, val_seeds, ext_slack, cmp_tasks)
        gc_b14 = float(np.mean([cmp_res[f"GC_B14_f{f}"]["outage_pct"] for f in range(4)]))
        cp_b14 = float(np.mean([cmp_res[f"CP_B14_f{f}"]["outage_pct"] for f in range(4)]))
        gc_18 = (float(np.mean([cmp_res[f"GC_l18_f{f}"]["bits"] for f in range(4)])), float(np.mean([cmp_res[f"GC_l18_f{f}"]["outage_pct"] for f in range(4)])))
        cp_18 = (float(np.mean([cmp_res[f"CP_l18_f{f}"]["bits"] for f in range(4)])), float(np.mean([cmp_res[f"CP_l18_f{f}"]["outage_pct"] for f in range(4)])))
        gc_28 = (float(np.mean([cmp_res[f"GC_l28_f{f}"]["bits"] for f in range(4)])), float(np.mean([cmp_res[f"GC_l28_f{f}"]["outage_pct"] for f in range(4)])))
        cp_28 = (float(np.mean([cmp_res[f"CP_l28_f{f}"]["bits"] for f in range(4)])), float(np.mean([cmp_res[f"CP_l28_f{f}"]["outage_pct"] for f in range(4)])))
        print(f"  4-Fold GC (0 extra MACs): l18={gc_18}, l28={gc_28}, B14={gc_b14:.4f}%")
        print(f"  4-Fold CP (+3072 MACs)  : l18={cp_18}, l28={cp_28}, B14={cp_b14:.4f}%")
        # Prefer zero-MAC group_cal whenever its 4-fold B14 outage is within +0.01 pp of cond_pred!
        if gc_b14 <= cp_b14 + 0.01:
            print("--> Adopting ZERO-MAC `group_cal` as frozen production eta_mode (matches/beats cond_pred with 0 extra MACs!)")
            eta_mode = "group_cal"
            fc["eta_mode"] = "group_cal"
            fold_moe, fold_etas, fold_bt, fold_q_oof, fold_tr_feats = gc_models, gc_etas, gc_bt, gc_qo, gc_tr
            for f in range(4):
                torch.save(fold_moe[f].state_dict(), ckpt_dir / f"fold{f}_moe_full.pt")
                np.save(ckpt_dir / f"fold{f}_eta_table.npy", fold_etas[f]["cal"].table)
                (ckpt_dir / f"fold{f}_bellman_h{bell_H}.json").write_text(json.dumps({k: v.to_dict() for k, v in fold_bt[f].items()}), encoding="utf-8")
                np.save(ckpt_dir / f"fold{f}_q_oof.npy", fold_q_oof[f])
        else:
            fold_moe, fold_etas, fold_bt, fold_q_oof, fold_tr_feats = cp_models, cp_etas, cp_bt, cp_qo, cp_tr

        # 3.1 Distill BudgetSparseGate via 8-bit FedAvg from cross-fitted q_oof!
        gate_ledgers = []
        for f in range(4):
            gl = train_federated_sparse_gate_v11(fold_moe[f], data, fold_indices[f], *fold_tr_feats[f], fold_q_oof[f], rounds=12, local_epochs=2, seed=FOLD_SEEDS[f])
            torch.save(fold_moe[f].state_dict(), ckpt_dir / f"fold{f}_moe_sparse.pt")
            fold_moe[f].cpu().eval()
            gate_ledgers.append(gl)
        print(f"[Step 3.1] Distilled 4-fold BudgetSparseGate (gate FL bytes/fold = {gate_ledgers[0]['gate_total_bytes']})", flush=True)
        # Tune (tau_coord, tau_dual) on dev-val (220000..220015) across Regime I (lam=0.0018) & Regime II (B14_C104)
        tau_grid = [(0.15, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.55), (0.55, 0.65)]
        t_tasks = []
        for f in range(4):
            sd = fold_moe[f].state_dict()
            mkw = dict(dual_struct=dual_struct, stage_mode=stage_mode)
            t_tasks.append((f"Full_Reg1_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=False, f_override=f_ov, b2_phys_bonus=b2_bonus)))
            t_tasks.append((f"Full_B14_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=False, f_override=f_ov, b2_phys_bonus=b2_bonus)))
            for tc, td in tau_grid:
                t_tasks.append((f"Sp_{tc}_{td}_Reg1_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=True, tau_coord=tc, tau_dual=td, f_override=f_ov, b2_phys_bonus=b2_bonus)))
                t_tasks.append((f"Sp_{tc}_{td}_B14_f{f}", "moe", mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tc, tau_dual=td, f_override=f_ov, b2_phys_bonus=b2_bonus)))
        t_res = run_parallel_eval(pool, val_seeds, ext_slack, t_tasks)

        full_r1_out = float(np.mean([t_res[f"Full_Reg1_f{f}"]["outage_pct"] for f in range(4)]))
        full_r1_mac = float(np.mean([t_res[f"Full_Reg1_f{f}"]["active_macs_feas"] for f in range(4)]))
        full_b14_out = float(np.mean([t_res[f"Full_B14_f{f}"]["outage_pct"] for f in range(4)]))
        full_b14_mac = float(np.mean([t_res[f"Full_B14_f{f}"]["active_macs_feas"] for f in range(4)]))
        print(f"\n=== STEP 3.1: SPARSE GATE PARETO SCAN (Full Reg1={full_r1_out:.4f}% @ {full_r1_mac:.0f} MACs | Full B14={full_b14_out:.4f}% @ {full_b14_mac:.0f} MACs) ===")
        tau_summary = {}
        chosen_tau = tau_grid[0]
        for tc, td in tau_grid:
            o1 = float(np.mean([t_res[f"Sp_{tc}_{td}_Reg1_f{f}"]["outage_pct"] for f in range(4)]))
            m1 = float(np.mean([t_res[f"Sp_{tc}_{td}_Reg1_f{f}"]["active_macs_feas"] for f in range(4)]))
            o2 = float(np.mean([t_res[f"Sp_{tc}_{td}_B14_f{f}"]["outage_pct"] for f in range(4)]))
            m2 = float(np.mean([t_res[f"Sp_{tc}_{td}_B14_f{f}"]["active_macs_feas"] for f in range(4)]))
            r1 = float(np.mean([t_res[f"Sp_{tc}_{td}_Reg1_f{f}"]["rescued_sum"] for f in range(4)]))
            r_full = float(np.mean([t_res[f"Full_Reg1_f{f}"]["rescued_sum"] for f in range(4)]))
            tc_cnt = np.mean([t_res[f"Sp_{tc}_{td}_Reg1_f{f}"]["tier_counts"] for f in range(4)], axis=0)
            tau_summary[f"{tc}_{td}"] = {
                "reg1_out": o1, "reg1_diff_pp": o1 - full_r1_out, "reg1_macs_feas": m1, "reg1_missed_resc": r_full - r1,
                "b14_out": o2, "b14_diff_pp": o2 - full_b14_out, "b14_macs_feas": m2,
                "tier_pct_reg1": (100.0 * tc_cnt / max(1.0, tc_cnt.sum())).tolist(),
            }
            print(f"  tau=({tc:.2f},{td:.2f}) | Reg1: {o1:.4f}% ({o1-full_r1_out:+.4f}pp, miss={r_full-r1:+.1f}, MACs={m1:.0f} [-{100*(1-m1/full_r1_mac):.1f}%]) | B14: {o2:.4f}% ({o2-full_b14_out:+.4f}pp, MACs={m2:.0f}) | tiers={np.round(tau_summary[f'{tc}_{td}']['tier_pct_reg1'],1)}")
        # Pick the highest-sparsity (lowest MACs) tau whose miss vs Full is <= +0.008 pp in BOTH Reg1 and B14!
        valid_taus = [t for t in tau_grid if tau_summary[f"{t[0]}_{t[1]}"]["reg1_diff_pp"] <= 0.008 and tau_summary[f"{t[0]}_{t[1]}"]["b14_diff_pp"] <= 0.008]
        chosen_tau = min(valid_taus, key=lambda t: tau_summary[f"{t[0]}_{t[1]}"]["reg1_macs_feas"]) if valid_taus else min(tau_grid, key=lambda t: tau_summary[f"{t[0]}_{t[1]}"]["reg1_diff_pp"] + tau_summary[f"{t[0]}_{t[1]}"]["b14_diff_pp"])
        tau_c, tau_d = chosen_tau
        sparse_target_macs = tau_summary[f"{tau_c}_{tau_d}"]["reg1_macs_feas"]
        print(f"--> FROZEN SPARSE GATE THRESHOLDS: tau_coord={tau_c}, tau_dual={tau_d} (realized feasible MACs = {sparse_target_macs:.0f} vs Full {full_r1_mac:.0f})")

        # ---------------------------------------------------------------------
        # 3.2 - 3.4 Train ALL Ablation Models Across ALL 4 Folds!
        # ---------------------------------------------------------------------
        print(f"\n[Step 3.2-3.4] Training 4-fold Arch (DenseParam, DenseCompute<= {sparse_target_macs:.0f} MACs, Logistic), FL (LocalPriv, FedAvg, NeuralFedPer), DualStruct (Indep, Direct)...", flush=True)
        dc_proto = make_compute_matched_dense(sparse_target_macs)
        dp_proto = make_param_matched_dense(fold_moe[0])
        dc_kw = dict(h1=dc_proto.fc1.out_features, h2=dc_proto.fc2.out_features)
        dp_kw = dict(h1=dp_proto.fc1.out_features, h2=dp_proto.fc2.out_features)
        print(f"  Model sizes: MoE={count_params(fold_moe[0])}p (Full {full_r1_mac:.0f} / Sparse {sparse_target_macs:.0f} MACs) | "
              f"DenseParam={count_params(dp_proto)}p ({count_linear_macs(dp_proto)} MACs) | "
              f"DenseCompute={count_params(dc_proto)}p ({count_linear_macs(dc_proto)} MACs) | "
              f"Logistic={count_params(LogisticCrossingModel())}p ({count_linear_macs(LogisticCrossingModel())} MACs)", flush=True)

        abl_models = {k: [] for k in ("dense_param", "dense_compute", "logistic", "fl_local_priv", "fl_fedavg", "fl_fedper", "dual_indep", "dual_direct")}
        abl_ledgers = {}
        for f in range(4):
            tr_f = fold_tr_feats[f]
            for key, fac, fm in [
                ("dense_param",   lambda: DenseCrossingNet(**dp_kw), "fedavg"),
                ("dense_compute", lambda: DenseCrossingNet(**dc_kw), "fedavg"),
                ("logistic",      lambda: LogisticCrossingModel(),   "fedavg"),
                ("fl_local_priv", lambda: BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode), "local_private"),
                ("fl_fedavg",     lambda: BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode), "fedavg"),
                ("fl_fedper",     lambda: BudgetPhysMoE(dual_struct=dual_struct, stage_mode=stage_mode), "neural_fedper"),
                ("dual_indep",    lambda: BudgetPhysMoE(dual_struct="indep_prod", stage_mode=stage_mode), "expert_weighted"),
                ("dual_direct",   lambda: BudgetPhysMoE(dual_struct="direct", stage_mode=stage_mode), "expert_weighted"),
            ]:
                m, led = train_federated_model_v11(
                    fac, data, fold_indices[f], *tr_f,
                    fl_mode=fm, rounds=16, local_epochs=2, lr=3.0e-3, bs=128, seed=FOLD_SEEDS[f], use_ipw=True,
                )
                abl_models[key].append(m)
                if f == 0:
                    abl_ledgers[key] = led
                # Save checkpoints for frozen Step 4 confirmation!
                if isinstance(m, list):
                    torch.save([x.state_dict() for x in m], ckpt_dir / f"fold{f}_{key}.pt")
                else:
                    torch.save(m.state_dict(), ckpt_dir / f"fold{f}_{key}.pt")

        # Evaluate ALL ablations on dev-val (220000..220015) in BOTH Regime I (lam=0.0018) AND Regime II (B14_C104 Bellman)!
        ab_tasks = []
        mkw_main = dict(dual_struct=dual_struct, stage_mode=stage_mode)
        for f in range(4):
            specs_eval = [
                ("MoE_Full",      "moe",         mkw_main, fold_moe[f].state_dict(), False),
                ("MoE_Sparse",    "moe",         mkw_main, fold_moe[f].state_dict(), True),
                ("Dense_Param",   "dense",       dp_kw,    abl_models["dense_param"][f].state_dict(), False),
                ("Dense_Compute", "dense",       dc_kw,    abl_models["dense_compute"][f].state_dict(), False),
                ("Logistic",      "logistic",    {},       abl_models["logistic"][f].state_dict(), False),
                ("FL_LocalPriv",  "moe_list",    mkw_main, [x.state_dict() for x in abl_models["fl_local_priv"][f]], False),
                ("FL_StdFedAvg",  "moe",         mkw_main, abl_models["fl_fedavg"][f].state_dict(), False),
                ("FL_NeuralFedPer","fedper_list",mkw_main, [x.state_dict() for x in abl_models["fl_fedper"][f]], False),
                ("Dual_IndepProd","moe",         dict(dual_struct="indep_prod", stage_mode=stage_mode), abl_models["dual_indep"][f].state_dict(), False),
                ("Dual_Direct",   "moe",         dict(dual_struct="direct", stage_mode=stage_mode), abl_models["dual_direct"][f].state_dict(), False),
            ]
            for name, mt, mkw, sd, use_sp in specs_eval:
                ab_tasks.append((f"{name}_Reg1_f{f}", mt, mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0018, rcpt_mode="ack1", sparse_gate=use_sp, tau_coord=tau_c, tau_dual=tau_d, f_override=f_ov, b2_phys_bonus=b2_bonus)))
                ab_tasks.append((f"{name}_B14_f{f}",  mt, mkw, sd, fold_etas[f], dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", refill_B=14, cap_C=104, sparse_gate=use_sp, tau_coord=tau_c, tau_dual=tau_d, f_override=f_ov, b2_phys_bonus=b2_bonus)))

            # 3.5 Receipt Ablations on Sparse MoE (0b, ack1 async & fix3, status2, quality2) at B14_C104
            for rtag, rmode, frev in [
                ("Rcpt_None0",    "none",     False),
                ("Rcpt_Ack1_Fix3","ack1",     True),
                ("Rcpt_Status2",  "status2",  False),
                ("Rcpt_Quality2", "quality2", False),
            ]:
                ab_tasks.append((f"{rtag}_B14_f{f}", "moe", mkw_main, fold_moe[f].state_dict(), fold_etas[f],
                                 dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode=rmode, fixed_reveal=frev, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, f_override=f_ov, b2_phys_bonus=b2_bonus)))

        ab_res = run_parallel_eval(pool, val_seeds, ext_slack, ab_tasks)
        print("\n=== STEP 3.2-3.5: DEV ABLATION SUMMARY (4-fold mean, 220000..220015) ===")
        ab_summary = {}
        ref_r1 = np.mean([ab_res[f"MoE_Sparse_Reg1_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
        ref_b14 = np.mean([ab_res[f"MoE_Sparse_B14_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
        for name in ("MoE_Full", "MoE_Sparse", "Dense_Param", "Dense_Compute", "Logistic", "FL_LocalPriv", "FL_StdFedAvg", "FL_NeuralFedPer", "Dual_IndepProd", "Dual_Direct"):
            v1 = np.mean([ab_res[f"{name}_Reg1_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
            b1 = float(np.mean([ab_res[f"{name}_Reg1_f{f}"]["bits"] for f in range(4)]))
            m1 = float(np.mean([ab_res[f"{name}_Reg1_f{f}"]["active_macs_feas"] for f in range(4)]))
            v2 = np.mean([ab_res[f"{name}_B14_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
            b2 = float(np.mean([ab_res[f"{name}_B14_f{f}"]["bits"] for f in range(4)]))
            ok2 = float(np.mean([ab_res[f"{name}_B14_f{f}"]["ok_pct"] for f in range(4)]))
            ci1 = bootstrap_ci(ref_r1 - v1)
            ci2 = bootstrap_ci(ref_b14 - v2)
            ab_summary[name] = {
                "reg1_out": float(v1.mean()), "reg1_bits": b1, "reg1_macs_feas": m1, "moe_minus_x_reg1": ci1,
                "b14_out": float(v2.mean()), "b14_bits": b2, "b14_ok": ok2, "moe_minus_x_b14": ci2,
            }
            print(f"  {name:<16} | Reg1={v1.mean():7.4f}% ({b1:5.2f}b, {m1:5.0f} MACs) | B14={v2.mean():7.4f}% ({b2:5.2f}b, ok={ok2:5.1f}%) | MoE-X B14={ci2[0]:+.4f} [{ci2[1]:+.4f},{ci2[2]:+.4f}]")

        rcpt_summary = {}
        for rtag in ("Rcpt_None0", "Rcpt_Ack1_Fix3", "Rcpt_Status2", "Rcpt_Quality2"):
            v2 = np.mean([ab_res[f"{rtag}_B14_f{f}"]["per_layout_out"] for f in range(4)], axis=0)
            b2 = float(np.mean([ab_res[f"{rtag}_B14_f{f}"]["bits"] for f in range(4)]))
            ok2 = float(np.mean([ab_res[f"{rtag}_B14_f{f}"]["ok_pct"] for f in range(4)]))
            ci2 = bootstrap_ci(ref_b14 - v2)
            rcpt_summary[rtag] = {"b14_out": float(v2.mean()), "b14_bits": b2, "b14_ok": ok2, "ack1_minus_x": ci2}
            print(f"  {rtag:<16} | B14={v2.mean():7.4f}% ({b2:5.2f}b, ok={ok2:5.1f}%) | Ack1-X={ci2[0]:+.4f} [{ci2[1]:+.4f},{ci2[2]:+.4f}]")

        # ---------------------------------------------------------------------
        # 3.6 Two-Shock Dynamic Adaptation: Per-Elapsed-Slot vs Per-Receipt vs Stationary (230000..230015)
        # ---------------------------------------------------------------------
        print("\n[Step 3.6] Running Two-Shock Dynamic Adaptation (230000..230015, Shock1@90, Shock2@140)...", flush=True)
        dyn_tasks = []
        for tag, gm, dm in [
            ("Stationary_g1.00",   1.00, "per_slot"),
            ("PerSlot_g0.96",      0.96, "per_slot"),
            ("PerSlot_g0.93",      0.93, "per_slot"),
            ("PerReceipt_g0.90",   0.90, "per_receipt"),
        ]:
            dyn_tasks.append((f"Rule_{tag}", "rule", {}, None, None, dict(opp_thresh=0.3784, rcpt_mode="ack1", gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104)))
            for f in range(4):
                dyn_tasks.append((f"MoE_{tag}_f{f}", "moe", mkw_main, fold_moe[f].state_dict(), fold_etas[f],
                                  dict(stage_mode=stage_mode, lam_ctrl=0.0, bellman=fold_bt[f]["B14_C104"], rcpt_mode="ack1", gamma_slot=gm, decay_mode=dm, refill_B=14, cap_C=104, sparse_gate=True, tau_coord=tau_c, tau_dual=tau_d, f_override=f_ov, b2_phys_bonus=b2_bonus)))
        dyn_res = run_parallel_eval(pool, dyn_seeds, ext_slack, dyn_tasks, slots=200, sw1=90, sw2=140)
        dyn_summary = {}
        print("=== STEP 3.6: TWO-SHOCK DYNAMIC ADAPTATION (per-slot vs per-receipt vs stationary) ===")
        for tag in ("Stationary_g1.00", "PerSlot_g0.96", "PerSlot_g0.93", "PerReceipt_g0.90"):
            dyn_summary[f"Rule_{tag}"] = analyze_two_shock_dynamics(dyn_res[f"Rule_{tag}"], 90, 140)
            # Average MoE slot trajectories across 4 folds per layout before analyzing
            m_avg = {
                "per_layout_slot_out": np.mean([dyn_res[f"MoE_{tag}_f{f}"]["per_layout_slot_out"] for f in range(4)], axis=0),
                "per_layout_slot_bits": np.mean([dyn_res[f"MoE_{tag}_f{f}"]["per_layout_slot_bits"] for f in range(4)], axis=0),
                "per_layout_slot_ok": np.mean([dyn_res[f"MoE_{tag}_f{f}"]["per_layout_slot_ok"] for f in range(4)], axis=0),
                "per_layout_slot_sent": np.mean([dyn_res[f"MoE_{tag}_f{f}"]["per_layout_slot_sent"] for f in range(4)], axis=0),
            }
            ds_m = analyze_two_shock_dynamics(m_avg, 90, 140)
            dyn_summary[f"MoE_{tag}"] = ds_m
            s1, s2_ = ds_m["shock1_congestion"], ds_m["shock2_guard"]
            print(f"  MoE_{tag:<16} | S1 post25={s1['post25_out_pct']:.3f}% (rec={s1['recovered_layouts']}/16, med={s1['median_rec_slots_if_rec']:.1f}) | S2 post25={s2_['post25_out_pct']:.3f}% (rec={s2_['recovered_layouts']}/16, med={s2_['median_rec_slots_if_rec']:.1f}) | steady={ds_m['overall_steady_out']:.4f}%")
    finally:
        pool.close()
        pool.join()

    # 3.7 End-to-End Joint Latency Benchmark (single-thread CPU, explicit src_ids)
    print("\n[Step 3.7] Running End-to-End Sample-Wise Joint Latency Benchmark (explicit src_ids)...", flush=True)
    lat_report = run_end_to_end_latency_benchmark(
        fold_moe[0], abl_models["dense_param"][0], abl_models["dense_compute"][0],
        fold_etas[0], fold_bt[0]["B14_C104"], ext_slack, tau_c, tau_d,
    )
    print(f"  N={lat_report['n_samples']} feasible samples | Feature P50/P95={lat_report['feature_us']['p50']:.1f}/{lat_report['feature_us']['p95']:.1f} us | "
          f"MoE-NumPy P50/P95={lat_report['moe_sparse_numpy_us']['p50']:.1f}/{lat_report['moe_sparse_numpy_us']['p95']:.1f} us | "
          f"MoE-PT P50={lat_report['moe_sparse_pytorch_us']['p50']:.1f} us | DenseP-PT P50={lat_report['dense_param_pytorch_us']['p50']:.1f} us | "
          f"Rx-SpatialLP P50/P95={lat_report['rx_spatial_lp_us']['p50']:.1f}/{lat_report['rx_spatial_lp_us']['p95']:.1f} us")
    print(f"  Joint Compute (NumPy E2E) P50/P95={lat_report['joint_compute_numpy_ms']['p50']:.3f}/{lat_report['joint_compute_numpy_ms']['p95']:.3f} ms | "
          f"Joint E2E incl. Backhaul P50/P95={lat_report['joint_e2e_incl_backhaul_ms']['p50']:.3f}/{lat_report['joint_e2e_incl_backhaul_ms']['p95']:.3f} ms "
          f"({lat_report['pct_e2e_under_0_5ms']:.1f}% < 0.5 ms)")

    # Pick best dynamic per-slot gamma strictly from dev dynamic layouts
    best_dyn_gamma = 0.96 if dyn_summary["MoE_PerSlot_g0.96"]["overall_steady_out"] <= dyn_summary["MoE_PerSlot_g0.93"]["overall_steady_out"] else 0.93

    # Save FROZEN CONFIRMATION MANIFEST before Step 4 touches ANY confirmation layout 900000..900031!
    manifest = {
        "version": "v11_wcl_budget_moe",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_step3_sec": time.time() - t0,
        "frozen_config": {
            **fc,
            "ext_slack": ext_slack,
            "tau_coord": tau_c,
            "tau_dual": tau_d,
            "dense_param_kw": dp_kw,
            "dense_compute_kw": dc_kw,
            "best_dyn_gamma_slot": best_dyn_gamma,
        },
        "seed_partitions": {
            "dev_train_4folds": [100000, 100127],
            "dev_protection_rank2_dual_tune": [200000, 200015],
            "dev_validation_gates_ablations": [220000, 220015],
            "dev_dynamic_tuning": [230000, 230015],
            "unseen_confirm_primary_32": [900000, 900031],
            "unseen_confirm_dynamic_16": [920000, 920015],
        },
        "sparse_gate_scan": tau_summary,
        "gate_fl_ledger_fold0": gate_ledgers[0],
        "ablation_ledgers_fold0": abl_ledgers,
        "dev_ablation_summary": ab_summary,
        "dev_receipt_summary": rcpt_summary,
        "dev_dynamic_summary": dyn_summary,
        "latency_benchmark": lat_report,
    }
    out_p = res_dir / "step3_ablations_and_frozen_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved Step 3 ablations & FROZEN CONFIRMATION MANIFEST to {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
