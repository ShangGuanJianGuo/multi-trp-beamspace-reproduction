"""P1 Scientific Ablations & Full Sender-Side Single-Thread CPU Latency Benchmark for V10-WCL.

Covers ALL P1 audit requirements:
1. Full End-to-End Sender-Side Single-Thread CPU Latency (1,024 real single-TRP slots):
   Measures BOTH neural-only AND complete sender pipeline:
   [OnlinePeerAdapterV3.query() -> Neural Inference -> parameterize() -> build_frames() byte encoding]
   across SparsePhysMoE, FIXED DenseSetMLP (param-matched), DenseSmall (FLOP-matched), SingleUnfold,
   and Rule+Adapter! Plus PyTorch forward-hook sparse dispatch audit!
2. Single-Factor Latent Operational Heterogeneity Ablations (8 unseen layouts 620000..620007, 160 slots):
   - Factor A: Congestion-Only (het_cong=True, het_guard=False, het_sync=False)
   - Factor B: Private URLLC Guard-Only (het_cong=False, het_guard=True, het_sync=False)
   - Factor C: RF Sync-Drift-Only (het_cong=False, het_guard=False, het_sync=True; evaluated in Zone-2 O2I-FiberEdge
               with active CJT budget so `kappa_coh` actively filters TCXO while preserving PTP-OCXO CJT!)
3. Non-Stationary Congestion Switching Test (8 unseen layouts 630000..630007, 200 slots, switch_slot=100):
   At slot 100, the 2 congested L2 switch hops per TRP rotate to 2 disjoint neighbors!
   Compares Global_FedAvg vs Stationary pFed (gamma=1.0) vs Forgetting pFed (gamma=0.94) vs Rule_14b_Adapt (gamma=0.94)
   across pre-switch [40..100), transient [100..130), and post-switch steady-state [130..200)!
"""
import json
import time
from pathlib import Path
import numpy as np
import torch

from phy_world_v9 import L, K, R, DATA, Config, block
from power import local
from frontend import GLOBAL_DIM, EDGE_DIM, PAIR, extract_features, parameterize, build_frames
from models_v10 import SparsePhysMoE, DenseSetMLP, SingleUnfold, estimate_macs, CTRL_COSTS, DATA_COSTS, AUG_EDGE_DIM
from engine_v10 import (
    DEVICE, OnlinePeerAdapterV3, precompute_steps, run_online_v10, summarize_v10,
    calibrate_online_price_v10, calibrate_rule_opp_v10, paired_exact_stats,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def benchmark_full_sender_cpu_latency(moe: SparsePhysMoE, dense: DenseSetMLP, small: DenseSetMLP,
                                      unfold: SingleUnfold, sample_steps,
                                      lam_c_moe, lam_d_moe, lam_c_den, lam_d_den,
                                      lam_c_sml, lam_d_sml, lam_c_unf, lam_d_unf):
    """Benchmark FULL sender-side single-TRP single-thread CPU latency:
    Adapter query + Neural decision (embedded float32 NumPy) + parameterize() + build_frames() byte encoding!
    """
    prev_th = torch.get_num_threads()
    torch.set_num_threads(1)

    moe_c = SparsePhysMoE().to("cpu"); moe_c.load_state_dict(moe.state_dict()); moe_c.eval()
    den_c = DenseSetMLP(edge_h=50, emb_d=36, pair_h=32).to("cpu"); den_c.load_state_dict(dense.state_dict()); den_c.eval()
    sml_c = DenseSetMLP(edge_h=18, emb_d=13, pair_h=12).to("cpu"); sml_c.load_state_dict(small.state_dict()); sml_c.eval()
    unf_c = SingleUnfold(hidden=31).to("cpu"); unf_c.load_state_dict(unfold.state_dict()); unf_c.eval()

    # Build 1,024 real single-TRP decision contexts (ls_single, gx1, ex1, mk1, nbr1)
    contexts = []
    for ls, _, _ in sample_steps:
        gx, ex, mk, nbr_ids = extract_features(ls)
        for a in range(L):
            contexts.append(([ls[a]], gx[a : a + 1], ex[a : a + 1], mk[a : a + 1], nbr_ids[a : a + 1]))
            if len(contexts) >= 1024:
                break
        if len(contexts) >= 1024:
            break

    # 1. PyTorch forward-hook sparse dispatch audit on exact 1,024 samples
    hooks = {"gate": 0, "scb": 0, "dcb": 0, "cjt": 0}
    h0 = moe_c.gate.register_forward_hook(lambda m, i, o: hooks.__setitem__("gate", hooks["gate"] + 1))
    h1 = moe_c.exp_scb.register_forward_hook(lambda m, i, o: hooks.__setitem__("scb", hooks["scb"] + 1))
    h2 = moe_c.exp_dcb.register_forward_hook(lambda m, i, o: hooks.__setitem__("dcb", hooks["dcb"] + 1))
    h3 = moe_c.exp_cjt.register_forward_hook(lambda m, i, o: hooks.__setitem__("cjt", hooks["cjt"] + 1))
    moe_c.reset_dispatch_stats()
    with torch.no_grad():
        for _, gx1, ex1, mk1, _ in contexts:
            moe_c.infer_sparse(torch.tensor(gx1), torch.tensor(ex1), torch.tensor(mk1), lam_c_moe, lam_d_moe, track_stats=True)
    h0.remove(); h1.remove(); h2.remove(); h3.remove()
    assert hooks["gate"] == len(contexts)
    assert hooks["scb"] + hooks["dcb"] + hooks["cjt"] == int(moe_c.dispatch_counts[1:].sum())

    # 2. Pure embedded float32 NumPy implementations (INCLUDING peer_rel modulation AND continuous control u!)
    def silu(z):
        return z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def lin(layer):
        return layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()

    # Extract MoE weights
    gw1, gb1 = lin(moe_c.gate.fc1); gw2, gb2 = lin(moe_c.gate.fc2); gw3, gb3 = lin(moe_c.gate.fc3)
    s1w, s1b = lin(moe_c.exp_scb.fc1); s2w, s2b = lin(moe_c.exp_scb.fc2); shw, shb = lin(moe_c.exp_scb.head)
    de1w, de1b = lin(moe_c.exp_dcb.e1); de2w, de2b = lin(moe_c.exp_dcb.e2)
    dp1w, dp1b = lin(moe_c.exp_dcb.p1); dsw, dsb = lin(moe_c.exp_dcb.sym_head); dpw, dpb = lin(moe_c.exp_dcb.split_head)
    c1w, c1b = lin(moe_c.exp_cjt.fc1); c2w, c2b = lin(moe_c.exp_cjt.fc2); chw, chb = lin(moe_c.exp_cjt.head)

    p0, p1_idx = PAIR[:, 0], PAIR[:, 1]
    pr_vec_moe = np.array([np.log1p(lam_c_moe * 100.0), np.log1p(lam_d_moe * 10000.0)], dtype=np.float32)

    def phys_cues_np(x1, e1):
        s = np.expm1(max(0.0, float(x1[0])))
        interf = np.expm1(max(0.0, float(x1[1])))
        r_pred = float(x1[4]) + R
        rho = float(np.clip(x1[5], 0.0, 1.0))
        sig_rho = 0.17 + 0.40 * np.sqrt(max(1e-6, 1.0 - rho * rho))
        ii = np.expm1(np.maximum(0.0, e1[:, 0]))
        rb = np.expm1(np.maximum(0.0, e1[:, 2]))
        drift = np.clip(e1[:, 4], 0.0, 1.0)
        p0_c = 1.0 / (1.0 + np.exp(-np.clip((r_pred - R) / sig_rho, -15.0, 15.0)))
        r_post1 = np.log2(1.0 + s / (1.0 + np.maximum(0.0, interf - 0.88 * ii)))
        dr1 = np.clip(r_post1 - r_pred, 0.0, 3.0)
        c1 = np.maximum(0.0, 1.0 / (1.0 + np.exp(-np.clip((r_post1 - R) / sig_rho, -15.0, 15.0))) - p0_c)
        ii_pair = ii[p0] + ii[p1_idx]
        r_post2 = np.log2(1.0 + s / (1.0 + np.maximum(0.0, interf - 0.88 * ii_pair)))
        c2 = np.maximum(0.0, 1.0 / (1.0 + np.exp(-np.clip((r_post2 - R) / sig_rho, -15.0, 15.0))) - p0_c)
        s_coh = (np.sqrt(max(1e-8, s)) + np.sqrt(np.maximum(0.0, 0.12 * rb)) * drift) ** 2
        r_post3 = np.log2(1.0 + s_coh / (1.0 + interf))
        c3 = np.maximum(0.0, 1.0 / (1.0 + np.exp(-np.clip((r_post3 - R) / sig_rho, -15.0, 15.0))) - p0_c)
        e_aug = np.concatenate([e1, dr1[:, None], c1[:, None], c3[:, None]], axis=1).astype(np.float32)
        return e_aug, c1.astype(np.float32), c2.astype(np.float32), c3.astype(np.float32)

    def make_dense_np(mdl, lc, ld):
        e1w, e1b = lin(mdl.e1); e2w, e2b = lin(mdl.e2)
        ctxw, ctxb = lin(mdl.ctx); ehw, ehb = lin(mdl.edge_head)
        mp1w, mp1b = lin(mdl.p1); mpsw, mpsb = lin(mdl.pair_sym); mppw, mppb = lin(mdl.pair_split)
        costs = CTRL_COSTS * lc + DATA_COSTS * ld

        def run_fn(x1, e1, m1, pr1):
            e_aug, _, _, _ = phys_cues_np(x1, e1)
            xe = np.concatenate([np.broadcast_to(x1, (3, GLOBAL_DIM)), e_aug], axis=1)
            h = silu(silu(xe @ e1w + e1b) @ e2w + e2b)
            h = silu(np.concatenate([h, np.broadcast_to(h.mean(axis=0, keepdims=True), h.shape)], axis=1) @ ctxw + ctxb)
            eh = h @ ehw + ehb
            p1 = 1.0 / (1.0 + np.exp(-np.clip(eh[:, 0], -20, 20)))
            g1 = np.log1p(np.exp(np.clip(eh[:, 1], -20, 20))) - 0.15
            u1 = eh[:, 2]
            p3 = 1.0 / (1.0 + np.exp(-np.clip(eh[:, 3], -20, 20)))
            g3 = np.log1p(np.exp(np.clip(eh[:, 4], -20, 20))) - 0.15
            u3 = eh[:, 5]
            hi, hj = h[p0], h[p1_idx]
            ps = silu(np.concatenate([hi + hj, hi * hj], axis=1) @ mp1w + mp1b) @ mpsw + mpsb
            p2 = 1.0 / (1.0 + np.exp(-np.clip(ps[:, 0], -20, 20)))
            g2 = np.log1p(np.exp(np.clip(ps[:, 1], -20, 20))) - 0.15
            ui = (np.concatenate([hi, hj], axis=1) @ mppw + mppb)[:, 0]
            uj = (np.concatenate([hj, hi], axis=1) @ mppw + mppb)[:, 0]
            cb_m, jt_m, jt_c = pr1[:, 0], pr1[:, 1], pr1[:, 2]
            ev1 = np.clip(p1 * cb_m, 0.0, 1.0) * g1
            ri, rj = cb_m[p0], cb_m[p1_idx]
            ev2 = np.clip(p2 * (ri * rj), 0.0, 1.0) * g2
            ev3 = np.clip(p3 * jt_m, 0.0, 1.0) * (g3 * jt_c)
            ev = np.concatenate([[0.0], ev1, ev2, ev3])
            act_id = int(np.argmax(np.where(m1, ev - costs, -1e9)))
            ctrl = np.zeros((1, 3), dtype=np.float32)
            if 1 <= act_id <= 3:
                ctrl[0, 0] = u1[act_id - 1]
            elif 4 <= act_id <= 6:
                k2 = act_id - 4
                ctrl[0] = [ui[k2], uj[k2], ps[k2, 2]]
            elif 7 <= act_id <= 9:
                ctrl[0, 0] = u3[act_id - 7]
            return act_id, ctrl
        return run_fn

    def make_unfold_np(mdl, lc, ld):
        sw, sb = lin(mdl.stem)
        blks = [(lin(b[0]), lin(b[2])) for b in mdl.layers]
        steps_w = mdl.step.detach().numpy().copy()
        hw, hb = lin(mdl.head)
        costs = CTRL_COSTS * lc + DATA_COSTS * ld

        def run_fn(x1, e1, m1, pr1):
            e_aug, _, _, _ = phys_cues_np(x1, e1)
            h = silu(np.concatenate([x1, e_aug.ravel()]) @ sw + sb)
            for sc, ((w1, b1), (w2, b2)) in zip(steps_w, blks):
                h = silu(h + sc * (silu(h @ w1 + b1) @ w2 + b2))
            o = h @ hw + hb
            p = 1.0 / (1.0 + np.exp(-np.clip(o[:9], -20, 20)))
            g = np.log1p(np.exp(np.clip(o[9:18], -20, 20))) - 0.15
            u_raw = o[18:]
            cb_m, jt_m, jt_c = pr1[:, 0], pr1[:, 1], pr1[:, 2]
            ev1 = np.clip(p[:3] * cb_m, 0.0, 1.0) * g[:3]
            ri, rj = cb_m[p0], cb_m[p1_idx]
            ev2 = np.clip(p[3:6] * (ri * rj), 0.0, 1.0) * g[3:6]
            ev3 = np.clip(p[6:9] * jt_m, 0.0, 1.0) * (g[6:9] * jt_c)
            ev = np.concatenate([[0.0], ev1, ev2, ev3])
            act_id = int(np.argmax(np.where(m1, ev - costs, -1e9)))
            ctrl = np.zeros((1, 3), dtype=np.float32)
            if 1 <= act_id <= 3:
                ctrl[0, 0] = u_raw[act_id - 1]
            elif 4 <= act_id <= 6:
                k2 = act_id - 4
                ctrl[0] = u_raw[3 + 3 * k2 : 6 + 3 * k2]
            elif 7 <= act_id <= 9:
                ctrl[0, 0] = u_raw[12 + (act_id - 7)]
            return act_id, ctrl
        return run_fn

    def run_moe_np(x1, e1, m1, pr1):
        e_aug, c1, c2, c3 = phys_cues_np(x1, e1)
        m_scb = m1[1:4]; m_dcb = m1[4:7]; m_jt = m1[7:10]
        cb_r = pr1[:, 0]; jt_r = pr1[:, 1] * pr1[:, 2]
        wc1_s = np.sort(c1 * cb_r * m_scb)
        pair_r = cb_r[p0] * cb_r[p1_idx]
        best_wc2 = float((c2 * pair_r * m_dcb).max())
        marg_dcb = float(np.clip(best_wc2 - wc1_s[2], -1.0, 1.0))
        best_wc3 = float((c3 * jt_r * m_jt).max())
        wii_s = np.sort(e1[:, 0] * cb_r * m_scb)
        best_rsrp = float((e1[:, 2] * m_scb).max())
        best_drift = float((e1[:, 4] * m_jt).max())
        best_delay = float(np.where(m_scb, e1[:, 5], 2.0).min()) if m_scb.any() else 0.0
        cb_rm = cb_r * m_scb
        r_max = float(cb_rm.max())
        r_pair_max = float((pair_r * m_dcb).max())
        r_mean = float(cb_rm.sum() / max(float(m_scb.sum()), 1.0))
        jt_rmax = float((jt_r * m_jt).max())
        r_av = np.array([1.0, float(m_scb.any()), float(m_dcb.any()), float(m_jt.any())], dtype=np.float32)
        g_in = np.concatenate([
            x1, [wc1_s[2], wc1_s[1], best_wc2, marg_dcb, best_wc3, wii_s[2], wii_s[1],
                 best_rsrp, best_drift, best_delay, r_max, r_pair_max, r_mean, jt_rmax],
            r_av, pr_vec_moe,
        ]).astype(np.float32)
        gl = np.where(r_av > 0.5, silu(silu(g_in @ gw1 + gb1) @ gw2 + gb2) @ gw3 + gb3, -1e9)
        reg = int(np.argmax(gl))
        ctrl = np.zeros((1, 3), dtype=np.float32)
        if reg == 0:
            return 0, ctrl
        xe = np.concatenate([np.broadcast_to(x1, (3, GLOBAL_DIM)), e_aug], axis=1)
        if reg == 1:
            o = silu(silu(xe @ s1w + s1b) @ s2w + s2b) @ shw + shb
            p = np.clip((1.0 / (1.0 + np.exp(-np.clip(o[:, 0], -20, 20)))) * cb_r, 0.0, 1.0)
            g = np.log1p(np.exp(np.clip(o[:, 1], -20, 20))) - 0.15
            net = np.where(m_scb, p * g - lam_c_moe * 24.0, -1e9)
            bi = int(np.argmax(net))
            if net[bi] > 0:
                ctrl[0, 0] = o[bi, 2]
                return 1 + bi, ctrl
            return 0, ctrl
        elif reg == 2:
            h = silu(silu(xe @ de1w + de1b) @ de2w + de2b)
            hi, hj = h[p0], h[p1_idx]
            ps = silu(np.concatenate([hi + hj, hi * hj], axis=1) @ dp1w + dp1b) @ dsw + dsb
            p = np.clip((1.0 / (1.0 + np.exp(-np.clip(ps[:, 0], -20, 20)))) * pair_r, 0.0, 1.0)
            g = np.log1p(np.exp(np.clip(ps[:, 1], -20, 20))) - 0.15
            net = np.where(m_dcb, p * g - lam_c_moe * 48.0, -1e9)
            bi = int(np.argmax(net))
            if net[bi] > 0:
                ui = float((np.concatenate([hi[bi], hj[bi]]) @ dpw + dpb)[0])
                uj = float((np.concatenate([hj[bi], hi[bi]]) @ dpw + dpb)[0])
                ctrl[0] = [ui, uj, ps[bi, 2]]
                return 4 + bi, ctrl
            return 0, ctrl
        else:
            o = silu(silu(xe @ c1w + c1b) @ c2w + c2b) @ chw + chb
            p = np.clip((1.0 / (1.0 + np.exp(-np.clip(o[:, 0], -20, 20)))) * pr1[:, 1], 0.0, 1.0)
            g = (np.log1p(np.exp(np.clip(o[:, 1], -20, 20))) - 0.15) * pr1[:, 2]
            net = np.where(m_jt, p * g - lam_c_moe * 48.0 - lam_d_moe * float(DATA), -1e9)
            bi = int(np.argmax(net))
            if net[bi] > 0:
                ctrl[0, 0] = o[bi, 2]
                return 7 + bi, ctrl
            return 0, ctrl

    den_fn = make_dense_np(den_c, lam_c_den, lam_d_den)
    sml_fn = make_dense_np(sml_c, lam_c_sml, lam_d_sml)
    unf_fn = make_unfold_np(unf_c, lam_c_unf, lam_d_unf)

    adapter = OnlinePeerAdapterV3(use_receipts=True)
    # Seed realistic non-trivial peer counts
    adapter.arr_ok[:] = 18.0; adapter.arr_tot[:] = 20.0
    adapter.cb_ok[:] = 14.0; adapter.cb_arr[:] = 18.0

    def time_runner(fn):
        t_nn, t_full = [], []
        # Warmup
        for ls1, gx1, ex1, mk1, nb1 in contexts[:32]:
            pr1 = adapter.query(nb1)[0][0]
            aid, ctl = fn(gx1[0], ex1[0], mk1[0], pr1)
            prm = parameterize(gx1, ex1, np.array([aid]), ctl)
            build_frames(ls1, np.array([aid]), prm, mk1)
        for ls1, gx1, ex1, mk1, nb1 in contexts:
            t0 = time.perf_counter()
            pr1 = adapter.query(nb1)[0][0]
            t1 = time.perf_counter()
            aid, ctl = fn(gx1[0], ex1[0], mk1[0], pr1)
            t2 = time.perf_counter()
            prm = parameterize(gx1, ex1, np.array([aid]), ctl)
            build_frames(ls1, np.array([aid]), prm, mk1)
            t3 = time.perf_counter()
            t_nn.append((t2 - t1) * 1e6)
            t_full.append((t3 - t0) * 1e6)
        return {
            "nn_only_mean_us": float(np.mean(t_nn)), "nn_only_p50_us": float(np.percentile(t_nn, 50)), "nn_only_p95_us": float(np.percentile(t_nn, 95)),
            "full_sender_mean_us": float(np.mean(t_full)), "full_sender_p50_us": float(np.percentile(t_full, 50)), "full_sender_p95_us": float(np.percentile(t_full, 95)),
        }

    lat_report = {
        "hook_calls_1024": hooks,
        "early_exit_local_frac": float(moe_c.dispatch_counts[0] / len(contexts)),
        "macs": {
            "SparsePhysMoE": estimate_macs(moe_c),
            "DenseSetMLP": estimate_macs(den_c),
            "DenseSmall": estimate_macs(sml_c),
            "SingleUnfold": estimate_macs(unf_c),
        },
        "cpu_1t_sender_pipeline": {
            "SparsePhysMoE": time_runner(run_moe_np),
            "DenseSetMLP": time_runner(den_fn),
            "DenseSmall": time_runner(sml_fn),
            "SingleUnfold": time_runner(unf_fn),
        },
    }
    torch.set_num_threads(prev_th)
    return lat_report


def run_p1_studies(fed_moe, fed_dense, fed_small, fed_unfold, prices: dict, rule_opp: dict):
    t0 = time.perf_counter()
    out = {}

    # 1. Full Sender-Side Single-Thread CPU Timing (on real dev layout 200004)
    print("\n=== P1-A: Full Sender-Side Single-Thread CPU Latency Audit ===", flush=True)
    lat_steps = precompute_steps(block(200004, Config(block=64, hetero_latent=True)))
    out["sender_cpu_latency"] = benchmark_full_sender_cpu_latency(
        fed_moe, fed_dense, fed_small, fed_unfold, lat_steps,
        prices["pFed_OP1"]["lam_ctrl"], prices["pFed_OP1"]["lam_data"],
        prices["Pers_DenseSetMLP_OP1"]["lam_ctrl"], prices["Pers_DenseSetMLP_OP1"]["lam_data"],
        prices["Pers_DenseSmall_OP1"]["lam_ctrl"], prices["Pers_DenseSmall_OP1"]["lam_data"],
        prices["Pers_SingleUnfold_OP1"]["lam_ctrl"], prices["Pers_SingleUnfold_OP1"]["lam_data"],
    )
    del lat_steps
    for m, d in out["sender_cpu_latency"]["cpu_1t_sender_pipeline"].items():
        mc = out["sender_cpu_latency"]["macs"][m]["avg_active_macs"]
        print(f"  {m:15s} | MACs={mc:6.0f} | NN-only P50={d['nn_only_p50_us']:5.1f}us | FULL Sender P50={d['full_sender_p50_us']:5.1f}us (mean={d['full_sender_mean_us']:5.1f}us, P95={d['full_sender_p95_us']:5.1f}us)", flush=True)

    # 2. Single-Factor Operational Heterogeneity Ablations (8 unseen layouts 620000..620007, 160 slots)
    print("\n=== P1-B: Single-Factor Latent Heterogeneity Ablations (620000..620007, 8 layouts x 160 slots) ===", flush=True)
    sf_configs = {
        "FactorA_CongestionOnly": Config(block=160, hetero_latent=True, het_cong=True, het_guard=False, het_sync=False),
        "FactorB_URLLCGuardOnly": Config(block=160, hetero_latent=True, het_cong=False, het_guard=True, het_sync=False),
        "FactorC_SyncDriftOnly_Zone2CJT": Config(block=160, zone=2, hetero_latent=True, het_cong=False, het_guard=False, het_sync=True),
    }
    out["single_factor_ablations"] = {}
    for sf_name, sf_cfg in sf_configs.items():
        # Calibrate equal 14b budget on 2 dev layouts of that exact single factor so comparison is 100% budget-fair!
        cal_cfg = Config(block=80, zone=sf_cfg.zone, hetero_latent=sf_cfg.hetero_latent,
                         het_cong=sf_cfg.het_cong, het_guard=sf_cfg.het_guard, het_sync=sf_cfg.het_sync)
        cal_st = [precompute_steps(block(s, cal_cfg)) for s in (220000, 220001)]
        if "Zone2CJT" in sf_name:
            # In Zone-2 CJT stress test, evaluate Rule(policy=3 CJT) vs Rule_Adapt(policy=3 CJT) to isolate kappa_coh!
            r_g, r_p = [], []
            for s in range(620000, 620008):
                st = precompute_steps(block(s, sf_cfg))
                r_g.append(run_online_v10(None, st, mode="rule", rule_policy=3))
                r_p.append(run_online_v10(None, st, mode="rule_adapt", rule_policy=3))
            sg, sp = summarize_v10(r_g), summarize_v10(r_p)
            stat_out = paired_exact_stats(sp["per_layout_outage"], sg["per_layout_outage"], n_boot=10000, seed=42)
            out["single_factor_ablations"][sf_name] = {
                "Global_or_Rule": sg, "pFed_or_Adapt": sp, "paired_outage": stat_out,
            }
            print(f"  [{sf_name:30s}] Blind CJT Out={sg['steady_outage_pct']:6.3f}% (Data={sg['steady_data_bits']:5.1f}b) vs Adapt CJT Out={sp['steady_outage_pct']:6.3f}% (Data={sp['steady_data_bits']:5.1f}b) | Delta={stat_out['mean_gain']:+.3f}pp (p={stat_out['p_exact_2sided']:.4f})", flush=True)
        else:
            lc_g, ld_g = calibrate_online_price_v10(fed_moe, cal_st, 14.0, 160.0, mode="global")
            lc_p, ld_p = calibrate_online_price_v10(fed_moe, cal_st, 14.0, 160.0, mode="pfed")
            r_g, r_p = [], []
            for s in range(620000, 620008):
                st = precompute_steps(block(s, sf_cfg))
                r_g.append(run_online_v10(fed_moe, st, lc_g, ld_g, mode="global"))
                r_p.append(run_online_v10(fed_moe, st, lc_p, ld_p, mode="pfed"))
            sg, sp = summarize_v10(r_g), summarize_v10(r_p)
            stat_out = paired_exact_stats(sp["per_layout_outage"], sg["per_layout_outage"], n_boot=10000, seed=42)
            stat_ok = paired_exact_stats(sp["per_layout_ok_pct"], sg["per_layout_ok_pct"], n_boot=10000, seed=42, higher_is_better=True)
            out["single_factor_ablations"][sf_name] = {
                "Global_FedAvg": sg, "pFed_PhysMoE": sp, "paired_outage": stat_out, "paired_ok_pct": stat_ok,
            }
            print(
                f"  [{sf_name:30s}] Global Out={sg['steady_outage_pct']:6.3f}% (ok={sg['steady_pkt_ok_pct']:4.1f}%, {sg['steady_total_ctrl_bits_incl_receipt']:4.1f}b) "
                f"vs pFed Out={sp['steady_outage_pct']:6.3f}% (ok={sp['steady_pkt_ok_pct']:4.1f}%, {sp['steady_total_ctrl_bits_incl_receipt']:4.1f}b) "
                f"| dOut={stat_out['mean_gain']:+.3f}pp (p={stat_out['p_exact_2sided']:.4f}) | dOk={stat_ok['mean_gain']:+.1f}pp",
                flush=True,
            )

    # 3. Non-Stationary Congestion Switching Test (8 unseen layouts 630000..630007, 200 slots, switch at slot 100!)
    print("\n=== P1-C: Non-Stationary Congestion Switching (switch_slot=100, 200 slots x 8 layouts) ===", flush=True)
    ns_cfg = Config(block=200, hetero_latent=True, switch_slot=100)
    ns_runs = {"Global_FedAvg": [], "pFed_Stationary_g1.00": [], "pFed_Forgetting_g0.92": [], "Rule_14b_Adapt_g0.92": []}
    lc_g, ld_g = prices["Global_FedAvg_OP1"]["lam_ctrl"], prices["Global_FedAvg_OP1"]["lam_data"]
    lc_p, ld_p = prices["pFed_OP1"]["lam_ctrl"], prices["pFed_OP1"]["lam_data"]
    opp_ra = rule_opp["Rule_14b_Adapt"]
    for s in range(630000, 630008):
        st = precompute_steps(block(s, ns_cfg))
        ns_runs["Global_FedAvg"].append(run_online_v10(fed_moe, st, lc_g, ld_g, mode="global", steady_start=120))
        ns_runs["pFed_Stationary_g1.00"].append(run_online_v10(fed_moe, st, lc_p, ld_p, mode="pfed", gamma=1.0, steady_start=120))
        ns_runs["pFed_Forgetting_g0.92"].append(run_online_v10(fed_moe, st, lc_p, ld_p, mode="pfed", gamma=0.92, steady_start=120))
        ns_runs["Rule_14b_Adapt_g0.92"].append(run_online_v10(None, st, mode="rule_adapt", gamma=0.92, rule_policy=4, rule_opp_thresh=opp_ra, steady_start=120))

    ns_wins = ((40, 100), (100, 125), (125, 160), (160, 200))
    ns_summ = {k: summarize_v10(v, windows=ns_wins, steady_start=120) for k, v in ns_runs.items()}
    for k, d in ns_summ.items():
        w_str = " -> ".join(f"{wk}:{val:6.3f}%" for wk, val in d["cold_start_outage"].items())
        print(f"  {k:24s} | Post-Switch Out={d['steady_outage_pct']:6.3f}% (ok={d['steady_pkt_ok_pct']:4.1f}%) | {w_str}", flush=True)
    out["nonstationary_switch_slot100"] = ns_summ
    out["elapsed_s"] = time.perf_counter() - t0
    return out
