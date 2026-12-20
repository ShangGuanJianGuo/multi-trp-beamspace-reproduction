"""V10.1-WCL P1 Studies: Full Sender CPU Latency, Single-Factor Heterogeneity (with Trained Neural CJT!),
and 16-Layout Two-Shock Dynamic Non-Stationary Suite (`820000..820015`, switch_slot=80 & guard_switch_slot=160).
"""
import time
import numpy as np
import torch

from phy_world_v10_1 import L, R, DATA, Config, block
from frontend import GLOBAL_DIM, PAIR, extract_features, parameterize, build_frames
from models_v10_1 import SparsePhysMoE, DenseSetMLP, SingleUnfold, estimate_macs, CTRL_COSTS, DATA_COSTS
from engine_v10_1 import (
    OnlinePeerAdapterV3, precompute_steps, run_online_v10_1,
    summarize_v10_1, summarize_dynamic_v10_1,
    calibrate_online_price_v10_1, paired_exact_stats, holm_bonferroni,
)


def benchmark_sender_cpu_v10_1(moe: SparsePhysMoE, moe2: SparsePhysMoE, dense: DenseSetMLP,
                               matched: DenseSetMLP, unfold: SingleUnfold, sample_steps,
                               lam_c_moe, lam_d_moe, lam_c_den, lam_d_den,
                               lam_c_mat, lam_d_mat, lam_c_unf, lam_d_unf):
    """Benchmark full sender-side single-thread CPU pipeline + PyTorch forward-hook sparse dispatch."""
    prev_th = torch.get_num_threads()
    torch.set_num_threads(1)

    moe_c = SparsePhysMoE(dual_mode="decomp").to("cpu"); moe_c.load_state_dict(moe.state_dict()); moe_c.eval()
    moe2_c = SparsePhysMoE(disabled_modes=(3,), dual_mode="decomp").to("cpu"); moe2_c.load_state_dict(moe2.state_dict()); moe2_c.eval()
    den_c = DenseSetMLP(edge_h=50, emb_d=36, pair_h=32, dual_mode="decomp").to("cpu"); den_c.load_state_dict(dense.state_dict()); den_c.eval()
    mat_c = DenseSetMLP(edge_h=21, emb_d=15, pair_h=14, dual_mode="decomp").to("cpu"); mat_c.load_state_dict(matched.state_dict()); mat_c.eval()
    unf_c = SingleUnfold(hidden=31, dual_mode="decomp").to("cpu"); unf_c.load_state_dict(unfold.state_dict()); unf_c.eval()

    contexts = []
    for ls, _, _ in sample_steps:
        gx, ex, mk, nbr_ids = extract_features(ls)
        for a in range(L):
            contexts.append(([ls[a]], gx[a : a + 1], ex[a : a + 1], mk[a : a + 1], nbr_ids[a : a + 1]))
            if len(contexts) >= 1024:
                break
        if len(contexts) >= 1024:
            break

    adapter = OnlinePeerAdapterV3(use_receipts=True)
    # Seed realistic heterogeneous peer states (6/8 clean, 2/8 degraded) so hook timing reflects realistic personalized routing!
    adapter.arr_ok[:] = 18.0; adapter.arr_tot[:] = 20.0
    adapter.cb_ok[:] = 15.0; adapter.cb_arr[:] = 18.0
    for a in range(L):
        for b_bad in ((a + 1) % L, (a + 4) % L):
            adapter.arr_ok[a, b_bad] = 3.0; adapter.arr_tot[a, b_bad] = 20.0
            adapter.cb_ok[a, b_bad] = 1.0; adapter.cb_arr[a, b_bad] = 10.0

    # 1. PyTorch forward-hook sparse dispatch audit on exact 1,024 personalized single-TRP slots!
    hooks = {"gate": 0, "scb": 0, "dcb": 0, "cjt": 0}
    h0 = moe_c.gate.register_forward_hook(lambda m, i, o: hooks.__setitem__("gate", hooks["gate"] + 1))
    h1 = moe_c.exp_scb.register_forward_hook(lambda m, i, o: hooks.__setitem__("scb", hooks["scb"] + 1))
    h2 = moe_c.exp_dcb.register_forward_hook(lambda m, i, o: hooks.__setitem__("dcb", hooks["dcb"] + 1))
    h3 = moe_c.exp_cjt.register_forward_hook(lambda m, i, o: hooks.__setitem__("cjt", hooks["cjt"] + 1))
    moe_c.reset_dispatch_stats()
    with torch.no_grad():
        for _, gx1, ex1, mk1, nb1 in contexts:
            pr1 = torch.tensor(adapter.query(nb1)[0], dtype=torch.float32)
            moe_c.infer_sparse(torch.tensor(gx1), torch.tensor(ex1), torch.tensor(mk1), lam_c_moe, lam_d_moe, peer_rel=pr1, track_stats=True)
    h0.remove(); h1.remove(); h2.remove(); h3.remove()
    assert hooks["gate"] == len(contexts)
    assert hooks["scb"] + hooks["dcb"] + hooks["cjt"] == int(moe_c.dispatch_counts[1:].sum())

    # 2. Pure embedded float32 NumPy single-thread CPU benchmark (INCLUDING adapter.query + decomp + parameterize + build_frames)
    def silu(z):
        return z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def sp(z):
        return np.log1p(np.exp(np.clip(z, -20.0, 20.0))) - 0.15

    def lin(layer):
        return layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()

    p0, p1_idx = PAIR[:, 0], PAIR[:, 1]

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

    def make_moe_np(mdl, lc, ld):
        gw1, gb1 = lin(mdl.gate.fc1); gw2, gb2 = lin(mdl.gate.fc2); gw3, gb3 = lin(mdl.gate.fc3)
        s1w, s1b = lin(mdl.exp_scb.fc1); s2w, s2b = lin(mdl.exp_scb.fc2); shw, shb = lin(mdl.exp_scb.head)
        de1w, de1b = lin(mdl.exp_dcb.e1); de2w, de2b = lin(mdl.exp_dcb.e2); demw, demb = lin(mdl.exp_dcb.edge_marg)
        dp1w, dp1b = lin(mdl.exp_dcb.p1); dsw, dsb = lin(mdl.exp_dcb.sym_head); dpw, dpb = lin(mdl.exp_dcb.split_head)
        has_cjt = mdl.exp_cjt is not None
        if has_cjt:
            c1w, c1b = lin(mdl.exp_cjt.fc1); c2w, c2b = lin(mdl.exp_cjt.fc2); chw, chb = lin(mdl.exp_cjt.head)
        pr_vec = np.array([np.log1p(lc * 100.0), np.log1p(ld * 10000.0)], dtype=np.float32)

        def run_fn(x1, e1, m1, pr1):
            e_aug, c1, c2, c3 = phys_cues_np(x1, e1)
            m_scb = m1[1:4]; m_dcb = m1[4:7]; m_jt = m1[7:10]
            cb_r = pr1[:, 0]; jt_r = pr1[:, 1] * pr1[:, 2]
            wc1_s = np.sort(c1 * cb_r * m_scb)
            ri = np.clip(0.72 * cb_r[p0], 0.0, 1.0); rj = np.clip(0.72 * cb_r[p1_idx], 0.0, 1.0)
            best_wc2 = float(((ri * (1.0 - rj) * c1[p0] + (1.0 - ri) * rj * c1[p1_idx] + ri * rj * c2) * m_dcb).max())
            marg_dcb = float(np.clip(best_wc2 - 0.72 * wc1_s[2], -1.0, 1.0))
            best_wc3 = float((c3 * jt_r * m_jt).max())
            wii_s = np.sort(e1[:, 0] * cb_r * m_scb)
            best_rsrp = float((e1[:, 2] * m_scb).max())
            best_drift = float((e1[:, 4] * m_jt).max())
            best_delay = float(np.where(m_scb, e1[:, 5], 2.0).min()) if m_scb.any() else 0.0
            cb_rm = cb_r * m_scb
            r_max = float(cb_rm.max())
            r_pair_max = float(((cb_r[p0] * cb_r[p1_idx]) * m_dcb).max())
            r_mean = float(cb_rm.sum() / max(float(m_scb.sum()), 1.0))
            jt_rmax = float((jt_r * m_jt).max())
            r_av = np.array([1.0, float(m_scb.any()), float(m_dcb.any()), float(m_jt.any()) if has_cjt else 0.0], dtype=np.float32)
            g_in = np.concatenate([
                x1, [wc1_s[2], wc1_s[1], best_wc2, marg_dcb, best_wc3, wii_s[2], wii_s[1],
                     best_rsrp, best_drift, best_delay, r_max, r_pair_max, r_mean, jt_rmax],
                r_av, pr_vec,
            ]).astype(np.float32)
            gl = np.where(r_av > 0.5, silu(silu(g_in @ gw1 + gb1) @ gw2 + gb2) @ gw3 + gb3, -1e9)
            reg = int(np.argmax(gl))
            ctrl = np.zeros((1, 3), dtype=np.float32)
            if reg == 0:
                return 0, ctrl
            xe = np.concatenate([np.broadcast_to(x1, (3, GLOBAL_DIM)), e_aug], axis=1)
            if reg == 1:
                o = silu(silu(xe @ s1w + s1b) @ s2w + s2b) @ shw + shb
                p = np.clip(sig(o[:, 0]) * cb_r, 0.0, 1.0)
                net = np.where(m_scb, p * sp(o[:, 1]) - lc * 24.0, -1e9)
                bi = int(np.argmax(net))
                if net[bi] > 0:
                    ctrl[0, 0] = o[bi, 2]; return 1 + bi, ctrl
                return 0, ctrl
            elif reg == 2:
                h = silu(silu(xe @ de1w + de1b) @ de2w + de2b)
                em = h @ demw + demb
                pm = np.clip(sig(em[:, 0]) * cb_r, 0.0, 1.0)
                gm = sp(em[:, 1])
                hi, hj = h[p0], h[p1_idx]
                ps = silu(np.concatenate([hi + hj, hi * hj], axis=1) @ dp1w + dp1b) @ dsw + dsb
                pi, pj = pm[p0], pm[p1_idx]
                ev2 = pi * (1.0 - pj) * gm[p0] + (1.0 - pi) * pj * gm[p1_idx] + (pi * pj) * sp(ps[:, 1])
                net = np.where(m_dcb, ev2 - lc * 48.0, -1e9)
                bi = int(np.argmax(net))
                if net[bi] > 0:
                    ui = float((np.concatenate([hi[bi], hj[bi]]) @ dpw + dpb)[0])
                    uj = float((np.concatenate([hj[bi], hi[bi]]) @ dpw + dpb)[0])
                    ctrl[0] = [ui, uj, ps[bi, 2]]; return 4 + bi, ctrl
                return 0, ctrl
            else:
                o = silu(silu(xe @ c1w + c1b) @ c2w + c2b) @ chw + chb
                p = np.clip(sig(o[:, 0]) * pr1[:, 1], 0.0, 1.0)
                net = np.where(m_jt, p * sp(o[:, 1]) * pr1[:, 2] - lc * 48.0 - ld * float(DATA), -1e9)
                bi = int(np.argmax(net))
                if net[bi] > 0:
                    ctrl[0, 0] = o[bi, 2]; return 7 + bi, ctrl
                return 0, ctrl
        return run_fn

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
            p1, g1, u1 = sig(eh[:, 0]), sp(eh[:, 1]), eh[:, 2]
            p3, g3, u3 = sig(eh[:, 3]), sp(eh[:, 4]), eh[:, 5]
            hi, hj = h[p0], h[p1_idx]
            ps = silu(np.concatenate([hi + hj, hi * hj], axis=1) @ mp1w + mp1b) @ mpsw + mpsb
            g2 = sp(ps[:, 1])
            ui = (np.concatenate([hi, hj], axis=1) @ mppw + mppb)[:, 0]
            uj = (np.concatenate([hj, hi], axis=1) @ mppw + mppb)[:, 0]
            cb_m, jt_m, jt_c = pr1[:, 0], pr1[:, 1], pr1[:, 2]
            pe1 = np.clip(p1 * cb_m, 0.0, 1.0)
            ev1 = pe1 * g1
            pi, pj = pe1[p0], pe1[p1_idx]
            ev2 = pi * (1.0 - pj) * g1[p0] + (1.0 - pi) * pj * g1[p1_idx] + (pi * pj) * g2
            ev3 = np.clip(p3 * jt_m, 0.0, 1.0) * (g3 * jt_c)
            ev = np.concatenate([[0.0], ev1, ev2, ev3])
            act_id = int(np.argmax(np.where(m1, ev - costs, -1e9)))
            ctrl = np.zeros((1, 3), dtype=np.float32)
            if 1 <= act_id <= 3:
                ctrl[0, 0] = u1[act_id - 1]
            elif 4 <= act_id <= 6:
                k2 = act_id - 4; ctrl[0] = [ui[k2], uj[k2], ps[k2, 2]]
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
            p = sig(o[:9]); g = sp(o[9:18]); u_raw = o[18:]
            cb_m, jt_m, jt_c = pr1[:, 0], pr1[:, 1], pr1[:, 2]
            pe1 = np.clip(p[:3] * cb_m, 0.0, 1.0)
            ev1 = pe1 * g[:3]
            pi, pj = pe1[p0], pe1[p1_idx]
            ev2 = pi * (1.0 - pj) * g[p0] + (1.0 - pi) * pj * g[p1_idx] + (pi * pj) * g[3:6]
            ev3 = np.clip(p[6:9] * jt_m, 0.0, 1.0) * (g[6:9] * jt_c)
            ev = np.concatenate([[0.0], ev1, ev2, ev3])
            act_id = int(np.argmax(np.where(m1, ev - costs, -1e9)))
            ctrl = np.zeros((1, 3), dtype=np.float32)
            if 1 <= act_id <= 3:
                ctrl[0, 0] = u_raw[act_id - 1]
            elif 4 <= act_id <= 6:
                k2 = act_id - 4; ctrl[0] = u_raw[3 + 3 * k2 : 6 + 3 * k2]
            elif 7 <= act_id <= 9:
                ctrl[0, 0] = u_raw[12 + (act_id - 7)]
            return act_id, ctrl
        return run_fn

    def time_runner(fn):
        t_nn, t_full = [], []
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
        "macs_profile_1024": {
            "SparsePhysMoE": estimate_macs(moe_c),
            "SparsePhysMoE_2Exp": estimate_macs(moe2_c),
            "DenseSetMLP": estimate_macs(den_c),
            "DenseMatched": estimate_macs(mat_c),
            "SingleUnfold": estimate_macs(unf_c),
        },
        "cpu_1t_sender_pipeline": {
            "SparsePhysMoE": time_runner(make_moe_np(moe_c, lam_c_moe, lam_d_moe)),
            "SparsePhysMoE_2Exp": time_runner(make_moe_np(moe2_c, lam_c_moe, 0.0)),
            "DenseSetMLP": time_runner(make_dense_np(den_c, lam_c_den, lam_d_den)),
            "DenseMatched": time_runner(make_dense_np(mat_c, lam_c_mat, lam_d_mat)),
            "SingleUnfold": time_runner(make_unfold_np(unf_c, lam_c_unf, lam_d_unf)),
        },
    }
    torch.set_num_threads(prev_th)
    return lat_report


def run_p1_and_dynamic_studies(fed_moe, fed_moe2, fed_dense, fed_matched, fed_unfold, prices: dict, rule_opp: dict):
    t0 = time.perf_counter()
    out = {}

    # 1. Full Sender-Side Single-Thread CPU Latency + Forward-Hook Audit
    print("\n=== P1-A: Full Sender-Side Single-Thread CPU Latency & Sparse Hook Audit ===", flush=True)
    lat_steps = precompute_steps(block(200004, Config(block=64, hetero_latent=True)))
    out["sender_cpu_latency"] = benchmark_sender_cpu_v10_1(
        fed_moe, fed_moe2, fed_dense, fed_matched, fed_unfold, lat_steps,
        prices["pFed_OP1"]["lam_ctrl"], prices["pFed_OP1"]["lam_data"],
        prices["Pers_DenseSetMLP_OP1"]["lam_ctrl"], prices["Pers_DenseSetMLP_OP1"]["lam_data"],
        prices["Pers_DenseMatched_OP1"]["lam_ctrl"], prices["Pers_DenseMatched_OP1"]["lam_data"],
        prices["Pers_SingleUnfold_OP1"]["lam_ctrl"], prices["Pers_SingleUnfold_OP1"]["lam_data"],
    )
    del lat_steps
    for m, d in out["sender_cpu_latency"]["cpu_1t_sender_pipeline"].items():
        mc = out["sender_cpu_latency"]["macs_profile_1024"][m]["avg_active_macs"]
        print(f"  {m:18s} | ProfileMACs={mc:6.0f} | NN-only P50={d['nn_only_p50_us']:5.1f}us | FULL Sender P50={d['full_sender_p50_us']:5.1f}us (P95={d['full_sender_p95_us']:5.1f}us)", flush=True)

    # 2. Single-Factor Heterogeneity Ablations on 8 Brand-New Unseen Layouts (830000..830007)
    #    FIXED: Factor C evaluates TRAINED NEURAL SparsePhysMoE vs Global AND vs 2-Exp No-CJT (NOT model=None!)
    print("\n=== P1-B: Single-Factor Heterogeneity Ablations (830000..830007, 8 layouts x 160 slots) ===", flush=True)
    sf_configs = {
        "FactorA_CongestionOnly": Config(block=160, hetero_latent=True, het_cong=True, het_guard=False, het_sync=False),
        "FactorB_URLLCGuardOnly": Config(block=160, hetero_latent=True, het_cong=False, het_guard=True, het_sync=False),
        "FactorC_SyncDriftOnly_Zone2CJT_Neural": Config(block=160, zone=2, hetero_latent=True, het_cong=False, het_guard=False, het_sync=True),
    }
    out["single_factor_ablations"] = {}
    for sf_name, sf_cfg in sf_configs.items():
        cal_cfg = Config(block=80, zone=sf_cfg.zone, hetero_latent=sf_cfg.hetero_latent,
                         het_cong=sf_cfg.het_cong, het_guard=sf_cfg.het_guard, het_sync=sf_cfg.het_sync)
        cal_st = [precompute_steps(block(s, cal_cfg)) for s in (220000, 220001)]
        if "Zone2CJT" in sf_name:
            # Zone-2 Fiber-Edge: zero data-plane surcharge (fiber available) -> directly tests trained Neural CJTExpert!
            lc_g, _ = calibrate_online_price_v10_1(fed_moe, cal_st, 16.0, 9999.0, mode="global")
            lc_p, _ = calibrate_online_price_v10_1(fed_moe, cal_st, 16.0, 9999.0, mode="pfed")
            lc_2, _ = calibrate_online_price_v10_1(fed_moe2, cal_st, 16.0, 9999.0, mode="pfed")
            r_g, r_p, r_2 = [], [], []
            for s in range(830000, 830008):
                st = precompute_steps(block(s, sf_cfg))
                r_g.append(run_online_v10_1(fed_moe, st, lc_g, 0.0, mode="global"))
                r_p.append(run_online_v10_1(fed_moe, st, lc_p, 0.0, mode="pfed"))
                r_2.append(run_online_v10_1(fed_moe2, st, lc_2, 0.0, mode="pfed"))
            sg, sp, s2 = summarize_v10_1(r_g), summarize_v10_1(r_p), summarize_v10_1(r_2)
            st_pg = paired_exact_stats(sp["per_layout_outage"], sg["per_layout_outage"], n_boot=10000, seed=42)
            st_p2 = paired_exact_stats(sp["per_layout_outage"], s2["per_layout_outage"], n_boot=10000, seed=42)
            out["single_factor_ablations"][sf_name] = {
                "Global_NeuralMoE": sg, "pFed_NeuralMoE": sp, "pFed_2Exp_NoCJT": s2,
                "paired_outage_vs_global": st_pg, "paired_outage_vs_2exp": st_p2,
            }
            print(
                f"  [{sf_name:37s}] Global={sg['steady_net_outage_pct']:6.3f}% (CJT={100*sg['steady_mode_fracs'][3]:.1f}%) "
                f"| pFed={sp['steady_net_outage_pct']:6.3f}% (CJT={100*sp['steady_mode_fracs'][3]:.1f}%) "
                f"| 2Exp={s2['steady_net_outage_pct']:6.3f}% | vsGlobal={st_pg['mean_gain']:+.3f}pp(p={st_pg['p_exact_2sided']:.4f}) "
                f"| vs2Exp={st_p2['mean_gain']:+.3f}pp(p={st_p2['p_exact_2sided']:.4f})",
                flush=True,
            )
        else:
            lc_g, ld_g = calibrate_online_price_v10_1(fed_moe, cal_st, 13.2, 160.0, mode="global")
            lc_p, ld_p = calibrate_online_price_v10_1(fed_moe, cal_st, 13.2, 160.0, mode="pfed")
            r_g, r_p = [], []
            for s in range(830000, 830008):
                st = precompute_steps(block(s, sf_cfg))
                r_g.append(run_online_v10_1(fed_moe, st, lc_g, ld_g, mode="global"))
                r_p.append(run_online_v10_1(fed_moe, st, lc_p, ld_p, mode="pfed"))
            sg, sp = summarize_v10_1(r_g), summarize_v10_1(r_p)
            stat_out = paired_exact_stats(sp["per_layout_outage"], sg["per_layout_outage"], n_boot=10000, seed=42)
            stat_ok = paired_exact_stats(sp["per_layout_ok_pct"], sg["per_layout_ok_pct"], n_boot=10000, seed=42, higher_is_better=True)
            out["single_factor_ablations"][sf_name] = {
                "Global_FedAvg": sg, "pFed_PhysMoE": sp, "paired_outage": stat_out, "paired_ok_pct": stat_ok,
            }
            print(
                f"  [{sf_name:37s}] Global={sg['steady_net_outage_pct']:6.3f}%(ok={sg['steady_pkt_ok_pct']:4.1f}%) "
                f"vs pFed={sp['steady_net_outage_pct']:6.3f}%(ok={sp['steady_pkt_ok_pct']:4.1f}%) "
                f"| dOut={stat_out['mean_gain']:+.3f}pp(p={stat_out['p_exact_2sided']:.4f}) | dOk={stat_ok['mean_gain']:+.1f}pp",
                flush=True,
            )

    # 3. 16-LAYOUT TWO-SHOCK DYNAMIC NON-STATIONARY BENCHMARK (820000..820015, 240 slots, switch=80 & guard_switch=160!)
    #    Equal-budget head-to-head of MoE vs DenseMatched vs DenseSetMLP vs Rule+Adapt vs Stationary vs Global!
    print("\n=== P1-C: 16-Layout Two-Shock Dynamic Suite (820000..820015, 240 slots, switch=80 & guard_switch=160) ===", flush=True)
    dyn_cfg = Config(block=240, hetero_latent=True, switch_slot=80, guard_switch_slot=160)
    dyn_keys = [
        "Global_FedAvg", "pFed_Stationary_g100", "Rule_CB_Adapt_g92",
        "Pers_DenseMatched_g92", "Pers_DenseSetMLP_g92", "pFed_MoE_g92",
    ]
    dyn_runs = {k: [] for k in dyn_keys}
    lc_g, ld_g = prices["Global_FedAvg_OP1"]["lam_ctrl"], prices["Global_FedAvg_OP1"]["lam_data"]
    lc_p, ld_p = prices["pFed_OP1"]["lam_ctrl"], prices["pFed_OP1"]["lam_data"]
    lc_m, ld_m = prices["Pers_DenseMatched_OP1"]["lam_ctrl"], prices["Pers_DenseMatched_OP1"]["lam_data"]
    lc_d, ld_d = prices["Pers_DenseSetMLP_OP1"]["lam_ctrl"], prices["Pers_DenseSetMLP_OP1"]["lam_data"]
    opp_ra = rule_opp["Rule_CB_14b_Adapt"]

    for idx_s, s in enumerate(range(820000, 820016)):
        st = precompute_steps(block(s, dyn_cfg))
        dyn_runs["Global_FedAvg"].append(run_online_v10_1(fed_moe, st, lc_g, ld_g, mode="global", steady_start=80))
        dyn_runs["pFed_Stationary_g100"].append(run_online_v10_1(fed_moe, st, lc_p, ld_p, mode="pfed", gamma=1.00, steady_start=80))
        dyn_runs["Rule_CB_Adapt_g92"].append(run_online_v10_1(None, st, mode="rule_adapt", gamma=0.92, rule_policy=4, rule_opp_thresh=opp_ra, cb_only=True, steady_start=80))
        dyn_runs["Pers_DenseMatched_g92"].append(run_online_v10_1(fed_matched, st, lc_m, ld_m, mode="pfed", gamma=0.92, steady_start=80))
        dyn_runs["Pers_DenseSetMLP_g92"].append(run_online_v10_1(fed_dense, st, lc_d, ld_d, mode="pfed", gamma=0.92, steady_start=80))
        dyn_runs["pFed_MoE_g92"].append(run_online_v10_1(fed_moe, st, lc_p, ld_p, mode="pfed", gamma=0.92, steady_start=80))
        if (idx_s + 1) % 4 == 0:
            print(f"  finished {idx_s + 1}/16 dynamic two-shock layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    dyn_summ = {k: summarize_dynamic_v10_1(v, shock_slots=(80, 160)) for k, v in dyn_runs.items()}
    for k, d in dyn_summ.items():
        print(
            f"  [DYN] {k:22s} | PostOut={d['steady_net_outage_pct']:6.3f}% | TransOut={d['transient_outage_pct']:6.3f}% | P5={d['steady_p5_se']:.4f} "
            f"| ok={d['steady_pkt_ok_pct']:5.1f}% | Wasted={d['steady_wasted_ctrl_bits']:4.2f}b | Resc/100b={d['steady_rescued_per_100b']:.3f} "
            f"| RecSlots={d['recovery_time_slots']:4.1f} | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b",
            flush=True,
        )

    # Paired 16-layout dynamic hypothesis tests (pFed_MoE_g92 vs every dynamic competitor!)
    dyn_pairs = [
        ("D1_MoE_vs_Global", "pFed_MoE_g92", "Global_FedAvg"),
        ("D2_MoE_vs_Stationary", "pFed_MoE_g92", "pFed_Stationary_g100"),
        ("D3_MoE_vs_DenseMatched", "pFed_MoE_g92", "Pers_DenseMatched_g92"),
        ("D4_MoE_vs_DenseSetMLP", "pFed_MoE_g92", "Pers_DenseSetMLP_g92"),
        ("D5_MoE_vs_RuleCBAdapt", "pFed_MoE_g92", "Rule_CB_Adapt_g92"),
    ]
    dyn_tests = {}
    for metric_lbl, arr_k, hib in [
        ("post_outage", "per_layout_outage", False),
        ("p5_se", "per_layout_p5", True),
        ("ok_pct", "per_layout_ok_pct", True),
        ("recovery_slots", "per_layout_recovery_slots", False),
    ]:
        fam = {}; ps = []; ns = []
        for hn, ma, mb in dyn_pairs:
            st = paired_exact_stats(dyn_summ[ma][arr_k], dyn_summ[mb][arr_k], n_boot=20000, seed=42, higher_is_better=hib)
            fam[hn] = st; ps.append(st["p_exact_2sided"]); ns.append(hn)
        for hn, hp in zip(ns, holm_bonferroni(ps)):
            fam[hn]["p_holm"] = hp
        dyn_tests[metric_lbl] = fam

    out["dynamic_two_shock_16layouts"] = dyn_summ
    out["dynamic_paired_tests"] = dyn_tests
    out["elapsed_s"] = time.perf_counter() - t0
    return out
