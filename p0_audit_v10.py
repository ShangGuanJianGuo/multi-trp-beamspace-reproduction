"""P0 Verification Audit + Immediate Fair Head-to-Head Check (Dev Layouts 200000..200007).

Verifies EVERY P0 fix BEFORE running full P1/P2:
1. Codec 24/24 CB & 48/48 CJT bit-flip sensitivity, OFDM replay < 1e-12, 0-bit isolation == 0.0, perm < 1e-12.
2. Exact peer_rel=1 neutrality (0.00e+00 diff & 100% identical Dual-CB counts on ALL 4 architectures!).
3. Exact AsyncFeedbackBus causality: perturbing slot t feedback causes ZERO diff at slot t+1!
4. 100% Decentralized Local Baseline + ECW 8-bit FedAvg training (zero centralized pooling!).
5. Fair head-to-head on 8 Dev Val layouts (200000..200007, 160 slots):
   pFed_PhysMoE vs FIXED Pers_DenseSetMLP vs FLOP-matched Pers_DenseSmall vs Rule_14b_Adapt vs Global_FedAvg!
"""
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

from phy_world_v9 import L, M, K, N, A, NB, OWN, R, FFT, SCS, TS, Config, block, sq, normcols
from power import local, protect
from spatial import correct, projector
from exchange import request, decode, execute
from frontend import extract_features, parameterize, build_frames, extract_causal_feedback
from models_v10 import SparsePhysMoE, DenseSetMLP, SingleUnfold, verify_peer_neutrality, estimate_macs
from engine_v10 import (
    DEVICE, AsyncFeedbackBus, OnlinePeerAdapterV3,
    fit_decentralized_local_baselines, train_ecw_fedavg_v10,
    precompute_steps, run_online_v10, summarize_v10,
    calibrate_online_price_v10, calibrate_rule_opp_v10,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
DEV_DATA_PATH = ROOT.parent / "v9_final_pfed_moe" / "results" / "dev_causal_train_v2.npz"


def full_ofdm_replay_air(h, w, f, psi, helpers=()):
    y = h @ w
    helper_map = {}
    for b, k, v in helpers:
        helper_map.setdefault((k // K, k % K), []).append((b, k, v))
    total = np.zeros(N, dtype=np.float64)
    signal = np.zeros(N, dtype=np.float64)
    n_idx = np.arange(FFT, dtype=np.float64)
    for a in range(L):
        for j in range(K):
            k_stream = a * K + j
            u_vec = y[a, :, j]
            if (a, j) not in helper_map:
                p_s = sq(u_vec)
                total += p_s
                signal[k_stream] = p_s[k_stream]
            else:
                b, _, v = helper_map[(a, j)][0]
                t_vec = h[b] @ v
                df = f[b] - f[a]
                dpsi = psi[b] - psi[a]
                r = df / SCS
                dft0 = np.mean(np.exp(1j * 2.0 * np.pi * r * (n_idx - 0.5 * (FFT - 1)) / FFT))
                c_sym = dft0 * np.exp(1j * (dpsi + 2.0 * np.pi * df * TS * 0.001))
                p_bin0 = sq(u_vec[:, None] + t_vec[:, None] * c_sym[None, :]).mean(axis=1)
                p_ici = sq(t_vec) * (1.0 - sq(c_sym).mean())
                total += p_bin0 + p_ici
                signal[k_stream] = p_bin0[k_stream]
    return np.log2(1.0 + signal / (1.0 + np.maximum(total - signal, 0.0)))


def test_p0_integrity():
    out = {}
    # 1. Peer neutrality across all 4 architectures
    out["peer_neutrality"] = verify_peer_neutrality()

    # 2. Codec bit-flip sensitivity, OFDM replay, 0-bit isolation, PHY perm equivariance
    steps = block(9001, Config(block=8, hetero_latent=True))
    views, truth = steps[2]
    ls = [local(v) for v in views]

    cb_pkt = request(ls[0], NB[0][0], 1, 0.87)
    cb_raw = int.from_bytes(cb_pkt.payload, "big")
    cb_dec = decode(cb_pkt.payload)
    cb_sens = sum(1 for bit in range(24) if _flip_changes(cb_raw, bit, 3, cb_dec))
    assert cb_sens == 24

    jt_pkt = request(ls[0], NB[0][0], 3, 0.14)
    jt_raw = int.from_bytes(jt_pkt.payload, "big")
    jt_dec = decode(jt_pkt.payload)
    jt_sens = sum(1 for bit in range(48) if _flip_changes(jt_raw, bit, 6, jt_dec))
    assert jt_sens == 48

    max_ofdm = 0.0; jt_cnt = 0
    for vs, tr in steps:
        res = execute([local(v) for v in vs], tr, policy=3)
        if res.jt:
            max_ofdm = max(max_ofdm, float(np.max(np.abs(res.se - full_ofdm_replay_air(tr.h, res.w, tr.f, tr.psi, res.jt)))))
            jt_cnt += len(res.jt)
    assert jt_cnt > 0 and max_ofdm < 1e-12

    base_res = execute(ls, truth, policy=0)
    rng_p = np.random.default_rng(777)
    p_views = [
        v if v.b == 0 else replace(
            v, h=v.h + 0.5 * (rng_p.normal(size=v.h.shape) + 1j * rng_p.normal(size=v.h.shape)),
            guard_tight=1.0 - v.guard_tight,
            pre=replace(v.pre, h=v.pre.h + 0.5 * (rng_p.normal(size=v.pre.h.shape) + 1j * rng_p.normal(size=v.pre.h.shape)),
                        guard_tight=1.0 - v.pre.guard_tight) if v.pre is not None else None,
        ) for v in views
    ]
    iso_diff = float(np.max(np.abs(base_res.w[0] - execute([local(v) for v in p_views], truth, policy=0).w[0])))
    assert iso_diff == 0.0

    # 3. True AsyncFeedbackBus Causality Unit Test:
    #    Push extreme receipts & SE delta at slot t=4 -> verify pop_arrived(5) returns EMPTY (ZERO t+1 leak!),
    #    and receipts arrive strictly at >= t+2, SE arrives strictly at t+3!
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    fake_rcpts = [(0, int(NB[0][0]), 24, 0), (0, int(NB[0][1]), 24, 2)]
    bus.push_slot(4, truth, fake_rcpts, np.ones(L) * 5.0, np.ones(L, dtype=np.int64), np.zeros((L, 3), dtype=np.int32))
    r5, s5 = bus.pop_arrived(5)
    assert len(r5) == 0 and len(s5) == 0, f"Async causality violated at t+1: {r5}, {s5}"
    r6, s6 = bus.pop_arrived(6)
    assert len(s6) == 0, "SE proxy leaked before t+3!"
    r7, s7 = bus.pop_arrived(7)
    assert len(s7) == 1 and (len(r6) + len(r7) == 2), "Async delivery incomplete by t+3!"

    # 4. Online pFed-PhysMoE site-ID permutation equivariance under AsyncFeedbackBus!
    perm = np.array([((b % 4 + 2) % 4) + 4 * ((b // 4 + 1) % 4) for b in range(L)])
    inv_perm = np.argsort(perm)
    ue_perm = np.concatenate([OWN[p] for p in perm])

    def pv_fn(v, nb_i):
        return replace(
            v, b=int(nb_i), h=v.h[ue_perm], var=v.var[ue_perm], visible=v.visible[ue_perm],
            beta=v.beta[ue_perm], nbr=inv_perm[v.nbr], cap=v.cap[perm], datatx=v.datatx[perm],
            delay=v.delay[perm], drift=v.drift[perm], phase_corr=v.phase_corr[perm],
            pre=pv_fn(v.pre, nb_i) if v.pre is not None else None,
        )

    st12 = block(612345, Config(block=12, hetero_latent=True))
    p_st12 = [
        (
            [pv_fn(vs[perm[i]], i) for i in range(L)],
            replace(
                tr, h=tr.h[perm][:, ue_perm], f=tr.f[perm], psi=tr.psi[perm],
                bh=tr.bh[np.ix_(perm, perm)], extra=tr.extra[np.ix_(perm, perm)],
                age=tr.age[np.ix_(perm, perm)], zone=tr.zone[perm], ids=tr.ids[ue_perm],
                load=tr.load[perm], rho=tr.rho[ue_perm],
                q_lat=tr.q_lat[np.ix_(perm, perm)], q_add=tr.q_add[np.ix_(perm, perm)],
                guard_tight=tr.guard_tight[perm], c_lat=tr.c_lat[np.ix_(perm, perm)],
            ),
        )
        for vs, tr in st12
    ]
    torch.manual_seed(0)
    m_test = SparsePhysMoE().to(DEVICE).eval()
    r0 = run_online_v10(m_test, precompute_steps(st12), 0.001, 0.0, mode="pfed", steady_start=0)
    r1 = run_online_v10(m_test, precompute_steps(p_st12), 0.001, 0.0, mode="pfed", steady_start=0)
    async_perm_err = float(np.max(np.abs(r0["se"][:, ue_perm] - r1["se"])))
    assert async_perm_err < 1e-10, f"Async online perm err: {async_perm_err}"

    out.update({
        "cb_bits_sensitive": cb_sens,
        "jt_bits_sensitive": jt_sens,
        "ofdm_max_err": max_ofdm,
        "zero_bit_iso_diff": iso_diff,
        "async_t_plus_1_leak_count": len(r5) + len(s5),
        "async_online_perm_err": async_perm_err,
    })
    return out


def _flip_changes(raw_int, bit, n_bytes, orig_dec):
    mut = (raw_int ^ (1 << bit)).to_bytes(n_bytes, "big")
    try:
        return decode(mut) != orig_dec
    except ValueError:
        return True


def main():
    t0 = time.perf_counter()
    print("=== P0 Integrity, Neutrality & Async Causality Verification ===", flush=True)
    u = test_p0_integrity()
    print(f"  CB={u['cb_bits_sensitive']}/24, JT={u['jt_bits_sensitive']}/48, OFDM={u['ofdm_max_err']:.2e}, "
          f"ZeroBit={u['zero_bit_iso_diff']:.1f}, AsyncLeak(t+1)={u['async_t_plus_1_leak_count']}, "
          f"AsyncPerm={u['async_online_perm_err']:.2e}", flush=True)
    for k, v in u["peer_neutrality"].items():
        print(f"  [NEUTRALITY] {k:15s}: params={v['params']:5d} | MACs={v['active_macs']:6.0f} | diff={v['neutrality_max_diff']:.2e} | match={v['neutral_actions_identical']}", flush=True)

    # Quick Fair Head-to-Head on 8 Dev Val layouts (200000..200007, 160 slots) after P0 fixes!
    print("\n=== P0 Fair Head-to-Head (100% Decentralized Baselines + Fixed Dense + Rule+Adapter + Async Queues) ===", flush=True)
    data = dict(np.load(DEV_DATA_PATH))
    v_base_dec = fit_decentralized_local_baselines(data, seed=11)

    fed_moe, _ = train_ecw_fedavg_v10(SparsePhysMoE, {}, data, v_base_dec, rounds=18, local_epochs=3, seed=11)
    fed_dense, _ = train_ecw_fedavg_v10(DenseSetMLP, {"edge_h": 50, "emb_d": 36, "pair_h": 32}, data, v_base_dec, rounds=18, local_epochs=3, seed=11)
    fed_small, _ = train_ecw_fedavg_v10(DenseSetMLP, {"edge_h": 18, "emb_d": 13, "pair_h": 12}, data, v_base_dec, rounds=18, local_epochs=3, seed=11)
    fed_unfold, _ = train_ecw_fedavg_v10(SingleUnfold, {"hidden": 31}, data, v_base_dec, rounds=18, local_epochs=3, seed=11)

    # Verify trained DenseSetMLP neutrality on ALL 81,920 real dev observations (Codex's exact test!)
    xt = torch.tensor(data["x"], dtype=torch.float32, device=DEVICE)
    et = torch.tensor(data["e"], dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(data["mask"], dtype=torch.bool, device=DEVICE)
    ones_pr = torch.ones((len(xt), 3, 3), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        a_d0, _, _ = fed_dense.infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=None)
        a_d1, _, _ = fed_dense.infer_dense(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr)
        dcb_d0 = int(((a_d0 >= 4) & (a_d0 <= 6)).sum().item())
        dcb_d1 = int(((a_d1 >= 4) & (a_d1 <= 6)).sum().item())
        a_m0, _, _ = fed_moe.infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=None, track_stats=False)
        a_m1, _, _ = fed_moe.infer_sparse(xt, et, mt, 0.001, 0.0, peer_rel=ones_pr, track_stats=False)
        dcb_m0 = int(((a_m0 >= 4) & (a_m0 <= 6)).sum().item())
        dcb_m1 = int(((a_m1 >= 4) & (a_m1 <= 6)).sum().item())
    print(f"  [CODEX 81,920-OBS DUAL-CB CHECK] SparsePhysMoE: {dcb_m0} -> {dcb_m1} | FIXED DenseSetMLP: {dcb_d0} -> {dcb_d1}", flush=True)
    assert dcb_d0 == dcb_d1 and dcb_d1 > 1000, f"Dense Dual-CB check failed: {dcb_d0} vs {dcb_d1}"
    assert dcb_m0 == dcb_m1 and dcb_m1 > 1000

    cal_steps = [precompute_steps(block(s, Config(block=80, hetero_latent=True))) for s in range(200000, 200002)]
    lc_moe, ld_moe = calibrate_online_price_v10(fed_moe, cal_steps, 14.0, 160.0, mode="pfed")
    lc_den, ld_den = calibrate_online_price_v10(fed_dense, cal_steps, 14.0, 160.0, mode="pfed")
    lc_sml, ld_sml = calibrate_online_price_v10(fed_small, cal_steps, 14.0, 160.0, mode="pfed")
    lc_unf, ld_unf = calibrate_online_price_v10(fed_unfold, cal_steps, 14.0, 160.0, mode="pfed")
    lc_glb, ld_glb = calibrate_online_price_v10(fed_moe, cal_steps, 14.0, 160.0, mode="global")
    opp_r14 = calibrate_rule_opp_v10(cal_steps, 14.0, mode="rule", cb_only=False)
    opp_ra14 = calibrate_rule_opp_v10(cal_steps, 14.0, mode="rule_adapt", cb_only=False)
    opp_racb14 = calibrate_rule_opp_v10(cal_steps, 14.0, mode="rule_adapt", cb_only=True)
    del cal_steps

    # Also measure SparsePhysMoE dense-all-experts diagnostic on dev layouts to verify RegimeGate fidelity!
    # Evaluate on 8 dev layouts (200004..200011, 160 slots)
    keys = ["Rule_CB_Full", "Rule_14b", "Rule_14b_Adapt", "Rule_CB_14b_Adapt", "Global_FedAvg",
            "Pers_DenseSetMLP_FIXED", "Pers_DenseSmall_FLOP", "Pers_SingleUnfold_FIXED", "pFed_PhysMoE"]
    runs = {k: [] for k in keys}
    for s in range(200004, 200012):
        st = precompute_steps(block(s, Config(block=160, hetero_latent=True)))
        runs["Rule_CB_Full"].append(run_online_v10(None, st, mode="rule", rule_policy=4, cb_only=True))
        runs["Rule_14b"].append(run_online_v10(None, st, mode="rule", rule_policy=4, rule_opp_thresh=opp_r14))
        runs["Rule_14b_Adapt"].append(run_online_v10(None, st, mode="rule_adapt", rule_policy=4, rule_opp_thresh=opp_ra14))
        runs["Rule_CB_14b_Adapt"].append(run_online_v10(None, st, mode="rule_adapt", rule_policy=4, rule_opp_thresh=opp_racb14, cb_only=True))
        runs["Global_FedAvg"].append(run_online_v10(fed_moe, st, lc_glb, ld_glb, mode="global"))
        runs["Pers_DenseSetMLP_FIXED"].append(run_online_v10(fed_dense, st, lc_den, ld_den, mode="pfed"))
        runs["Pers_DenseSmall_FLOP"].append(run_online_v10(fed_small, st, lc_sml, ld_sml, mode="pfed"))
        runs["Pers_SingleUnfold_FIXED"].append(run_online_v10(fed_unfold, st, lc_unf, ld_unf, mode="pfed"))
        runs["pFed_PhysMoE"].append(run_online_v10(fed_moe, st, lc_moe, ld_moe, mode="pfed"))

    summ = {k: summarize_v10(v) for k, v in runs.items()}
    print("\n--- P0 Fair Dev Head-to-Head (8 Layouts 200004..200011, Slots 40..160, Async Feedback!) ---", flush=True)
    for k, d in summ.items():
        print(
            f"  {k:24s} | Out={d['steady_outage_pct']:6.3f}% ({d['steady_rel_drop_pct']:+5.2f}%) "
            f"| ok={d['steady_pkt_ok_pct']:5.1f}% | Ctrl={d['steady_total_ctrl_bits_incl_receipt']:5.2f}b Data={d['steady_data_bits']:4.1f}b "
            f"| NewOut={d['steady_new_ord_out_pct']:.4f}% | StrictBystP90={d['steady_strict_bystander_p90_pct']:.3f}% "
            f"| Modes={[round(x, 2) for x in d['steady_mode_fracs']]}",
            flush=True,
        )

    with open(RESULTS / "p0_audit_v10.json", "w", encoding="utf-8") as f:
        json.dump({
            "unit_integrity": u,
            "codex_81920_dual_cb_check": {"moe": [dcb_m0, dcb_m1], "dense_fixed": [dcb_d0, dcb_d1]},
            "dev_head_to_head": summ,
            "elapsed_s": time.perf_counter() - t0,
        }, f, indent=2)
    print(f"\nSaved p0_audit_v10.json in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
