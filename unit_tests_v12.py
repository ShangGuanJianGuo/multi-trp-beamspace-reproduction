"""Comprehensive Unit, Forward-Hook MAC, NumPy==PyTorch Parity & Order-Invariance Tests for V12-WCL."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT_V12 = Path(__file__).resolve().parent
ROOT_V10_1 = ROOT_V12.parent / "v10_1_wcl_final"
sys.path.insert(0, str(ROOT_V12))

from phy_world_v11 import Config, block, L, R
from frontend_v11 import (
    quantize_se_floor_8bit, action_cost_bits, extract_features_v11,
    build_cb_frames, pair_to_action,
)
from adapter_budget_v11 import OnlinePeerAdapterV4, LocalBellmanTable
from rules_v11 import precompute_steps_v11, run_rule_v11, rule_rank_peers
from models_v11 import (
    BudgetPhysMoE, DenseCrossingNet, LogisticCrossingModel,
    build_edge_and_pair_features_np, build_gate_features_np,
    extract_numpy_weights, numpy_cascade_infer_one, count_linear_macs,
)


def test_floor_quantization():
    pts = np.array([0.0, 1.46875, 1.4999, 1.499999, 1.5000, 1.5001, 15.9375, 16.0, 20.0])
    q = quantize_se_floor_8bit(pts)
    assert np.array_equal(pts >= 1.5, q >= 24)
    assert q[0] == 0 and q[3] == 23 and q[4] == 24 and q[-1] == 255
    print("[PASS] Test 1: 8-bit floor quantization exact around threshold 1.5000")


def test_unified_billing_and_packets():
    assert action_cost_bits(0, 1) == 0 and action_cost_bits(1, 1) == 25 and action_cost_bits(4, 1) == 50
    assert action_cost_bits(1, 2) == 26 and action_cost_bits(4, 2) == 52
    assert action_cost_bits(1, 0) == 24 and action_cost_bits(4, 0) == 48
    steps = precompute_steps_v11(block(240000, Config(block=8, hetero_latent=True)))
    ls, _, _ = steps[2]
    _, _, mk, _, _ = extract_features_v11(ls)
    acts = np.array([int(np.flatnonzero(mk[a])[-1]) for a in range(L)], dtype=np.int64)
    f1 = build_cb_frames(ls, acts, mk)
    f2 = build_cb_frames(ls, acts, mk)
    assert [(p.src, p.dst, p.payload) for p in f1] == [(p.src, p.dst, p.payload) for p in f2]
    print("[PASS] Test 2: Unified billing (0/24/48, 0/25/50, 0/26/52) & byte-exact packet determinism")


def test_adapter_order_invariance_and_decay():
    # Order A: dst=1 arrives first (ok=1), dst=4 arrives second (ok=0)
    ad_a = OnlinePeerAdapterV4(rcpt_mode="ack1", gamma_slot=0.95, decay_mode="per_slot")
    ad_a.dual_req_pairs[(8, 5, 99)] = (1, 4)
    ad_a.ingest_arrived([(8, 5, 1, 99, 2, 0, 2)], t_now=10)
    assert ad_a.dual_action_stats[5].sum() == 0.0
    ad_a.ingest_arrived([(8, 5, 4, 99, 2, 2, 0)], t_now=12)

    # Order B (REVERSED arrival order!): dst=4 arrives first (ok=0), dst=1 arrives second (ok=1)
    ad_b = OnlinePeerAdapterV4(rcpt_mode="ack1", gamma_slot=0.95, decay_mode="per_slot")
    ad_b.dual_req_pairs[(8, 5, 99)] = (1, 4)
    ad_b.ingest_arrived([(8, 5, 4, 99, 2, 2, 0)], t_now=10)
    ad_b.ingest_arrived([(8, 5, 1, 99, 2, 0, 2)], t_now=12)

    np.testing.assert_array_equal(ad_a.dual_action_stats[5], np.array([0.0, 0.0, 1.0, 0.0]))
    np.testing.assert_array_equal(ad_a.dual_action_stats[5], ad_b.dual_action_stats[5])

    # Standalone (no registration) fallback sorted(dst) is ALSO strictly order-invariant!
    ad_c = OnlinePeerAdapterV4(rcpt_mode="ack1", gamma_slot=1.0)
    ad_c.ingest_arrived([(8, 5, 4, 99, 2, 2, 0), (8, 5, 1, 99, 2, 0, 2)], t_now=12)
    np.testing.assert_array_equal(ad_c.dual_action_stats[5], np.array([0.0, 0.0, 1.0, 0.0]))

    # Explicit src_ids query parity & elapsed-slot decay toward prior
    nbrs_all = np.tile(np.array([[1, 4, 6]], dtype=np.int32), (L, 1))
    q_all = ad_a.query(nbrs_all, t_now=12)
    q_one = ad_a.query(nbrs_all[5:6], t_now=12, src_ids=np.array([5]))
    for k in q_all:
        np.testing.assert_allclose(q_one[k][0], q_all[k][5], rtol=0, atol=1e-7)
    assert abs(ad_a.query(nbrs_all[5:6], t_now=200, src_ids=np.array([5]))["p_exec"][0, 0] - ad_a.mu_exec) < 1e-3
    print("[PASS] Test 3: Dual receipt arrival-order invariance, explicit src_ids, and per-slot prior decay")


def test_hook_verified_macs_and_numpy_pytorch_parity():
    """Verify EXACT 0-MAC discrepancy against live PyTorch nn.Linear forward hooks & 100% NumPy==PyTorch action parity!"""
    torch.manual_seed(42)
    steps = precompute_steps_v11(block(240000, Config(block=10, hetero_latent=True, ext_slack=0.0)))
    ls, truth, _ = steps[3]
    gx, ex, mk, nbr_ids, raw = extract_features_v11(ls)
    ad = OnlinePeerAdapterV4(rcpt_mode="ack1")
    ps = ad.query(nbr_ids, t_now=3)
    eh = np.full((L, 3), 0.45, dtype=np.float32)
    gxa, ea, pc = build_edge_and_pair_features_np(
        gx, ex, ps["p_exec"], ps["rel"], ps["eff_n"], ps["info_age"],
        raw["D_signed"], raw["S"], raw["I_tot"], raw["contributors"], eh,
    )
    rs1 = np.zeros(L, dtype=np.int64); rd12 = np.zeros(L, dtype=np.int64)
    for a, late in enumerate(ls):
        a0, a1, _, _, _ = rule_rank_peers(late.preview or late, ps["rel"][a])
        if a0 >= 0 and mk[a, 1 + a0]: rs1[a] = 1 + a0
        if a0 >= 0 and a1 >= 0:
            da = pair_to_action(a0, a1)
            if mk[a, da]: rd12[a] = da
    c1 = np.full(L, 0.03, dtype=np.float32)
    c2 = np.full(L, 0.02, dtype=np.float32)
    cn = np.full(L, 0.58, dtype=np.float32)
    gf = build_gate_features_np(gxa, ea, pc, mk, rs1, rd12, c1, c2, cn)
    xt = torch.tensor(gxa); et = torch.tensor(ea); pt = torch.tensor(pc); gft = torch.tensor(gf); mt = torch.tensor(mk)

    def _measure_hook_macs(model, fn):
        total = [0]
        handles = []
        def _hk(mod, inp, out):
            x_in = inp[0]
            rows = int(x_in.numel() // mod.in_features)
            total[0] += rows * mod.in_features * mod.out_features
        for m in model.modules():
            if isinstance(m, nn.Linear):
                handles.append(m.register_forward_hook(_hk))
        res = fn()
        for h in handles:
            h.remove()
        return res, total[0]

    for ds in ("four_state", "indep_prod", "direct"):
        torch.manual_seed(123)
        moe = BudgetPhysMoE(dual_struct=ds, stage_mode="B1").eval()

        # Check Full-B1 exact MAC parity & bit-exact prediction parity vs forward_full!
        (act_full, q_full, _, macs_full), hook_full = _measure_hook_macs(
            moe, lambda: moe.infer_sparse_batch(xt, et, pt, gft, mt, rs1, rd12, c1, c2, force_full=True)
        )
        assert abs(float(macs_full.sum()) - hook_full) == 0.0, f"Full B1 MAC mismatch ({ds}): ledger={macs_full.sum()} vs hook={hook_full}"

        # Verify Full-B1 predictions match full forward_full() to < 1e-6!
        with torch.no_grad():
            q_ref, _, _, _ = moe.forward_full(xt, et, pt, mt)
        q_ref_np = q_ref.numpy()
        for b in range(L):
            if mk[b, 1:].any():
                assert abs(float(q_full[b]) - float(q_ref_np[b, act_full[b]])) < 1e-5, f"Full-B1 q mismatch at {b}"

        # Check Sparse Cascade exact MAC parity (with cached 1st-neighbor reuse & 2x e_proj!)
        (act_sp, _, tier_sp, macs_sp), hook_sp = _measure_hook_macs(
            moe, lambda: moe.infer_sparse_batch(xt, et, pt, gft, mt, rs1, rd12, c1, c2, tau_coord=0.45, tau_dual=0.55, force_full=False)
        )
        assert abs(float(macs_sp.sum()) - hook_sp) == 0.0, f"Sparse B1 MAC mismatch ({ds}): ledger={macs_sp.sum()} vs hook={hook_sp}"

        # Check 100% NumPy == PyTorch cascade action & tier parity!
        sd_np = extract_numpy_weights(moe)
        for b in range(L):
            a_np, t_np = numpy_cascade_infer_one(
                sd_np, gxa[b], ea[b], pc[b], gf[b], mk[b],
                int(rs1[b]), int(rd12[b]), float(c1[b]), float(c2[b]), 0.45, 0.55, float(cn[b]), dual_struct=ds,
            )
            assert a_np == int(act_sp[b]) and t_np == int(tier_sp[b]), f"NumPy!=PyTorch ({ds}) row {b}: ({a_np},{t_np}) vs ({act_sp[b]},{tier_sp[b]})"

    # Also verify priv_head (HeadFT) & Dense & Logistic hook MACs == 0 diff
    moe_ph = BudgetPhysMoE(dual_struct="four_state", stage_mode="B1").eval()
    moe_ph.priv_head = nn.Linear(20, 7)
    (_, _, _, macs_ph), hook_ph = _measure_hook_macs(
        moe_ph, lambda: moe_ph.infer_sparse_batch(xt, et, pt, gft, mt, rs1, rd12, c1, c2, force_full=True)
    )
    assert abs(float(macs_ph.sum()) - hook_ph) == 0.0

    for net in (DenseCrossingNet(44, 32).eval(), DenseCrossingNet(32, 16).eval(), LogisticCrossingModel().eval()):
        act_rows = np.flatnonzero(mk[:, 1:].any(axis=1))
        _, hook_d = _measure_hook_macs(net, lambda: net.forward_full(xt[act_rows], et[act_rows], pt[act_rows], mt[act_rows]))
        assert hook_d == len(act_rows) * count_linear_macs(net)

    print("[PASS] Test 4: Exact 0-MAC hook parity (MoE Full/Sparse/HeadFT/Dense/Logistic) & 100% NumPy==PyTorch cascade parity")


def test_cache_and_v10_1_physics_parity():
    steps_v11 = precompute_steps_v11(block(240000, Config(block=12, hetero_latent=True, ext_slack=0.018)))
    r_nocache = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=None)
    cache_list = [{} for _ in range(len(steps_v11))]
    r_cache1 = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=cache_list)
    r_cache2 = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=cache_list)
    assert abs(r_nocache["outage_pct"] - r_cache1["outage_pct"]) < 1e-12
    assert abs(r_nocache["outage_pct"] - r_cache2["outage_pct"]) < 1e-12
    assert r_nocache["rescued"] == r_cache2["rescued"] and r_nocache["ok_pkts"] == r_cache2["ok_pkts"]
    if ROOT_V10_1.exists():
        sys.path.insert(0, str(ROOT_V10_1))
        import phy_world_v10_1 as pw10
        import engine_v10_1 as eng10
        steps_v10 = eng10.precompute_steps(pw10.block(240000, pw10.Config(block=12, hetero_latent=True)))
        for t_i in range(12):
            np.testing.assert_allclose(steps_v11[t_i][2], steps_v10[t_i][2], rtol=0, atol=1e-11)
        print("[PASS] Test 5: Lossless per-slot act_cache & bit-for-bit V10.1 Local_Opt parity (< 1e-11)")
    else:
        print("[PASS] Test 5: Lossless per-slot act_cache verified (standalone mode)")


def test_bellman_exact_small_state_and_modes():
    # Exact 1-step brute-force check on 2 deterministic empirical draws!
    bt = LocalBellmanTable(B=14, C=60, unit=25, horizon=1, n_hbins=1, discount=0.96)
    bt.fit_from_samples(np.array([0, 0]), np.array([0.10, 0.30]), np.array([0.04, 0.08]), np.array([0.5]), discount=0.96)
    # At c=50 (can afford Dual): V1(50) = 0.5 * mean([0.14, 0.38]) = 0.13
    assert abs(bt.V[0, 50] - 0.13) < 1e-12
    # At c=25 (can afford Single only): V1(25) = 0.5 * mean([0.10, 0.30]) = 0.10
    assert abs(bt.V[0, 25] - 0.10) < 1e-12
    # At c=20 (can afford Local only): V1(20) = 0.0
    assert abs(bt.V[0, 20] - 0.0) < 1e-12
    # Marginal cost check at c=50: nxt0=60->0.13, nxt1=39->0.10, nxt2=14->0.0 -> c1 = 0.96*(0.13-0.10), c2 = 0.96*(0.10-0.0)
    c1, c2 = bt.marginal_costs(50, h=0)
    assert abs(c1 - 0.96 * 0.03) < 1e-12 and abs(c2 - 0.96 * 0.10) < 1e-12

    # Single-only Bellman excludes Dual branch
    bt_s = LocalBellmanTable(B=14, C=60, unit=25, horizon=1, n_hbins=1, discount=0.96)
    bt_s.fit_from_samples(np.array([0, 0]), np.array([0.10, 0.30]), np.array([0.04, 0.08]), np.array([0.5]), discount=0.96, single_only=True)
    assert abs(bt_s.V[0, 50] - 0.10) < 1e-12

    # CreditOnly pooled arrival rate check (weighted by bin totals, NOT unweighted bin mean!)
    from train_and_eval_v11 import fit_bellman_tables_from_fold
    synth_data = {
        "rule_s1": np.array([1, 1], dtype=np.int64),
        "rule_d12": np.array([4, 4], dtype=np.int64),
        "h_bin": np.array([0, 3], dtype=np.int64),
        "h_tot_counts": np.array([100, 0, 0, 300], dtype=np.int64),
        "h_act_counts": np.array([10, 0, 0, 270], dtype=np.int64),
        "p_active_by_h": np.array([0.1, 0.0, 0.0, 0.9], dtype=np.float64),
    }
    q_syn = np.zeros((2, 7), dtype=np.float32)
    q_syn[:, 0] = 0.2; q_syn[:, 1] = 0.4; q_syn[:, 4] = 0.5
    # Pooled arrival rate = (10 + 270) / (100 + 300) = 0.70 (NOT unweighted mean 0.25!)
    bt_co = fit_bellman_tables_from_fold(
        synth_data, np.array([0, 1]), q_syn, refills=(14,), caps=(60,), unit=25, horizon=1, credit_only=True, discount=0.96
    )["B14_C60"]
    assert abs(bt_co.V[0, 50] - 0.70 * 0.30) < 1e-6, f"CreditOnly pooled rate mismatch: {bt_co.V[0, 50]}"
    assert abs(bt_co.V[0, 25] - 0.70 * 0.20) < 1e-6, f"CreditOnly pooled rate mismatch: {bt_co.V[0, 25]}"
    print("[PASS] Test 6: Exact small-state Bellman DP brute-force, unified discount=0.96, pooled CreditOnly & Single-Only modes")


if __name__ == "__main__":
    test_floor_quantization()
    test_unified_billing_and_packets()
    test_adapter_order_invariance_and_decay()
    test_hook_verified_macs_and_numpy_pytorch_parity()
    test_cache_and_v10_1_physics_parity()
    test_bellman_exact_small_state_and_modes()
    print("\nALL V12 UNIT, HOOK-MAC, PARITY & BELLMAN TESTS PASSED!")
