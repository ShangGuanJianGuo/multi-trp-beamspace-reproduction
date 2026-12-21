"""Unit Tests for V11 Changes A (Protocol, Floor Quantization, Billing, Correlation, Forgetting, Cache, Src Indexing)."""
import sys
from pathlib import Path
import numpy as np

ROOT_V11 = Path(__file__).resolve().parent
ROOT_V10_1 = ROOT_V11.parent / "v10_1_wcl_final"
sys.path.insert(0, str(ROOT_V11))

from phy_world_v11 import Config, block, L, R
from power_v11 import local
from exchange_v11 import execute_cb
from frontend_v11 import (
    quantize_se_floor_8bit, action_cost_bits, extract_features_v11,
    build_cb_frames, extract_causal_feedback_v11,
)
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable
from rules_v11 import precompute_steps_v11, run_rule_v11


def test_floor_quantization():
    pts = np.array([0.0, 1.46875, 1.4999, 1.499999, 1.5000, 1.5001, 15.9375, 16.0, 20.0])
    q = quantize_se_floor_8bit(pts)
    expected_pass = pts >= 1.5
    decoded_pass = q >= 24
    assert np.array_equal(expected_pass, decoded_pass), f"Mismatch: {list(zip(pts, q, expected_pass, decoded_pass))}"
    assert q[0] == 0 and q[1] == 23 and q[2] == 23 and q[3] == 23 and q[4] == 24 and q[5] == 24 and q[-1] == 255
    print("[PASS] Test 1: 8-bit floor quantization exact around threshold 1.5000 (+/- 0.0001, bounds, saturation)")


def test_unified_billing_and_packets():
    assert action_cost_bits(0, 1) == 0
    assert action_cost_bits(1, 1) == 25 and action_cost_bits(3, 1) == 25
    assert action_cost_bits(4, 1) == 50 and action_cost_bits(6, 1) == 50
    assert action_cost_bits(1, 2) == 26 and action_cost_bits(4, 2) == 52
    assert action_cost_bits(1, 0) == 24 and action_cost_bits(4, 0) == 48

    steps = precompute_steps_v11(block(240000, Config(block=8, hetero_latent=True)))
    ls, truth, _ = steps[2]
    _, _, mk, _, _ = extract_features_v11(ls)
    acts = np.array([int(np.flatnonzero(mk[a])[-1]) for a in range(L)], dtype=np.int64)
    f1 = build_cb_frames(ls, acts, mk)
    f2 = build_cb_frames(ls, acts, mk)
    assert [(p.src, p.dst, p.payload) for p in f1] == [(p.src, p.dst, p.payload) for p in f2]
    print("[PASS] Test 2: Unified billing (0/25/50 & 0/26/52) and byte-exact packet determinism")


def test_adapter_src_indexing_and_dual_correlation_and_decay():
    ad = OnlinePeerAdapterV4(rcpt_mode="ack1", gamma_slot=0.95, decay_mode="per_slot")
    # Out-of-order Dual-CB receipts for src=5 (req_id=99, req_mode=2): dst=1 arrives at t=10 (ok), dst=4 arrives at t=12 (late)
    ad.ingest_arrived([(8, 5, 1, 99, 2, 0, 2)], t_now=10)
    assert ad.dual_action_stats[5].sum() == 0.0  # Incomplete dual waits for second packet
    ad.ingest_arrived([(8, 5, 4, 99, 2, 2, 0)], t_now=12)
    assert ad.dual_action_stats[5].sum() == 1.0 and ad.dual_action_stats[5, 2] == 1.0  # (1, 0) -> index 2!

    # Test single-row query with explicit src_ids=[5] matches full 16-row query row 5!
    nbrs_all = np.tile(np.array([[1, 4, 6]], dtype=np.int32), (L, 1))
    q_all = ad.query(nbrs_all, t_now=12)
    q_one = ad.query(nbrs_all[5:6], t_now=12, src_ids=np.array([5]))
    for k in q_all:
        np.testing.assert_allclose(q_one[k][0], q_all[k][5], rtol=0, atol=1e-7)

    # Test per-elapsed-slot decay reverts toward prior mean without NaN or collapse
    q_t12 = ad.query(nbrs_all[5:6], t_now=12, src_ids=np.array([5]))["p_exec"][0, 0]
    q_t200 = ad.query(nbrs_all[5:6], t_now=200, src_ids=np.array([5]))["p_exec"][0, 0]
    assert abs(q_t12 - ad.mu_exec) > abs(q_t200 - ad.mu_exec)
    assert abs(q_t200 - ad.mu_exec) < 1e-3
    print("[PASS] Test 3: Explicit src_ids indexing, Dual-CB action correlation, and per-elapsed-slot prior decay")


def test_cache_and_v10_1_physics_parity():
    steps_v11 = precompute_steps_v11(block(240000, Config(block=12, hetero_latent=True, ext_slack=0.018)))
    # Cache vs uncached bit-for-bit equality
    r_nocache = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=None)
    cache_list = [{} for _ in range(len(steps_v11))]
    r_cache1 = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=cache_list)
    r_cache2 = run_rule_v11(steps_v11, opp_thresh=0.3784, steady_start=4, act_cache=cache_list)
    assert abs(r_nocache["outage_pct"] - r_cache1["outage_pct"]) < 1e-12
    assert abs(r_nocache["outage_pct"] - r_cache2["outage_pct"]) < 1e-12
    assert r_nocache["rescued"] == r_cache2["rescued"] and r_nocache["ok_pkts"] == r_cache2["ok_pkts"]

    # Parity with frozen V10.1 Local_Opt on exact same seed 240000 (when sibling archive present)
    if ROOT_V10_1.exists():
        sys.path.insert(0, str(ROOT_V10_1))
        import phy_world_v10_1 as pw10
        import engine_v10_1 as eng10
        steps_v10 = eng10.precompute_steps(pw10.block(240000, pw10.Config(block=12, hetero_latent=True)))
        for t_i in range(12):
            np.testing.assert_allclose(steps_v11[t_i][2], steps_v10[t_i][2], rtol=0, atol=1e-11)
        print("[PASS] Test 4: Lossless per-slot act_cache & bit-for-bit V10.1 Local_Opt channel parity (< 1e-11)")
    else:
        print("[PASS] Test 4: Lossless per-slot act_cache verified (standalone mode: sibling V10.1 archive absent)")


def test_bellman_table():
    bt = LocalBellmanTable(B=14, C=104, unit=25, horizon=4, n_hbins=4)
    rng = np.random.default_rng(7)
    h = rng.integers(0, 4, size=2000)
    d1 = rng.uniform(0.02, 0.25, size=2000)
    d2 = rng.uniform(0.0, 0.10, size=2000)
    bt.fit_from_samples(h, d1, d2, np.array([0.2, 0.4, 0.6, 0.8]))
    c1_low, c2_low = bt.marginal_costs(50, h=3)
    c1_hi, c2_hi = bt.marginal_costs(100, h=0)
    assert c2_low > c2_hi >= 0.0, f"Expected higher opportunity cost when tight & busy: {c2_low} vs {c2_hi}"
    print(f"[PASS] Test 5: LocalBellmanTable monotonicity (tight/busy c2={c2_low:.4f} > slack/quiet c2={c2_hi:.4f})")


if __name__ == "__main__":
    test_floor_quantization()
    test_unified_billing_and_packets()
    test_adapter_src_indexing_and_dual_correlation_and_decay()
    test_cache_and_v10_1_physics_parity()
    test_bellman_table()
    print("\nALL V11 CHANGES-A UNIT TESTS PASSED!")
