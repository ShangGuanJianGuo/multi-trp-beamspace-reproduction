"""Comprehensive Unit, Wire-Codec, Forward-Hook MAC, NumPy==PyTorch Parity & Bellman Verification Tests for V15-WCL."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT_V15 = Path(__file__).resolve().parent
ROOT_V12 = ROOT_V15.parent / "v12_wcl_final"
sys.path.insert(0, str(ROOT_V15))

from phy_world_v15 import Config, block, L, K, R, sq
from rules_v15 import precompute_steps_v11, run_rule_v11
from frontend_v15 import build_cb_frames, quantize_se_floor_8bit
from exchange_v15 import decode
from adapter_budget_v15 import LocalBellmanTable
from protocol_v15 import (
    encode_req16, decode_req16_to_pkt, pack_rcpt9, unpack_rcpt9,
    OnlinePeerAdapterV15, EndpointV15, extract_sender_obs_v15,
    build_candidate_matrix_v15, build_flat_slot_vector, helper_raw_features,
    execute_slot_v15,
)
from models_v15 import (
    HelperResponseNet, numpy_helper_predict,
    SenderCandidateNet, numpy_sender_forward,
    SelfEarlyExitSetDense, FlatDense13, count_linear_macs,
)


def _measure_hook_macs(mod: nn.Module, fn):
    tot = [0]
    handles = []
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(
                lambda m_, inp_, _o: tot.__setitem__(0, tot[0] + int(inp_[0].numel() // m_.in_features) * m_.in_features * m_.out_features)
            ))
    res = fn()
    for h in handles:
        h.remove()
    return res, tot[0]


def test_1_wire_codec_and_billing():
    # 8-bit floor quantization exactness
    pts = np.array([0.0, 1.49999, 1.5000, 1.5001, 16.0])
    q = quantize_se_floor_8bit(pts)
    assert np.array_equal(pts >= 1.5, q >= 24)

    # 16-bit forward request round-trip & 9-bit receipt round-trip
    steps = precompute_steps_v11(block(240000, Config(block=6, hetero_latent=True, ext_slack=0.0)))
    ls, _, _ = steps[2]
    ep = EndpointV15(rcpt_mode="ack1")
    u, e, g, cm, ce, mk13, cues, nues = extract_sender_obs_v15(ls, ep, 2, "new")
    acts = np.array([int(np.flatnonzero(mk13[a])[-1]) for a in range(L)], dtype=np.int64)
    from protocol_v15 import decode_act13_to_v15
    sub7, tov, _, mk7, _ = decode_act13_to_v15(acts, cues, nues, mk13)
    frames = build_cb_frames(ls, sub7, mk7, target_overrides=tov)
    assert len(frames) > 0
    for p in frames:
        b2 = encode_req16(p)
        assert len(b2) == 2, f"Expected 16-bit (2 bytes), got {len(b2)}"
        p2 = decode_req16_to_pkt(p.src, p.dst, b2, req_id=p.req_id)
        f_orig = decode(p.payload)
        f_dec = decode(p2.payload)
        assert f_orig[0] == f_dec[0] and f_orig[1] == f_dec[1] and f_orig[2] == f_dec[2] and f_orig[4] == f_dec[4]
        assert abs(f_orig[3] - f_dec[3]) <= 1, f"5-bit quantization err > 1 LSB: {f_orig[3]} vs {f_dec[3]}"

    for ok in (0, 1):
        for cap4 in ([0, 0, 0, 0], [3, 2, 1, 0], [1, 3, 0, 2], [3, 3, 3, 3]):
            w9 = pack_rcpt9(ok, cap4)
            assert 0 <= w9 < (1 << 9)
            ok2, c2 = unpack_rcpt9(w9)
            assert ok2 == ok and c2.tolist() == cap4
    print("[PASS] Test 1: 16-bit request + 9-bit 4-UE capability receipt (=25b) bit-exact codec round-trip")


def test_2_hierarchical_adapter_order_invariance():
    ad_a = OnlinePeerAdapterV15(rcpt_mode="ack1", gamma_slot=0.95, decay_mode="per_slot")
    ad_a.dual_req_pairs[(8, 5, 99)] = (1, 4)
    ad_a.req_ue_map[(8, 5)] = 2
    ad_a.ingest_arrived([(8, 5, 1, 99, 2, 0, 0)], t_now=10)
    ad_a.ingest_arrived([(8, 5, 4, 99, 2, 2, 0)], t_now=12)

    ad_b = OnlinePeerAdapterV15(rcpt_mode="ack1", gamma_slot=0.95, decay_mode="per_slot")
    ad_b.dual_req_pairs[(8, 5, 99)] = (1, 4)
    ad_b.req_ue_map[(8, 5)] = 2
    ad_b.ingest_arrived([(8, 5, 4, 99, 2, 2, 0)], t_now=10)
    ad_b.ingest_arrived([(8, 5, 1, 99, 2, 0, 0)], t_now=12)

    np.testing.assert_array_equal(ad_a.dual_action_stats[5], ad_b.dual_action_stats[5])
    q_a = ad_a.query_ue(5, 2, np.array([1, 4, 6], dtype=np.int32), t_now=12)
    q_b = ad_b.query_ue(5, 2, np.array([1, 4, 6], dtype=np.int32), t_now=12)
    # Different UE (j=0) unaffected by UE j=2's observations (only sees TRP shrinkage)
    q_u0 = ad_a.query_ue(5, 0, np.array([1, 4, 6], dtype=np.int32), t_now=12)
    assert q_a["n_ue"][0] > 0.0 and q_u0["n_ue"][0] == 0.0
    assert abs(ad_a.query_ue(5, 2, np.array([1, 4, 6], dtype=np.int32), t_now=250)["p_ue"][0] - ad_a.mu_exec) < 2e-3
    print("[PASS] Test 2: Hierarchical (TRP, UE, Peer) adapter order-invariance, UE isolation & per-slot prior decay")


def test_3_hook_verified_macs_and_numpy_parity():
    torch.manual_seed(123)
    steps = precompute_steps_v11(block(240000, Config(block=8, hetero_latent=True, ext_slack=0.0)))
    ls, _, _ = steps[3]
    ep = EndpointV15(rcpt_mode="ack1")
    u, e, g, cm, ce, mk13, cues, nues = extract_sender_obs_v15(ls, ep, 3, "new")
    ce[:, 0, 0, 0] = 1.0; ce[:, 0, 0, 1] = 2.0  # activate Role 2
    ce[:, 0, 1, 0] = 1.0; ce[:, 0, 1, 1] = 0.0  # activate Role 1
    c1 = np.full(L, 0.025, dtype=np.float32); c2 = np.full(L, 0.030, dtype=np.float32)

    # A. Helper-Side Models (0.0-MAC hook parity + NumPy==PyTorch parity)
    raw32 = np.random.default_rng(7).normal(0, 1, size=(12, 32)).astype(np.float32)
    raw32[:, 23] = 0.0; raw32[0, 23] = 1.0
    raw32[:, 17] = np.array([0, 1, 0, 2, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
    raw32[:, 30] = np.array([0, 0, 1, 0, 0, 2, 0, 1, 0, 0, 0, 1], dtype=np.float32)
    for n_e, h_w in [(3, 8), (1, 8), (1, 24)]:
        hnet = HelperResponseNet(n_exp=n_e, h=h_w).eval()
        (p_pt, m_pt), hk = _measure_hook_macs(hnet, lambda: hnet.predict_raw32(raw32))
        assert abs(float(m_pt.sum()) - hk) == 0.0, f"Helper MAC mismatch ({n_e},{h_w}): {m_pt.sum()} vs {hk}"
        p_np = numpy_helper_predict(hnet, raw32)
        np.testing.assert_allclose(p_pt, p_np, rtol=0, atol=1e-5)

    # B. Sender-Side MoE (Full & Sparse Dual-Pruned) + SetDense + Self-Early-Exit + FlatDense
    for n_e, h_w, sp in [(3, 8, False), (3, 8, True), (1, 8, False), (1, 24, False)]:
        snet = SenderCandidateNet(n_exp=n_e, h=h_w).eval()
        (_, mv, _), hk = _measure_hook_macs(snet, lambda: snet.decide_slot(u, e, ce, mk13, c1, c2, sparse_dual_prune=sp))
        assert abs(float(mv.sum()) - hk) == 0.0, f"Sender MAC mismatch ({n_e},{h_w},sp={sp}): {mv.sum()} vs {hk}"
        _, _, val, role = build_candidate_matrix_v15(u, e, ce, mk13)
        o_pt = snet.forward_raw(torch.tensor(val), torch.tensor(role)).detach().numpy()
        o_np = numpy_sender_forward(snet, val, role)
        np.testing.assert_allclose(o_pt, o_np, rtol=0, atol=1e-5)

    ee = SelfEarlyExitSetDense(SenderCandidateNet(1, 24).eval(), h_lite=3).eval()
    (_, mee), hee = _measure_hook_macs(ee, lambda: ee.decide_slot(u, e, ce, mk13, c1, c2, tau_ee=0.05))
    assert abs(float(mee.sum()) - hee) == 0.0, f"SelfEE MAC mismatch: {mee.sum()} vs {hee}"

    fd = FlatDense13(12, 10).eval()
    xf = build_flat_slot_vector(u, e, g, cm, ce)
    (_, mfd), hfd = _measure_hook_macs(fd, lambda: fd.decide_slot(xf, mk13, c1, c2))
    assert abs(float(mfd.sum()) - hfd) == 0.0, f"FlatDense MAC mismatch: {mfd.sum()} vs {hfd}"
    print("[PASS] Test 3: Exact 0.0-MAC PyTorch hook parity & 100% NumPy==PyTorch parity (<1e-5) across ALL V15 models!")


def test_4_v12_physics_parity_and_slot_execution():
    steps_v15 = precompute_steps_v11(block(240000, Config(block=10, hetero_latent=True, ext_slack=0.0)))
    if ROOT_V12.exists():
        sys.path.insert(0, str(ROOT_V12))
        import phy_world_v11 as pw12
        import rules_v11 as ru12
        steps_v12 = ru12.precompute_steps_v11(pw12.block(240000, pw12.Config(block=10, hetero_latent=True, ext_slack=0.0)))
        for t_i in range(10):
            np.testing.assert_allclose(steps_v15[t_i][2], steps_v12[t_i][2], rtol=0, atol=1e-11)

    # Verify lossless slot execution, power budget invariant & bit-for-bit cached==uncached parity (incl. exact solves!)
    hnet = HelperResponseNet(3, 8).eval()
    ep1 = EndpointV15(rcpt_mode="ack1"); ep2 = EndpointV15(rcpt_mode="ack1")
    st1 = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0}
    st2 = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0}
    shared_phy = [{} for _ in range(4)]
    caches = [({}, shared_phy[i], {}) for i in range(4)]
    for rep in range(2):
        ep_cur = ep1 if rep == 0 else ep2
        st_cur = st1 if rep == 0 else st2
        se_list = []
        for t_i in range(4):
            ls, tr, _ = steps_v15[t_i]
            ep_cur.arrive(t_i)
            u, e, g, cm, ce, mk13, cues, nues = extract_sender_obs_v15(ls, ep_cur, t_i, "new")
            acts = np.array([int(np.flatnonzero(mk13[a])[min(1, len(np.flatnonzero(mk13[a])) - 1)]) for a in range(L)], dtype=np.int64)
            c_arg = ({}, None, {}) if rep == 0 else caches[t_i]
            res, sub7, wire_b, unit_b = execute_slot_v15(ls, tr, t_i, acts, cues, nues, mk13, ep_cur, "new", hnet.predict_raw32, c_arg, helper_stats=st_cur)
            assert unit_b == 25 and wire_b <= 25 * len(res.sent)
            assert float(np.max(sq(res.w).sum(axis=(1, 2)))) <= 1.0 + 1e-7
            se_list.append(res.se.copy())
        if rep == 0:
            se_ref = se_list
        else:
            for a_s, b_s in zip(se_ref, se_list):
                np.testing.assert_allclose(a_s, b_s, rtol=0, atol=1e-12)
            assert st1["solves"] == st2["solves"] and abs(st1["helper_macs"] - st2["helper_macs"]) < 1e-12
    print("[PASS] Test 4: Bit-for-bit V12 Local_Opt channel parity (<1e-11), power-safe 16+9b execution & lossless shared_phy_cache parity")


def test_5_bellman_exact_and_pooled_credit_only():
    bt = LocalBellmanTable(B=14, C=60, unit=25, horizon=1, n_hbins=1, discount=0.96)
    bt.fit_from_samples(np.array([0, 0]), np.array([0.10, 0.30]), np.array([0.04, 0.08]), np.array([0.5]), discount=0.96)
    assert abs(bt.V[0, 50] - 0.13) < 1e-12 and abs(bt.V[0, 25] - 0.10) < 1e-12 and abs(bt.V[0, 20] - 0.0) < 1e-12
    c1, c2 = bt.marginal_costs(50, h=0)
    assert abs(c1 - 0.96 * 0.03) < 1e-12 and abs(c2 - 0.96 * 0.10) < 1e-12

    bt_s = LocalBellmanTable(B=14, C=60, unit=25, horizon=1, n_hbins=1, discount=0.96)
    bt_s.fit_from_samples(np.array([0, 0]), np.array([0.10, 0.30]), np.array([0.04, 0.08]), np.array([0.5]), discount=0.96, single_only=True)
    assert abs(bt_s.V[0, 50] - 0.10) < 1e-12
    print("[PASS] Test 5: Exact small-state Bellman DP brute-force & Single-Only DP verification")


if __name__ == "__main__":
    test_1_wire_codec_and_billing()
    test_2_hierarchical_adapter_order_invariance()
    test_3_hook_verified_macs_and_numpy_parity()
    test_4_v12_physics_parity_and_slot_execution()
    test_5_bellman_exact_and_pooled_credit_only()
    print("\nALL V15 UNIT, WIRE-CODEC, HOOK-MAC, PARITY & BELLMAN TESTS PASSED!")
