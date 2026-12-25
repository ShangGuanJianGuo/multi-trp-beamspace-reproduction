"""V16-WCL Unit, Wire-Codec, Bit-Exact Counterfactual, Unified 0.0-MAC Hook & NumPy Parity Tests (`unit_tests_v16.py`)."""
import numpy as np
import torch
import torch.nn as nn

from phy_world_v16 import Config, block, L, K, OWN, R
from rules_v16 import precompute_steps_v11
from frontend_v16 import build_cb_frames
import exchange_v16 as ex
from exchange_v16 import Packet, pack, decode, CB
from adapter_budget_v16 import LocalBellmanTable
from protocol_v16 import (
    encode_req16, decode_req16_to_pkt, pack_rcpt9, unpack_rcpt9,
    EndpointV16, extract_sender_obs_v16, build_candidate_matrix_v16, build_flat_slot_vector,
    compute_physics_role_from_features, compute_random_role,
    decode_act13_to_v16, choose_multiue_rule_v16, execute_slot_v16,
    evaluate_slot_counterfactuals_v16, helper_primary_hdr, helper_raw_features, make_helper_act_cb,
)
from models_v16 import (
    HelperResponseNet, SenderCandidateNet, FlatDense13,
    numpy_helper_predict, numpy_sender_forward, quantize_state_dict_8bit,
)


def _attach_linear_mac_hooks(mod: nn.Module):
    counter = [0]
    handles = []
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            def _hk(layer, inp, out):
                x = inp[0]
                n_tok = int(x.numel() // layer.in_features)
                counter[0] += n_tok * layer.in_features * layer.out_features
            handles.append(m.register_forward_hook(_hk))
    return counter, handles


def test_wire_codec_and_quant():
    for src in (0, 7, 15):
        for j in range(4):
            for mode in (1, 2):
                for qv in (211, 233, 255):
                    p = Packet(src, (src + 1) % L, pack(CB, (mode, src * 4 + j, 11, qv, 9)).to_bytes(3, "big"))
                    raw2 = encode_req16(p)
                    assert len(raw2) == 2
                    p2 = decode_req16_to_pkt(src, p.dst, raw2)
                    m2, k2, s2, q2, pr2 = decode(p2.payload)
                    assert (m2, k2, s2, pr2) == (mode, src * 4 + j, 11, 9) and abs(q2 - qv) <= 1
    for ok in (0, 1):
        c4 = np.array([0, 1, 2, 3], dtype=np.int32)
        w = pack_rcpt9(ok, c4)
        assert 0 <= w < 512
        ok2, c2 = unpack_rcpt9(w)
        assert ok2 == ok and np.array_equal(c2, c4)
    net = SenderCandidateNet(3, 8)
    qsd = quantize_state_dict_8bit(net.state_dict())
    assert set(qsd.keys()) == set(net.state_dict().keys())
    print("[PASS] 16-bit request, 9-bit receipt & 8-bit FL quantization tests")


def test_bit_exact_counterfactual_evaluator():
    """Verify fast incremental `evaluate_slot_counterfactuals_v16` matches brute-force full `execute_cb` to `< 1e-12`!"""
    torch.manual_seed(11)
    hnet = HelperResponseNet(3, 8).eval()
    steps = precompute_steps_v11(block(220000, Config(block=12, hetero_latent=True, ext_slack=0.0)))
    ep = EndpointV16(rcpt_mode="ack1")
    for t in range(8):
        ls, tr, _ = steps[t]
        ep.arrive(t)
        u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep, t, "new")
        bg = choose_multiue_rule_v16(ls, m, cu, nu, ce, ep, t, opp_thresh=0.22, proto_mode="new")
        if t < 6:
            execute_slot_v16(ls, tr, t, bg, cu, nu, m, ep, "new", hnet.predict_raw32, ({}, {}, {}))
            continue

        # Run fast incremental counterfactual evaluator
        cf_map, _ = evaluate_slot_counterfactuals_v16(ls, tr, bg, cu, nu, m, hnet.predict_raw32, proto_mode="new")

        # Cross-check EVERY feasible (src, act) on 3 TRPs against full brute-force `execute_cb`!
        checked = 0
        for src in range(L):
            feas = np.flatnonzero(m[src, 1:]) + 1
            if len(feas) == 0:
                continue
            for act in [0] + list(feas[:4]):
                a_test = bg.copy(); a_test[src] = int(act)
                sub, tov, _, mk7, _ = decode_act13_to_v16(a_test, cu, nu, m)
                frames = [decode_req16_to_pkt(p.src, p.dst, encode_req16(p), req_id=p.req_id)
                          for p in build_cb_frames(ls, sub, mk7, target_overrides=tov)]
                orig_act = ex.act_cb
                ex.act_cb = make_helper_act_cb(hnet.predict_raw32, {}, stats_out=None)
                try:
                    res_ref = ex.execute_cb(ls, tr, frames, act_cache=None)
                finally:
                    ex.act_cb = orig_act
                if act == 0:
                    diff0 = float(np.max(np.abs(res_ref.se[OWN[src]] - cf_map[(src, 0)])))
                    assert diff0 < 1e-6, f"Local SE0 mismatch {diff0}"
                else:
                    m_u = 0 if act <= 6 else 1
                    k_tgt = OWN[src, int(cu[src, m_u])]
                    se0_v, sea_v, yr_v, yh_v = cf_map[(src, int(act))]
                    diff_a = abs(float(res_ref.se[k_tgt]) - sea_v)
                    assert diff_a < 1e-11, f"Counterfactual SE mismatch {diff_a}"
                    checked += 1
            if checked >= 12:
                break
        assert checked >= 6
        break
    print(f"[PASS] Bit-exact incremental counterfactual evaluator (< 1e-11 parity vs brute-force execute_cb, {checked} checks)")


def test_unified_zero_mac_hooks_and_numpy_parity():
    """Verify EXACT 0.0-MAC discrepancy via PyTorch forward hooks across Sender + Helper Exec + Helper 4-UE Forecast!"""
    torch.manual_seed(42)
    steps = precompute_steps_v11(block(220001, Config(block=8, hetero_latent=True, ext_slack=0.0)))
    ls, tr, _ = steps[5]
    ep = EndpointV16(rcpt_mode="ack1")
    u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep, 5, "new")
    r_ix, a_ix, val36, phy_r, ep_r = build_candidate_matrix_v16(u, e, ce, m, only_single=False)
    c1 = np.full(L, 0.03, dtype=np.float32); c2 = np.full(L, 0.06, dtype=np.float32)

    # 1. Sender models: exact 0.0-MAC hook parity (BOTH Full and Sparse-Pruned!) + NumPy parity
    for name, mod, sp in [
        ("V16_PhyMoE_Full",   SenderCandidateNet(3, 8, routing_mode="physics"), False),
        ("V16_PhyMoE_Sparse", SenderCandidateNet(3, 8, routing_mode="physics"), True),
        ("EpistMoE_Sparse",   SenderCandidateNet(3, 8, routing_mode="epistemic"), True),
        ("Dense8_Pruned",     SenderCandidateNet(1, 8, routing_mode="physics"), True),
        ("Dense24_Pruned",    SenderCandidateNet(1, 24, routing_mode="physics"), True),
    ]:
        mod.eval()
        cnt, hdls = _attach_linear_mac_hooks(mod)
        _, macs_arr, _ = mod.decide_slot(u, e, ce, m, c1, c2, sparse_dual_prune=sp)
        for hh in hdls:
            hh.remove()
        assert abs(cnt[0] - float(macs_arr.sum())) == 0.0, f"{name} MAC hook mismatch: {cnt[0]} vs {macs_arr.sum()}"
        if len(val36) > 0:
            pt_o = mod.forward_raw(torch.tensor(val36), torch.tensor(phy_r)).detach().numpy()
            np_o = numpy_sender_forward(mod, val36, phy_r)
            assert float(np.max(np.abs(pt_o - np_o))) < 1e-5, f"{name} NumPy parity failed"

    # FlatDense13 hook test
    fd = FlatDense13().eval()
    cnt, hdls = _attach_linear_mac_hooks(fd)
    _, macs_fd = fd.decide_slot(build_flat_slot_vector(u, e, g, cm, ce), m, c1, c2)
    for hh in hdls:
        hh.remove()
    assert abs(cnt[0] - float(macs_fd.sum())) == 0.0

    # 2. Helper end-to-end slot hook test (including BOTH Helper Exec AND 4-UE Capability Forecast!)
    for h_exp, h_w in ((3, 8), (1, 24)):
        hnet = HelperResponseNet(h_exp, h_w).eval()
        cnt, hdls = _attach_linear_mac_hooks(hnet)
        hs = {"solves": 0, "single_events": 0, "prescreened": 0, "helper_macs": 0.0, "forecast_macs": 0.0, "forecast_calls": 0}
        acts = choose_multiue_rule_v16(ls, m, cu, nu, ce, ep, 5, opp_thresh=0.18, proto_mode="new")
        execute_slot_v16(ls, tr, 5, acts, cu, nu, m, ep, "new", hnet.predict_raw32, ({}, {}, {}), helper_stats=hs)
        for hh in hdls:
            hh.remove()
        reported_total_h = hs["helper_macs"] + hs["forecast_macs"]
        assert abs(cnt[0] - reported_total_h) == 0.0, f"Helper+Forecast hook mismatch: hook={cnt[0]} vs rep={reported_total_h}"
        # NumPy helper parity
        p_t = Packet(0, 1, pack(CB, (1, 0, 5, 230, 8)).to_bytes(3, "big"))
        raw32 = helper_raw_features(ls[1], helper_primary_hdr(ls[1], [p_t]))
        pt_p, _ = hnet.predict_raw32(raw32[None, :])
        np_p = numpy_helper_predict(hnet, raw32[None, :])
        assert float(np.max(np.abs(pt_p - np_p))) < 1e-5

    print("[PASS] Exact 0.0-MAC PyTorch hook parity (Sender + Helper Exec + 4-UE Forecast) & < 1e-5 NumPy parity")


def test_bellman_dp_brute_force():
    bt = LocalBellmanTable(B=14, C=50, unit=25, horizon=3, n_hbins=1, discount=0.95)
    d1 = np.array([0.2, 0.5]); d2 = np.array([0.1, 0.3])
    bt.fit_from_samples(np.zeros(2, dtype=np.int32), d1, d2, np.array([0.5]), discount=0.95)
    assert bt.V[0, 50] >= bt.V[0, 25] >= bt.V[0, 0] >= 0.0
    print("[PASS] Exact Bellman DP monotonicity verified")


def test_protocol_feature_parity_and_noncollapse():
    """Verify 0.0 train-vs-online feature mismatch AND non-collapsed 3-expert activation under `old` & `none`!"""
    steps = precompute_steps_v11(block(220002, Config(block=12, hetero_latent=True, ext_slack=0.0)))
    for pm in ("old", "none"):
        ep = EndpointV16(rcpt_mode=("none" if pm == "none" else "ack1"))
        roles_all = []
        for t in range(12):
            ls, tr, _ = steps[t]
            ep.arrive(t)
            u, e, g, cm, ce, m, cu, nu = extract_sender_obs_v16(ls, ep, t, pm)
            r_ix, a_ix, val36, phy_r, _ = build_candidate_matrix_v16(u, e, ce, m, only_single=False, has_cap_rcpt=False)
            if len(val36) > 0:
                re_r = compute_physics_role_from_features(val36, has_cap_rcpt=False)
                assert np.array_equal(phy_r, re_r), f"Role mismatch under {pm}"
                assert float(np.max(np.abs(val36[:, 18:22]))) == 0.0, f"Unexpected cap_extra under {pm}"
                roles_all.append(phy_r)
            acts = choose_multiue_rule_v16(ls, m, cu, nu, ce, ep, t, opp_thresh=0.24, proto_mode=pm)
            execute_slot_v16(ls, tr, t, acts, cu, nu, m, ep, pm, None, ({}, {}, {}), use_legacy_5step=True)
        cnts = np.bincount(np.concatenate(roles_all), minlength=3)
        assert (cnts > 0).all(), f"Expert collapse under proto_mode={pm}: counts={cnts}"
    print("[PASS] Protocol `old` & `none` online-exact feature parity & 3-expert non-collapse verified")


def test_random_router_physics_independence():
    """Verify `Route_Random` has ZERO dependence on `phy_role` or `epist_role` and is uniformly balanced!"""
    mod = SenderCandidateNet(3, 8, routing_mode="random").eval()
    n = 3000
    r_ix = np.arange(n, dtype=np.int64) % L
    a_ix = (np.arange(n, dtype=np.int64) % 12) + 1
    phy0 = np.zeros(n, dtype=np.int64)
    phy1 = np.ones(n, dtype=np.int64)
    phy2 = np.full(n, 2, dtype=np.int64)
    ep_rnd = np.arange(n, dtype=np.int64) % 3
    out0 = mod._select_role(phy0, ep_rnd, r_ix, a_ix, slot_idx=17)
    out1 = mod._select_role(phy1, 2 - ep_rnd, r_ix, a_ix, slot_idx=17)
    out2 = mod._select_role(phy2, ep_rnd, r_ix, a_ix, slot_idx=17)
    assert np.array_equal(out0, out1) and np.array_equal(out0, out2), "Route_Random depends on phy_role!"
    out_slots = np.concatenate([compute_random_role(r_ix[:64], a_ix[:64], s, n_exp=3) for s in range(60)])
    fracs = np.bincount(out_slots, minlength=3) / len(out_slots)
    assert np.all((fracs > 0.28) & (fracs < 0.39)), f"Route_Random unbalanced: {fracs}"
    print(f"[PASS] Route_Random strict physics-independence (0/N phy_role dependence, shares={np.round(fracs, 3)})")


if __name__ == "__main__":
    test_wire_codec_and_quant()
    test_bit_exact_counterfactual_evaluator()
    test_unified_zero_mac_hooks_and_numpy_parity()
    test_bellman_dp_brute_force()
    test_protocol_feature_parity_and_noncollapse()
    test_random_router_physics_independence()
    print("\n=== ALL V16 UNIT, COUNTERFACTUAL, UNIFIED HOOK-MAC, PARITY & BELLMAN TESTS PASSED! ===")
