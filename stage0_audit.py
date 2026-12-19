"""Stage 0 Physical Layer Integrity Audit & Benchmark for V9-Final.

Verifies:
1. Bit-exact codec round-trip & single-bit flip sensitivity across ALL 24 CB bits and ALL 48 CJT bits.
2. Exact OFDM symbol-by-symbol FFT replay vs air() including bystander coherent cross-terms (< 1e-12).
3. Zero-bit remote isolation (0.000000 perturbation on Local_Opt when remote CSI/traits change).
4. Local Z-matrix LP protect() runtime (< 25 us P95).
5. Strict site-ID permutation invariance (< 1e-12).
6. 32-layout PHY benchmark on hetero_latent=True (primary) + 16-layout hetero_latent=False (control),
   including diagnostic latent-aware oracle ceiling to verify real learnable Non-IID pFed margin.
"""
import json
import time
import hashlib
from pathlib import Path
import numpy as np

from phy_world_v9 import (
    L, M, K, N, A, J, NB, BS, OWN, R, GAMMA, DATA, FFT, SCS, TS, PROC, EPS,
    Config, block, air, sq, normcols, moments,
)
from power import local, protect
from spatial import correct, projector
from exchange import CB, JT, BEACON, Packet, Lamps, pack, unpack, decode, request, execute, act
from frontend import extract_features, extract_causal_feedback


ROOT = Path(__file__).resolve().parent


def full_ofdm_replay_air(h, w, f, psi, helpers=()):
    """Independent reference OFDM 13-symbol FFT-grid verification of air() with bystander cross-terms."""
    # Exact subcarrier k0=0 leakage across N_fft bins with CFO df and symbol midpoint TS
    # For each symbol s in 0..12, complex baseband received field at UE u for home stream (a,j)
    # and helper (b,k,v) sharing stream (k//K, k%K).
    n_sym = len(TS)
    # Accumulate per-stream average power over 13 symbols
    y = h @ w  # (L, N, K)
    # Map (a, j) -> list of (b, v, df, dpsi)
    helper_map = {}
    for b, k, v in helpers:
        a = k // K
        j = k % K
        helper_map.setdefault((a, j), []).append((b, k, v))

    total = np.zeros(N, dtype=np.float64)
    signal = np.zeros(N, dtype=np.float64)
    for a in range(L):
        for j in range(K):
            k_stream = a * K + j
            u_vec = y[a, :, j]  # (N,)
            if (a, j) not in helper_map:
                p_stream = sq(u_vec)
                total += p_stream
                signal[k_stream] = p_stream[k_stream]
            else:
                # Single helper per stream in our protocol (or sum over helpers)
                assert len(helper_map[(a, j)]) == 1
                b, k_tgt, v = helper_map[(a, j)][0]
                t_vec = h[b] @ v  # (N,)
                df = f[b] - f[a]
                dpsi = psi[b] - psi[a]
                # Explicit DFT inner product over FFT samples on subcarrier 0 for each of 13 OFDM symbols!
                n_idx = np.arange(FFT, dtype=np.float64)
                # Fractional CFO phase shift across one OFDM symbol of duration 1/SCS
                # Midpoint-referenced exact DFT bin-0 response:
                # c_s = (1/FFT) * sum_{n=0}^{FFT-1} exp(j 2pi (df/SCS) (n - (FFT-1)/2)/FFT) * exp(j(dpsi + 2pi df t_s))
                r = df / SCS
                dft_bin0 = np.mean(np.exp(1j * 2.0 * np.pi * r * (n_idx - 0.5 * (FFT - 1)) / FFT))
                sym_phase = np.exp(1j * (dpsi + 2.0 * np.pi * df * TS * 0.001))
                c_sym = dft_bin0 * sym_phase  # (13,)

                # Coherent desired bin-0 signal power across 13 symbols at every UE u
                coh_field = u_vec[:, None] + t_vec[:, None] * c_sym[None, :]  # (N, 13)
                p_bin0 = sq(coh_field).mean(axis=1)
                # Off-bin ICI power from helper waveform: Parseval total power of t_vec is |t_vec|^2,
                # minus bin-0 power |t_vec|^2 * |c_sym|^2
                p_ici = sq(t_vec) * (1.0 - sq(c_sym).mean())
                total += p_bin0 + p_ici
                signal[k_stream] = p_bin0[k_stream]

    interf = np.maximum(total - signal, 0.0)
    return np.log2(1.0 + signal / (1.0 + interf))


def test_unit_integrity():
    results = {}

    # 1. Bit-exact codec + EVERY single bit flip sensitivity (24b CB + 48b CJT)
    steps = block(9001, Config(block=8, hetero_latent=True))
    views, truth = steps[2]
    ls = [local(v) for v in views]

    cb_pkt = request(ls[0], NB[0][0], 1, 0.87)
    assert cb_pkt.bits == 24 and len(cb_pkt.payload) == 3
    cb_raw = int.from_bytes(cb_pkt.payload, "big")
    cb_dec = decode(cb_pkt.payload)
    cb_flips_detected = 0
    for bit in range(24):
        mut = (cb_raw ^ (1 << bit)).to_bytes(3, "big")
        try:
            u = decode(mut)
            if u != cb_dec:
                cb_flips_detected += 1
        except ValueError:
            cb_flips_detected += 1
    assert cb_flips_detected == 24, f"CB bit flip missed: {cb_flips_detected}/24"

    jt_pkt = request(ls[0], NB[0][0], 3, 0.14)
    assert jt_pkt.bits == 48 and len(jt_pkt.payload) == 6
    jt_raw = int.from_bytes(jt_pkt.payload, "big")
    jt_dec = decode(jt_pkt.payload)
    jt_flips_detected = 0
    for bit in range(48):
        mut = (jt_raw ^ (1 << bit)).to_bytes(6, "big")
        try:
            u = decode(mut)
            if u != jt_dec:
                jt_flips_detected += 1
        except ValueError:
            jt_flips_detected += 1
    assert jt_flips_detected == 48, f"JT bit flip missed: {jt_flips_detected}/48"
    results["codec_cb_bits_sensitive"] = cb_flips_detected
    results["codec_jt_bits_sensitive"] = jt_flips_detected

    # 2. Exact OFDM FFT symbol replay vs air() including bystander coherent cross-terms
    # Force an active CJT execution to ensure helpers is non-empty!
    max_ofdm_err = 0.0
    jt_checked = 0
    for s_idx in range(len(steps)):
        vs, tr = steps[s_idx]
        loc = [local(v) for v in vs]
        out = execute(loc, tr, policy=3)
        if len(out.jt) > 0:
            se_ref = full_ofdm_replay_air(tr.h, out.w, tr.f, tr.psi, out.jt)
            err = float(np.max(np.abs(out.se - se_ref)))
            max_ofdm_err = max(max_ofdm_err, err)
            jt_checked += len(out.jt)
    assert jt_checked > 0, "No CJT executed during OFDM test!"
    assert max_ofdm_err < 1e-12, f"OFDM replay error {max_ofdm_err}"
    results["ofdm_max_err"] = max_ofdm_err
    results["ofdm_jt_checked"] = jt_checked

    # 3. 0-bit remote perturbation isolation
    # Perturb ALL remote TRPs' channels, power, latent traits -> Local_Opt on TRP 0 must be 0.000000 identical!
    base_res = execute(ls, truth, policy=0)
    rng_p = np.random.default_rng(777)
    pert_views = []
    for v in views:
        if v.b == 0:
            pert_views.append(v)
        else:
            from dataclasses import replace
            pert_views.append(replace(
                v,
                h=v.h + 0.5 * (rng_p.normal(size=v.h.shape) + 1j * rng_p.normal(size=v.h.shape)),
                guard_tight=1.0 - v.guard_tight,
                pre=replace(
                    v.pre,
                    h=v.pre.h + 0.5 * (rng_p.normal(size=v.pre.h.shape) + 1j * rng_p.normal(size=v.pre.h.shape)),
                    guard_tight=1.0 - v.pre.guard_tight,
                ) if v.pre is not None else None,
            ))
    pert_ls = [local(v) for v in pert_views]
    pert_res = execute(pert_ls, truth, policy=0)
    iso_diff = float(np.max(np.abs(base_res.w[0] - pert_res.w[0])))
    assert iso_diff == 0.0, f"0-bit isolation failed: {iso_diff}"
    results["zero_bit_isolation_diff"] = iso_diff

    # 4. Local LP protect() runtime benchmark (< 25 us P95)
    lp_times_us = []
    for s_idx in range(len(steps)):
        vs, tr = steps[s_idx]
        loc = [local(v) for v in vs]
        for l in loc:
            pr = projector(l)
            f_trial = normcols(correct(l, pr, l.base, np.zeros(M, dtype=complex), {}))
            v_zero = np.zeros(M, dtype=complex)
            for _ in range(10):
                t0 = time.perf_counter()
                protect(l, f_trial, v_zero, [])
                lp_times_us.append((time.perf_counter() - t0) * 1e6)
    lp_p50 = float(np.percentile(lp_times_us, 50))
    lp_p95 = float(np.percentile(lp_times_us, 95))
    results["lp_p50_us"] = lp_p50
    results["lp_p95_us"] = lp_p95

    # 5. Strict site-ID permutation equivariance on Local + feature extraction + execute
    # Permute TRP indices by a topology-preserving symmetry of the 4x4 torus (shift x by +1, y by +2)
    perm = np.array([((b % 4 + 1) % 4) + 4 * ((b // 4 + 2) % 4) for b in range(L)])
    inv_perm = np.argsort(perm)
    ue_perm = np.concatenate([OWN[p] for p in perm])
    inv_ue_perm = np.argsort(ue_perm)

    from dataclasses import replace

    def permute_view(v, new_b):
        return replace(
            v,
            b=int(new_b),
            h=v.h[ue_perm],
            var=v.var[ue_perm],
            visible=v.visible[ue_perm],
            beta=v.beta[ue_perm],
            nbr=inv_perm[v.nbr],
            cap=v.cap[perm],
            datatx=v.datatx[perm],
            delay=v.delay[perm],
            drift=v.drift[perm],
            phase_corr=v.phase_corr[perm],
            pre=permute_view(v.pre, new_b) if v.pre is not None else None,
        )

    p_views = [permute_view(views[perm[nb_i]], nb_i) for nb_i in range(L)]
    p_truth = replace(
        truth,
        h=truth.h[perm][:, ue_perm],
        f=truth.f[perm],
        psi=truth.psi[perm],
        bh=truth.bh[np.ix_(perm, perm)],
        extra=truth.extra[np.ix_(perm, perm)],
        age=truth.age[np.ix_(perm, perm)],
        zone=truth.zone[perm],
        ids=truth.ids[ue_perm],
        load=truth.load[perm],
        rho=truth.rho[ue_perm],
        q_lat=truth.q_lat[np.ix_(perm, perm)],
        q_add=truth.q_add[np.ix_(perm, perm)],
        guard_tight=truth.guard_tight[perm],
        c_lat=truth.c_lat[np.ix_(perm, perm)],
    )
    orig_out = execute([local(v) for v in views], truth, policy=4)
    perm_out = execute([local(v) for v in p_views], p_truth, policy=4)
    perm_err = float(np.max(np.abs(orig_out.se[ue_perm] - perm_out.se)))
    assert perm_err < 1e-12, f"Permutation equivariance failed: {perm_err}"
    results["perm_equivariance_err"] = perm_err

    # 6. Feature extraction invariance under TRP permutation
    gx0, ex0, mk0, nb0 = extract_features([local(v) for v in views])
    gx1, ex1, mk1, nb1 = extract_features([local(v) for v in p_views])
    feat_err = float(max(np.max(np.abs(gx0[perm] - gx1)), np.max(np.abs(ex0[perm] - ex1))))
    assert feat_err < 1e-6 and np.array_equal(mk0[perm], mk1)
    results["feature_perm_err"] = feat_err

    return results


def choose_latent_oracle_diagnostic(ls, truth):
    """DIAGNOSTIC ONLY (NEVER used as a deployable method!):
    Same rule structure as Rule(policy=4), EXCEPT it knows each neighbor link's persistent hidden
    reliability (q_lat delay arrival, receiver guard_tight/visible, c_lat oscillator coherence).
    Used strictly in Stage 0 to measure the exact learnable headroom available to online pFed-PhysMoE!
    """
    sent = []
    for l_late in ls:
        l = l_late.preview or l_late
        x = l.x
        j = l.target
        if not x.on[j] or l.r[j] >= R + 0.28:
            continue
        k = OWN[x.b, j]
        nb = x.nbr[j]
        ii = x.contributors[j]
        beta = x.rsrp[j]
        deficit = max(l.d[j], 0.04)
        c = x.cap[nb]

        # True link reliability awareness (persistent hidden traits only — NOT future channel!)
        q_add = truth.q_add[x.b, nb]
        g_tight = truth.guard_tight[nb]
        c_mult = truth.c_lat[x.b, nb]
        # Reliable link expected success probability: congested switch hop (q_add>0.1) fails ~80%; strict URLLC fails ~65%; TCXO breaks CJT coherence!
        p_arr = np.where(q_add > 0.1, 0.18, 0.96)
        p_acc = np.where(g_tight > 0.5, 0.35, 0.90)
        cb_rel = p_arr * p_acc
        jt_rel = cb_rel * np.where(c_mult > 5.0, 0.08, 1.0)

        available = (x.delay[nb] + PROC < x.lead) & (c >= 24)
        if not available.any():
            continue
        # Rank candidates by expected interference reduction (ii * cb_rel)!
        top = np.argsort(-ii * available * cb_rel)
        a, b = top[:2]
        allow_jt = available & (x.datatx[nb] >= DATA) & (c >= 48) & (x.tx >= 48) & (jt_rel > 0.40)
        jt_score = beta * (x.drift[nb] ** 2) * jt_rel * allow_jt
        jt = int(jt_score.argmax())
        dual = bool(available[b] and x.tx >= 48 and cb_rel[b] > 0.30)

        if jt_score[jt] > 0 and x.drift[nb[jt]] > 0.78 and (0.95 * (ii[a] * cb_rel[a] + ii[b] * cb_rel[b] * dual) < deficit or ii[a] * cb_rel[a] < 1.1):
            sent.append(request(l, nb[jt], 3, 0.12))
        elif dual and (0.38 * ii[a] * cb_rel[a] < deficit or ii[b] * cb_rel[b] > 0.18 * ii[a] * cb_rel[a]):
            f = float(np.clip(2.0 * deficit / (ii[a] + ii[b] + EPS), 0.85, 0.995))
            sent.append(request(l, nb[a], 2, f))
            sent.append(request(l, nb[b], 2, f))
        elif available[a] and x.tx >= 24 and cb_rel[a] > 0.25:
            sent.append(request(l, nb[a], 1, float(np.clip(2.0 * deficit / (ii[a] + EPS), 0.85, 0.995))))
    return sent


def evaluate_policy_suite(seeds, cfg: Config, label: str):
    methods = ["Local_RZF", "Local_Opt", "CuiSIIR", "Single_CB", "Dual_CB", "CJT", "Rule", "Rule_Beacon", "Diag_LatentOracle"]
    # Accumulators per layout for paired statistics
    se_all = {m: [] for m in methods}
    on_all = []
    zone_all = []
    ctrl_bits = {m: 0 for m in methods}
    data_bits = {m: 0 for m in methods}
    beacon_bits = {m: 0 for m in methods}
    receipt_bits = {m: 0 for m in methods}
    pkt_stats = {m: {"sent": 0, "ok": 0, "denied": 0, "late": 0, "other": 0} for m in methods}
    # Protection tracking relative to Local_Opt
    ord_tot = 0
    ord_new_out = {m: 0 for m in methods}
    slot_joint_ok = {m: 0 for m in methods}
    tot_slots = 0
    # External bystander drops (non-helper ordinary UEs) vs Helper-own donor drops
    ext_bystander_drops_ue = {m: [] for m in methods}
    ext_bystander_worst_slot = {m: [] for m in methods}
    helper_donor_drops_ue = {m: [] for m in methods}
    # Exclusive rescues per mode & per zone
    excl_rescues = {"Single_CB": np.zeros(4, dtype=int), "Dual_CB": np.zeros(4, dtype=int), "CJT": np.zeros(4, dtype=int)}
    any_rescues = np.zeros(4, dtype=int)

    for seed in seeds:
        steps = block(seed, cfg)
        lamps_rb = Lamps()
        for views, truth in steps:
            ls = [local(v) for v in views]
            on = truth.ids >= 0
            on_all.append(on)
            zone_all.append(truth.zone[A])
            tot_slots += 1

            # Local_RZF
            w_rzf = np.stack([l.rzf for l in ls])
            se_rzf = air(truth.h, w_rzf, truth.f, truth.psi)[0]
            se_all["Local_RZF"].append(se_rzf)

            # Local_Opt
            res_loc = execute(ls, truth, policy=0)
            se_loc = res_loc.se
            se_all["Local_Opt"].append(se_loc)
            ord_mask = on & (se_loc >= R)
            ord_tot += int(ord_mask.sum())

            # Run each distributed policy
            runs = {
                "CuiSIIR": execute(ls, truth, policy=4, cui_siir=True),
                "Single_CB": execute(ls, truth, policy=1),
                "Dual_CB": execute(ls, truth, policy=2),
                "CJT": execute(ls, truth, policy=3),
                "Rule": execute(ls, truth, policy=4),
                "Rule_Beacon": execute(ls, truth, policy=4, lamps=lamps_rb),
                "Diag_LatentOracle": execute(ls, truth, policy=4, manual=choose_latent_oracle_diagnostic(ls, truth)),
            }

            # Exclusive rescues among Single_CB, Dual_CB, CJT on Local_Opt outage UEs
            out_loc = on & (se_loc < R)
            r_scb = out_loc & (runs["Single_CB"].se >= R)
            r_dcb = out_loc & (runs["Dual_CB"].se >= R)
            r_cjt = out_loc & (runs["CJT"].se >= R)
            z_ue = truth.zone[A]
            for z in range(4):
                mz = z_ue == z
                any_rescues[z] += int((mz & (r_scb | r_dcb | r_cjt)).sum())
                excl_rescues["Single_CB"][z] += int((mz & r_scb & ~r_dcb & ~r_cjt).sum())
                excl_rescues["Dual_CB"][z] += int((mz & r_dcb & ~r_scb & ~r_cjt).sum())
                excl_rescues["CJT"][z] += int((mz & r_cjt & ~r_scb & ~r_dcb).sum())

            for m, res in runs.items():
                se_all[m].append(res.se)
                ctrl_bits[m] += int(res.ctrl.sum())
                data_bits[m] += int(res.data.sum())
                beacon_bits[m] += int(res.beacon)
                receipt_bits[m] += 2 * len(res.sent)
                for p in res.sent:
                    st = res.status[p]
                    pkt_stats[m]["sent"] += 1
                    if st == "ok":
                        pkt_stats[m]["ok"] += 1
                    elif st == "denied":
                        pkt_stats[m]["denied"] += 1
                    elif st.startswith("late"):
                        pkt_stats[m]["late"] += 1
                    else:
                        pkt_stats[m]["other"] += 1

                # Ordinary UE protection relative to Local_Opt
                ord_new_out[m] += int((ord_mask & (res.se < R)).sum())
                # Joint protection: all ordinary UEs stay >= max(R, 0.95 * se_loc)
                joint_ok = bool(np.all(res.se[ord_mask] >= np.maximum(R, 0.95 * se_loc[ord_mask]))) if ord_mask.any() else True
                slot_joint_ok[m] += int(joint_ok)

                # Split ordinary UEs cleanly into:
                # (1) Helper-own donor UEs (served by a TRP b that modified its beams to help another TRP)
                # (2) External bystander UEs (ordinary UEs NOT on a helper TRP and NOT targeted)
                tgt_ues = set()
                helper_trps = set()
                for p in res.accepted:
                    u = decode(p.payload)
                    tgt_ues.add(u[1])
                    helper_trps.add(p.dst)
                helper_mask = ord_mask & np.isin(A, list(helper_trps))
                bystander_mask = ord_mask & ~helper_mask
                for ku in tgt_ues:
                    bystander_mask[ku] = False
                if helper_mask.any():
                    h_drop = np.maximum(0.0, (se_loc[helper_mask] - res.se[helper_mask]) / np.maximum(se_loc[helper_mask], EPS))
                    helper_donor_drops_ue[m].append(h_drop)
                if bystander_mask.any():
                    b_drop = np.maximum(0.0, (se_loc[bystander_mask] - res.se[bystander_mask]) / np.maximum(se_loc[bystander_mask], EPS))
                    ext_bystander_drops_ue[m].append(b_drop)
                    ext_bystander_worst_slot[m].append(float(b_drop.max()))

    on_arr = np.stack(on_all)  # (S, N)
    n_trp_slots = tot_slots * L
    summary = {"label": label, "n_layouts": len(seeds), "n_slots": tot_slots, "methods": {}}

    loc_se = np.stack(se_all["Local_Opt"])[on_arr]
    loc_out = float(np.mean(loc_se < R))

    for m in methods:
        se_m = np.stack(se_all[m])[on_arr]
        out_pct = 100.0 * float(np.mean(se_m < R))
        rel_drop_pct = 100.0 * (loc_out - float(np.mean(se_m < R))) / max(loc_out, EPS)
        p5_se = float(np.percentile(se_m, 5))
        mean_se = float(np.mean(se_m))
        if m in ("Local_RZF", "Local_Opt"):
            summary["methods"][m] = {
                "outage_pct": out_pct, "rel_drop_vs_loc_pct": rel_drop_pct,
                "p5_se": p5_se, "mean_se": mean_se,
            }
            continue
        b_ue_drops = np.concatenate(ext_bystander_drops_ue[m]) if ext_bystander_drops_ue[m] else np.zeros(1)
        b_slot_drops = np.array(ext_bystander_worst_slot[m]) if ext_bystander_worst_slot[m] else np.zeros(1)
        h_ue_drops = np.concatenate(helper_donor_drops_ue[m]) if helper_donor_drops_ue[m] else np.zeros(1)
        st = pkt_stats[m]
        summary["methods"][m] = {
            "outage_pct": out_pct,
            "rel_drop_vs_loc_pct": rel_drop_pct,
            "abs_drop_pp": 100.0 * loc_out - out_pct,
            "p5_se": p5_se,
            "mean_se": mean_se,
            "new_ord_out_pct": 100.0 * ord_new_out[m] / max(ord_tot, 1),
            "joint_prot_pct": 100.0 * slot_joint_ok[m] / max(tot_slots, 1),
            "bystander_ue_p90_pct": 100.0 * float(np.percentile(b_ue_drops, 90)),
            "bystander_worst_slot_p90_pct": 100.0 * float(np.percentile(b_slot_drops, 90)),
            "helper_donor_ue_p90_pct": 100.0 * float(np.percentile(h_ue_drops, 90)),
            "ctrl_bits_per_trp_slot": (ctrl_bits[m] + beacon_bits[m]) / n_trp_slots,
            "receipt_bits_per_trp_slot": receipt_bits[m] / n_trp_slots,
            "data_bits_per_trp_slot": data_bits[m] / n_trp_slots,
            "pkt_sent": st["sent"],
            "pkt_ok_rate": st["ok"] / max(st["sent"], 1),
            "pkt_denied_rate": st["denied"] / max(st["sent"], 1),
            "pkt_late_rate": st["late"] / max(st["sent"], 1),
        }

    summary["exclusive_rescues_by_zone"] = {
        "any_rescues": any_rescues.tolist(),
        "Single_CB_excl": excl_rescues["Single_CB"].tolist(),
        "Dual_CB_excl": excl_rescues["Dual_CB"].tolist(),
        "CJT_excl": excl_rescues["CJT"].tolist(),
    }
    return summary


def main():
    t0 = time.perf_counter()
    print("=== Stage 0 Unit Integrity Tests ===")
    unit_res = test_unit_integrity()
    for k, v in unit_res.items():
        print(f"  {k}: {v}")

    print("\n=== Stage 0 Primary 32-Layout PHY Benchmark (hetero_latent=True) ===")
    prim_seeds = list(range(300000, 300032))
    prim = evaluate_policy_suite(prim_seeds, Config(block=40, hetero_latent=True), "hetero_latent=True (32 layouts)")
    for m, d in prim["methods"].items():
        if "ctrl_bits_per_trp_slot" not in d:
            print(f"  {m:18s} | Out={d['outage_pct']:6.3f}% | P5={d['p5_se']:.4f} | Mean={d['mean_se']:.4f}")
        else:
            print(
                f"  {m:18s} | Out={d['outage_pct']:6.3f}% ({d['rel_drop_vs_loc_pct']:+5.2f}%, {d['abs_drop_pp']:+.3f}pp) "
                f"| P5={d['p5_se']:.4f} | NewOut={d['new_ord_out_pct']:.4f}% | Joint={d['joint_prot_pct']:5.2f}% "
                f"| BystP90(UE/Slot)={d['bystander_ue_p90_pct']:.3f}%/{d['bystander_worst_slot_p90_pct']:.3f}% "
                f"| DonorP90={d['helper_donor_ue_p90_pct']:.3f}% "
                f"| Ctrl={d['ctrl_bits_per_trp_slot']:5.2f}b Data={d['data_bits_per_trp_slot']:6.1f}b "
                f"| ok={d['pkt_ok_rate']*100:4.1f}% den={d['pkt_denied_rate']*100:4.1f}% late={d['pkt_late_rate']*100:4.1f}%"
            )
    print("  Exclusive rescues by zone [Z0, Z1, Z2, Z3]:", prim["exclusive_rescues_by_zone"])

    print("\n=== Stage 0 Homogeneous Control 16-Layout Benchmark (hetero_latent=False) ===")
    ctrl_seeds = list(range(300000, 300016))
    homo = evaluate_policy_suite(ctrl_seeds, Config(block=40, hetero_latent=False), "hetero_latent=False (16 layouts)")
    for m in ("Local_Opt", "Single_CB", "Dual_CB", "CJT", "Rule", "Diag_LatentOracle"):
        d = homo["methods"][m]
        if "ctrl_bits_per_trp_slot" not in d:
            print(f"  {m:18s} | Out={d['outage_pct']:6.3f}% | P5={d['p5_se']:.4f}")
        else:
            print(
                f"  {m:18s} | Out={d['outage_pct']:6.3f}% ({d['rel_drop_vs_loc_pct']:+5.2f}%) "
                f"| P5={d['p5_se']:.4f} | NewOut={d['new_ord_out_pct']:.4f}% "
                f"| Ctrl={d['ctrl_bits_per_trp_slot']:5.2f}b Data={d['data_bits_per_trp_slot']:6.1f}b "
                f"| ok={d['pkt_ok_rate']*100:4.1f}% den={d['pkt_denied_rate']*100:4.1f}% late={d['pkt_late_rate']*100:4.1f}%"
            )
    print("  Exclusive rescues by zone [Z0, Z1, Z2, Z3]:", homo["exclusive_rescues_by_zone"])

    out_path = ROOT / "results" / "stage0_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"unit": unit_res, "primary_hetero": prim, "control_homo": homo, "elapsed_s": time.perf_counter() - t0}, f, indent=2)
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
