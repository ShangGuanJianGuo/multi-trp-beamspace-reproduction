"""Build the complete 96-window 8x12 Pre-WMMSE Causal Feature & Decoupled-Guard Dataset.

Key properties:
1. Strictly causal pre-WMMSE features extracted BEFORE any WMMSE optimization:
   - Window-level physical state (18D): channel aging/drift quantiles, weak-UE SNR gap,
     startup dual-TRP RZF margins (min, 2nd-min, q25, median, net), deficit, drift.
   - Mode-specific subspace features (16D x 3 modes = {ia_full, energy, role_aware}):
     energy captures (total, weak, leakage), angular overlap, weak/peer ratio,
     subspace divergence from startup prior & IA basis, AND zero-iteration projected
     startup RZF scores (weak gain, peer/net margins under h0 & h1, projected drift).
2. Reuses the 6 exact pre-computed solves in windows/8x12/{seed}.json (verified exact
   signature & seed match) and computes 7 new decoupled-guard solves (5 for ia_full,
   2 for energy) -> 13-point mode x guard ground truth per window!
3. Atomic per-window JSON caching under dataset_8x12/{seed}.json for full resumability.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

NS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NS_DIR))
sys.path.insert(0, str(NS_DIR.parent))

import numpy as np
from scale_entry import study

OUT_DIR = Path(__file__).resolve().parent / "dataset_8x12"
EXISTING_DIR = NS_DIR / "windows" / "8x12"

# Modes in canonical order: 0=ia_full, 1=energy, 2=role_aware
MODES = ("ia_full", "energy", "role_aware")

# New decoupled-guard solves to compute per window (in addition to 6 reused from windows/8x12)
NEW_SOLVES = [
    ("ia_full",    "ia_g0_15_08", 0.15, 0.08),
    ("ia_full",    "ia_g1_32_15", 0.32, 0.15),
    ("ia_full",    "ia_g2_48_22", 0.48, 0.22),
    ("ia_full",    "ia_g3_68_30", 0.68, 0.30),
    ("ia_full",    "ia_g4_85_55", 0.85, 0.55),
    ("energy",     "en_g0_32_15", 0.32, 0.15),
    ("energy",     "en_g1_72_35", 0.72, 0.35),
]

# Reused exact solves already verified in windows/8x12/{seed}.json
REUSED_MAP = [
    ("ia_full",    "Efull",         "ia_std_55_67", 0.55, 0.67),
    ("energy",     "energy_strong", "en_std_55_67", 0.55, 0.67),
    ("role_aware", "role_low",      "ro_g0_17_08",  0.17, 0.08),
    ("role_aware", "role_med",      "ro_g1_40_18",  0.40, 0.18),
    ("role_aware", "role_strong",   "ro_std_55_67", 0.55, 0.67),
    ("role_aware", "role_extra",    "ro_g3_80_95",  0.80, 0.95),
]

STATE = None


def init_worker():
    global STATE
    STATE = study.initialize(*study.SCALES["8x12"])


def _energy_captures(fields, basis, roles, weak):
    """Strictly causal energy capture metrics for ANY orthonormal basis B_l (S, 32, L)."""
    # fields: (H=2, T=8, F=48, U, S, R=2, Tx=32) -> evaluate on post-report slots [2:]
    sl = fields[:, 2:]  # (2, 6, 48, U, S, 2, 32)
    # Total power per (u, s): sum over h, t, f, r, tx
    link_tot = (np.abs(sl) ** 2).sum(axis=(0, 1, 2, 5, 6))  # (U, S)
    # Projected power per (u, s): ||H B_s||_F^2
    proj = np.einsum("htfusrd,sdl->htfusrl", sl, basis, optimize=True)
    link_cap = (np.abs(proj) ** 2).sum(axis=(0, 1, 2, 5, 6))  # (U, S)

    roles_b = roles.astype(bool)
    wk_mask = np.zeros_like(roles_b)
    wk_mask[weak, :] = roles_b[weak, :]
    peer_mask = roles_b & (~wk_mask)
    leak_mask = ~roles_b

    cap_tot = float(link_cap.sum() / max(link_tot.sum(), 1e-12))
    cap_wk = float(link_cap[wk_mask].sum() / max(link_tot[wk_mask].sum(), 1e-12))
    cap_peer = float(link_cap[peer_mask].sum() / max(link_tot[peer_mask].sum(), 1e-12))
    cap_leak = float(link_cap[leak_mask].sum() / max(link_tot[leak_mask].sum(), 1e-12))
    return dict(cap_tot=cap_tot, cap_wk=cap_wk, cap_peer=cap_peer, cap_leak=cap_leak)


def _subspace_overlap(b1, b2):
    """Mean normalized subspace overlap (1/(S*L)) * sum_s ||B1_s^H B2_s||_F^2 in [0, 1]."""
    gram = np.einsum("sdi,sdj->sij", b1.conj(), b2)
    return float((np.abs(gram) ** 2).sum() / (b1.shape[0] * b1.shape[2]))


def _prior_retention(prior, basis):
    """Fraction of startup dual-TRP RZF waveform energy retained in subspace basis."""
    # prior: (2, 12, S, 32, 2*U), basis: (S, 32, L)
    tot = float((np.abs(prior) ** 2).sum())
    proj = np.einsum("fbsdu,sdl->fbslu", prior, basis.conj(), optimize=True)
    cap = float((np.abs(proj) ** 2).sum())
    return float(cap / max(tot, 1e-12))


def extract_pre_wmmse_features(view, channels, prefix, refs, prior, risk, bases, models_by_mode, rank):
    """Extract strictly causal Pre-WMMSE window features (18D) and per-mode features (16D x 3)."""
    roles = view.ctx.online.roles.astype(bool)
    weak = int(view.ctx.weak)
    users, sites = roles.shape
    fields = np.asarray(channels)  # (2, 8, 48, U, S, 2, 32)
    raw_target = study.bw.restore.floors(refs, weak)

    # --- 1. Window-level Pre-WMMSE features (18D) ---
    # Link-level powers & 4-vs-8 history drift on post-report slots [2:]
    f0, f1 = fields[0, 2:], fields[1, 2:]
    p0 = (np.abs(f0) ** 2).sum(axis=(0, 1, 4, 5))  # (U, S)
    diff = (np.abs(f0 - f1) ** 2).sum(axis=(0, 1, 4, 5))  # (U, S)
    rel_drift = np.sqrt(diff / np.maximum(p0, 1e-12))  # (U, S)

    wk_serv = roles[weak]
    peer_mask = roles.copy()
    peer_mask[weak] = False
    non_serv = ~roles

    wk_drift = float(rel_drift[weak, wk_serv].mean())
    peer_drift_mean = float(rel_drift[peer_mask].mean())
    peer_drift_p90 = float(np.percentile(rel_drift[peer_mask], 90))
    peer_drift_max = float(rel_drift[peer_mask].max())
    leak_drift_mean = float(rel_drift[non_serv].mean())
    leak_drift_p90 = float(np.percentile(rel_drift[non_serv], 90))

    # Serving signal power vs interference power per UE (physical crowding)
    sig_u = (p0 * roles).sum(axis=1)  # (U,)
    int_u = (p0 * non_serv).sum(axis=1)  # (U,)
    sir_u = np.log10(np.maximum(sig_u, 1e-12) / np.maximum(int_u, 1e-12))
    wk_sir = float(sir_u[weak])
    peer_sir = sir_u[np.arange(users) != weak]
    peer_sir_min = float(peer_sir.min())
    peer_sir_med = float(np.median(peer_sir))
    wk_power_gap = float(np.log10(max(sig_u[weak], 1e-12) / max(float(np.median(sig_u[np.arange(users) != weak])), 1e-12)))

    # Startup RZF modeled rates (from refs[:, 0] = h4_sparse, refs[:, 2] = h8_sparse)
    # refs: (2, 4, U)
    h8_ref_h0, h8_ref_h1 = refs[0, 2], refs[1, 2]
    wk_ref_mean = float(0.5 * (h8_ref_h0[weak] + h8_ref_h1[weak]))
    net_ref_mean = float(0.5 * (h8_ref_h0.mean() + h8_ref_h1.mean()))
    peer_ref_min = float(min(h8_ref_h0[np.arange(users) != weak].min(), h8_ref_h1[np.arange(users) != weak].min()))
    ref_wk_drift = float(abs(h8_ref_h0[weak] - h8_ref_h1[weak]))
    ref_peer_drift = float(np.max(np.abs(h8_ref_h0 - h8_ref_h1)))
    ref_net_drift = float(abs(h8_ref_h0.mean() - h8_ref_h1.mean()))
    ref_spread = float(np.max(refs[:, :, weak]) - np.min(refs[:, :, weak]))

    win_feat = [
        float(risk), wk_drift, peer_drift_mean, peer_drift_p90, peer_drift_max,
        leak_drift_mean, leak_drift_p90, wk_sir, peer_sir_min, peer_sir_med,
        wk_power_gap, wk_ref_mean, net_ref_mean, peer_ref_min,
        ref_wk_drift, ref_peer_drift, ref_net_drift, ref_spread,
    ]
    assert len(win_feat) == 18

    # --- 2. Mode-specific strictly Pre-WMMSE subspace features (16D x 3 modes) ---
    b_ia = bases["ia_full"]
    b_en = bases["energy"]
    mode_feats = {}
    for mode in MODES:
        basis = bases[mode]
        models = models_by_mode[mode]
        cap = _energy_captures(fields, basis, roles, weak)
        overlap, wk_peer_ratio = study.learned._beam_angular_overlap(channels, basis, roles, weak)
        prior_ret = _prior_retention(prior, basis)
        ov_ia = _subspace_overlap(basis, b_ia)
        ov_en = _subspace_overlap(basis, b_en)

        # Zero-iteration projected startup RZF evaluation (NO WMMSE! ~0.05s)
        base_c = study.bw._project_preserve_power(prior, basis, view.cap)
        base_scores = prefix + sum(
            3 * view.post / 8 * study.bw.rx.per_band(m, c, r).mean(1)
            for m, c, r in zip(models, base_c, rank)
        )
        m_proj = study.bw.restore.margins(base_scores, raw_target)  # (2, U) -> cols 0..U-2 peers, col U-1 net
        peer_m = m_proj[:, :-1]  # (2, U-1)
        net_m = m_proj[:, -1]    # (2,)
        wk_g = base_scores[:, weak] - refs[:, 2, weak]  # (2,)

        p_min_h0 = float(peer_m[0].min())
        p_min_h1 = float(peer_m[1].min())
        p_2nd = float(np.sort(peer_m.min(axis=0))[1])
        p_q25 = float(np.percentile(peer_m.min(axis=0), 25))
        n_min = float(net_m.min())
        proj_deficit = float(np.maximum(-m_proj, 0.0).sum())
        proj_wk_gain = float(wk_g.mean())
        proj_peer_drift = float(abs(p_min_h0 - p_min_h1))
        proj_net_drift = float(abs(net_m[0] - net_m[1]))

        mf = [
            cap["cap_tot"], cap["cap_wk"], cap["cap_peer"], cap["cap_leak"],
            float(overlap), float(wk_peer_ratio), prior_ret, ov_ia, ov_en,
            proj_wk_gain, min(p_min_h0, p_min_h1), p_2nd, p_q25, n_min,
            proj_deficit, proj_peer_drift + proj_net_drift,
        ]
        assert len(mf) == 16
        mode_feats[mode] = mf

    return win_feat, mode_feats


def process_window(seed, group):
    out_file = OUT_DIR / f"{seed}.json"
    if out_file.exists():
        return json.loads(out_file.read_text(encoding="utf8"))

    t0 = time.perf_counter()
    existing = json.loads((EXISTING_DIR / f"{seed}.json").read_text(encoding="utf8"))
    assert existing["seed"] == seed and existing["group"] == group

    view, rx, channels, prefix, refs, ctrl, prior, risk, feedback, positions = study.setup(*STATE, seed, group)
    roles = view.ctx.online.roles
    weak = view.ctx.weak
    users, sites = roles.shape
    rank = np.full((2, 12, users), 2, dtype=np.uint8)
    pilots = study.bw.rx.pilot_draws(seed, 8, 48, 3, 842189)
    budget = study.cb.beamspace_packet_bits(roles, rank, 8, 7)
    raw_target = study.bw.restore.floors(refs, weak)
    true_target = study.bw.restore.floors(ctrl[None], weak)
    fields = np.asarray(channels)
    guarded_std = study.bw.freq.port.BASE.field.trajectory.parent.guarded_references(refs, weak, (0.55, 0.67))

    # Build the 3 bases + lightweight models (needed for pre-WMMSE features & new solves)
    bases, ids_map, models_map, banks_map, basis_times = {}, {}, {}, {}, {}
    for mode in MODES:
        tb = time.perf_counter()
        if mode == "ia_full":
            basis, ids = study.ia_basis(fields[:, 2:], roles, view.cap)
        else:
            basis, ids, _ = study.cb.select_trp_bases(
                study.BOOK, fields, roles, weak, 8,
                mode=mode, prior_wave=prior, weak_boost=1.6, prior_weight=0.45
            )
        assert study.cb.verify_unitary_bases(basis) < 1e-10
        bases[mode] = basis
        ids_map[mode] = ids
        models_map[mode] = study.small_models(fields, basis, pilots)
        basis_times[mode] = time.perf_counter() - tb

    # Extract strictly causal Pre-WMMSE features BEFORE running WMMSE!
    tf0 = time.perf_counter()
    win_feat, mode_feats = extract_pre_wmmse_features(
        view, channels, prefix, refs, prior, risk, bases, models_map, rank
    )
    feat_time = time.perf_counter() - tf0

    # Only build banks for modes that need new solves (ia_full & energy)
    for mode in ("ia_full", "energy"):
        tb2 = time.perf_counter()
        banks_map[mode] = study.bw.make_beamspace_bank(
            view, models_map[mode], channels, bases[mode], prior, rank, prefix, guarded_std, arm="locked"
        )
        basis_times[f"bank_{mode}"] = time.perf_counter() - tb2

    grid = {}
    # 1. Reuse the 6 already-computed exact solves from windows/8x12/{seed}.json
    for mode, old_key, new_key, rp, rm in REUSED_MAP:
        old = existing["methods"][old_key]
        rates = np.asarray(old["rate"])
        prot = bool(old["protected"])
        wk_gain = float(old["actual"][0])
        grid[new_key] = {
            "mode": mode, "rp": rp, "rm": rm,
            "protected": prot, "J": wk_gain if prot else 0.0,
            "weak_se": float(rates[weak]), "net_se": float(rates.mean()),
            "min_ue_se": float(rates.min()),
            "actual_wk_gain": wk_gain,
            "actual_peer_m": float(old["actual"][1]), "actual_net_m": float(old["actual"][2]),
            "pred_wk_gain": float(old["base"][0]),
            "pred_peer_m": float(old["base"][1]), "pred_net_m": float(old["base"][2]),
            "fallback": bool(old["fallback"]),
            "solve_s": None,
        }

    # 2. Compute the 7 new decoupled-guard solves
    for mode, new_key, rp, rm in NEW_SOLVES:
        ts = time.perf_counter()
        coeff, estimate, status, fallback, target = study.solve(
            view, models_map[mode], prior, bases[mode], rank, prefix, refs, (rp, rm), banks_map[mode], budget
        )
        dt_solve = time.perf_counter() - ts
        rates, bits, sent = study.bw.send_beamspace_packet(rx, study.BOOK, ids_map[mode], coeff, rank, budget)
        assert bits == budget
        actual = study.bw.restore.margins(rates[None], true_target)[0]
        m = study.bw.restore.margins(estimate, raw_target)
        wk_pred = float((estimate[:, weak] - refs[:, 2, weak]).mean())
        peer_pred = float(m[:, :-1].min())
        net_pred = float(m[:, -1].min())
        prot = bool(actual.min() >= -4e-7)
        wk_gain = float(rates[weak] - ctrl[2, weak])
        grid[new_key] = {
            "mode": mode, "rp": rp, "rm": rm,
            "protected": prot, "J": wk_gain if prot else 0.0,
            "weak_se": float(rates[weak]), "net_se": float(rates.mean()),
            "min_ue_se": float(rates.min()),
            "actual_wk_gain": wk_gain,
            "actual_peer_m": float(actual[:-1].min()), "actual_net_m": float(actual[-1]),
            "pred_wk_gain": wk_pred,
            "pred_peer_m": peer_pred, "pred_net_m": net_pred,
            "fallback": bool(fallback),
            "solve_s": dt_solve,
        }

    record = {
        "seed": seed, "group": group, "weak": int(weak),
        "ref_weak_se": float(ctrl[2, weak]), "ref_net_se": float(ctrl[2].mean()),
        "win_feat": win_feat,
        "mode_feats": mode_feats,
        "grid": grid,
        "timings": {**basis_times, "feat_s": feat_time, "total_s": time.perf_counter() - t0},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
    tmp.replace(out_file)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--test-one", action="store_true")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    roster = study.roster()
    if args.test_one:
        roster = roster[:1]

    pending = [(s, g) for s, g in roster if not (OUT_DIR / f"{s}.json").exists()]
    print(f"Total target windows: {len(roster)}, already cached: {len(roster)-len(pending)}, pending: {len(pending)}", flush=True)

    t_all = time.perf_counter()
    if pending:
        workers = min(args.workers, len(pending))
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
            futs = [pool.submit(process_window, s, g) for s, g in pending]
            done = 0
            for f in as_completed(futs):
                rec = f.result()
                done += 1
                print(f"[{done:2d}/{len(pending)}] seed={rec['seed']} ({rec['group']}) total={rec['timings']['total_s']:.1f}s feat={rec['timings']['feat_s']:.2f}s", flush=True)

    # Print full summary once done
    records = [json.loads((OUT_DIR / f"{s}.json").read_text(encoding="utf8")) for s, _ in roster]
    print(f"\n=== DATASET SUMMARY ({len(records)} windows, wall={time.perf_counter()-t_all:.1f}s) ===")
    all_keys = list(records[0]["grid"].keys())
    for k in all_keys:
        Js = [r["grid"][k]["J"] for r in records]
        ps = sum(r["grid"][k]["protected"] for r in records)
        ws = [r["grid"][k]["weak_se"] for r in records]
        ns = [r["grid"][k]["net_se"] for r in records]
        print(f"  {k:16s} | pass={ps:2d}/{len(records)} | J={np.mean(Js):.4f} | weak_SE={np.mean(ws):.3f} | net_SE={np.mean(ns):.3f}")

    # Oracle summary
    for label, filt in [
        ("Fixed Efull (0.55,0.67)", lambda k: k == "ia_std_55_67"),
        ("Oracle IA-Full Adaptive Guard", lambda k: k.startswith("ia_")),
        ("Oracle All 3 Modes x Adaptive Guard", lambda k: True),
    ]:
        oJ, oP, oW, oN = [], 0, [], []
        for r in records:
            cands = [(k, v) for k, v in r["grid"].items() if filt(k)]
            feas = [(k, v) for k, v in cands if v["protected"]]
            if feas:
                oP += 1
                _, bv = max(feas, key=lambda t: t[1]["J"])
            else:
                _, bv = max(cands, key=lambda t: min(t[1]["actual_peer_m"], t[1]["actual_net_m"]))
            oJ.append(bv["J"]); oW.append(bv["weak_se"]); oN.append(bv["net_se"])
        print(f">> {label:36s}: pass={oP:2d}/{len(records)} | J={np.mean(oJ):.4f} | weak_SE={np.mean(oW):.3f} | net_SE={np.mean(oN):.3f}")


if __name__ == "__main__":
    main()
