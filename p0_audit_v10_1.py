"""V10.1-WCL P0 Integrity, Cross-Thread BLAS Determinism, Neutrality, Async & Receipt-Cache Unit Auditor."""
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

from phy_world_v10_1 import L, M, K, N, A, NB, OWN, R, FFT, SCS, TS, Config, block, sq
from power import local
from exchange import request, decode, execute
from models_v10_1 import SparsePhysMoE, DenseSetMLP, SingleUnfold, verify_peer_neutrality, estimate_macs
from engine_v10_1 import (
    DEVICE, AsyncFeedbackBus, precompute_steps, run_online_v10_1, run_local_online_v10_1,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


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


def _flip_changes(raw_int, bit, n_bytes, orig_dec):
    mut = (raw_int ^ (1 << bit)).to_bytes(n_bytes, "big")
    try:
        return decode(mut) != orig_dec
    except ValueError:
        return True


def test_blas_thread_determinism() -> float:
    """Verify Cholesky channel draw & Local_Opt outage are invariant under OPENBLAS_NUM_THREADS=1 vs default!"""
    probe = (
        "import sys; sys.path.insert(0, %r); "
        "import numpy as np; from phy_world_v10_1 import Config, block, R; "
        "from power import local; from exchange import execute; "
        "st = block(700000, Config(block=24, hetero_latent=True)); "
        "h0 = st[0][1].h[0,0,0]; "
        "se = np.concatenate([execute([local(v) for v in vs], tr, policy=0).se[tr.ids>=0] for vs, tr in st[8:]]); "
        "print(f'{h0.real:.12f},{h0.imag:.12f},{100*np.mean(se<R):.8f}')"
    ) % str(ROOT)
    env1 = os.environ.copy()
    env1["OPENBLAS_NUM_THREADS"] = "1"
    env1["MKL_NUM_THREADS"] = "1"
    env1["OMP_NUM_THREADS"] = "1"
    r_def = subprocess.check_output([sys.executable, "-c", probe], text=True).strip().split(",")
    r_1t = subprocess.check_output([sys.executable, "-c", probe], env=env1, text=True).strip().split(",")
    out_diff = abs(float(r_def[2]) - float(r_1t[2]))
    h_rel_diff = abs(complex(float(r_def[0]), float(r_def[1])) - complex(float(r_1t[0]), float(r_1t[1]))) / max(abs(complex(float(r_def[0]), float(r_def[1]))), 1e-12)
    assert out_diff == 0.0, f"BLAS thread Local_Opt outage mismatch: {r_def[2]} vs {r_1t[2]}"
    assert h_rel_diff < 1e-8, f"BLAS thread channel rel diff too high: {h_rel_diff:.2e}"
    return float(h_rel_diff)


def test_p0_integrity(check_blas: bool = True):
    out = {}
    out["peer_neutrality"] = verify_peer_neutrality()

    steps = block(9001, Config(block=12, hetero_latent=True))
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

    # AsyncFeedbackBus zero t+1 leak
    bus = AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3)
    fake_rcpts = [(0, int(NB[0][0]), 24, 0), (0, int(NB[0][1]), 24, 2)]
    bus.push_slot(4, truth, fake_rcpts, np.ones(L) * 5.0, np.ones(L, dtype=np.int64), np.zeros((L, 3), dtype=np.int32))
    r5, s5 = bus.pop_arrived(5)
    assert len(r5) == 0 and len(s5) == 0
    r6, s6 = bus.pop_arrived(6)
    assert len(s6) == 0
    r7, s7 = bus.pop_arrived(7)
    assert len(s7) == 1 and (len(r6) + len(r7) == 2)

    # Fixed Local-Online cross-slot receipt cache test (t+2 receipts MUST be matched at t+3!)
    pre12 = precompute_steps(steps)
    lo_res = run_local_online_v10_1(pre12, 0.001, 0.0, use_adapter=True, seed=0, steady_start=0)
    assert lo_res["t_plus_2_matched"] > 0, f"Cross-slot receipt cache failed: t+2 matched = {lo_res['t_plus_2_matched']}"

    # Site-ID permutation equivariance under AsyncFeedbackBus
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
    r0 = run_online_v10_1(m_test, precompute_steps(st12), 0.001, 0.0, mode="pfed", steady_start=0)
    r1 = run_online_v10_1(m_test, precompute_steps(p_st12), 0.001, 0.0, mode="pfed", steady_start=0)
    async_perm_err = float(np.max(np.abs(r0["se"][:, ue_perm] - r1["se"])))
    assert async_perm_err < 1e-10, f"Async online perm err: {async_perm_err}"

    blas_rel_diff = test_blas_thread_determinism() if check_blas else 0.0

    out.update({
        "cb_bits_sensitive": cb_sens,
        "jt_bits_sensitive": jt_sens,
        "ofdm_max_err": max_ofdm,
        "zero_bit_iso_diff": iso_diff,
        "async_t_plus_1_leak_count": len(r5) + len(s5),
        "local_online_t_plus_2_matched": int(lo_res["t_plus_2_matched"]),
        "async_online_perm_err": async_perm_err,
        "blas_1t_vs_default_h_rel_diff": blas_rel_diff,
    })
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    u = test_p0_integrity(check_blas=True)
    print(f"=== V10.1 P0 Unit Integrity PASSED in {time.perf_counter() - t0:.1f}s ===")
    print(f"  CB={u['cb_bits_sensitive']}/24 | JT={u['jt_bits_sensitive']}/48 | OFDM={u['ofdm_max_err']:.2e} | ZeroBit={u['zero_bit_iso_diff']:.1f}")
    print(f"  AsyncLeak(t+1)={u['async_t_plus_1_leak_count']} | LocalOnline_t2_Matched={u['local_online_t_plus_2_matched']} | AsyncPerm={u['async_online_perm_err']:.2e} | BLAS_RelDiff={u['blas_1t_vs_default_h_rel_diff']:.2e}")
    for k, v in u["peer_neutrality"].items():
        print(f"  [NEUTRALITY] {k:18s}: params={v['params']:5d} | MACs={v['active_macs']:6.0f} | diff={v['neutrality_max_diff']:.2e} | match={v['neutral_actions_identical']}")
    with open(RESULTS / "p0_audit_v10_1.json", "w", encoding="utf-8") as f:
        json.dump(u, f, indent=2)
