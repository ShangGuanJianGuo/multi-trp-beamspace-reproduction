"""Fast 12-window (4 per deployment) 8x12 physics headroom pilot.

Measures the exact real noisy-DMRS Weak-UE SE, Net SE, Pass Rate, and J
when varying continuous safety guards (rp, rm) across IA-Full (Efull),
Energy, and Role-Aware bases — verifying how much headroom exists BEFORE
building the full 96-window pre-WMMSE neural control dataset.
"""
import os, sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

NS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NS_DIR))
sys.path.insert(0, str(NS_DIR.parent))

import numpy as np
from scale_entry import study

# Guard ladder covering loose -> medium -> standard -> tight -> ultra-tight
GUARD_LADDER = [
    ("g0_05_02", 0.05, 0.02),
    ("g1_17_08", 0.17, 0.08),
    ("g2_32_18", 0.32, 0.18),
    ("g3_45_35", 0.45, 0.35),
    ("g4_55_67", 0.55, 0.67),  # standard fixed baseline
    ("g5_75_85", 0.75, 0.85),
    ("g6_95_105", 0.95, 1.05),
]

BASIS_MODES = ["ia_full", "energy", "role_aware"]

STATE = None

def init_worker():
    global STATE
    STATE = study.initialize(*study.SCALES["8x12"])

def run_pilot_window(seed, group):
    t0 = time.perf_counter()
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

    out = {"seed": seed, "group": group, "weak": int(weak), "ref_weak": float(ctrl[2, weak]), "ref_net": float(ctrl[2].mean()), "grid": {}}
    timings = {}

    for mode in BASIS_MODES:
        tb0 = time.perf_counter()
        if mode == "ia_full":
            basis, ids = study.ia_basis(fields[:, 2:], roles, view.cap)
        else:
            basis, ids, _ = study.cb.select_trp_bases(
                study.BOOK, fields, roles, weak, 8,
                mode=mode, prior_wave=prior, weak_boost=1.6, prior_weight=0.45
            )
        models = study.small_models(fields, basis, pilots)
        bank = study.bw.make_beamspace_bank(view, models, channels, basis, prior, rank, prefix, guarded_std, arm="locked")
        timings[f"basis_bank_{mode}"] = time.perf_counter() - tb0

        for gname, rp, rm in GUARD_LADDER:
            # For energy & role_aware, test subset of guards to save pilot time while testing all 7 for ia_full
            if mode != "ia_full" and gname in ("g0_05_02", "g3_45_35", "g6_95_105"):
                continue
            ts0 = time.perf_counter()
            coeff, estimate, status, fallback, target = study.solve(
                view, models, prior, basis, rank, prefix, refs, (rp, rm), bank, budget
            )
            dt_solve = time.perf_counter() - ts0
            rates, bits, sent = study.bw.send_beamspace_packet(rx, study.BOOK, ids, coeff, rank, budget)
            actual = study.bw.restore.margins(rates[None], true_target)[0]
            m = study.bw.restore.margins(estimate, raw_target)
            wk_pred = float((estimate[:, weak] - refs[:, 2, weak]).mean())
            peer_pred = float(m[:, :-1].min())
            net_pred = float(m[:, -1].min())
            prot = bool(actual.min() >= -4e-7)
            wk_gain = float(rates[weak] - ctrl[2, weak])
            J = wk_gain if prot else 0.0
            key = f"{mode}__{gname}"
            out["grid"][key] = {
                "mode": mode, "rp": rp, "rm": rm,
                "protected": prot, "J": J,
                "weak_se": float(rates[weak]), "net_se": float(rates.mean()),
                "actual_peer_m": float(actual[:-1].min()), "actual_net_m": float(actual[-1]),
                "pred_wk": wk_pred, "pred_peer_m": peer_pred, "pred_net_m": net_pred,
                "fallback": bool(fallback), "solve_s": dt_solve,
            }
    out["timings"] = timings
    out["total_s"] = time.perf_counter() - t0
    return out

def main():
    # 4 windows per deployment = 12 windows from 8x12 roster
    jobs = [(262401000 + 1000 * i + j, g) for i, g in enumerate(study.GROUPS) for j in range(4)]
    results = []
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6, initializer=init_worker) as pool:
        futs = [pool.submit(run_pilot_window, s, g) for s, g in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"Done seed={r['seed']} ({r['group']}) in {r['total_s']:.1f}s", flush=True)
    results.sort(key=lambda x: x["seed"])

    out_path = Path(__file__).resolve().parent / "pilot_12win_8x12.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf8")

    print(f"\n=== 12-WINDOW 8x12 PILOT SUMMARY (elapsed {time.perf_counter()-t_all:.1f}s) ===")
    keys = list(results[0]["grid"].keys())
    for k in keys:
        Js = [r["grid"][k]["J"] for r in results]
        ps = [r["grid"][k]["protected"] for r in results]
        ws = [r["grid"][k]["weak_se"] for r in results]
        ns = [r["grid"][k]["net_se"] for r in results]
        ts = [r["grid"][k]["solve_s"] for r in results]
        print(f"  {k:22s} | pass={sum(ps):2d}/12 | J={np.mean(Js):.4f} | weak_SE={np.mean(ws):.3f} | net_SE={np.mean(ns):.3f} | med_solve={np.median(ts):.2f}s")

    # Check oracle over IA-Full guards only vs all 3 modes!
    for label, filt in [
        ("Fixed Efull (0.55,0.67)", lambda k: k == "ia_full__g4_55_67"),
        ("Oracle IA-Full Continuous Guard ONLY", lambda k: k.startswith("ia_full__")),
        ("Oracle All 3 Modes x Adaptive Guard", lambda k: True),
    ]:
        oJ, oP, oW, oN = [], 0, [], []
        best_keys = {}
        for r in results:
            cands = [(k, v) for k, v in r["grid"].items() if filt(k)]
            feas = [(k, v) for k, v in cands if v["protected"]]
            if feas:
                oP += 1
                bk, bv = max(feas, key=lambda t: t[1]["J"])
            else:
                bk, bv = max(cands, key=lambda t: min(t[1]["actual_peer_m"], t[1]["actual_net_m"]))
            oJ.append(bv["J"]); oW.append(bv["weak_se"]); oN.append(bv["net_se"])
            best_keys[bk] = best_keys.get(bk, 0) + 1
        print(f"\n>> {label:38s}: pass={oP:2d}/12 | J={np.mean(oJ):.4f} | weak_SE={np.mean(oW):.3f} | net_SE={np.mean(oN):.3f}")
        print(f"   winners: {best_keys}")

    # Per-deployment breakdown for IA-Full guard sweep!
    print("\n=== Per-Deployment IA-Full Guard Sweep (4 windows each) ===")
    for dep in study.GROUPS:
        sub = [r for r in results if r["group"] == dep]
        print(f"\n  [{dep}]")
        for gname, rp, rm in GUARD_LADDER:
            k = f"ia_full__{gname}"
            Js = [r["grid"][k]["J"] for r in sub]
            ps = [r["grid"][k]["protected"] for r in sub]
            ws = [r["grid"][k]["weak_se"] for r in sub]
            am = [min(r["grid"][k]["actual_peer_m"], r["grid"][k]["actual_net_m"]) for r in sub]
            print(f"    ({rp:.2f},{rm:.2f}) | pass={sum(ps)}/4 | J={np.mean(Js):.4f} | weak_SE={np.mean(ws):.3f} | min_m={[round(x,2) for x in am]}")

if __name__ == "__main__":
    main()
