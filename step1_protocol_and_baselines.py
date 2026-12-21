"""Step 1: Protocol Audit, Per-Layout Protection Calibration, Rank-2 Target Check, and Regime I/II Strong Rule Baselines.

All layouts used here are STRICTLY DEV ONLY:
  - 200000..200015 (16 dev layouts): ext_slack scan, rank-2 target diagnostic, TunedDual tuning
  - 220000..220015 (16 dev val layouts): Regime I (average realized bits), Regime II (per-TRP token
    buckets C in {52, 104, 208}, B in {8, 14, 20, 26}, burst_load=True), and fixed-reveal receipt check!
NEVER touches unseen confirmation seeds 900000..900031!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import multiprocessing as mp
from pathlib import Path
import numpy as np

ROOT_V11 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V11))

from phy_world_v11 import Config, block, L, K, R, OWN
from frontend_v11 import extract_features_v11, build_cb_frames, extract_causal_feedback_v11
from exchange_v11 import execute_cb
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4
from rules_v11 import precompute_steps_v11, run_rule_v11, choose_rule_actions_v11, rule_rank_peers

SLACKS = [0.018, 0.012, 0.008, 0.005, 0.002, 0.000]
OPP_GRID = [-99.0, 0.10, 0.25, 0.3784, 0.55, 0.75, 0.95, 1.25]


def _scan_slack_layout(seed):
    out = {"seed": seed, "slacks": {}}
    for sl in SLACKS:
        steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=sl)))
        res = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode="ack1", steady_start=40)
        out["slacks"][str(sl)] = {
            "outage_pct": res["outage_pct"],
            "rescued": res["rescued"],
            "new_out": res["new_out"],
            "new_out_pct": res["new_out_pct"],
            "joint_prot_pct": res["joint_prot_pct"],
            "bits": res["bits_per_trp_slot"],
            "ok_pct": res["ok_pct"],
            "byst_slot_p90": res["byst_slot_p90_pct"],
            "byst_vis_p90": res["byst_slot_vis_p90_pct"],
            "byst_invis_p90": res["byst_slot_invis_p90_pct"],
            "byst_pool_p90": res["byst_pool_p90_pct"],
            "donor_pool_p90": res["donor_pool_p90_pct"],
        }
    return out


def _rank2_and_tuneddual_layout(args):
    seed, best_slack = args
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=best_slack)))
    cache_list = [{} for _ in range(len(steps))]

    # 1. Rank-2 target diagnostic: how many baseline outages are NOT target1, and what if we swap to target2?
    tot_bf = 0
    bf_is_t1 = 0
    bf_is_t2 = 0
    # Run standard Rule_Adapt_1b (target1) vs fallback-to-target2 when target1 doesn't fire (still max 1 target/TRP)
    bus1, ad1 = AsyncFeedbackBusV11(), OnlinePeerAdapterV4(rcpt_mode="ack1")
    bus2, ad2 = AsyncFeedbackBusV11(), OnlinePeerAdapterV4(rcpt_mode="ack1")
    resc1 = resc2 = new1 = new2 = 0
    bits1 = bits2 = 0.0
    for t_idx, (ls, truth, se_loc) in enumerate(steps):
        on = truth.ids >= 0
        bf = on & (se_loc < R)
        if t_idx >= 40:
            tot_bf += int(bf.sum())
            for a, late in enumerate(ls):
                l = late.preview or late
                if bf[OWN[a, l.target]]:
                    bf_is_t1 += 1
                if l.target2 >= 0 and bf[OWN[a, l.target2]]:
                    bf_is_t2 += 1

        # Policy 1: standard target1
        arr1, _ = bus1.pop_arrived(t_idx)
        ad1.ingest_arrived(arr1, t_idx)
        _, _, mk1, nbr1, _ = extract_features_v11(ls)
        ps1 = ad1.query(nbr1, t_now=t_idx)
        act1 = choose_rule_actions_v11(ls, mk1, ps1, opp_thresh=0.3784)
        sent1 = build_cb_frames(ls, act1, mk1)
        res1 = execute_cb(ls, truth, manual=sent1, act_cache=cache_list[t_idx])
        px1, rc1, _ = extract_causal_feedback_v11(ls, res1, act1, rcpt_mode="ack1")
        bus1.push_slot(t_idx, truth, rc1, px1, act1, nbr1)

        # Policy 2: if target1 stays Local, try target2 with same rule!
        arr2, _ = bus2.pop_arrived(t_idx)
        ad2.ingest_arrived(arr2, t_idx)
        _, _, mk2a, nbr2a, _ = extract_features_v11(ls)
        ps2a = ad2.query(nbr2a, t_now=t_idx)
        act2 = choose_rule_actions_v11(ls, mk2a, ps2a, opp_thresh=0.3784)
        t_ov = np.full(L, -1, dtype=np.int32)
        idle_trps = np.flatnonzero(act2 == 0)
        if len(idle_trps) > 0:
            t2_all = np.array([(late.preview or late).target2 for late in ls], dtype=np.int32)
            _, _, mk2b, nbr2b, _ = extract_features_v11(ls, target_overrides=t2_all)
            ps2b = ad2.query(nbr2b, t_now=t_idx)
            # Check target2 only for idle TRPs
            for a in idle_trps:
                if t2_all[a] < 0 or (not mk2b[a, 1:].any()):
                    continue
                l = ls[a].preview or ls[a]
                # Temporarily check rule on target2
                j2 = int(t2_all[a])
                nb2 = l.x.nbr[j2]
                ii2 = l.x.contributors[j2].astype(np.float64)
                av2 = (l.x.delay[nb2] + 0.05 < l.x.lead) & (l.x.cap[nb2] >= 24)
                if l.r[j2] >= R + 0.28 or (not av2.any()) or l.x.tx < 24:
                    continue
                rel2 = ps2b["rel"][a].astype(np.float64)
                eff2 = ii2 * av2 * rel2
                aff2 = np.sort(eff2)
                res_sc2 = (aff2[-1] + (l.x.tx >= 48) * aff2[-2]) / (1.0 + l.x.i_ext[j2])
                width2 = 0.17 + 0.4 * np.sqrt(1.0 - min(1.0, float(l.x.rho[j2]) ** 2))
                gain2 = 0.65 * min(1.0, float(res_sc2))
                center2 = R - 0.35 * gain2 + 0.035
                opp2 = (gain2 / width2) * np.exp(-0.5 * ((l.r[j2] - center2) / width2) ** 2) if res_sc2 > 0 else -10.0
                top2 = np.argsort(-eff2)
                i0 = int(top2[0])
                if opp2 >= 0.3784 and rel2[i0] > 0.25 and mk2b[a, 1 + i0]:
                    act2[a] = 1 + i0
                    t_ov[a] = j2
                    mk2a[a] = mk2b[a]
                    nbr2a[a] = nbr2b[a]
        sent2 = build_cb_frames(ls, act2, mk2a, target_overrides=t_ov)
        res2 = execute_cb(ls, truth, manual=sent2, act_cache=cache_list[t_idx])
        px2, rc2, _ = extract_causal_feedback_v11(ls, res2, act2, rcpt_mode="ack1")
        bus2.push_slot(t_idx, truth, rc2, px2, act2, nbr2a)

        if t_idx >= 40:
            om = on & (se_loc >= R)
            resc1 += int((bf & (res1.se >= R)).sum())
            resc2 += int((bf & (res2.se >= R)).sum())
            new1 += int((om & (res1.se < R)).sum())
            new2 += int((om & (res2.se < R)).sum())
            bits1 += (res1.ctrl.sum() + len(res1.sent)) / L
            bits2 += (res2.ctrl.sum() + len(res2.sent)) / L

    # 2. Tune (dual_d_coeff, dual_i2_ratio) grid on this layout at matched opp_thresh=0.3784 & 0.15
    grid_res = {}
    for dc in (0.35, 0.55, 0.80, 1.10):
        for ir in (0.18, 0.40, 0.65, 99.0):
            r = run_rule_v11(steps, opp_thresh=0.25, dual_d_coeff=dc, dual_i2_ratio=ir,
                             rcpt_mode="ack1", steady_start=40, act_cache=cache_list)
            grid_res[f"dc{dc}_ir{ir}"] = {
                "outage_pct": r["outage_pct"], "bits": r["bits_per_trp_slot"],
                "rescued": r["rescued"], "resc100b": r["rescued_per_100b"],
            }

    return {
        "seed": seed,
        "rank2": {
            "tot_bf": tot_bf, "bf_is_t1": bf_is_t1, "bf_is_t2": bf_is_t2,
            "resc1": resc1, "resc2": resc2, "new1": new1, "new2": new2,
            "bits1": bits1 / 120.0, "bits2": bits2 / 120.0,
        },
        "dual_grid": grid_res,
    }


def _eval_regime_layout(args):
    seed, best_slack, tuned_dc, tuned_ir = args
    steps = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=best_slack)))
    cache_list = [{} for _ in range(len(steps))]
    out = {"seed": seed, "regime1": {}, "regime2": {}, "receipts": {}, "burst": {}}

    # Local_Opt reference
    r_loc = run_rule_v11(steps, opp_thresh=99.0, rcpt_mode="none", steady_start=40, act_cache=cache_list)
    out["local_opt"] = {"outage_pct": r_loc["outage_pct"], "p5_se": r_loc["p5_se"], "base_fail": r_loc["base_fail"]}

    # Regime I: Network-Average Realized Bits Curve
    for name, kw in [
        ("Rule_Single_1b", dict(single_only=True)),
        ("Rule_Adapt_1b", dict(single_only=False, dual_d_coeff=0.35, dual_i2_ratio=0.18)),
        ("Rule_TunedDual_1b", dict(single_only=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
    ]:
        out["regime1"][name] = []
        for thr in OPP_GRID:
            r = run_rule_v11(steps, opp_thresh=thr, rcpt_mode="ack1", steady_start=40, act_cache=cache_list, **kw)
            out["regime1"][name].append({
                "opp_thresh": thr, "outage_pct": r["outage_pct"], "bits": r["bits_per_trp_slot"],
                "rescued": r["rescued"], "new_out": r["new_out"], "p5_se": r["p5_se"],
                "ok_pct": r["ok_pct"], "byst_slot_p90": r["byst_slot_p90_pct"],
            })

    # Regime II: Per-TRP Token Bucket Policer (C=104 across B in {8,14,20,26}; C in {52,208} at B=14,20)
    bucket_configs = [(8, 104), (14, 104), (20, 104), (26, 104), (14, 52), (20, 52), (14, 208), (20, 208)]
    for B, C in bucket_configs:
        key = f"B{B}_C{C}"
        out["regime2"][key] = {}
        for pname, kw in [
            ("Rule_Single_1b", dict(single_only=True, reserve2=False)),
            ("Rule_Adapt_1b", dict(single_only=False, reserve2=False, dual_d_coeff=0.35, dual_i2_ratio=0.18)),
            ("Rule_TunedDual_1b", dict(single_only=False, reserve2=False, dual_d_coeff=tuned_dc, dual_i2_ratio=tuned_ir)),
            ("Rule_Reserve2_1b", dict(single_only=False, reserve2=True, dual_d_coeff=0.35, dual_i2_ratio=0.18)),
        ]:
            r = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode="ack1", refill_B=B, cap_C=C,
                             steady_start=40, act_cache=cache_list, **kw)
            out["regime2"][key][pname] = {
                "outage_pct": r["outage_pct"], "bits": r["bits_per_trp_slot"],
                "rescued": r["rescued"], "new_out": r["new_out"], "n_dual": r["n_dual"],
                "ok_pct": r["ok_pct"], "byst_slot_p90": r["byst_slot_p90_pct"],
                "starved_pct": r["credit_starved_pct"],
            }

    # Receipt ablation (both normal async arrival & fixed_reveal=True at t+3, Regime I & Regime II B=14)
    for rname, rmode, frev in [
        ("none_0b", "none", False),
        ("ack1_async", "ack1", False),
        ("ack1_fix3", "ack1", True),
        ("status2_async", "status2", False),
        ("status2_fix3", "status2", True),
        ("quality2_async", "quality2", False),
        ("quality2_fix3", "quality2", True),
    ]:
        r_avg = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode=rmode, fixed_reveal=frev,
                             steady_start=40, act_cache=cache_list)
        r_b14 = run_rule_v11(steps, opp_thresh=0.3784, rcpt_mode=rmode, fixed_reveal=frev,
                             refill_B=14, cap_C=104, steady_start=40, act_cache=cache_list)
        out["receipts"][rname] = {
            "avg_out": r_avg["outage_pct"], "avg_bits": r_avg["bits_per_trp_slot"],
            "b14_out": r_b14["outage_pct"], "b14_bits": r_b14["bits_per_trp_slot"],
        }

    # Burst load stress test (Regime II, B=14 & B=20, C=104)
    steps_burst = precompute_steps_v11(block(seed, Config(block=160, hetero_latent=True, ext_slack=best_slack, burst_load=True)))
    cache_b = [{} for _ in range(len(steps_burst))]
    for B in (14, 20):
        out["burst"][f"B{B}_C104"] = {}
        for pname, kw in [
            ("Rule_Single_1b", dict(single_only=True, reserve2=False)),
            ("Rule_Adapt_1b", dict(single_only=False, reserve2=False)),
            ("Rule_Reserve2_1b", dict(single_only=False, reserve2=True)),
        ]:
            r = run_rule_v11(steps_burst, opp_thresh=0.3784, rcpt_mode="ack1", refill_B=B, cap_C=104,
                             steady_start=40, act_cache=cache_b, **kw)
            out["burst"][f"B{B}_C104"][pname] = {
                "outage_pct": r["outage_pct"], "bits": r["bits_per_trp_slot"],
                "rescued": r["rescued"], "n_dual": r["n_dual"],
            }
    return out


def main():
    t0 = time.time()
    out_dir = ROOT_V11 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))

    # 1. Per-layout external bystander protection slack scan (200000..200015)
    print(f"[Step 1.1] Scanning ext_slack on 16 dev layouts (200000..200015) using {workers} workers...", flush=True)
    with mp.Pool(workers) as pool:
        slack_rows = pool.map(_scan_slack_layout, list(range(200000, 200016)))

    print("\n=== STEP 1.1: PER-LAYOUT EXTERNAL BYSTANDER PROTECTION SCAN (200000..200015) ===")
    print(f"{'Slack':>7} {'Outage%':>8} {'Resc':>6} {'NewO%':>7} {'Joint%':>7} {'PoolP90':>8} {'MeanSlotP90':>12} {'MaxSlotP90':>11} {'VisP90':>8} {'InvP90':>8} {'>1%_Lay':>8}")
    slack_summary = {}
    chosen_slack = 0.018
    found_zero = False
    for sl in SLACKS:
        sub = [r["slacks"][str(sl)] for r in slack_rows]
        max_slot = float(np.max([x["byst_slot_p90"] for x in sub]))
        n_over = int(sum(x["byst_slot_p90"] > 1.0 for x in sub))
        s = {
            "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
            "rescued_16lay": float(np.sum([x["rescued"] for x in sub])),
            "new_out_pct": float(np.mean([x["new_out_pct"] for x in sub])),
            "joint_prot_pct": float(np.mean([x["joint_prot_pct"] for x in sub])),
            "byst_pool_p90": float(np.mean([x["byst_pool_p90"] for x in sub])),
            "byst_slot_p90_mean": float(np.mean([x["byst_slot_p90"] for x in sub])),
            "byst_slot_p90_max": max_slot,
            "byst_vis_p90_mean": float(np.mean([x["byst_vis_p90"] for x in sub])),
            "byst_invis_p90_mean": float(np.mean([x["byst_invis_p90"] for x in sub])),
            "n_layouts_over_1pct": n_over,
        }
        slack_summary[str(sl)] = s
        print(
            f"{sl:7.3f} {s['outage_pct']:8.4f} {s['rescued_16lay']:6.0f} {s['new_out_pct']:7.4f} "
            f"{s['joint_prot_pct']:7.2f} {s['byst_pool_p90']:8.4f} {s['byst_slot_p90_mean']:12.4f} "
            f"{s['byst_slot_p90_max']:11.4f} {s['byst_vis_p90_mean']:8.4f} {s['byst_invis_p90_mean']:8.4f} {n_over:>5}/16"
        )
        if (not found_zero) and n_over == 0:
            chosen_slack = sl
            found_zero = True
    if not found_zero:
        # Pick slack minimizing n_layouts_over_1pct, tie-breaking by lowest outage
        chosen_slack = min(SLACKS, key=lambda sl: (slack_summary[str(sl)]["n_layouts_over_1pct"], slack_summary[str(sl)]["outage_pct"]))
    print(f"--> Selected dev-calibrated ext_slack = {chosen_slack:.4f} (n_over_1% = {slack_summary[str(chosen_slack)]['n_layouts_over_1pct']}/16)")

    # 2. Rank-2 Target Check & TunedDual Grid Search (200000..200015)
    print(f"\n[Step 1.2] Running Rank-2 target check & TunedDual grid search on 200000..200015...", flush=True)
    with mp.Pool(workers) as pool:
        r2_rows = pool.map(_rank2_and_tuneddual_layout, [(s, chosen_slack) for s in range(200000, 200016)])

    tot_bf = sum(r["rank2"]["tot_bf"] for r in r2_rows)
    bf_t1 = sum(r["rank2"]["bf_is_t1"] for r in r2_rows)
    bf_t2 = sum(r["rank2"]["bf_is_t2"] for r in r2_rows)
    resc1 = sum(r["rank2"]["resc1"] for r in r2_rows)
    resc2 = sum(r["rank2"]["resc2"] for r in r2_rows)
    new1 = sum(r["rank2"]["new1"] for r in r2_rows)
    new2 = sum(r["rank2"]["new2"] for r in r2_rows)
    b1 = float(np.mean([r["rank2"]["bits1"] for r in r2_rows]))
    b2 = float(np.mean([r["rank2"]["bits2"] for r in r2_rows]))
    print(
        f"Rank-2 Target Audit: base_fail={tot_bf}, target1_share={100*bf_t1/tot_bf:.1f}%, target2_share={100*bf_t2/tot_bf:.1f}% | "
        f"T1-only: resc={resc1}, new={new1}, bits={b1:.3f} | T1+T2 fallback: resc={resc2} (+{resc2-resc1}), new={new2}, bits={b2:.3f} (+{b2-b1:.3f}b)"
    )

    grid_keys = list(r2_rows[0]["dual_grid"].keys())
    best_g = None
    grid_summary = {}
    for gk in grid_keys:
        out_m = float(np.mean([r["dual_grid"][gk]["outage_pct"] for r in r2_rows]))
        bit_m = float(np.mean([r["dual_grid"][gk]["bits"] for r in r2_rows]))
        r100 = float(np.mean([r["dual_grid"][gk]["resc100b"] for r in r2_rows]))
        grid_summary[gk] = {"outage_pct": out_m, "bits": bit_m, "resc100b": r100}
        # Pick highest efficiency (rescued per 100 bits) among dual-enabled rules (ir < 50)
        if not gk.endswith("ir99.0"):
            if best_g is None or (r100 > grid_summary[best_g]["resc100b"]):
                best_g = gk
    tuned_dc = float(best_g.split("_")[0][2:])
    tuned_ir = float(best_g.split("_")[1][2:])
    print(f"--> Best dev TunedDual params (by rescued/100b): dc={tuned_dc}, ir={tuned_ir} ({grid_summary[best_g]})")

    # 3. Regime I & II Strong Rule Benchmarks + Receipts + Burst Stress on 220000..220015
    print(f"\n[Step 1.3] Running Regime I/II/Receipt/Burst benchmarks on 16 dev-val layouts (220000..220015)...", flush=True)
    with mp.Pool(workers) as pool:
        reg_rows = pool.map(_eval_regime_layout, [(s, chosen_slack, tuned_dc, tuned_ir) for s in range(220000, 220016)])

    print("\n=== STEP 1.3A: REGIME I (NETWORK-AVERAGE REALIZED BITS CURVE, 220000..220015) ===")
    loc_out = float(np.mean([r["local_opt"]["outage_pct"] for r in reg_rows]))
    print(f"Local_Opt (0 bit): Outage = {loc_out:.4f}%")
    reg1_agg = {}
    for name in ("Rule_Single_1b", "Rule_Adapt_1b", "Rule_TunedDual_1b"):
        reg1_agg[name] = []
        print(f"  [{name}]")
        for idx, thr in enumerate(OPP_GRID):
            sub = [r["regime1"][name][idx] for r in reg_rows]
            row = {
                "opp_thresh": thr,
                "bits": float(np.mean([x["bits"] for x in sub])),
                "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
                "rescued_16": float(np.sum([x["rescued"] for x in sub])),
                "new_out_16": float(np.sum([x["new_out"] for x in sub])),
                "byst_max_p90": float(np.max([x["byst_slot_p90"] for x in sub])),
                "byst_over_1pct": int(sum(x["byst_slot_p90"] > 1.0 for x in sub)),
            }
            reg1_agg[name].append(row)
            print(f"    thr={thr:6.3f} | bits={row['bits']:6.3f} | out={row['outage_pct']:7.4f}% | resc={row['rescued_16']:5.0f} | new={row['new_out_16']:3.0f} | byst_max={row['byst_max_p90']:.3f}% ({row['byst_over_1pct']}/16)")

    print("\n=== STEP 1.3B: REGIME II (PER-TRP TOKEN BUCKET POLICER, 220000..220015) ===")
    reg2_agg = {}
    for key in list(reg_rows[0]["regime2"].keys()):
        reg2_agg[key] = {}
        print(f"  [{key}]")
        for pname in ("Rule_Single_1b", "Rule_Adapt_1b", "Rule_TunedDual_1b", "Rule_Reserve2_1b"):
            sub = [r["regime2"][key][pname] for r in reg_rows]
            row = {
                "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
                "bits": float(np.mean([x["bits"] for x in sub])),
                "rescued_16": float(np.sum([x["rescued"] for x in sub])),
                "n_dual_16": float(np.sum([x["n_dual"] for x in sub])),
                "starved_pct": float(np.mean([x["starved_pct"] for x in sub])),
            }
            reg2_agg[key][pname] = row
            print(f"    {pname:<18} | out={row['outage_pct']:7.4f}% | bits={row['bits']:6.3f} | resc={row['rescued_16']:5.0f} | dual={row['n_dual_16']:5.0f} | starved={row['starved_pct']:5.1f}%")

    print("\n=== STEP 1.3C: BURST LOAD STRESS TEST (220000..220015, burst_load=True) ===")
    burst_agg = {}
    for key in ("B14_C104", "B20_C104"):
        burst_agg[key] = {}
        for pname in ("Rule_Single_1b", "Rule_Adapt_1b", "Rule_Reserve2_1b"):
            sub = [r["burst"][key][pname] for r in reg_rows]
            row = {
                "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
                "bits": float(np.mean([x["bits"] for x in sub])),
                "rescued_16": float(np.sum([x["rescued"] for x in sub])),
                "n_dual_16": float(np.sum([x["n_dual"] for x in sub])),
            }
            burst_agg[key][pname] = row
            print(f"  {key} {pname:<18} | out={row['outage_pct']:7.4f}% | bits={row['bits']:6.3f} | resc={row['rescued_16']:5.0f} | dual={row['n_dual_16']:5.0f}")

    print("\n=== STEP 1.3D: RECEIPT ABLATION (NORMAL ASYNC vs FIXED REVEAL t+3) ===")
    rcpt_agg = {}
    for rname in list(reg_rows[0]["receipts"].keys()):
        sub = [r["receipts"][rname] for r in reg_rows]
        row = {k: float(np.mean([x[k] for x in sub])) for k in sub[0]}
        rcpt_agg[rname] = row
        print(f"  {rname:<16} | Avg: out={row['avg_out']:7.4f}% bits={row['avg_bits']:6.3f} | B14: out={row['b14_out']:7.4f}% bits={row['b14_bits']:6.3f}")

    report = {
        "elapsed_sec": time.time() - t0,
        "chosen_ext_slack": chosen_slack,
        "tuned_dual_params": {"dual_d_coeff": tuned_dc, "dual_i2_ratio": tuned_ir},
        "slack_scan": slack_summary,
        "rank2_audit": {
            "tot_bf": tot_bf, "bf_is_t1": bf_t1, "bf_is_t2": bf_t2,
            "resc1": resc1, "resc2": resc2, "new1": new1, "new2": new2, "bits1": b1, "bits2": b2,
        },
        "dual_grid": grid_summary,
        "local_opt_val_outage_pct": loc_out,
        "regime1": reg1_agg,
        "regime2": reg2_agg,
        "burst": burst_agg,
        "receipts": rcpt_agg,
    }
    out_path = out_dir / "step1_protocol_and_baselines.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Step 1 report to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
