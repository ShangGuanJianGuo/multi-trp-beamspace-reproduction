"""Step 2A: Strictly Causal Actionable Dev Exploration Data Collector for V11-WCL.

Key V11 Upgrades over V10.1 (eliminating every bias audited in bias_probe.py & WCL_v11_plan.md):
1. ZERO `fresh_r` features! All features strictly pre-decision from `l = late.preview or late`.
2. Stores ONLY actionable TRP-slots (`mask[:, 1:].any() == True`), completely eliminating the
   69.7% non-actionable `r >= 1.78` dilution that biased V10.1!
3. Warms up OnlinePeerAdapterV4 for 12 slots per layout before collecting 48 steady exploration
   slots (128 layouts x 48 slots = 98,304 TRP-slots -> ~56,000 actionable samples across 4
   strictly disjoint 32-layout folds: 100000..100031, 100032..100063, 100064..100095, 100096..100127).
4. Exact logged propensity vector `pi(a|x)` for all 7 CB actions (40% 1-bit rule + 30% uniform
   over canonical B1 {Local, Rule-Top1-Single, Rule-Top2-Dual} + 30% uniform over all feasible
   actions {0..6}), guaranteeing well-conditioned IPW/AIPW weights (>= 0.0428) for BOTH Stage B1
   and Stage B2!
5. Exact 8-bit `floor`-quantized binary threshold-crossing target `y_pass = 1{proxy >= 24}`
   (strictly equivalent to `se >= 1.5000`, zero rounding false positives!), plus delayed 1-bit
   execution flags `(ok_p0, ok_p1)` and training-fold helper `eta_hat` for `eta_b` feature ablation.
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
from frontend_v11 import (
    GLOBAL_DIM, EDGE_DIM, N_ACT, MODES, FIRST, SECOND, pair_to_action,
    extract_features_v11, build_cb_frames, extract_causal_feedback_v11,
)
from exchange_v11 import execute_cb
from adapter_budget_v11 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker
from rules_v11 import precompute_steps_v11, choose_rule_actions_v11, rule_rank_peers


def _collect_one_layout(args):
    lay_idx, seed, ext_slack, warm_slots, collect_slots = args
    tot_slots = warm_slots + collect_slots
    steps = precompute_steps_v11(block(seed, Config(block=tot_slots, hetero_latent=True, ext_slack=ext_slack)))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 11021, lay_idx]))

    bus = AsyncFeedbackBusV11(se_delay_slots=3, timeout_slots=3, fixed_reveal=False)
    adapter = OnlinePeerAdapterV4(rcpt_mode="ack1", gamma_slot=1.0)
    tracker = PerTRPBudgetTracker(refill_B=0, cap_C=104, rcpt_bits=1, warm_slots=warm_slots)

    # Track per-load-bin actionable rates across steady slots (for Bellman idle probability p_active_by_h)
    h_tot_counts = np.zeros(4, dtype=np.int64)
    h_act_counts = np.zeros(4, dtype=np.int64)

    rows = {k: [] for k in (
        "gx", "ex", "mask", "nbr_ids", "p_exec", "rel", "eff_n", "info_age",
        "pred_r", "D_signed", "S", "I_tot", "contributors", "rho", "delay_margin",
        "rule_act", "rule_s1", "rule_d12", "rule_opp", "b1_idx",
        "act", "pi_vec", "pi_chosen", "y_pass", "se_proxy",
        "ok_p0", "ok_p1", "eta_hat_p0", "eta_hat_p1",
        "h_bin", "zone", "trp_idx", "lay_idx", "slot_idx",
    )}

    for t_idx, (ls, truth, se_loc) in enumerate(steps):
        arr_r, _ = bus.pop_arrived(t_idx)
        adapter.ingest_arrived(arr_r, t_idx)

        gx, ex, mk, nbr_ids, raw = extract_features_v11(ls)
        h_bins = tracker.load_bins()  # Strictly causal load bin BEFORE seeing current slot
        actionable = mk[:, 1:].any(axis=1)
        tracker.update_load(actionable)
        pstats = adapter.query(nbr_ids, t_now=t_idx)

        # Compute deterministic 1-bit adaptive rule action & canonical B1 actions (rule_s1, rule_d12)
        rule_acts = choose_rule_actions_v11(ls, mk, pstats, opp_thresh=0.3784, single_only=False)
        rule_s1 = np.zeros(L, dtype=np.int64)
        rule_d12 = np.zeros(L, dtype=np.int64)
        rule_opp = np.full(L, -10.0, dtype=np.float32)

        for a, late in enumerate(ls):
            l = late.preview or late
            a0, a1, avail, _, opp = rule_rank_peers(l, pstats["rel"][a])
            rule_opp[a] = float(opp)
            if a0 >= 0 and mk[a, 1 + a0]:
                rule_s1[a] = 1 + a0
            if a0 >= 0 and a1 >= 0:
                da = pair_to_action(a0, a1)
                if mk[a, da]:
                    rule_d12[a] = da

        # Choose actions: warmup uses pure rule; steady window uses exact propensity-logged mixture!
        actions = np.zeros(L, dtype=np.int64)
        pi_mat = np.zeros((L, N_ACT), dtype=np.float32)
        pi_mat[:, 0] = 1.0

        if t_idx < warm_slots:
            actions = rule_acts.copy()
        else:
            for a in range(L):
                h_tot_counts[h_bins[a]] += 1
                if not actionable[a]:
                    actions[a] = 0
                    continue
                h_act_counts[h_bins[a]] += 1
                feas = np.flatnonzero(mk[a])
                b1_set = [0]
                if rule_s1[a] > 0:
                    b1_set.append(int(rule_s1[a]))
                if rule_d12[a] > 0:
                    b1_set.append(int(rule_d12[a]))

                pi = np.zeros(N_ACT, dtype=np.float64)
                # 40% 1-bit adaptive rule + 30% uniform over canonical B1 + 30% uniform over all feasible
                pi[int(rule_acts[a])] += 0.40
                for act_b in b1_set:
                    pi[act_b] += 0.30 / len(b1_set)
                for act_f in feas:
                    pi[int(act_f)] += 0.30 / len(feas)
                pi = pi / pi.sum()
                pi_mat[a] = pi.astype(np.float32)
                actions[a] = int(rng.choice(N_ACT, p=pi))

        sent = build_cb_frames(ls, actions, mk)
        res = execute_cb(ls, truth, manual=sent)
        proxy, receipts, _ = extract_causal_feedback_v11(ls, res, actions, rcpt_mode="ack1")
        bus.push_slot(t_idx, truth, receipts, proxy, actions, nbr_ids)

        if t_idx < warm_slots:
            continue

        # Map executed packet outcomes by (src, dst) for exact per-packet flags
        pkt_by_sd = {}
        for p in res.sent:
            pkt_by_sd[(p.src, p.dst)] = (
                1.0 if res.status[p] == "ok" else 0.0,
                float(res.eta_hat.get(p, 0.0)) if res.status[p] == "ok" else -1.0,
            )

        for a in range(L):
            if not actionable[a]:
                continue
            act_a = int(actions[a])
            j_tgt = ls[a].target
            q_se = int(proxy[a, j_tgt])
            y_pass = 1.0 if q_se >= 24 else 0.0  # Exact floor threshold >= 1.5000!

            ok0 = ok1 = 0.0
            eh0 = eh1 = -1.0
            m_a = int(MODES[act_a])
            if m_a == 1:
                dst0 = int(nbr_ids[a, FIRST[act_a]])
                ok0, eh0 = pkt_by_sd.get((a, dst0), (0.0, -1.0))
            elif m_a == 2:
                dst0 = int(nbr_ids[a, FIRST[act_a]])
                dst1 = int(nbr_ids[a, SECOND[act_a]])
                ok0, eh0 = pkt_by_sd.get((a, dst0), (0.0, -1.0))
                ok1, eh1 = pkt_by_sd.get((a, dst1), (0.0, -1.0))

            # Canonical B1 class index: 0=Local, 1=rule_s1, 2=rule_d12, -1=other alt peer (for Stage B2)
            if act_a == 0:
                b1_i = 0
            elif act_a == int(rule_s1[a]):
                b1_i = 1
            elif act_a == int(rule_d12[a]):
                b1_i = 2
            else:
                b1_i = -1

            rows["gx"].append(gx[a])
            rows["ex"].append(ex[a])
            rows["mask"].append(mk[a])
            rows["nbr_ids"].append(nbr_ids[a])
            rows["p_exec"].append(pstats["p_exec"][a])
            rows["rel"].append(pstats["rel"][a])
            rows["eff_n"].append(pstats["eff_n"][a])
            rows["info_age"].append(pstats["info_age"][a])
            rows["pred_r"].append(raw["pred_r"][a])
            rows["D_signed"].append(raw["D_signed"][a])
            rows["S"].append(raw["S"][a])
            rows["I_tot"].append(raw["I_tot"][a])
            rows["contributors"].append(raw["contributors"][a])
            rows["rho"].append(raw["rho"][a])
            rows["delay_margin"].append(raw["delay_margin"][a])
            rows["rule_act"].append(int(rule_acts[a]))
            rows["rule_s1"].append(int(rule_s1[a]))
            rows["rule_d12"].append(int(rule_d12[a]))
            rows["rule_opp"].append(float(rule_opp[a]))
            rows["b1_idx"].append(b1_i)
            rows["act"].append(act_a)
            rows["pi_vec"].append(pi_mat[a])
            rows["pi_chosen"].append(float(pi_mat[a, act_a]))
            rows["y_pass"].append(y_pass)
            rows["se_proxy"].append(float(q_se) / 16.0)
            rows["ok_p0"].append(ok0)
            rows["ok_p1"].append(ok1)
            rows["eta_hat_p0"].append(eh0)
            rows["eta_hat_p1"].append(eh1)
            rows["h_bin"].append(int(h_bins[a]))
            rows["zone"].append(int(truth.zone[a]))
            rows["trp_idx"].append(a)
            rows["lay_idx"].append(lay_idx)
            rows["slot_idx"].append(t_idx)

    out = {k: np.asarray(v) for k, v in rows.items()}
    return out, h_tot_counts, h_act_counts


def collect_dev_dataset_v11(n_layouts: int = 128, seed_start: int = 100000, ext_slack: float = 0.018,
                            warm_slots: int = 12, collect_slots: int = 48, out_path: Path = None):
    t0 = time.time()
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    jobs = [(i, seed_start + i, ext_slack, warm_slots, collect_slots) for i in range(n_layouts)]
    print(f"[Collect V11] Generating {n_layouts} dev layouts x ({warm_slots} warm + {collect_slots} steady) slots (ext_slack={ext_slack}) on {workers} workers...", flush=True)
    with mp.Pool(workers) as pool:
        res_list = pool.map(_collect_one_layout, jobs)

    merged = {}
    keys = list(res_list[0][0].keys())
    for k in keys:
        merged[k] = np.concatenate([r[0][k] for r in res_list], axis=0)
    h_tot = sum(r[1] for r in res_list)
    h_act = sum(r[2] for r in res_list)
    merged["h_tot_counts"] = h_tot
    merged["h_act_counts"] = h_act
    merged["p_active_by_h"] = (h_act / np.maximum(1, h_tot)).astype(np.float64)
    merged["ext_slack"] = np.array([ext_slack], dtype=np.float64)

    if out_path is None:
        out_path = ROOT_V11 / "results" / "dev_causal_train_v11.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **merged)

    n = len(merged["act"])
    print(f"[Collect V11] Saved {n} strictly actionable samples to {out_path} in {time.time() - t0:.1f}s")
    print(f"  min pi_chosen = {merged['pi_chosen'].min():.4f}, median = {np.median(merged['pi_chosen']):.4f}")
    print(f"  p_active_by_h = {np.round(merged['p_active_by_h'], 4)}")
    for b_lbl, lo, hi in [("deep", -1, 1.15), ("below", 1.15, 1.35), ("weak", 1.35, 1.50), ("at_risk", 1.50, 1.78)]:
        m = (merged["pred_r"] >= lo) & (merged["pred_r"] < hi)
        a0 = m & (merged["act"] == 0)
        a1 = m & (merged["b1_idx"] == 1)
        a2 = m & (merged["b1_idx"] == 2)
        print(
            f"  bin {b_lbl:<7}: N={m.sum():5d} | "
            f"p0={merged['y_pass'][a0].mean():.3f} (n={a0.sum():4d}) | "
            f"pS={merged['y_pass'][a1].mean():.3f} (n={a1.sum():4d}) | "
            f"pD={merged['y_pass'][a2].mean():.3f} (n={a2.sum():4d})"
        )
    return out_path


if __name__ == "__main__":
    plan_p = ROOT_V11 / "results" / "step1_protocol_and_baselines.json"
    slack = 0.018
    if plan_p.exists():
        slack = float(json.loads(plan_p.read_text(encoding="utf-8"))["chosen_ext_slack"])
    collect_dev_dataset_v11(ext_slack=slack)
