"""Step 0: Closed-Loop Modular Replacement Audit of V10.1 SparsePhysMoE vs 1-bit & 2-bit Rule.

Read-only diagnostic against frozen v10_1_wcl_final checkpoints (`fold0..3_SparsePhysMoE.pt`) on
historical layouts 800000..800015 (DEV/DIAGNOSTIC ONLY -- never used for V11 confirmation!).

Fixes the same target UE (`l.target`) and isolates EVERY module independently in closed loop:
  A_Rule_2b         : Trigger=Rule, Mode=Rule, Peer=Rule, f=Rule (2-bit receipt)
  A_Rule_1b         : Trigger=Rule, Mode=Rule, Peer=Rule, f=Rule (1-bit receipt)
  B_Swap_Trigger    : Trigger=MoE(sparse), Mode=Rule, Peer=Rule, f=Rule
  C_Swap_Mode       : Trigger=Rule, Mode=MoE(full-exp), Peer=Rule, f=Rule
  D_Swap_Peer       : Trigger=Rule, Mode=Rule, Peer=MoE(full-exp), f=Rule
  E_Swap_Strength   : Trigger=Rule, Mode=Rule, Peer=Rule, f=MoE(param)
  F_Seq_TrigMode    : Trigger=MoE, Mode=MoE, Peer=Rule, f=Rule
  G_Seq_TrigModePeer: Trigger=MoE, Mode=MoE, Peer=MoE, f=Rule
  H_MoE_Sparse      : Full V10.1 SparsePhysMoE (exact archived policy)
  I_MoE_FullCompute : Same V10.1 weights with dense argmax (no sparse gate)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

ROOT_V11 = Path(__file__).resolve().parent
ROOT_V10_1 = ROOT_V11.parent / "v10_1_wcl_final"
sys.path.insert(0, str(ROOT_V10_1))

import exchange
from exchange import execute, request
from phy_world_v10_1 import Config, block, L, R, PROC, EPS
from frontend import extract_features, parameterize, build_frames, extract_causal_feedback, PAIR, MODES, FIRST, SECOND
from models_v10_1 import SparsePhysMoE, CTRL_COSTS
from engine_v10_1 import AsyncFeedbackBus, OnlinePeerAdapterV3, precompute_steps, _choose_rule_with_rel

PLAN = json.loads((ROOT_V10_1 / "results" / "confirmation_plan_v10_1.json").read_text(encoding="utf-8"))
THR_RULE = float(PLAN["rule_opp_thresholds"]["Rule_CB_14b_Adapt"])
FOLD_LAMS = [float(PLAN["fold_prices_op1"][f]["pFed_OP1"]["lam_ctrl"]) for f in range(4)]

POLICIES = [
    "A_Rule_2b",
    "A_Rule_1b",
    "B_Swap_Trigger",
    "C_Swap_Mode",
    "D_Swap_Peer",
    "E_Swap_Strength",
    "F_Seq_TrigMode",
    "G_Seq_TrigModePeer",
    "H_MoE_Sparse",
    "I_MoE_FullCompute",
]


def _rule_strength(l, mode: int, i1: int, i2: int = -1) -> float:
    j = l.target
    ii = l.x.contributors[j]
    deficit = max(l.d[j], 0.04)
    if mode == 1:
        return float(np.clip(2.0 * deficit / (ii[i1] + EPS), 0.85, 0.995))
    return float(np.clip(2.0 * deficit / (ii[i1] + ii[i2] + EPS), 0.85, 0.995))


def _rule_decision_parts(l, rel_vec, opp_thresh: float):
    x = l.x
    j = l.target
    nb = x.nbr[j]
    ii = x.contributors[j]
    deficit = max(l.d[j], 0.04)
    c = x.cap[nb]
    avail = (x.delay[nb] + PROC < x.lead) & (c >= 24)
    if (not x.on[j]) or l.r[j] >= R + 0.28 or (not avail.any()) or x.tx < 24:
        return False, 0, -1, -1, avail
    cb_r = rel_vec[:, 0].astype(np.float64)
    aff = np.sort(ii * avail * cb_r)
    res_sc = (aff[-1] + (x.tx >= 48) * aff[-2]) / (1.0 + x.i_ext[j])
    width = 0.17 + 0.4 * np.sqrt(1.0 - min(1.0, float(x.rho[j]) ** 2))
    gain = 0.65 * min(1.0, float(res_sc))
    center = R - 0.35 * gain + 0.035
    opp = (gain / width) * np.exp(-0.5 * ((l.r[j] - center) / width) ** 2) if res_sc > 0 else -10.0
    eff_ii = ii * avail * cb_r
    top = np.argsort(-eff_ii)
    a0, a1 = int(top[0]), int(top[1])
    dual_ok = bool(avail[a1] and x.tx >= 48 and cb_r[a1] > 0.45)
    single_ok = bool(avail[a0] and x.tx >= 24 and cb_r[a0] > 0.25)
    if opp < opp_thresh or (not single_ok):
        return False, 0, a0, a1, avail
    if dual_ok and (0.35 * eff_ii[a0] < deficit or eff_ii[a1] > 0.18 * eff_ii[a0]):
        return True, 2, a0, a1, avail
    return True, 1, a0, a1, avail


def _pair_to_action(i0: int, i1: int) -> int:
    lo, hi = (i0, i1) if i0 < i1 else (i1, i0)
    for idx in range(3):
        if PAIR[idx, 0] == lo and PAIR[idx, 1] == hi:
            return 4 + idx
    raise ValueError((i0, i1))


class OneBitAdapter:
    def __init__(self):
        self.mu = (2.0 / 2.5) * (2.2 / 2.8)
        self.n = np.full((L, L), 2.5)
        self.s = self.mu * self.n

    def ingest_arrived(self, arrivals, se_arr):
        for src, dst, _, code, _ in arrivals:
            self.n[src, dst] += 1.0
            self.s[src, dst] += float(code == 0)

    def query(self, nbrs):
        rel = np.ones((L, 3, 3), dtype=np.float32)
        p = (self.s / self.n)[np.arange(L)[:, None], nbrs]
        rel[:, :, 0] = np.clip(p / self.mu, 0.06, 1.45).astype(np.float32)
        return rel, np.zeros((L, 4), dtype=np.float32)


def _eval_layout_all_folds(seed):
    torch.set_num_threads(1)
    steps = precompute_steps(block(seed, Config(block=160, hetero_latent=True)))
    orig_act = exchange.act
    cc_t = torch.tensor(CTRL_COSTS, dtype=torch.float32)

    models = []
    for f in range(4):
        m = SparsePhysMoE(reuse_single_for_dual=False, disabled_modes=(), dual_mode="decomp")
        ckpt = ROOT_V10_1 / "results" / "checkpoints_v10_1" / f"fold{f}_SparsePhysMoE.pt"
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)

    # All (policy, fold) pairs share ONE per-slot cache -> massive lossless speedup!
    keys = [("A_Rule_2b", 0), ("A_Rule_1b", 0)] + [
        (pol, f) for f in range(4) for pol in POLICIES if pol not in ("A_Rule_2b", "A_Rule_1b")
    ]
    runners = {}
    for pol, f in keys:
        ad = OneBitAdapter() if pol == "A_Rule_1b" else OnlinePeerAdapterV3(use_receipts=True, fedper_only=False, gamma=1.0)
        runners[(pol, f)] = {
            "bus": AsyncFeedbackBus(se_delay_slots=3, timeout_slots=3),
            "adapter": ad,
            "active": 0, "base_fail": 0, "rescued": 0, "ord": 0, "new_out": 0,
            "ctrl_bits": 0.0, "rcpt_bits": 0.0, "sent_pkts": 0, "ok_pkts": 0,
            "n_single": 0, "n_dual": 0, "se_list": [],
        }

    bin_names = ["deep", "below", "weak", "at_risk"]
    diag = {
        b: {
            "n": 0,
            "rule_fire": 0, "moe_sp_fire": 0, "moe_fc_fire": 0,
            "rule_yes_sp_no": 0, "rule_no_sp_yes": 0,
            "fc_yes_sp_no": 0, "fc_no_sp_yes": 0,
            "rule_dual": 0, "sp_dual": 0, "fc_dual": 0,
            "rule_f_sum": 0.0, "rule_f_n": 0,
            "moe_f_sum": 0.0, "moe_f_n": 0,
        }
        for b in bin_names
    }

    cache = {}
    def cached_act(l, inbox, locked):
        key = (l.x.b, tuple((p.src, p.dst, p.payload) for p in inbox), bool(locked))
        if key not in cache:
            w_b, v_b, who_b, acc_b = orig_act(l, inbox, locked)
            acc_idx = [inbox.index(p) for p in acc_b]
            cache[key] = (w_b, v_b, who_b, acc_idx)
        w_b, v_b, who_b, acc_idx = cache[key]
        return w_b, v_b, who_b, [inbox[i] for i in acc_idx]

    with patch.object(exchange, "act", cached_act), torch.no_grad():
        for t_idx, (ls, truth, se_loc) in enumerate(steps):
            cache.clear()
            gx, ex, mk, nbr_ids = extract_features(ls)
            mk_cb = mk.copy()
            mk_cb[:, 7:10] = False
            on = truth.ids >= 0
            xt = torch.tensor(gx, dtype=torch.float32)
            et = torch.tensor(ex, dtype=torch.float32)
            mt_full = torch.tensor(mk, dtype=torch.bool)
            mt_cb = torch.tensor(mk_cb, dtype=torch.bool)

            for pol, f in keys:
                st = runners[(pol, f)]
                arr_r, arr_se = st["bus"].pop_arrived(t_idx)
                st["adapter"].ingest_arrived(arr_r, arr_se)
                pr_np, lb_np = st["adapter"].query(nbr_ids)

                use_moe = pol not in ("A_Rule_2b", "A_Rule_1b")
                if use_moe:
                    model = models[f]
                    lam_ctrl = FOLD_LAMS[f]
                    pr_t = torch.tensor(pr_np, dtype=torch.float32)
                    lb_t = torch.tensor(lb_np, dtype=torch.float32)
                    sp_act_t, sp_ctrl_t, _ = model.infer_sparse(
                        xt, et, mt_full, lam_ctrl, 0.0, peer_rel=pr_t, local_gate_bias=lb_t, track_stats=False
                    )
                    sp_act = sp_act_t.numpy()
                    sp_ctrl = sp_ctrl_t.numpy()
                    ev_all, _, _, ctrl_all = model.forward_all_experts(xt, et, peer_rel=pr_t)
                    net_all = ev_all - lam_ctrl * cc_t[None, :]
                    net_cb = net_all.masked_fill(~mt_cb, -1e9)
                    fc_act = net_cb.argmax(dim=1).numpy()
                    fc_ctrl = ctrl_all[torch.arange(L), torch.tensor(fc_act)].numpy()
                    net_np = net_cb.numpy()
                    ctrl_all_np = ctrl_all.numpy()

                if pol == "H_MoE_Sparse" and t_idx >= 40:
                    sp_params = parameterize(gx, ex, sp_act, sp_ctrl)
                    for a_i, l_late in enumerate(ls):
                        l = l_late.preview or l_late
                        j = l.target
                        if (not l.x.on[j]) or (not mk_cb[a_i, 1:7].any()):
                            continue
                        rv = float(l.r[j])
                        bn = "deep" if rv < 1.15 else ("below" if rv < 1.35 else ("weak" if rv < 1.50 else "at_risk"))
                        rf, rm, a0, a1, _ = _rule_decision_parts(l, pr_np[a_i], THR_RULE)
                        d = diag[bn]
                        d["n"] += 1
                        sf = sp_act[a_i] > 0
                        ff = fc_act[a_i] > 0
                        d["rule_fire"] += int(rf)
                        d["moe_sp_fire"] += int(sf)
                        d["moe_fc_fire"] += int(ff)
                        d["rule_yes_sp_no"] += int(rf and not sf)
                        d["rule_no_sp_yes"] += int((not rf) and sf)
                        d["fc_yes_sp_no"] += int(ff and not sf)
                        d["fc_no_sp_yes"] += int((not ff) and sf)
                        d["rule_dual"] += int(rf and rm == 2)
                        d["sp_dual"] += int(MODES[sp_act[a_i]] == 2)
                        d["fc_dual"] += int(MODES[fc_act[a_i]] == 2)
                        if rf:
                            d["rule_f_sum"] += _rule_strength(l, rm, a0, a1)
                            d["rule_f_n"] += 1
                        if sf:
                            if MODES[sp_act[a_i]] == 1:
                                d["moe_f_sum"] += float(sp_params[a_i, 0])
                                d["moe_f_n"] += 1
                            elif MODES[sp_act[a_i]] == 2:
                                d["moe_f_sum"] += 0.5 * float(sp_params[a_i, 0] + sp_params[a_i, 1])
                                d["moe_f_n"] += 1

                sent = []
                actions = np.zeros(L, dtype=np.int64)
                if pol in ("A_Rule_2b", "A_Rule_1b"):
                    for a_i, l_late in enumerate(ls):
                        l = l_late.preview or l_late
                        ps = _choose_rule_with_rel(l, 4, rel_vec=pr_np[a_i], opp_thresh=THR_RULE, cb_only=True)
                        sent.extend(ps)
                        if len(ps) == 1:
                            i0 = int(np.flatnonzero(nbr_ids[a_i] == ps[0].dst)[0])
                            actions[a_i] = 1 + i0
                        elif len(ps) == 2:
                            i0 = int(np.flatnonzero(nbr_ids[a_i] == ps[0].dst)[0])
                            i1 = int(np.flatnonzero(nbr_ids[a_i] == ps[1].dst)[0])
                            actions[a_i] = _pair_to_action(i0, i1)
                elif pol == "H_MoE_Sparse":
                    actions = sp_act.copy()
                    params = parameterize(gx, ex, actions, sp_ctrl)
                    sent = build_frames(ls, actions, params, mk)
                elif pol == "I_MoE_FullCompute":
                    actions = fc_act.copy()
                    params = parameterize(gx, ex, actions, fc_ctrl)
                    sent = build_frames(ls, actions, params, mk)
                else:
                    for a_i, l_late in enumerate(ls):
                        l = l_late.preview or l_late
                        rf, rm, a0, a1, avail = _rule_decision_parts(l, pr_np[a_i], THR_RULE)
                        nb = l.x.nbr[l.target]
                        best_s = 1 + int(np.argmax(net_np[a_i, 1:4])) if mk_cb[a_i, 1:4].any() else 0
                        best_d = 4 + int(np.argmax(net_np[a_i, 4:7])) if mk_cb[a_i, 4:7].any() else 0
                        moe_wants_dual = (best_d > 0) and (best_s == 0 or net_np[a_i, best_d] > net_np[a_i, best_s])

                        if pol == "B_Swap_Trigger":
                            if sp_act[a_i] == 0 or (not mk_cb[a_i, 1:7].any()):
                                continue
                            _, rm_forced, ra0, ra1, _ = _rule_decision_parts(l, pr_np[a_i], -99.0)
                            if rm_forced == 0:
                                continue
                            f_r = _rule_strength(l, rm_forced, ra0, ra1)
                            if rm_forced == 1:
                                actions[a_i] = 1 + ra0
                                sent.append(request(l, nb[ra0], 1, f_r))
                            else:
                                actions[a_i] = _pair_to_action(ra0, ra1)
                                sent.append(request(l, nb[ra0], 2, f_r))
                                sent.append(request(l, nb[ra1], 2, f_r))

                        elif pol == "C_Swap_Mode":
                            if not rf:
                                continue
                            cb_r = pr_np[a_i, :, 0]
                            dual_can = bool(avail[a1] and l.x.tx >= 48 and cb_r[a1] > 0.45)
                            m_use = 2 if (moe_wants_dual and dual_can) else 1
                            f_r = _rule_strength(l, m_use, a0, a1)
                            if m_use == 1:
                                actions[a_i] = 1 + a0
                                sent.append(request(l, nb[a0], 1, f_r))
                            else:
                                actions[a_i] = _pair_to_action(a0, a1)
                                sent.append(request(l, nb[a0], 2, f_r))
                                sent.append(request(l, nb[a1], 2, f_r))

                        elif pol == "D_Swap_Peer":
                            if not rf:
                                continue
                            if rm == 1 and best_s > 0:
                                act_u = best_s
                                i0 = int(FIRST[act_u])
                                f_r = _rule_strength(l, 1, i0)
                                actions[a_i] = act_u
                                sent.append(request(l, nb[i0], 1, f_r))
                            elif rm == 2 and best_d > 0:
                                act_u = best_d
                                i0, i1 = int(FIRST[act_u]), int(SECOND[act_u])
                                f_r = _rule_strength(l, 2, i0, i1)
                                actions[a_i] = act_u
                                sent.append(request(l, nb[i0], 2, f_r))
                                sent.append(request(l, nb[i1], 2, f_r))

                        elif pol == "E_Swap_Strength":
                            if not rf:
                                continue
                            act_u = (1 + a0) if rm == 1 else _pair_to_action(a0, a1)
                            actions[a_i] = act_u
                            c_u = ctrl_all_np[a_i : a_i + 1, act_u]
                            p_u = parameterize(gx[a_i : a_i + 1], ex[a_i : a_i + 1], np.array([act_u]), c_u)[0]
                            if rm == 1:
                                sent.append(request(l, nb[a0], 1, float(p_u[0])))
                            else:
                                i0, i1 = int(FIRST[act_u]), int(SECOND[act_u])
                                sent.append(request(l, nb[i0], 2, float(p_u[0])))
                                sent.append(request(l, nb[i1], 2, float(p_u[1])))

                        elif pol == "F_Seq_TrigMode":
                            if sp_act[a_i] == 0:
                                continue
                            _, _, ra0, ra1, _ = _rule_decision_parts(l, pr_np[a_i], -99.0)
                            if ra0 < 0 or (not avail[ra0]):
                                continue
                            m_use = int(MODES[sp_act[a_i]])
                            if m_use == 2 and (not (avail[ra1] and l.x.tx >= 48)):
                                m_use = 1
                            if m_use not in (1, 2):
                                continue
                            f_r = _rule_strength(l, m_use, ra0, ra1)
                            if m_use == 1:
                                actions[a_i] = 1 + ra0
                                sent.append(request(l, nb[ra0], 1, f_r))
                            else:
                                actions[a_i] = _pair_to_action(ra0, ra1)
                                sent.append(request(l, nb[ra0], 2, f_r))
                                sent.append(request(l, nb[ra1], 2, f_r))

                        elif pol == "G_Seq_TrigModePeer":
                            act_u = int(sp_act[a_i])
                            if act_u == 0 or MODES[act_u] not in (1, 2):
                                continue
                            m_use = int(MODES[act_u])
                            i0, i1 = int(FIRST[act_u]), int(SECOND[act_u])
                            f_r = _rule_strength(l, m_use, i0, i1)
                            actions[a_i] = act_u
                            if m_use == 1:
                                sent.append(request(l, nb[i0], 1, f_r))
                            else:
                                sent.append(request(l, nb[i0], 2, f_r))
                                sent.append(request(l, nb[i1], 2, f_r))

                res = execute(ls, truth, policy=4, manual=sent)
                proxy, receipts, rcpt_b = extract_causal_feedback(ls, res, actions, with_receipts=True)
                rcpt_bill = (rcpt_b // 2) if pol == "A_Rule_1b" else rcpt_b
                se_delta = np.array([
                    float(proxy[a_i, ls[a_i].target]) / 16.0 - float((ls[a_i].preview or ls[a_i]).r[ls[a_i].target])
                    for a_i in range(L)
                ])
                st["bus"].push_slot(t_idx, truth, receipts, se_delta, actions, nbr_ids)

                if t_idx >= 40:
                    st["active"] += int(on.sum())
                    bf = on & (se_loc < R)
                    om = on & (se_loc >= R)
                    st["base_fail"] += int(bf.sum())
                    st["rescued"] += int((bf & (res.se >= R)).sum())
                    st["ord"] += int(om.sum())
                    st["new_out"] += int((om & (res.se < R)).sum())
                    st["ctrl_bits"] += float(res.ctrl.sum()) / L
                    st["rcpt_bits"] += float(rcpt_bill.sum()) / L
                    st["sent_pkts"] += len(res.sent)
                    st["ok_pkts"] += len(res.accepted)
                    st["n_single"] += int(np.sum(MODES[actions] == 1))
                    st["n_dual"] += int(np.sum(MODES[actions] == 2))
                    st["se_list"].append(res.se[on])

    out = {"seed": seed, "diag": diag, "policies": {}}
    for pol in POLICIES:
        f_list = [0] if pol in ("A_Rule_2b", "A_Rule_1b") else [0, 1, 2, 3]
        per_f = []
        for f in f_list:
            st = runners[(pol, f)]
            se_all = np.concatenate(st["se_list"])
            per_f.append({
                "active": st["active"],
                "base_fail": st["base_fail"],
                "rescued": st["rescued"],
                "new_out": st["new_out"],
                "outage_pct": 100.0 * float(np.mean(se_all < R)),
                "p5_se": float(np.percentile(se_all, 5)),
                "ctrl_incl_rcpt": (st["ctrl_bits"] + st["rcpt_bits"]) / 120.0,
                "ok_pct": 100.0 * st["ok_pkts"] / max(1, st["sent_pkts"]),
                "n_single": st["n_single"],
                "n_dual": st["n_dual"],
            })
        out["policies"][pol] = {k: float(np.mean([x[k] for x in per_f])) for k in per_f[0]}
    print(f"  done layout {seed} (R1b={out['policies']['A_Rule_1b']['outage_pct']:.3f}%, Sp={out['policies']['H_MoE_Sparse']['outage_pct']:.3f}%, FC={out['policies']['I_MoE_FullCompute']['outage_pct']:.3f}%)", flush=True)
    return out


def main():
    t0 = time.time()
    out_dir = ROOT_V11 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [800000 + i for i in range(16)]
    workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    print(f"[Step 0] Running 16 historical layouts (4 folds each, shared inbox cache) on {workers} workers...", flush=True)
    with mp.Pool(workers) as pool:
        results = pool.map(_eval_layout_all_folds, seeds)

    summary = {}
    for pol in POLICIES:
        sub = [r["policies"][pol] for r in results]
        summary[pol] = {
            "outage_pct": float(np.mean([x["outage_pct"] for x in sub])),
            "p5_se": float(np.mean([x["p5_se"] for x in sub])),
            "ctrl_incl_rcpt": float(np.mean([x["ctrl_incl_rcpt"] for x in sub])),
            "ok_pct": float(np.mean([x["ok_pct"] for x in sub])),
            "rescued_16lay": float(np.sum([x["rescued"] for x in sub])),
            "newout_16lay": float(np.sum([x["new_out"] for x in sub])),
            "single_16lay": float(np.sum([x["n_single"] for x in sub])),
            "dual_16lay": float(np.sum([x["n_dual"] for x in sub])),
            "per_layout_out": [x["outage_pct"] for x in sub],
        }

    diag_agg = {}
    for bn in ["deep", "below", "weak", "at_risk"]:
        keys = list(results[0]["diag"][bn].keys())
        agg = {k: sum(r["diag"][bn][k] for r in results) / 4.0 for k in keys}
        agg["rule_f_mean"] = agg["rule_f_sum"] / max(1.0, agg["rule_f_n"])
        agg["moe_f_mean"] = agg["moe_f_sum"] / max(1.0, agg["moe_f_n"])
        diag_agg[bn] = agg

    report = {"elapsed_sec": time.time() - t0, "summary": summary, "bin_diagnostics": diag_agg}
    out_path = out_dir / "step0_v10_1_modular_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== STEP 0: V10.1 CLOSED-LOOP MODULAR ATTRIBUTION (16 historical layouts, 4-fold mean) ===")
    print(f"{'Policy':<20} {'Outage%':>8} {'vs_R1b':>8} {'Resc':>7} {'NewO':>5} {'P5_SE':>7} {'Bits':>7} {'ok%':>6} {'S_cnt':>7} {'D_cnt':>7}")
    r1b = summary["A_Rule_1b"]["outage_pct"]
    for pol in POLICIES:
        s = summary[pol]
        print(
            f"{pol:<20} {s['outage_pct']:8.4f} {s['outage_pct']-r1b:+8.4f} "
            f"{s['rescued_16lay']:7.1f} {s['newout_16lay']:5.1f} {s['p5_se']:7.4f} "
            f"{s['ctrl_incl_rcpt']:7.3f} {s['ok_pct']:6.2f} {s['single_16lay']:7.1f} {s['dual_16lay']:7.1f}"
        )

    print("\n=== PER-BIN DISAGREEMENT ON STEADY ACTIONABLE SLOTS (4-fold mean, 16 layouts) ===")
    print(f"{'Bin':<8} {'N':>7} {'R_fire':>7} {'SP_fire':>7} {'FC_fire':>7} {'R1_SP0':>7} {'R0_SP1':>7} {'FC1_SP0':>7} {'R_dual':>7} {'SP_dual':>7} {'R_f':>6} {'M_f':>6}")
    for bn in ["deep", "below", "weak", "at_risk"]:
        d = diag_agg[bn]
        print(
            f"{bn:<8} {d['n']:7.0f} {d['rule_fire']:7.1f} {d['moe_sp_fire']:7.1f} {d['moe_fc_fire']:7.1f} "
            f"{d['rule_yes_sp_no']:7.1f} {d['rule_no_sp_yes']:7.1f} {d['fc_yes_sp_no']:7.1f} "
            f"{d['rule_dual']:7.1f} {d['sp_dual']:7.1f} {d['rule_f_mean']:6.3f} {d['moe_f_mean']:6.3f}"
        )
    print(f"\nSaved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
