"""V16-WCL Step 1: Train 4 Independent Random Seeds (8-bit FL) & Freeze Manifest strictly on Dev Pools.

Zero blind-pool access! Trains seeds `(1011, 2022, 3033, 4044)` across all V16 models, fair baselines,
supervision/routing/protocol ablations, and FL scarcity models, tunes FixedPrice 1P/2P on dev `220000..220007`,
and freezes `results/frozen_manifest_v16.json` + `results/checkpoints_v16_frozen/`.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from phy_world_v16 import Config, block
from rules_v16 import precompute_steps_v11
from models_v16 import HelperResponseNet, SenderCandidateNet
import train_eval_v16 as te

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
CKPT = RES / "checkpoints_v16_frozen"
CKPT.mkdir(parents=True, exist_ok=True)

SEEDS = (1011, 2022, 3033, 4044)
CELLS = ((8, 104), (14, 52), (14, 104), (14, 208), (20, 104), (26, 104))
W_RANK = 0.05
W_MARG = 0.15
DUAL_PRUNE_SLACK = 0.035


def _sd_cpu(mod):
    if isinstance(mod, list):
        return [{k: v.cpu() for k, v in m.state_dict().items()} for m in mod]
    return {k: v.cpu() for k, v in mod.state_dict().items()}


def _train_one_seed(args):
    seed, router_cfg = args
    torch.set_num_threads(1)
    t0 = time.time()
    h_data = dict(np.load(RES / "dev_helper_v16.npz"))
    cf_data = dict(np.load(RES / "dev_sender_cf_v16.npz"))
    bd_data = dict(np.load(RES / "dev_sender_bandit_v16.npz"))
    h_tot, h_act = cf_data["h_tot"], cf_data["h_act"]

    # 1. Helper-side 8-bit FL models
    h_moe, h_comm = te.train_helper_fl_v16(h_data, 3, 8, seed=seed)
    h_d8, _ = te.train_helper_fl_v16(h_data, 1, 8, seed=seed)
    h_d24, _ = te.train_helper_fl_v16(h_data, 1, 24, seed=seed)
    torch.save({
        "h_moe": _sd_cpu(h_moe), "h_d8": _sd_cpu(h_d8), "h_d24": _sd_cpu(h_d24),
        "h_comm_bytes": int(h_comm),
    }, CKPT / f"helper_seed{seed}.pt")

    # 2. Sender-side 8-bit FL models (ALL with identical 36-D physics features & OOF SameSlotMax Bellman!)
    s_phy, s_comm = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    oof_phy = te.predict_oof_cf_gains_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    bt_phy = te.fit_sameslot_bellman_v16(oof_phy, cf_data, h_tot, h_act, cells=CELLS, unit=25)
    bt_phy_s = te.fit_sameslot_bellman_v16(oof_phy, cf_data, h_tot, h_act, cells=CELLS, unit=25, single_only=True)
    bt_phy_cr = te.fit_sameslot_bellman_v16(oof_phy, cf_data, h_tot, h_act, cells=((14, 104),), unit=25, credit_only=True)["B14_C104"]
    bt_phy_rand = te.fit_random_legacy_bellman_v16(s_phy, bd_data, h_tot, h_act, routing_mode="physics", router_cfg=router_cfg, cells=((14, 104),))["B14_C104"]

    # Unconfounded routing controls (exact same loss, features & OOF Bellman!)
    s_ep, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="epistemic", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    oof_ep = te.predict_oof_cf_gains_v16(cf_data, 3, 8, routing_mode="epistemic", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    bt_ep = te.fit_sameslot_bellman_v16(oof_ep, cf_data, h_tot, h_act, cells=CELLS, unit=25)

    s_rnd, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="random", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    oof_rnd = te.predict_oof_cf_gains_v16(cf_data, 3, 8, routing_mode="random", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    bt_rnd = te.fit_sameslot_bellman_v16(oof_rnd, cf_data, h_tot, h_act, cells=((14, 104),), unit=25)["B14_C104"]

    # Fair Dense controls (same 36-D features, same loss, same OOF Bellman, same Dual pruning!)
    s_d8, _ = te.train_sender_cf_fl_v16(cf_data, 1, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    oof_d8 = te.predict_oof_cf_gains_v16(cf_data, 1, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    bt_d8 = te.fit_sameslot_bellman_v16(oof_d8, cf_data, h_tot, h_act, cells=CELLS, unit=25)

    s_d24, _ = te.train_sender_cf_fl_v16(cf_data, 1, 24, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    oof_d24 = te.predict_oof_cf_gains_v16(cf_data, 1, 24, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed)
    bt_d24 = te.fit_sameslot_bellman_v16(oof_d24, cf_data, h_tot, h_act, cells=CELLS, unit=25)

    # Unstructured FlatDense13
    s_flat = te.train_flat_dense_fl_v16(bd_data, seed=seed)
    with torch.no_grad():
        o_fl = s_flat.forward_raw(torch.tensor(bd_data["flat_x"]))
        o_fl = o_fl[torch.arange(len(o_fl)), torch.tensor(bd_data["act"])]
        g_fl = (torch.sigmoid(o_fl[:, 0]) - torch.sigmoid(o_fl[:, 1])).numpy()
    # Fit FlatDense Bellman cleanly on bandit distribution
    bt_flat = {}
    is_d_b = bd_data["x"][:, 0] > 0.5; hb_b = bd_data["h_bin"]
    p_h = h_act.astype(np.float64) / np.maximum(1, h_tot)
    hs_f, d1_f, d2_f = [], [], []
    for hi in range(4):
        ms = (~is_d_b) & (hb_b == hi); md = is_d_b & (hb_b == hi)
        gs = np.maximum(0.0, g_fl[ms]) if ms.any() else np.maximum(0.0, g_fl[~is_d_b])
        gd = np.maximum(0.0, g_fl[md]) if md.any() else np.maximum(0.0, g_fl[is_d_b])
        n = min(len(gs), 3500); rg = np.random.default_rng(1234 + hi)
        sd_ = rg.choice(gs, size=n, replace=(len(gs) < n)); dd_ = rg.choice(gd, size=n, replace=(len(gd) < n))
        hs_f.append(np.full(n, hi, dtype=np.int32)); d1_f.append(sd_); d2_f.append(np.maximum(0.0, dd_ - 0.85 * sd_))
    for B, C in CELLS:
        bt_t = te.LocalBellmanTable(B=B, C=C, unit=25, horizon=6, n_hbins=4, discount=0.96)
        bt_t.fit_from_samples(np.concatenate(hs_f), np.concatenate(d1_f), np.concatenate(d2_f), p_h, discount=0.96)
        bt_flat[f"B{B}_C{C}"] = bt_t

    # Loss & Supervision ablations (B14_C104)
    s_cf_bce, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=0.0, w_marg=0.0, seed=seed)
    oof_cf_bce = te.predict_oof_cf_gains_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=0.0, w_marg=0.0, seed=seed)
    bt_cf_bce = te.fit_sameslot_bellman_v16(oof_cf_bce, cf_data, h_tot, h_act, cells=((14, 104),), unit=25)["B14_C104"]

    s_bd_phy, _ = te.train_sender_bandit_fl_v16(bd_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, use_soft_g=False, seed=seed)
    oof_bd_phy = te.predict_oof_cf_gains_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, seed=seed, use_bandit_data=bd_data, use_soft_g=False)
    bt_bd_phy = te.fit_sameslot_bellman_v16(oof_bd_phy, cf_data, h_tot, h_act, cells=((14, 104),), unit=25)["B14_C104"]

    s_v15_orig, _ = te.train_sender_bandit_fl_v16(bd_data, 3, 8, routing_mode="epistemic", router_cfg=router_cfg, use_soft_g=True, seed=seed)
    bt_v15_orig = te.fit_random_legacy_bellman_v16(s_v15_orig, bd_data, h_tot, h_act, routing_mode="epistemic", router_cfg=router_cfg, cells=CELLS)

    # Protocol ablations (`24+1b` old & `24+0b` no-receipt): 100% online-exact features + non-collapsed 3-expert routing
    # PLUS zero-routing `Dense8` pure-protocol controls (`s_d8_old24`, `s_d8_norcpt`)!
    cf_old = dict(np.load(RES / "dev_sender_cf_old_v16.npz"))
    h_tot_old, h_act_old = cf_old["h_tot"], cf_old["h_act"]
    s_old24, _ = te.train_sender_cf_fl_v16(
        cf_old, 3, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    oof_old24 = te.predict_oof_cf_gains_v16(
        cf_old, 3, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    bt_old24 = te.fit_sameslot_bellman_v16(oof_old24, cf_old, h_tot_old, h_act_old, cells=((14, 104),), unit=25)["B14_C104"]

    s_d8_old24, _ = te.train_sender_cf_fl_v16(
        cf_old, 1, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    oof_d8_old24 = te.predict_oof_cf_gains_v16(
        cf_old, 1, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    bt_d8_old24 = te.fit_sameslot_bellman_v16(oof_d8_old24, cf_old, h_tot_old, h_act_old, cells=((14, 104),), unit=25)["B14_C104"]

    cf_no = dict(np.load(RES / "dev_sender_cf_none_v16.npz"))
    h_tot_no, h_act_no = cf_no["h_tot"], cf_no["h_act"]
    s_norcpt, _ = te.train_sender_cf_fl_v16(
        cf_no, 3, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    oof_no = te.predict_oof_cf_gains_v16(
        cf_no, 3, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    bt_norcpt = te.fit_sameslot_bellman_v16(oof_no, cf_no, h_tot_no, h_act_no, cells=((14, 104),), unit=24)["B14_C104"]

    s_d8_norcpt, _ = te.train_sender_cf_fl_v16(
        cf_no, 1, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    oof_d8_no = te.predict_oof_cf_gains_v16(
        cf_no, 1, 8, routing_mode="physics", router_cfg=router_cfg, has_cap_rcpt=False,
        w_rank=W_RANK, w_marg=W_MARG, seed=seed,
    )
    bt_d8_norcpt = te.fit_sameslot_bellman_v16(oof_d8_no, cf_no, h_tot_no, h_act_no, cells=((14, 104),), unit=24)["B14_C104"]

    # FL Scarcity & Aggregation models (10%, 25%, 50%, 100%)
    s_std100, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, seed=seed, std_fedavg=True)
    fl_pack = {"std_fedavg_100": _sd_cpu(s_std100)}
    for frac, tag in ((1.0, "100"), (0.50, "50"), (0.25, "25"), (0.10, "10")):
        if frac < 1.0:
            mf, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, frac=frac, seed=seed)
            md24, _ = te.train_sender_cf_fl_v16(cf_data, 1, 24, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, frac=frac, seed=seed)
            fl_pack[f"fed_phy_{tag}"] = _sd_cpu(mf)
            fl_pack[f"fed_d24_{tag}"] = _sd_cpu(md24)
        mp, _ = te.train_sender_cf_fl_v16(cf_data, 3, 8, routing_mode="physics", router_cfg=router_cfg, w_rank=W_RANK, w_marg=W_MARG, frac=frac, seed=seed, local_private=True)
        fl_pack[f"priv_phy_{tag}"] = _sd_cpu(mp)

    torch.save({
        "s_phy": _sd_cpu(s_phy), "bt_phy": bt_phy, "bt_phy_s": bt_phy_s, "bt_phy_cr": bt_phy_cr, "bt_phy_rand": bt_phy_rand,
        "s_ep": _sd_cpu(s_ep), "bt_ep": bt_ep,
        "s_rnd": _sd_cpu(s_rnd), "bt_rnd": bt_rnd,
        "s_d8": _sd_cpu(s_d8), "bt_d8": bt_d8,
        "s_d24": _sd_cpu(s_d24), "bt_d24": bt_d24,
        "s_flat": _sd_cpu(s_flat), "bt_flat": bt_flat,
        "s_cf_bce": _sd_cpu(s_cf_bce), "bt_cf_bce": bt_cf_bce,
        "s_bd_phy": _sd_cpu(s_bd_phy), "bt_bd_phy": bt_bd_phy,
        "s_v15_orig": _sd_cpu(s_v15_orig), "bt_v15_orig": bt_v15_orig,
        "s_old24": _sd_cpu(s_old24), "bt_old24": bt_old24,
        "s_norcpt": _sd_cpu(s_norcpt), "bt_norcpt": bt_norcpt,
        "s_d8_old24": _sd_cpu(s_d8_old24), "bt_d8_old24": bt_d8_old24,
        "s_d8_norcpt": _sd_cpu(s_d8_norcpt), "bt_d8_norcpt": bt_d8_norcpt,
        "fl_pack": fl_pack,
        "s_comm_bytes": int(s_comm),
    }, CKPT / f"sender_seed{seed}.pt")
    return seed, int(h_comm), int(s_comm), round(time.time() - t0, 1)


def _tune_fixed_price_dev(router_cfg):
    """Tune FixedPrice 1P and 2P strictly on dev tuning layouts `220000..220007` using seed-1011."""
    ck_h = torch.load(CKPT / "helper_seed1011.pt", map_location="cpu", weights_only=False)
    ck_s = torch.load(CKPT / "sender_seed1011.pt", map_location="cpu", weights_only=False)
    hnet = HelperResponseNet(3, 8); hnet.load_state_dict(ck_h["h_moe"]); hnet.eval()
    snet = SenderCandidateNet(3, 8, routing_mode="physics"); snet.load_state_dict(ck_s["s_phy"]); snet.eval()

    dev_steps = [precompute_steps_v11(block(s, Config(block=160, hetero_latent=True, ext_slack=0.0))) for s in range(220000, 220008)]
    caches = [[({}, {}, {}) for _ in range(len(st))] for st in dev_steps]

    best_1p = (1e9, 0.03)
    for l1 in (0.015, 0.025, 0.035, 0.050, 0.070):
        o = np.mean([te.eval_closed_loop_v16(st, proto_mode="new", kind="sender_cand", helper_predict_fn=hnet.predict_raw32,
                                             slot_caches=cc, sender_model=snet, B_ref=14, C_cap=104,
                                             pricing_mode="fixed", fixed_lam=(l1, l1), sparse_dual_prune=True,
                                             dual_prune_slack=DUAL_PRUNE_SLACK, router_cfg=router_cfg)["outage_pct"]
                     for st, cc in zip(dev_steps, caches)])
        if o < best_1p[0]:
            best_1p = (float(o), float(l1))

    best_2p = (1e9, (0.025, 0.050))
    for l1 in (0.015, 0.025, 0.035, 0.045):
        for l2 in (0.030, 0.055, 0.080, 0.110):
            o = np.mean([te.eval_closed_loop_v16(st, proto_mode="new", kind="sender_cand", helper_predict_fn=hnet.predict_raw32,
                                                 slot_caches=cc, sender_model=snet, B_ref=14, C_cap=104,
                                                 pricing_mode="fixed", fixed_lam=(l1, l2), sparse_dual_prune=True,
                                                 dual_prune_slack=DUAL_PRUNE_SLACK, router_cfg=router_cfg)["outage_pct"]
                         for st, cc in zip(dev_steps, caches)])
            if o < best_2p[0]:
                best_2p = (float(o), (float(l1), float(l2)))
    return best_1p[1], list(best_2p[1])


def main():
    t0 = time.time()
    scr = json.loads((RES / "stage1_dev_screening_v16.json").read_text(encoding="utf-8"))
    router_cfg = scr["router_cfg"]
    print(f"[V16 Step 1] Training 4 independent random seeds {SEEDS} in parallel with router_cfg={router_cfg}...", flush=True)

    with ProcessPoolExecutor(max_workers=4) as ex_pool:
        done = list(ex_pool.map(_train_one_seed, [(s, router_cfg) for s in SEEDS]))
    for s, hc, sc, dt in done:
        print(f"  Seed {s}: Helper FL={hc/1024:.1f} KB, Sender FL={sc/1024:.1f} KB, Total={(hc+sc)/1024:.1f} KB ({dt:.1f}s)", flush=True)

    print("[V16 Step 1] Tuning FixedPrice 1P/2P controls strictly on dev 220000..220007...", flush=True)
    lam1p, lam2p = _tune_fixed_price_dev(router_cfg)
    print(f"  Frozen dev-tuned FixedPrice: 1P={lam1p}, 2P={lam2p}", flush=True)

    manifest = {
        "version": "v16_wcl_physics_moe",
        "seeds": list(SEEDS),
        "dev_pools": {
            "helper": "100000..100031 (32 layouts)",
            "sender_cf_and_bandit": "100032..100079 (48 layouts)",
            "dev_screen_and_tune": "220000..220015 (16 layouts)",
        },
        "locked_blind_pools": {
            "static_32": "985000..985031 (32 brand-new unseen layouts)",
            "dynamic_16": "995000..995015 (16 brand-new unseen two-shock layouts)",
        },
        "router_cfg": router_cfg,
        "loss_cfg": {"w_rank": W_RANK, "w_marg": W_MARG, "rank_temp": 0.10},
        "dual_prune_slack": DUAL_PRUNE_SLACK,
        "fixed_price_1p": lam1p,
        "fixed_price_2p": lam2p,
        "fl_comm_bytes_per_seed": {
            "helper": done[0][1], "sender": done[0][2], "total": done[0][1] + done[0][2],
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RES / "frozen_manifest_v16.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Frozen V16 manifest & all 4-seed checkpoints in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
