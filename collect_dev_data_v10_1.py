"""Standalone V10.1 Offline Causal Training Dataset Collector (100% Self-Contained, High-SNR).

Generates `results/dev_causal_train_v10_1.npz` directly from V10.1's OWN BLAS-deterministic physics,
tightened protection guards (`WorstSlotByst <= 1.0%`), and `[0.84, 0.995]` CB parameterization on 128 dev
layouts (`100000..100127`, 40 slots/layout = 81,920 per-TRP strictly causal observations).

Logs ONLY strictly causal observations available to each TRP:
- Pre-slot local features `x (N,13)`, `e (N,3,12)`, `mask (N,10)`, `pred_r (N,)`, `fresh_r (N,)` (own local SRS rate!)
- Executed action `act (N,)`, `ctrl (N,3)` (stratified 45% strong-interferer + 55% uniform exploration!)
- Post-slot causal 2-bit receipt outcomes: `ok_any`, `ok_both`, `ok_p0`, `ok_p1`, and `ok_iw`
- Post-slot 8-bit quantized own-UE SE proxy `se_tgt`
- Partition keys `lay_idx (0..127)` and `trp_idx (0..15)` for 4 STRICTLY DISJOINT 32-layout folds!
"""
import time
from pathlib import Path
import numpy as np

from phy_world_v10_1 import L, OWN, R, EPS, Config, block
from power import local
from exchange import execute
from frontend import PAIR, MODES, FIRST, SECOND, extract_features, parameterize, build_frames, extract_causal_feedback

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS / "dev_causal_train_v10_1.npz"


def collect_dev_dataset(n_layouts: int = 128, slots_per_layout: int = 40, seed_start: int = 100000, out_path: Path = OUT_PATH):
    t0 = time.perf_counter()
    print(f"=== Collecting Standalone V10.1 High-SNR Offline Causal Dev Dataset ({n_layouts} layouts x {slots_per_layout} slots) ===", flush=True)

    xs, es, masks, acts, ctrls = [], [], [], [], []
    ok_anys, ok_boths, ok_p0s, ok_p1s, ok_iws = [], [], [], [], []
    se_tgts, pred_rs, fresh_rs, lay_idxs, trp_idxs = [], [], [], [], []

    for l_idx in range(n_layouts):
        lay_seed = seed_start + l_idx
        rng = np.random.default_rng(lay_seed + 99001)
        steps = block(lay_seed, Config(block=slots_per_layout, hetero_latent=True))

        for views, truth in steps:
            ls = [local(v) for v in views]
            gx, ex, mk, nbr_ids = extract_features(ls)

            act = np.zeros(L, dtype=np.int64)
            ctl = np.zeros((L, 3), dtype=np.float32)
            for a in range(L):
                feas = np.flatnonzero(mk[a])
                if len(feas) <= 1:
                    act[a] = 0
                    continue
                feas_reg = [0]
                if mk[a, 1:4].any():
                    feas_reg.append(1)
                if mk[a, 4:7].any():
                    feas_reg.append(2)
                if mk[a, 7:10].any():
                    feas_reg.append(3)
                w_reg = np.array([{0: 0.26, 1: 0.28, 2: 0.26, 3: 0.24}[r] for r in feas_reg], dtype=np.float64)
                w_reg /= w_reg.sum()
                chosen_reg = int(rng.choice(feas_reg, p=w_reg))
                if chosen_reg == 0:
                    act[a] = 0
                elif chosen_reg == 1:
                    cands = np.flatnonzero(mk[a, 1:4]) + 1
                    if rng.random() < 0.45:
                        act[a] = int(cands[int(np.argmax(ex[a, cands - 1, 0]))])
                    else:
                        act[a] = int(rng.choice(cands))
                    ctl[a, 0] = float(rng.uniform(-1.2, 2.8))
                elif chosen_reg == 2:
                    cands = np.flatnonzero(mk[a, 4:7]) + 4
                    if rng.random() < 0.45:
                        p_idx = PAIR[cands - 4]
                        scores = ex[a, p_idx[:, 0], 0] + ex[a, p_idx[:, 1], 0]
                        act[a] = int(cands[int(np.argmax(scores))])
                    else:
                        act[a] = int(rng.choice(cands))
                    ctl[a] = rng.uniform(-1.5, 2.2, size=3).astype(np.float32)
                else:
                    cands = np.flatnonzero(mk[a, 7:10]) + 7
                    if rng.random() < 0.45:
                        scores = ex[a, cands - 7, 2] * ex[a, cands - 7, 4]
                        act[a] = int(cands[int(np.argmax(scores))])
                    else:
                        act[a] = int(rng.choice(cands))
                    ctl[a, 0] = float(rng.uniform(-1.5, 1.8))

            params = parameterize(gx, ex, act, ctl)
            frames = build_frames(ls, act, params, mk)
            res = execute(ls, truth, policy=4, manual=frames)
            proxy, receipts, _ = extract_causal_feedback(ls, res, act, with_receipts=True)

            rcpt_map = {}
            for src, dst, bits, code in receipts:
                rcpt_map[(src, dst)] = 1.0 if code == 0 else 0.0

            ok_any = np.zeros(L, dtype=np.float32)
            ok_both = np.zeros(L, dtype=np.float32)
            ok_p0 = np.zeros(L, dtype=np.float32)
            ok_p1 = np.zeros(L, dtype=np.float32)
            ok_iw = np.zeros(L, dtype=np.float32)
            se_t = np.zeros(L, dtype=np.float32)
            pr_t = np.zeros(L, dtype=np.float32)
            fr_t = np.zeros(L, dtype=np.float32)

            for a in range(L):
                tgt = ls[a].target
                se_t[a] = float(proxy[a, tgt]) / 16.0
                pr_t[a] = float((ls[a].preview or ls[a]).r[tgt])
                fr_t[a] = float(ls[a].r[tgt])  # Strictly TRP a's own local refreshed SRS rate!
                aid = int(act[a])
                md = int(MODES[aid])
                if md == 0:
                    ok_any[a] = ok_both[a] = ok_p0[a] = ok_p1[a] = ok_iw[a] = 1.0
                elif md in (1, 3):
                    d0 = int(nbr_ids[a, FIRST[aid]])
                    v0 = rcpt_map.get((a, d0), 0.0)
                    ok_any[a] = ok_both[a] = ok_p0[a] = ok_iw[a] = v0
                else:
                    i0, i1 = int(FIRST[aid]), int(SECOND[aid])
                    d0, d1 = int(nbr_ids[a, i0]), int(nbr_ids[a, i1])
                    v0 = rcpt_map.get((a, d0), 0.0)
                    v1 = rcpt_map.get((a, d1), 0.0)
                    ii0 = float(np.expm1(max(0.0, ex[a, i0, 0])))
                    ii1 = float(np.expm1(max(0.0, ex[a, i1, 0])))
                    ok_p0[a] = v0
                    ok_p1[a] = v1
                    ok_any[a] = max(v0, v1)
                    ok_both[a] = min(v0, v1)
                    ok_iw[a] = (ii0 * v0 + ii1 * v1) / max(ii0 + ii1, EPS)

            xs.append(gx); es.append(ex); masks.append(mk)
            acts.append(act); ctrls.append(ctl)
            ok_anys.append(ok_any); ok_boths.append(ok_both)
            ok_p0s.append(ok_p0); ok_p1s.append(ok_p1); ok_iws.append(ok_iw)
            se_tgts.append(se_t); pred_rs.append(pr_t); fresh_rs.append(fr_t)
            lay_idxs.append(np.full(L, l_idx, dtype=np.int32))
            trp_idxs.append(np.arange(L, dtype=np.int32))

        if (l_idx + 1) % 32 == 0:
            print(f"  collected {l_idx + 1}/{n_layouts} dev layouts ({time.perf_counter() - t0:.1f}s)", flush=True)

    dataset = {
        "x": np.concatenate(xs, axis=0).astype(np.float32),
        "e": np.concatenate(es, axis=0).astype(np.float32),
        "mask": np.concatenate(masks, axis=0).astype(bool),
        "act": np.concatenate(acts, axis=0).astype(np.int64),
        "ctrl": np.concatenate(ctrls, axis=0).astype(np.float32),
        "ok_any": np.concatenate(ok_anys, axis=0).astype(np.float32),
        "ok_both": np.concatenate(ok_boths, axis=0).astype(np.float32),
        "ok_p0": np.concatenate(ok_p0s, axis=0).astype(np.float32),
        "ok_p1": np.concatenate(ok_p1s, axis=0).astype(np.float32),
        "ok_iw": np.concatenate(ok_iws, axis=0).astype(np.float32),
        "se_tgt": np.concatenate(se_tgts, axis=0).astype(np.float32),
        "pred_r": np.concatenate(pred_rs, axis=0).astype(np.float32),
        "fresh_r": np.concatenate(fresh_rs, axis=0).astype(np.float32),
        "lay_idx": np.concatenate(lay_idxs, axis=0).astype(np.int32),
        "trp_idx": np.concatenate(trp_idxs, axis=0).astype(np.int32),
    }
    np.savez_compressed(out_path, **dataset)
    print(f"Saved standalone V10.1 high-SNR dev dataset ({len(dataset['act']):,} obs) to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


if __name__ == "__main__":
    collect_dev_dataset()
