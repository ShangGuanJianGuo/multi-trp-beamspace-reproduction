"""Candidate and training definitions for the network-scale study."""
import numpy as np
import torch
import pfedmoe_beam_controller as ctrl
import receiver_aware_rank_study as study

CLIENTS = ("regular_central", "regular_uniform", "shift_uniform")

ACTION_MENU = (
    ("role_low", "role_aware", 0.17, 0.08, True),
    ("role_med", "role_aware", 0.40, 0.18, True),
    ("role_strong", "role_aware", 0.55, 0.67, True),
    ("role_extra", "role_aware", 0.80, 0.95, True),
    ("energy_strong", "energy", 0.55, 0.67, True),
    ("widenull_extra", "wide_null", 0.80, 0.95, True),
    ("safe_incumbent", "energy", 0.00, 0.00, False),
)

WMMSE_CFG = {**study.CONFIG, "iterations": 5}

TRAIN_CFG = dict(
    cv_folds=4,
    fold_seed=20261127,
    train_seeds=(77, 101, 2026),
    rounds=24,
    local_epochs=2,
    batch_size=64,
    lr=0.005,
    weight_decay=0.02,
    prox=0.20,
    lower_quantile=0.12,
    asymmetric_weight=0.55,
    safety_tau=0.02,
    bootstrap_draws=8000,
    bootstrap_seed=20261127,
)

def _beam_angular_overlap(channels: list[np.ndarray], bases: np.ndarray, roles: np.ndarray, weak: int) -> tuple[float, float]:
    """Compute strictly causal beamspace angular overlap & weak-to-peer energy ratio."""
    payload = np.asarray(channels)[:, 2:8]  # (H, 6, 48, U, TRP, RX, 32)
    h_beam = np.einsum("hsrulxt,ltk->hsrulxk", payload, bases, optimize=True)
    # Per-(UE, TRP) beam energy profile: (U, TRP, L)
    e_utl = (np.abs(h_beam) ** 2).mean(axis=(0, 1, 2, 5))
    wk_e = float(e_utl[weak, roles[weak]].sum())
    peer_mask = np.arange(roles.shape[0]) != weak
    peer_e = float(e_utl[peer_mask][roles[peer_mask]].sum()) / max(int(peer_mask.sum()), 1)
    ratio = wk_e / max(peer_e, 1e-12)

    # Cosine overlap between weak UE beam profile and non-weak UEs at weak UE's serving TRPs
    overlaps = []
    for trp in np.flatnonzero(roles[weak]):
        v_wk = e_utl[weak, trp]
        n_wk = float(np.linalg.norm(v_wk))
        if n_wk < 1e-12:
            continue
        for u in range(roles.shape[0]):
            if u == weak:
                continue
            v_u = e_utl[u, trp]
            n_u = float(np.linalg.norm(v_u))
            if n_u > 1e-12:
                overlaps.append(float(np.dot(v_wk, v_u) / (n_wk * n_u)))
    return float(np.mean(overlaps)) if overlaps else 0.0, float(np.log1p(ratio))

def make_stratified_folds(windows: list[dict], n_folds: int, seed: int) -> list[set[int]]:
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(n_folds)]
    for client in CLIENTS:
        seeds = [w["seed"] for w in windows if w["group"] == client]
        perm = rng.permutation(seeds)
        for i, s in enumerate(perm):
            folds[i % n_folds].add(int(s))
    return folds

def _to_tensors(rows: list[dict], mean: np.ndarray, std: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    xs = np.stack([(np.asarray(a["x"], dtype=np.float32) - mean) / std for r in rows for a in r["actions"]])
    bs = np.stack([np.asarray(a["base"], dtype=np.float32) for r in rows for a in r["actions"]])
    ys = np.stack([np.asarray(a["actual"], dtype=np.float32) for r in rows for a in r["actions"]])
    return torch.tensor(xs), torch.tensor(bs), torch.tensor(ys), len(rows)
