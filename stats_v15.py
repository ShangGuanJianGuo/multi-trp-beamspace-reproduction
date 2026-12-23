"""Pure NumPy/SciPy Nonparametric Paired Statistics for V12-WCL (Zero PyTorch Dependency)."""
import numpy as np
from scipy.stats import wilcoxon


def paired_stats(diffs: np.ndarray, n_boot: int = 10000, n_perm: int = 50000, seed: int = 2026) -> dict:
    """Paired bootstrap 95% CI + 2-sided random sign-flip permutation p + Wilcoxon signed-rank.

    Filters strictly finite paired differences (`np.isfinite`) so out-of-range NaN pairs are excluded cleanly!
    """
    raw = np.asarray(diffs, dtype=np.float64)
    d = raw[np.isfinite(raw)]
    n = len(d)
    if n == 0:
        return {
            "mean": float("nan"), "ci95": [float("nan"), float("nan")],
            "p_perm": float("nan"), "p_wilcoxon": float("nan"),
            "wins_neg": 0, "losses_pos": 0, "ties_zero": 0, "n_layouts": 0, "n_excluded": int(len(raw)),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    ci = [float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))]

    obs = abs(float(d.mean()))
    if n <= 16:
        # Exact exhaustive 2^n sign-flip test for n <= 16!
        n_all = 1 << n
        bits = ((np.arange(n_all, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        signs = 2.0 * bits.astype(np.float64) - 1.0
        pmeans = np.abs((signs * d[None, :]).mean(axis=1))
        p_perm = float(np.mean(pmeans >= obs - 1e-15))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        pmeans = np.abs((signs * d[None, :]).mean(axis=1))
        p_perm = float((np.sum(pmeans >= obs - 1e-15) + 1) / (n_perm + 1))

    nz = d[np.abs(d) > 1e-12]
    p_wil = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    return {
        "mean": float(d.mean()),
        "ci95": ci,
        "p_perm": p_perm,
        "p_wilcoxon": p_wil,
        "wins_neg": int(np.sum(d < -1e-12)),
        "losses_pos": int(np.sum(d > 1e-12)),
        "ties_zero": int(np.sum(np.abs(d) <= 1e-12)),
        "n_layouts": int(n),
        "n_excluded": int(len(raw) - n),
    }


def holm_adjust(pvals: list) -> list:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        adj[idx] = val
        prev = val
    return adj.tolist()
