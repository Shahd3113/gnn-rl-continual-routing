"""Statistical protocol helpers (proposal §11): bootstrap CIs, paired tests, Friedman, Holm."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_ci(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI of mean(a − b) over paired units (resampling pairs)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return bootstrap_ci(a[ok] - b[ok], n_boot, alpha, seed)


def wilcoxon_p(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value on paired samples (1.0 if all differences are 0)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if d.size == 0 or np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def friedman(blocks: np.ndarray) -> dict:
    """Friedman test; ``blocks`` is [n_blocks, k_treatments]. Also returns mean ranks."""
    blocks = np.asarray(blocks, float)
    blocks = blocks[np.all(np.isfinite(blocks), axis=1)]
    res = stats.friedmanchisquare(*blocks.T)
    ranks = np.apply_along_axis(stats.rankdata, 1, blocks).mean(axis=0)
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "n_blocks": int(len(blocks)),
            "mean_ranks": ranks.tolist()}


def holm(pvals) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
