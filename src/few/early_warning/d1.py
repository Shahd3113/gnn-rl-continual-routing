"""D1 (proposal v4 addendum): keep-or-adapt rule, per-topology miss rate and conformal risk control.

Definitions follow ``docs/proposal_v4_addendum_D1.md`` §2:

* beneficial event ``b(e) = 1[g(e) > delta]`` with ``g`` the seed-mean adapt gain;
* rule ``keep if s(e) <= tau`` (a high score means adaptation is likely to help);
* topology loss ``L_T(tau)`` = share of beneficial events in T that the rule keeps (0 if none);
* coverage ``C_T(tau)`` = share of events in T that the rule keeps;
* conformal risk control with topologies as the exchangeable unit (Angelopoulos et al. 2022):
  ``tau_hat = sup{tau : n/(n+1) * mean_T L_T(tau) + 1/(n+1) <= eps}``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DELTA = 0.01
EPS = 0.20
TAU_GRID = np.linspace(0.0, 1.0, 201)


def beneficial(g: np.ndarray | pd.Series, delta: float = DELTA) -> np.ndarray:
    """``1[g > delta]`` as an int array."""
    return (np.asarray(g, dtype=float) > delta).astype(int)


def miss_rate(b: np.ndarray, s: np.ndarray, tau: float) -> float:
    """Share of beneficial events (b = 1) that the rule ``s <= tau`` keeps; 0 when there is none."""
    b = np.asarray(b, dtype=int)
    s = np.asarray(s, dtype=float)
    n_pos = int(b.sum())
    if n_pos == 0:
        return 0.0
    return float(((s <= tau) & (b == 1)).sum() / n_pos)


def coverage(s: np.ndarray, tau: float) -> float:
    """Share of events that the rule ``s <= tau`` keeps."""
    s = np.asarray(s, dtype=float)
    return float((s <= tau).mean()) if len(s) else 0.0


def topology_losses(df: pd.DataFrame, score: str, tau: float, group: str = "family", b: str = "b") -> pd.Series:
    """``L_T(tau)`` for every topology (group) in ``df``."""
    return df.groupby(group).apply(lambda d: miss_rate(d[b].to_numpy(), d[score].to_numpy(), tau),
                                   include_groups=False)


def crc_threshold(df: pd.DataFrame, score: str, eps: float = EPS, group: str = "family", b: str = "b",
                  grid: np.ndarray = TAU_GRID) -> float:
    """Topology-level conformal risk control threshold; ``-inf`` (always adapt) if no grid value is valid.

    The loss is bounded by 1 and non-decreasing in tau, so the CRC bound applies with B = 1.
    """
    n = df[group].nunique()
    best = -np.inf
    for tau in grid:
        risk = topology_losses(df, score, float(tau), group, b).mean()
        if n / (n + 1) * risk + 1.0 / (n + 1) <= eps:
            best = float(tau)
    return best


def risk_coverage_curve(b: np.ndarray, s: np.ndarray, grid: np.ndarray = TAU_GRID) -> pd.DataFrame:
    """Event-level miss rate and coverage of ``keep if s <= tau`` over a tau grid."""
    return pd.DataFrame({"tau": grid, "miss_rate": [miss_rate(b, s, t) for t in grid],
                         "coverage": [coverage(s, t) for t in grid]})


def rank_normalise(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to [0, 1] (average ranks for ties); a constant input maps to 0.5."""
    x = pd.Series(np.asarray(x, dtype=float))
    if len(x) < 2 or x.nunique() < 2:
        return np.full(len(x), 0.5)
    r = x.rank(method="average").to_numpy()
    return (r - r.min()) / (r.max() - r.min())


def zero_shot_score(p_zs: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Primary D1 score after amendment A1: frozen empirical CDF of ``1 - P_norm_zero_shot``.

    ``reference`` holds the design-data values of ``1 - P_norm_zero_shot``
    (``configs/d1/zero_shot_score_reference.csv``); the map is fixed and uses no calibration or
    test data. Ties share the mid-rank; values outside the design range map to 0 or 1.
    """
    ref = np.sort(np.asarray(reference, dtype=float))
    x = 1.0 - np.asarray(p_zs, dtype=float)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / (2.0 * len(ref))


# ---------------------------------------------------------------------- amendment A1: event-level CRC, tests
def pooled_miss_rate(b: np.ndarray, s: np.ndarray, tau: float) -> float:
    """Event-level loss: missed beneficial events / all beneficial events, pooled over topologies."""
    return miss_rate(b, s, tau)


def crc_threshold_events(df: pd.DataFrame, score: str, eps: float = EPS, b: str = "b",
                         grid: np.ndarray = TAU_GRID) -> float:
    """Event-level conformal risk control (A1.2): events pooled and treated as exchangeable;
    n = number of pooled beneficial events; ``-inf`` if no grid value is valid."""
    bb, ss = df[b].to_numpy(), df[score].to_numpy()
    n = int(bb.sum())
    best = -np.inf
    for tau in grid:
        if n / (n + 1) * pooled_miss_rate(bb, ss, float(tau)) + 1.0 / (n + 1) <= eps:
            best = float(tau)
    return best


def per_topology_table(df: pd.DataFrame, score: str, tau: float, eps: float = EPS, group: str = "family",
                       b: str = "b") -> pd.DataFrame:
    """Miss rate L_T, coverage C_T and excess risk max(0, L_T - eps) per topology for one rule."""
    rows = []
    for t, d in df.groupby(group):
        L = miss_rate(d[b].to_numpy(), d[score].to_numpy(), tau)
        rows.append({group: t, "n_events": len(d), "n_beneficial": int(d[b].sum()), "miss_rate": L,
                     "coverage": coverage(d[score].to_numpy(), tau), "excess_risk": max(0.0, L - eps)})
    return pd.DataFrame(rows)


def bootstrap_mean(x: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap distribution of the mean (resampling topologies)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    return x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)


def h1_validity(miss_rates: np.ndarray, eps: float = EPS, n_boot: int = 10_000, seed: int = 0) -> dict:
    """D1-H1: fails if the bootstrap lower 95% bound (5th percentile, one-sided) of the mean miss
    rate over test topologies is above eps. ``p_fail`` = share of bootstrap means <= eps (a one-sided
    p-value for 'mean > eps'; small values mean the guarantee is violated)."""
    bs = bootstrap_mean(miss_rates, n_boot, seed)
    lo = float(np.percentile(bs, 5))
    return {"mean_miss_rate": float(np.mean(miss_rates)), "lower95": lo, "upper95": float(np.percentile(bs, 95)),
            "eps": eps, "p_fail": float((bs <= eps).mean()), "failed": bool(lo > eps)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
