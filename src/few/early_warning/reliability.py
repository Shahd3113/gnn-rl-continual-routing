"""Label reliability (proposal §7.1, §11): split-seed Spearman, its ceiling and the H4 threshold.

* ρ_rel: Spearman correlation, across events, between the label averaged over seed group A
  and over the disjoint seed group B (the pilot uses A = {0, 1, 2}, B = {3, 4, 5}).
* ρ_rel describes a label averaged over *one* group. If the final labels average both groups,
  their reliability is the Spearman–Brown value 2ρ/(1 + ρ).
* Ceiling for a predictor's correlation with the observed labels: √(reliability).
* H4 threshold: ρ* = min(0.6, 0.75 × √ρ_rel).
* Stop rule: ρ_rel < 0.4 → labels too noisy; increase seeds or action length before continuing.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STOP_RULE = 0.4


def spearman_brown(rho: float, k: float = 2.0) -> float:
    """Reliability of the mean of k parallel measurements, each of reliability rho."""
    return k * rho / (1 + (k - 1) * rho)


def h4_threshold(rho_rel: float) -> float:
    if not np.isfinite(rho_rel):
        return float("nan")
    return float(min(0.6, 0.75 * np.sqrt(max(rho_rel, 0.0))))


def group_means(labels: pd.DataFrame, seeds: list[int], label: str, unit=("family", "event_id", "h")) -> pd.Series:
    d = labels[labels["seed"].isin(seeds)]
    return d.groupby(list(unit))[label].mean()


def split_reliability(labels: pd.DataFrame, group_a: list[int], group_b: list[int], label: str,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """ρ_rel for one label (one action) with a bootstrap CI over events."""
    a = group_means(labels, group_a, label)
    b = group_means(labels, group_b, label).loc[a.index]
    rho = float(spearmanr(a.values, b.values).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(a)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.unique(i).size > 2:
            r = spearmanr(a.values[i], b.values[i]).statistic
            if np.isfinite(r):
                boots.append(r)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"n_events": int(n), "rho_rel": rho, "ci_low": float(lo), "ci_high": float(hi),
            "rho_both_groups": spearman_brown(rho) if np.isfinite(rho) else np.nan,
            "ceiling_one_group": float(np.sqrt(max(rho, 0))), "h4_threshold": h4_threshold(rho),
            "stop_rule_triggered": bool(not np.isfinite(rho) or rho < STOP_RULE),
            "label_sd_between_events": float(pd.concat([a, b], axis=1).mean(axis=1).std()),
            "label_sd_within_event": float(labels.groupby(["family", "event_id", "h"])[label].std().mean())}


def all_splits_reliability(labels: pd.DataFrame, seeds: list[int], label: str) -> dict:
    """Mean and range of ρ over every split of the seeds into two equal halves (secondary)."""
    seeds = sorted(seeds)
    k = len(seeds) // 2
    rhos = []
    for ga in itertools.combinations(seeds, k):
        if seeds[0] not in ga:
            continue
        gb = [s for s in seeds if s not in ga]
        a = group_means(labels, list(ga), label)
        b = group_means(labels, gb, label).loc[a.index]
        rhos.append(spearmanr(a.values, b.values).statistic)
    return {"n_splits": len(rhos), "rho_mean": float(np.nanmean(rhos)), "rho_min": float(np.nanmin(rhos)),
            "rho_max": float(np.nanmax(rhos))}


def icc_mean_reliability(labels: pd.DataFrame, label: str, k: int | None = None) -> dict:
    """One-way random-effects reliability of the k-seed mean (ICC(1,k)); supplementary, Pearson-type."""
    g = labels.groupby(["family", "event_id", "h"])[label]
    n_per = g.size()
    k = int(k or n_per.median())
    means, var_w = g.mean(), g.var(ddof=1)
    ms_w = float(var_w.mean())
    ms_b = float(k * means.var(ddof=1))
    icc_k = (ms_b - ms_w) / ms_b if ms_b > 0 else np.nan
    return {"k": k, "icc_k": float(icc_k)}
