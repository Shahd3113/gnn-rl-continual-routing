"""Continual-learning metrics from the accuracy matrix (proposal §9.1).

``A[i, j]`` is the normalised performance on regime i's test set after training stage j
(j = 0 is the pre-trained policy), for i, j = 0..K.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def forgetting(A: np.ndarray) -> np.ndarray:
    """F_i = max_{i <= j < K} A[i, j] − A[i, K] for every regime i < K.

    # DEVIATION: the proposal writes max over j < K. Values before regime i was trained on
    # (j < i) are zero-shot transfer, not learned performance, so the maximum runs from
    # j = i, the usual definition (Chaudhry et al., 2018).
    """
    K = A.shape[1] - 1
    return np.array([np.max(A[i, i:K]) - A[i, K] for i in range(K)])


def summary_metrics(A: np.ndarray) -> dict:
    """Average final performance, forgetting, backward transfer, zero-shot and absorption."""
    K = A.shape[1] - 1
    F = forgetting(A)
    zs = np.array([A[j, j - 1] for j in range(1, K + 1)])
    learned = np.array([A[j, j] for j in range(1, K + 1)])
    with np.errstate(divide="ignore", invalid="ignore"):
        absorption = np.where(learned > 0, zs / learned, np.nan)
    one_step = np.array([A[j - 1, j - 1] - A[j - 1, j] for j in range(1, K + 1)])
    return {"acc_final": float(np.mean(A[:, K])), "forgetting_mean": float(np.mean(F)),
            "forgetting_max": float(np.max(F)), "forgetting_base": float(F[0]),
            "bwt": float(np.mean([A[i, K] - A[i, i] for i in range(K)])),
            "zero_shot_mean": float(np.mean(zs)), "learned_mean": float(np.mean(learned)),
            "absorption_mean": float(np.nanmean(absorption)), "one_step_forgetting_mean": float(np.mean(one_step)),
            "base_final": float(A[0, K])}


def adaptation_speed(curve: pd.DataFrame, metric: str = "p_norm_delivery", frac: float = 0.9) -> float:
    """Environment steps until the validation metric first reaches ``frac`` × its best value in the stage.

    ``curve`` has columns ``step`` (0 = before the first update) and ``metric``.
    """
    c = curve.sort_values("step")
    best = c[metric].max()
    if not np.isfinite(best):
        return float("nan")
    hit = c[c[metric] >= frac * best]
    return float(hit["step"].iloc[0])
