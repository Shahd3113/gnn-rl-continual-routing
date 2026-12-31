"""Chronological splits (never random), per proposal §5.1."""
from __future__ import annotations

import numpy as np


def chronological_split(n: int, fractions=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    """Split indices 0..n-1 (already in time order) into contiguous train/val/test blocks.

    Every block is non-empty when ``n >= 3``. Fractions must sum to 1.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    if n < 3:
        raise ValueError("need at least 3 items for a 3-way split")
    n_train = max(1, int(round(fractions[0] * n)))
    n_val = max(1, int(round(fractions[1] * n)))
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)
    idx = np.arange(n)
    return {"train": idx[:n_train], "val": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}
