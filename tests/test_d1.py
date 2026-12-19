"""Tests for the D1 keep-or-adapt helpers (proposal v4 addendum §2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from few.early_warning import d1


def test_beneficial_threshold():
    assert d1.beneficial([0.0, 0.01, 0.0101, -0.2]).tolist() == [0, 0, 1, 0]


def test_miss_rate_and_coverage():
    b = np.array([1, 1, 0, 0])
    s = np.array([0.1, 0.9, 0.2, 0.8])
    assert d1.miss_rate(b, s, 0.5) == 0.5       # keeps the first beneficial event only
    assert d1.coverage(s, 0.5) == 0.5
    assert d1.miss_rate(np.zeros(4, int), s, 1.0) == 0.0   # no beneficial event -> 0
    assert d1.miss_rate(b, s, -1.0) == 0.0 and d1.coverage(s, -1.0) == 0.0


def test_miss_rate_monotone_in_tau():
    rng = np.random.default_rng(0)
    b, s = rng.integers(0, 2, 50), rng.random(50)
    vals = [d1.miss_rate(b, s, t) for t in d1.TAU_GRID]
    assert all(x <= y for x, y in zip(vals, vals[1:]))


def test_crc_threshold_respects_bound_and_is_inf_when_too_few_topologies():
    rng = np.random.default_rng(1)
    rows = []
    for t in range(12):
        b = rng.integers(0, 2, 20)
        s = np.clip(0.5 * b + 0.5 * rng.random(20), 0, 1)   # informative score
        rows += [{"family": f"T{t}", "b": bi, "s": si} for bi, si in zip(b, s)]
    df = pd.DataFrame(rows)
    tau = d1.crc_threshold(df, "s", eps=0.2)
    n = 12
    assert np.isfinite(tau)
    assert n / (n + 1) * d1.topology_losses(df, "s", tau).mean() + 1 / (n + 1) <= 0.2
    # with 3 topologies, 1/(n+1) = 0.25 > eps: the rule must always adapt
    small = df[df["family"].isin(["T0", "T1", "T2"])]
    assert d1.crc_threshold(small, "s", eps=0.2) == -np.inf


def test_rank_normalise():
    assert d1.rank_normalise(np.array([3.0, 1.0, 2.0])).tolist() == [1.0, 0.0, 0.5]
    assert d1.rank_normalise(np.array([1.0, 1.0])).tolist() == [0.5, 0.5]


def test_zero_shot_score_monotone_and_bounded():
    ref = np.array([0.0, 0.25, 0.5, 0.75])
    s = d1.zero_shot_score(np.array([1.5, 1.0, 0.85, 0.75, -1.0]), ref)
    assert s[0] == 0.0 and s[-1] == 1.0
    assert all(a <= b for a, b in zip(s, s[1:]))   # lower zero-shot performance -> higher score
    assert d1.zero_shot_score(np.array([0.75]), ref)[0] == 0.375   # tie with 0.25 -> mid-rank


def test_zoo_version_parsing():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "scripts" / "select_d1_topologies.py"
    spec = importlib.util.spec_from_file_location("sel", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.network_and_version("Garr201201") == ("garr", (2012, 1))
    assert m.network_and_version("Arpanet19706") == ("arpanet", (1970, 6))
    assert m.network_and_version("Arpanet196912") == ("arpanet", (1969, 12))
    assert m.network_and_version("Cogentco") == ("cogentco", (-1, -1))
    assert m.network_and_version("Ai3") == ("ai3", (-1, -1))
