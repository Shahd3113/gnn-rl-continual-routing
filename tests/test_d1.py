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


def test_d1_seed_layout():
    import importlib.util
    import sys
    from pathlib import Path

    import pytest
    import yaml
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("d1ev", root / "scripts" / "run_d1_events.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = yaml.safe_load((root / "configs" / "experiments" / "d1_events.yaml").read_text())
    m.check_seed_layout(cfg)                                   # the committed config passes
    for bad in ({"seeds": [1000, 1001, 1002]}, {"seeds": [0, 7, 8]}, {"history_seed": 16}):
        with pytest.raises(ValueError):
            m.check_seed_layout({**cfg, **bad})


def test_event_level_crc_and_tables():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"family": np.repeat([f"T{i}" for i in range(10)], 30), "b": rng.integers(0, 2, 300)})
    df["s"] = np.clip(0.6 * df["b"] + 0.4 * rng.random(300), 0, 1)
    tau = d1.crc_threshold_events(df, "s", eps=0.2)
    n = int(df["b"].sum())
    assert np.isfinite(tau) and n / (n + 1) * d1.pooled_miss_rate(df["b"], df["s"], tau) + 1 / (n + 1) <= 0.2
    tab = d1.per_topology_table(df, "s", tau)
    assert len(tab) == 10 and ((tab["excess_risk"] >= 0) & (tab["excess_risk"] <= 0.8)).all()


def test_h1_and_holm():
    ok = d1.h1_validity(np.array([0.1, 0.15, 0.05, 0.2, 0.1, 0.0, 0.12, 0.1]), eps=0.2, n_boot=2000)
    bad = d1.h1_validity(np.array([0.5, 0.6, 0.4, 0.7, 0.5, 0.45, 0.55, 0.6]), eps=0.2, n_boot=2000)
    assert not ok["failed"] and bad["failed"] and bad["p_fail"] < 0.05
    h = d1.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h == {"a": 0.03, "b": 0.08, "c": 0.5}
