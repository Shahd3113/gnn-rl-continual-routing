"""Shared fixtures: small synthetic topologies that need no downloaded data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from few.data.topology import Topology
from few.env.network import AttributeConfig, build_instance

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def make_topo(edges, n=None, name="toy") -> Topology:
    n = n or (max(max(e) for e in edges) + 1)
    return Topology(name=name, nodes=[str(i) for i in range(n)], edges=sorted(tuple(sorted(e)) for e in edges))


@pytest.fixture
def ring6():
    """6-node ring plus one chord: two routes between most pairs."""
    return make_topo([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)])


@pytest.fixture
def ring6_inst(ring6):
    d = np.ones((6, 6))
    cfg = AttributeConfig(capacity_mode="uniform", capacity_uniform_choices=(2,), latency_mode="uniform",
                          latency_uniform_range=(1, 3), buffer_packets=16)
    return build_instance(ring6, d, cfg, np.random.default_rng(0))


needs_data = pytest.mark.skipif(not (PROCESSED / "topologies" / "abilene.json").exists(),
                                reason="processed data not present (run scripts/prepare_data.py)")
