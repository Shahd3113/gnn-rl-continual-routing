"""Data parsing, splits and processed-artefact checks."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import PROCESSED, needs_data
from few.data.sndlib import parse_native
from few.data.splits import chronological_split
from few.data.topology import Topology, bfs_subgraph

SNDLIB_SAMPLE = """?SNDlib native format; type: network; version: 1.0
# network toy
META (
  unit  = MBITPERSEC
)
NODES (
  A ( 0.0 0.0 )
  B ( 1.0 0.0 )
  C ( 1.0 1.0 )
)
LINKS (
  A_B ( A B ) 10.00 0.00 0.00 0.00 ( 40.00 1.00 )
  B_C ( B C ) 0.00 0.00 0.00 0.00 ( 40.00 1.00 80.00 2.00 )
)
DEMANDS (
  A_C ( A C ) 1 5.50 UNLIMITED
)
"""


def test_parse_native(tmp_path):
    p = tmp_path / "toy.txt"
    p.write_text(SNDLIB_SAMPLE)
    net = parse_native(p)
    assert net.nodes == ["A", "B", "C"]
    assert net.coords["C"] == (1.0, 1.0)
    assert net.links["A_B"][:3] == ("A", "B", 10.0)
    assert net.links["B_C"][3] == [40.0, 80.0]
    assert net.demands["A_C"] == ("A", "C", 5.5)
    assert net.meta["unit"] == "MBITPERSEC"


@pytest.mark.parametrize("n", [3, 10, 101, 48096])
def test_chronological_split_contiguous(n):
    s = chronological_split(n)
    allidx = np.concatenate([s["train"], s["val"], s["test"]])
    assert np.array_equal(allidx, np.arange(n))           # ordered, complete, no overlap
    assert s["train"].max() < s["val"].min() <= s["val"].max() < s["test"].min()
    assert all(len(v) > 0 for v in s.values())


def test_bfs_subgraph_deterministic_and_capped():
    import networkx as nx
    g = nx.barabasi_albert_graph(500, 2, seed=1)
    a = bfs_subgraph(g, 10, 100, max_degree=30)
    b = bfs_subgraph(g, 10, 100, max_degree=30)
    assert set(a.edges()) == set(b.edges())
    assert a.number_of_nodes() <= 100
    assert nx.is_connected(a)


@needs_data
@pytest.mark.parametrize("name,n,m", [("abilene", 12, 15), ("geant", 22, 36), ("germany50", 50, 88)])
def test_sndlib_topology_counts(name, n, m):
    t = Topology.load(PROCESSED / "topologies" / f"{name}.json")
    assert (t.n, t.m) == (n, m)


@needs_data
def test_traffic_matrices_consistent():
    z = np.load(PROCESSED / "traffic" / "abilene_tm.npz")
    assert z["tm"].shape == (48096, 12, 12)
    ts = z["timestamps"]
    assert list(ts) == sorted(ts)                            # chronological
    assert z["train_idx"].max() < z["val_idx"].min()
    assert (z["tm"] >= 0).all()
