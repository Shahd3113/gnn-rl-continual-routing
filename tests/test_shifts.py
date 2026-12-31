"""Shift generators, regimes, descriptive measures and the stale-routing magnitude."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from conftest import make_topo, needs_data
from few.env.network import AttributeConfig, arrival_rates, shortest_paths
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import eval_seeds
from few.shifts.descriptive import describe_shift
from few.shifts.regime import Regime, family_norms, make_base_regime
from few.shifts.s1_topology import add_links, add_nodes, remove_links, remove_nodes, srlg_failure
from few.shifts.s2_attributes import capacity_degree, capacity_redraw, capacity_upgrade, latency_rescale
from few.shifts.s3_demand import hotspot, load_level, mass_reassignment
from few.shifts.stale_routing import FrozenTable, FrozenTablePolicy, first_hops, stale_routing_magnitude

ATTR = AttributeConfig(capacity_mode="uniform", capacity_uniform_choices=(2, 4), latency_mode="uniform",
                       latency_uniform_range=(1, 3), buffer_packets=16, capacity_max=4)


def grid_regime(util: float = 0.5, seed: int = 0) -> Regime:
    """4x4 grid: many cycles, so removals can keep it connected."""
    g = nx.grid_2d_graph(4, 4)
    idx = {v: i for i, v in enumerate(sorted(g.nodes))}
    topo = make_topo([(idx[a], idx[b]) for a, b in g.edges], n=16, name="grid")
    d = np.random.default_rng(1).random((16, 16)) + 0.1
    return make_base_regime(topo, d, ATTR, util, seed)


def rng(k=0):
    return np.random.default_rng(k)


# ----------------------------------------------------------------- regime
def test_regime_roundtrip(tmp_path):
    r = grid_regime()
    r.save(tmp_path / "x")
    q = Regime.load(tmp_path / "x")
    assert q.nodes == r.nodes and q.topo.edges == r.topo.edges
    assert (q.capacity == r.capacity).all() and np.allclose(q.demand, r.demand)
    assert q.demand_scale == r.demand_scale


def test_regime_names_with_dots_do_not_collide(tmp_path):
    r = grid_regime()
    a, b = remove_links(r, 0.05, rng()), remove_links(r, 0.25, rng())
    a.save(tmp_path / a.name)
    b.save(tmp_path / b.name)
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert Regime.load(tmp_path / a.name).topo.m == a.topo.m


def test_absolute_load_changes_utilisation_when_capacity_drops():
    r = grid_regime(util=0.5)
    alive = np.ones(2 * r.topo.m, dtype=bool)
    _, i0 = arrival_rates(r.to_instance(), alive, 0.5)
    half = r.copy(capacity=np.maximum(1, r.capacity // 2))
    _, i1 = arrival_rates(half.to_instance(), alive, 0.5)
    assert i0["max_util"] == pytest.approx(0.5)
    assert i1["max_util"] > i0["max_util"] * 1.4          # not re-normalised away


def test_fixed_norms_make_features_comparable():
    r = grid_regime()
    up = capacity_upgrade(r, 0.25, rng())
    norms = family_norms(r)
    e0 = RoutingEnv(r.to_instance(), EnvConfig(norms=norms))
    e1 = RoutingEnv(up.to_instance(), EnvConfig(norms=norms))
    assert e0.cap_max == e1.cap_max and e0.hop_norm == e1.hop_norm


# ----------------------------------------------------------------- S1
def test_remove_links_keeps_connectivity_and_count():
    r = grid_regime()
    s = remove_links(r, 0.2, rng())
    assert s.topo.m == r.topo.m - round(0.2 * r.topo.m)
    assert nx.is_connected(s.graph())
    assert set(s.edge_names()) < set(r.edge_names())


def test_remove_links_reports_unreachable_fraction():
    path = make_topo([(0, 1), (1, 2), (2, 3)])           # a tree: every link is a bridge
    r = make_base_regime(path, np.ones((4, 4)), ATTR, 0.5, 0)
    s = remove_links(r, 0.5, rng())
    assert s.topo.m == 3 and s.meta["achieved_fraction"] == 0.0


def test_remove_nodes_keeps_names_and_demand():
    r = grid_regime()
    s = remove_nodes(r, 0.2, rng())
    assert nx.is_connected(s.graph())
    i0, i1 = r.node_index(), s.node_index()
    a, b = s.nodes[0], s.nodes[-1]
    assert s.demand[i1[a], i1[b]] == r.demand[i0[a], i0[b]]


def test_add_nodes_and_links():
    r = grid_regime()
    s = add_nodes(r, 0.125, rng())
    new = [v for v in s.nodes if v.startswith("new")]
    assert len(new) == 2
    deg = dict(s.graph().degree())
    assert all(deg[s.node_index()[v]] == 2 for v in new)
    t = add_links(r, 0.1, rng())
    assert t.topo.m == r.topo.m + round(0.1 * r.topo.m)
    # an unchanged link keeps its attributes
    k = r.edge_names()[0]
    assert dict(zip(t.edge_names(), t.capacity))[k] == dict(zip(r.edge_names(), r.capacity))[k]


def test_srlg_removes_groups():
    s = srlg_failure(grid_regime(), 0.25, rng())
    assert nx.is_connected(s.graph()) and s.meta["achieved_count"] > 0


# ----------------------------------------------------------------- S2 / S3
def test_s2_generators():
    r = grid_regime()
    d = capacity_degree(r, 1.0, rng(), mode="anti")
    assert sorted(d.capacity) == sorted(r.capacity)        # same multiset, new arrangement
    l = latency_rescale(r, 0.5, rng(), factor=2.0)
    assert (l.latency >= r.latency).all() and l.meta["achieved_fraction"] == pytest.approx(0.5, abs=0.05)
    c = capacity_redraw(r, 1.0, rng(), dist="heavy")
    assert set(np.unique(c.capacity)) <= {1, 2, 4}
    assert c.topo.edges == r.topo.edges


def test_s3_generators_preserve_or_scale_volume():
    r = grid_regime()
    for s in (mass_reassignment(r, 0.5, rng()), hotspot(r, 4.0, rng())):
        assert s.demand.sum() == pytest.approx(r.demand.sum())
        assert describe_shift(r, s)["demand_tv"] > 0.01
        assert s.demand_scale == r.demand_scale
    ll = load_level(r, 1.5)
    assert ll.demand_scale == pytest.approx(1.5 * r.demand_scale)
    assert describe_shift(r, ll)["load_ratio"] == pytest.approx(1.5)


def test_descriptive_zero_for_identity():
    r = grid_regime()
    d = describe_shift(r, r)
    assert d["edge_edit_fraction"] == 0 and d["demand_tv"] == 0 and d["spectral_w1"] < 1e-12
    assert d["capacity_w1"] == 0


# ----------------------------------------------------------------- stale routing
def test_first_hops_match_networkx():
    r = grid_regime()
    inst = r.to_instance()
    cost = inst.latency.astype(float) + 0.01
    dist, pred = shortest_paths(inst, cost, np.ones(inst.num_arcs, dtype=bool))
    nh = first_hops(pred, dist)
    g = nx.DiGraph()
    for k in range(inst.num_arcs):
        g.add_edge(int(inst.src[k]), int(inst.dst[k]), w=cost[k])
    for s, d in [(0, 15), (3, 12), (5, 10)]:
        p = nx.shortest_path(g, s, d, weight="w")
        assert nh[s, d] == p[1]
        assert nx.path_weight(g, p, "w") == pytest.approx(dist[s, d])


def test_identity_shift_has_zero_magnitude_on_idle_network():
    r = grid_regime(util=1e-6)
    m = stale_routing_magnitude(r, r, eval_seeds(40), EnvConfig(norms=family_norms(r)))
    assert m["M"] == pytest.approx(0.0, abs=1e-9)
    assert m["repair_delivery"] == 1.0


def test_repair_delivers_where_drop_variant_drops():
    r = grid_regime(util=1e-6)
    s = remove_links(r, 0.2, rng(3))
    m = stale_routing_magnitude(r, s, eval_seeds(150), EnvConfig(norms=family_norms(r)))
    assert m["drop_delivery"] < m["repair_delivery"]
    assert m["M_drop"] >= m["M_repair"] - 1e-9


def test_new_destination_is_reached_via_proxy():
    r = grid_regime(util=1e-6)
    s = add_nodes(r, 0.125, rng())
    env = RoutingEnv(s.to_instance(), EnvConfig(norms=family_norms(r), invalid_action="drop"))
    pol = FrozenTablePolicy(FrozenTable.build(r), env, "repair")
    new = s.node_index()["new0"]
    for src in (0, 5, 15):
        obs, info = env.reset(seed=eval_seeds(1)[0], options={"eval": True, "sd": (src, new)})
        done = False
        while not done:
            obs, rew, done, _, info = env.step(pol(env, obs, info))
        assert info["outcome"] == "delivered"


@needs_data
def test_as733_attributes_are_stable_across_days():
    from few.shifts.bases import as733_regime, load_as733_series
    ser = load_as733_series(577)
    a = as733_regime(577, 10, AttributeConfig(), series=ser)
    b = as733_regime(577, 40, AttributeConfig(), demand_scale=a.demand_scale, series=ser)
    ca, cb = dict(zip(a.edge_names(), a.capacity)), dict(zip(b.edge_names(), b.capacity))
    shared = set(ca) & set(cb)
    assert shared and all(ca[k] == cb[k] for k in shared)
