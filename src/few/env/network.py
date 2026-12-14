"""Directed network instance: arcs, attributes and background load.

A *regime* in the proposal is (topology, link attributes, demand). This module
turns one regime into flat NumPy arrays that the simulator uses.

Units: time is measured in integer simulator ticks; capacity in packets/tick;
buffers in packets. Every attribute not given by a data source is synthetic and
is labelled as such in ``NetworkInstance.provenance``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from few.data.topology import Topology, great_circle_km


@dataclass
class AttributeConfig:
    """How link attributes are assigned when building an instance."""

    capacity_mode: str = "real_or_uniform"   # "real_or_uniform" | "uniform"
    capacity_max: int = 8                     # packets/tick of the fastest link
    capacity_uniform_choices: tuple[int, ...] = (2, 4, 8)
    latency_mode: str = "geo_or_uniform"      # "geo_or_uniform" | "uniform"
    tick_ms: float = 1.0                      # one tick in milliseconds (for geographic latency)
    km_per_ms: float = 200.0                  # signal speed in fibre ~ 2/3 c
    latency_uniform_range: tuple[int, int] = (1, 10)  # ticks, inclusive
    buffer_packets: int = 64


@dataclass
class NetworkInstance:
    """Arrays describing one regime. Arc k goes from ``src[k]`` to ``dst[k]``."""

    name: str
    n: int
    src: np.ndarray          # [A] int
    dst: np.ndarray          # [A] int
    edge_of_arc: np.ndarray  # [A] undirected edge index
    capacity: np.ndarray     # [A] int packets/tick
    latency: np.ndarray      # [A] int ticks
    buffer: np.ndarray       # [A] int packets
    out_ptr: np.ndarray      # [n+1] CSR pointers into out_arcs
    out_arcs: np.ndarray     # [A] arc ids grouped by source, sorted by destination
    arc_id: np.ndarray       # [n, n] arc index or -1
    demand: np.ndarray       # [n, n] relative demand (diagonal zero)
    provenance: dict = field(default_factory=dict)
    nodes: list[str] | None = None   # node names (stable across regimes; used to align regimes)
    # Packets/tick per demand unit. ``None``: background load is re-scaled so the busiest
    # alive arc sits at the environment's target utilisation (Phase 1 behaviour). A number:
    # absolute load, so a shift in topology, capacity or demand changes utilisation.
    demand_scale: float | None = None

    @property
    def num_arcs(self) -> int:
        return int(self.src.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_of_arc.max()) + 1

    def out_arcs_of(self, v: int) -> np.ndarray:
        return self.out_arcs[self.out_ptr[v]:self.out_ptr[v + 1]]

    def max_out_degree(self) -> int:
        return int(np.diff(self.out_ptr).max())

    def static_cost(self) -> np.ndarray:
        """Per-arc static cost for static Dijkstra and background routing: propagation latency
        plus a small per-hop term (ties between equal-latency paths go to fewer hops)."""
        return self.latency.astype(float) + 0.01


def build_instance(topo: Topology, demand: np.ndarray, cfg: AttributeConfig,
                   rng: np.random.Generator) -> NetworkInstance:
    """Build a directed instance from an undirected topology.

    Each undirected edge becomes two arcs with the same capacity and latency.
    ``demand`` is an [n, n] non-negative matrix (any unit; only relative values matter
    unless ``demand_scale`` is set later).
    """
    m = topo.m
    prov = {"topology": topo.name}

    # Capacity per undirected edge.
    if cfg.capacity_mode == "real_or_uniform" and topo.capacity is not None:
        cap_e = np.asarray(topo.capacity, dtype=float)
        cap_e = np.maximum(1, np.round(cap_e / cap_e.max() * cfg.capacity_max)).astype(np.int64)
        prov["capacity"] = "real (relative to max, scaled to capacity_max)"
    else:
        cap_e = rng.choice(np.asarray(cfg.capacity_uniform_choices), size=m).astype(np.int64)
        prov["capacity"] = f"synthetic uniform over {cfg.capacity_uniform_choices}"

    # Latency per undirected edge.
    if cfg.latency_mode == "geo_or_uniform" and topo.lonlat is not None:
        km = np.array([great_circle_km(topo.lonlat[a], topo.lonlat[b]) for a, b in topo.edges])
        lat_e = np.maximum(1, np.round(km / cfg.km_per_ms / cfg.tick_ms)).astype(np.int64)
        prov["latency"] = "derived from real node coordinates (great-circle / fibre speed)"
    else:
        lo, hi = cfg.latency_uniform_range
        lat_e = rng.integers(lo, hi + 1, size=m)
        prov["latency"] = f"synthetic uniform integer ticks in [{lo}, {hi}]"
    prov["buffer"] = f"synthetic constant {cfg.buffer_packets} packets"
    return instance_from_arrays(topo.name, list(topo.nodes), topo.edges, cap_e, lat_e,
                                np.full(m, cfg.buffer_packets, dtype=np.int64), demand, prov)


def instance_from_arrays(name: str, nodes: list[str], edges, cap_e, lat_e, buf_e, demand,
                         provenance: dict | None = None, demand_scale: float | None = None) -> NetworkInstance:
    """Build an instance from per-undirected-edge attribute arrays (arc k < m is edge k forward)."""
    n = len(nodes)
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    m = e.shape[0]
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    edge_of_arc = np.concatenate([np.arange(m), np.arange(m)])
    order = np.lexsort((dst, src))  # group by source, then by destination
    out_arcs = order.astype(np.int64)
    out_ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(out_ptr, src + 1, 1)
    out_ptr = np.cumsum(out_ptr)
    arc_id = -np.ones((n, n), dtype=np.int64)
    arc_id[src, dst] = np.arange(2 * m)

    dmd = np.asarray(demand, dtype=float).copy()
    np.fill_diagonal(dmd, 0.0)
    if dmd.shape != (n, n) or (dmd < 0).any() or dmd.sum() <= 0:
        raise ValueError("demand must be a non-negative [n, n] matrix with positive total")
    cap_e, lat_e, buf_e = (np.asarray(x, dtype=np.int64) for x in (cap_e, lat_e, buf_e))
    return NetworkInstance(
        name=name, n=n, src=src, dst=dst, edge_of_arc=edge_of_arc,
        capacity=cap_e[edge_of_arc], latency=lat_e[edge_of_arc], buffer=buf_e[edge_of_arc],
        out_ptr=out_ptr, out_arcs=out_arcs, arc_id=arc_id, demand=dmd,
        provenance=dict(provenance or {}), nodes=list(nodes), demand_scale=demand_scale)


def alive_arc_mask(inst: NetworkInstance, failed_edges: np.ndarray | None) -> np.ndarray:
    """Boolean [A] mask of arcs whose undirected edge has not failed."""
    if failed_edges is None or len(failed_edges) == 0:
        return np.ones(inst.num_arcs, dtype=bool)
    dead = np.zeros(inst.num_edges, dtype=bool)
    dead[np.asarray(failed_edges, dtype=np.int64)] = True
    return ~dead[inst.edge_of_arc]


def shortest_paths(inst: NetworkInstance, cost: np.ndarray, alive: np.ndarray,
                   sources=None) -> tuple[np.ndarray, np.ndarray]:
    """Dijkstra over alive arcs. Returns (dist [S, n], predecessors [S, n]).

    Ties are broken by SciPy's deterministic implementation.
    """
    w = np.where(alive, cost, 0.0)
    a = alive
    g = csr_matrix((w[a] + 0.0, (inst.src[a], inst.dst[a])), shape=(inst.n, inst.n))
    dist, pred = dijkstra(g, directed=True, indices=sources, return_predecessors=True)
    return np.atleast_2d(dist), np.atleast_2d(pred)


def background_arc_load(inst: NetworkInstance, alive: np.ndarray) -> tuple[np.ndarray, float]:
    """Route ``inst.demand`` on static shortest paths over alive arcs.

    Returns (load per arc in demand units, fraction of demand that is unroutable).
    Accumulation walks each source's shortest-path tree from the leaves up, vectorised
    over sources.
    """
    n = inst.n
    dist, pred = shortest_paths(inst, inst.static_cost(), alive)
    reach = np.isfinite(dist)
    flow = np.where(reach, inst.demand, 0.0)            # flow[s, v] demand from s that ends at v
    unroutable = float(inst.demand[~reach].sum() / inst.demand.sum())
    order = np.argsort(np.where(reach, -dist, np.inf), axis=1, kind="stable")  # farthest first
    load = np.zeros(inst.num_arcs)
    rows = np.arange(n)
    for k in range(n):
        v = order[:, k]
        p = pred[rows, v]
        ok = (p >= 0) & reach[rows, v]
        if not ok.any():
            continue
        s_ok, v_ok, p_ok = rows[ok], v[ok], p[ok]
        f = flow[s_ok, v_ok]
        np.add.at(flow, (s_ok, p_ok), f)
        np.add.at(load, inst.arc_id[p_ok, v_ok], f)
    return load, unroutable


def calibrate_scale(inst: NetworkInstance, alive: np.ndarray, target_max_util: float) -> float:
    """Demand scale (packets/tick per demand unit) that puts the busiest alive arc at
    ``target_max_util``."""
    load, _ = background_arc_load(inst, alive)
    util = np.where(alive, load / inst.capacity, 0.0)
    return float(target_max_util / util.max()) if util.max() > 0 else 0.0


def arrival_rates(inst: NetworkInstance, alive: np.ndarray, target_max_util: float) -> tuple[np.ndarray, dict]:
    """Per-arc Poisson arrival rate (packets/tick) for background traffic.

    If ``inst.demand_scale`` is set, the load is absolute (``target_max_util`` is ignored),
    so failures and shifts change utilisation. Otherwise the demand is scaled so that the
    most utilised alive arc has utilisation ``target_max_util``. Rates on failed arcs are zero.
    """
    load, unroutable = background_arc_load(inst, alive)
    util = np.where(alive, load / inst.capacity, 0.0)
    if inst.demand_scale is not None:
        scale = float(inst.demand_scale)
    else:
        scale = target_max_util / util.max() if util.max() > 0 else 0.0
    lam = np.where(alive, load * scale, 0.0)
    u = lam / inst.capacity
    info = {"scale": float(scale), "unroutable_fraction": unroutable,
            "mean_util": float(u[alive].mean()) if alive.any() else 0.0, "max_util": float(u.max()),
            "overloaded_arcs": int((u > 1.0).sum()),
            "scale_mode": "absolute" if inst.demand_scale is not None else "target_max_util"}
    return lam, info


def hop_diameter(inst: NetworkInstance) -> int:
    """Hop-count diameter of the intact graph (largest finite distance)."""
    dist, _ = shortest_paths(inst, np.ones(inst.num_arcs), np.ones(inst.num_arcs, dtype=bool))
    return int(dist[np.isfinite(dist)].max())


def feature_norms(inst: NetworkInstance) -> dict:
    """Normalisers for observation features and the reward's per-hop latency term.

    Fix these once per topology family (from its base regime) and pass them to every
    regime of that family through ``EnvConfig.norms``, so that the same link looks the same
    and the reward function stays identical after a shift (proposal §4.4).
    """
    return {"capacity": float(inst.capacity.max()), "latency": float(inst.latency.max()),
            "degree": float(inst.max_out_degree()),
            "hop": float(((inst.buffer + inst.capacity) // inst.capacity + inst.latency).max())}
