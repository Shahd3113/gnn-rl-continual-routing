"""Canonical topology container and loaders for every data source."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from few.data.sndlib import parse_native


@dataclass
class Topology:
    """An undirected network topology.

    Attributes:
        name: identifier, e.g. ``"abilene"``.
        nodes: node labels; index in this list is the node id used everywhere else.
        edges: undirected edges as (i, j) with i < j, no duplicates, no self-loops.
        lonlat: optional (lon, lat) per node (real geography when the source gives it).
        capacity: optional capacity per edge in the source's unit (real when given).
        provenance: free-form dict recording source, unit and what is real vs synthetic.
    """

    name: str
    nodes: list[str]
    edges: list[tuple[int, int]]
    lonlat: list[tuple[float, float]] | None = None
    capacity: list[float] | None = None
    provenance: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def m(self) -> int:
        return len(self.edges)

    def to_networkx(self) -> nx.Graph:
        """Return an undirected networkx graph with integer node ids."""
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from(self.edges)
        return g

    def save(self, path: Path) -> None:
        d = asdict(self)
        d["edges"] = [list(e) for e in self.edges]
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path: Path) -> "Topology":
        d = json.loads(Path(path).read_text())
        d["edges"] = [tuple(e) for e in d["edges"]]
        if d.get("lonlat") is not None:
            d["lonlat"] = [tuple(x) for x in d["lonlat"]]
        return Topology(**d)


def _canonical_edges(pairs) -> list[tuple[int, int]]:
    return sorted({(min(a, b), max(a, b)) for a, b in pairs if a != b})


def great_circle_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km between two (lon, lat) points."""
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def load_sndlib_topology(path: Path, name: str) -> Topology:
    """Load an SNDlib network file as a Topology (capacity kept only if non-zero)."""
    net = parse_native(path)
    idx = {v: i for i, v in enumerate(net.nodes)}
    cap_by_edge: dict[tuple[int, int], float] = {}
    for s, t, cap, _mods in net.links.values():
        e = (min(idx[s], idx[t]), max(idx[s], idx[t]))
        cap_by_edge[e] = cap_by_edge.get(e, 0.0) + cap  # parallel links add up
    edges = _canonical_edges(cap_by_edge)
    caps = [cap_by_edge[e] for e in edges]
    real_cap = all(c > 0 for c in caps)
    lonlat = [net.coords[v] for v in net.nodes] if len(net.coords) == len(net.nodes) else None
    return Topology(
        name=name, nodes=list(net.nodes), edges=edges, lonlat=lonlat,
        capacity=caps if real_cap else None,
        provenance={"source": "SNDlib", "file": str(path), "unit": net.meta.get("unit"),
                    "capacity": "real (pre_installed_capacity)" if real_cap else "absent in source -> synthetic later",
                    "geography": "real (node coordinates)" if lonlat else "absent"},
    )


def load_zoo_topology(path: Path, name: str) -> Topology:
    """Load a Topology Zoo GraphML file: simple undirected graph, largest connected component."""
    g = nx.Graph(nx.read_graphml(path))  # collapses multi-edges and direction
    g.remove_edges_from(nx.selfloop_edges(g))
    n_raw, m_raw = g.number_of_nodes(), g.number_of_edges()
    cc = max(nx.connected_components(g), key=len)
    g = g.subgraph(cc).copy()
    nodes = sorted(g.nodes(), key=lambda v: (len(v), v))
    idx = {v: i for i, v in enumerate(nodes)}
    edges = _canonical_edges((idx[a], idx[b]) for a, b in g.edges())
    labels = [str(g.nodes[v].get("label", v)) for v in nodes]
    return Topology(
        name=name, nodes=labels, edges=edges, lonlat=None, capacity=None,
        provenance={"source": "Internet Topology Zoo", "file": str(path),
                    "raw_nodes": n_raw, "raw_simple_edges": m_raw,
                    "kept": "largest connected component, multi-edges collapsed, self-loops removed",
                    "capacity": "absent -> synthetic later", "geography": "absent (yEd drawing coords only)"},
    )


def read_as733_snapshot(path: Path) -> nx.Graph:
    """Read one AS-733 snapshot (each undirected edge listed twice) as a simple graph."""
    arr = np.loadtxt(path, dtype=np.int64, comments="#")
    g = nx.Graph()
    g.add_edges_from(map(tuple, arr))
    g.remove_edges_from(nx.selfloop_edges(g))
    return g


def bfs_subgraph(g: nx.Graph, seed: int, n_target: int, max_degree: int | None = None) -> nx.Graph:
    """Deterministic BFS ball around ``seed`` with at most ``n_target`` nodes.

    Neighbours are visited in increasing node-id order. Nodes with degree above
    ``max_degree`` (in ``g``) are skipped as expansion targets except the seed,
    so a single hub cannot fill the whole ball (# DEVIATION: proposal says
    "BFS from a fixed seed set"; the degree cap is added because plain BFS from
    an AS hub returns a star). Returns the largest connected component of the
    induced subgraph.
    """
    if seed not in g:
        return nx.Graph()
    seen, order, frontier = {seed}, [seed], [seed]
    while frontier and len(order) < n_target:
        nxt = []
        for u in frontier:
            for v in sorted(g.neighbors(u)):
                if v in seen or (max_degree is not None and g.degree(v) > max_degree):
                    continue
                seen.add(v); order.append(v); nxt.append(v)
                if len(order) >= n_target:
                    break
            if len(order) >= n_target:
                break
        frontier = nxt
    sub = g.subgraph(order).copy()
    cc = max(nx.connected_components(sub), key=len)
    return sub.subgraph(cc).copy()
