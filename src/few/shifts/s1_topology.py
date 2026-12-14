"""S1 topology shifts: change the action sets N(v) and the transition structure (proposal §5.3).

Generators: remove links, remove nodes, add links, add nodes, SRLG-style correlated link
loss. Each takes a base regime, a fraction and a NumPy generator and returns a new regime.
Attributes of surviving links and demand between surviving nodes are unchanged.

# DEVIATION: the proposal does not say whether removals may disconnect the network. Here
# removals keep the graph connected (an operator's topology change, not a partition), so
# every source–destination pair stays routable. On sparse networks (many bridges) the
# requested fraction may be unreachable; the achieved fraction is recorded in
# ``meta["achieved_fraction"]`` and the magnitude is measured on what was achieved.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from few.data.topology import Topology, great_circle_km
from few.shifts.regime import Regime


# ---------------------------------------------------------------------- helpers
def _rebuild(base: Regime, keep_nodes: list[str], edges: list[tuple[str, str]], attrs: dict,
             demand: np.ndarray, lonlat: dict | None, suffix: str, meta: dict) -> Regime:
    """New regime from node names, edge name pairs and per-edge attributes by name pair."""
    idx = {v: i for i, v in enumerate(keep_nodes)}
    pairs = sorted({tuple(sorted((idx[a], idx[b]))) for a, b in edges})
    names = [tuple(sorted((keep_nodes[a], keep_nodes[b]))) for a, b in pairs]
    cap = np.array([attrs[k][0] for k in names], dtype=np.int64)
    lat = np.array([attrs[k][1] for k in names], dtype=np.int64)
    buf = np.array([attrs[k][2] for k in names], dtype=np.int64)
    topo = Topology(name=f"{base.topo.name}{suffix}", nodes=list(keep_nodes), edges=pairs,
                    lonlat=[tuple(lonlat[v]) for v in keep_nodes] if lonlat else None,
                    provenance=dict(base.topo.provenance))
    r = base.copy(name=f"{base.name}{suffix}", topo=topo, capacity=cap, latency=lat, buffer=buf, demand=demand)
    r.meta.update(meta, parent=base.name)
    return r


def _attr_map(base: Regime) -> dict:
    return {k: (int(c), int(l), int(b)) for k, c, l, b in
            zip(base.edge_names(), base.capacity, base.latency, base.buffer)}


def _lonlat_map(base: Regime) -> dict | None:
    return dict(zip(base.nodes, base.topo.lonlat)) if base.topo.lonlat else None


def _name_graph(base: Regime) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(base.nodes)
    g.add_edges_from(base.edge_names())
    return g


def _new_link_attrs(base: Regime, a: str, b: str, lonlat: dict | None, rng: np.random.Generator,
                    km_per_tick: float = 200.0) -> tuple[int, int, int]:
    """Attributes of a new link: capacity drawn from the base's empirical capacity
    distribution; latency from geography if coordinates exist, else from the base's
    empirical latency distribution; base buffer size."""
    cap = int(rng.choice(base.capacity))
    if lonlat:
        lat = max(1, int(round(great_circle_km(lonlat[a], lonlat[b]) / km_per_tick)))
    else:
        lat = int(rng.choice(base.latency))
    return cap, lat, int(np.median(base.buffer))


def _sub_demand(base: Regime, keep_nodes: list[str]) -> np.ndarray:
    idx = base.node_index()
    k = np.array([idx[v] for v in keep_nodes])
    return base.demand[np.ix_(k, k)].copy()


def _meta(gen: str, frac: float, target: int, achieved: int, total: int, unit: str) -> dict:
    return {"shift": "S1", "generator": gen, "params": {"fraction": frac},
            "target_count": int(target), "achieved_count": int(achieved),
            "achieved_fraction": achieved / max(1, total), "unit": unit}


# ---------------------------------------------------------------------- generators
def remove_links(base: Regime, fraction: float, rng: np.random.Generator) -> Regime:
    """Remove ``fraction`` of the links, chosen at random among non-bridges (stays connected)."""
    g = _name_graph(base)
    target = int(round(fraction * g.number_of_edges()))
    removed = []
    while len(removed) < target:
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        cand = sorted(tuple(sorted(e)) for e in g.edges() if tuple(sorted(e)) not in bridges)
        if not cand:
            break
        e = cand[int(rng.integers(len(cand)))]
        g.remove_edge(*e)
        removed.append(e)
    meta = _meta("remove_links", fraction, target, len(removed), base.topo.m, "links")
    meta["removed"] = removed
    return _rebuild(base, base.nodes, list(g.edges()), _attr_map(base), base.demand.copy(),
                    _lonlat_map(base), f"_rmL{fraction:g}", meta)


def srlg_failure(base: Regime, fraction: float, rng: np.random.Generator, group_size: int = 3) -> Regime:
    """Correlated loss of link groups (shared-risk link groups). Each group is a random link
    plus its ``group_size - 1`` nearest links (by midpoint distance when coordinates exist,
    otherwise links sharing an endpoint). Links are only removed if the graph stays connected."""
    g = _name_graph(base)
    ll = _lonlat_map(base)
    target = int(round(fraction * g.number_of_edges()))
    removed, groups = [], []
    attempts = 0
    while len(removed) < target and attempts < 10 * max(1, target):
        attempts += 1
        edges = sorted(tuple(sorted(e)) for e in g.edges())
        seed_e = edges[int(rng.integers(len(edges)))]
        if ll:
            mid = lambda e: ((ll[e[0]][0] + ll[e[1]][0]) / 2, (ll[e[0]][1] + ll[e[1]][1]) / 2)
            m0 = mid(seed_e)
            near = sorted(edges, key=lambda e: (great_circle_km(m0, mid(e)), e))
        else:
            adj = [e for e in edges if e != seed_e and (set(e) & set(seed_e))]
            rng.shuffle(adj)
            near = [seed_e] + adj
        group = []
        for e in near[:group_size]:
            if len(removed) + len(group) >= target:
                break
            g.remove_edge(*e)
            if nx.is_connected(g):
                group.append(e)
            else:
                g.add_edge(*e)
        if group:
            groups.append(group)
            removed += group
    meta = _meta("srlg_failure", fraction, target, len(removed), base.topo.m, "links")
    meta.update(groups=groups, params={"fraction": fraction, "group_size": group_size})
    return _rebuild(base, base.nodes, list(g.edges()), _attr_map(base), base.demand.copy(),
                    _lonlat_map(base), f"_srlg{fraction:g}", meta)


def remove_nodes(base: Regime, fraction: float, rng: np.random.Generator) -> Regime:
    """Remove ``fraction`` of the nodes (with their links), chosen among non-articulation
    points so the rest stays connected. Demand to and from removed nodes disappears."""
    g = _name_graph(base)
    target = int(round(fraction * g.number_of_nodes()))
    removed = []
    while len(removed) < target and g.number_of_nodes() > 3:
        art = set(nx.articulation_points(g))
        cand = sorted(v for v in g.nodes() if v not in art)
        if not cand:
            break
        v = cand[int(rng.integers(len(cand)))]
        g.remove_node(v)
        removed.append(v)
    keep = [v for v in base.nodes if v in g]
    meta = _meta("remove_nodes", fraction, target, len(removed), base.topo.n, "nodes")
    meta["removed"] = removed
    return _rebuild(base, keep, list(g.edges()), _attr_map(base), _sub_demand(base, keep),
                    _lonlat_map(base), f"_rmN{fraction:g}", meta)


def add_links(base: Regime, fraction: float, rng: np.random.Generator) -> Regime:
    """Add ``fraction`` × |E| new links between non-adjacent nodes two hops apart (shortcuts
    an operator would plausibly build); falls back to three hops if needed."""
    g = _name_graph(base)
    target = int(round(fraction * g.number_of_edges()))
    ll = _lonlat_map(base)
    attrs = _attr_map(base)
    hops = dict(nx.all_pairs_shortest_path_length(g, cutoff=3))
    added = []
    for h in (2, 3):
        cand = sorted({tuple(sorted((a, b))) for a in g for b, d in hops[a].items() if d == h})
        order = rng.permutation(len(cand))
        for i in order:
            if len(added) >= target:
                break
            a, b = cand[i]
            if g.has_edge(a, b):
                continue
            g.add_edge(a, b)
            attrs[(a, b)] = _new_link_attrs(base, a, b, ll, rng)
            added.append((a, b))
    meta = _meta("add_links", fraction, target, len(added), base.topo.m, "links")
    meta["added"] = added
    return _rebuild(base, base.nodes, list(g.edges()), attrs, base.demand.copy(), ll,
                    f"_addL{fraction:g}", meta)


def add_nodes(base: Regime, fraction: float, rng: np.random.Generator) -> Regime:
    """Add ``fraction`` × |V| new nodes. Each attaches to a random existing node u and one of
    u's neighbours w (a new site between two connected sites). Its demand row and column
    are the mean row and column of the base demand (an average-sized gravity mass)."""
    g = _name_graph(base)
    target = max(1, int(round(fraction * g.number_of_nodes())))
    ll = _lonlat_map(base)
    attrs = _attr_map(base)
    nodes = list(base.nodes)
    new = []
    for i in range(target):
        u = nodes[int(rng.integers(len(base.nodes)))]
        nb = sorted(g.neighbors(u))
        w = nb[int(rng.integers(len(nb)))]
        v = f"new{i}"
        if ll is not None:
            ll[v] = ((ll[u][0] + ll[w][0]) / 2, (ll[u][1] + ll[w][1]) / 2)
        g.add_edge(u, v)
        g.add_edge(w, v)
        attrs[tuple(sorted((u, v)))] = _new_link_attrs(base, u, v, ll, rng)
        attrs[tuple(sorted((w, v)))] = _new_link_attrs(base, w, v, ll, rng)
        nodes.append(v)
        new.append([v, u, w])
    n0, n1 = base.topo.n, len(nodes)
    d = np.zeros((n1, n1))
    d[:n0, :n0] = base.demand
    d[n0:, :n0] = base.demand.mean(axis=0)
    d[:n0, n0:] = base.demand.mean(axis=1)[:, None]
    d[n0:, n0:] = base.demand.mean()
    np.fill_diagonal(d, 0.0)
    meta = _meta("add_nodes", fraction, target, len(new), base.topo.n, "nodes")
    meta["added"] = new
    return _rebuild(base, nodes, list(g.edges()), attrs, d, ll, f"_addN{fraction:g}", meta)


S1_GENERATORS = {"remove_links": remove_links, "remove_nodes": remove_nodes, "add_links": add_links,
                 "add_nodes": add_nodes, "srlg_failure": srlg_failure}
