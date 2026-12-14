"""A regime = (topology, link attributes, demand, absolute load). Proposal §5.

Regimes are aligned by node *names*, never by index: a shift may remove or add nodes,
so index i in one regime need not be the same router as index i in another.

Link attributes are stored per undirected edge, demand per ordered node pair. The
demand scale (packets/tick per demand unit) is fixed when the base regime is built and
inherited by every shifted regime, so a shift changes utilisation instead of being
re-normalised away. Only an explicit load shift (S3 load level) changes the scale.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from few.data.topology import Topology
from few.env.network import (AttributeConfig, NetworkInstance, build_instance, calibrate_scale,
                             feature_norms, instance_from_arrays)


@dataclass
class Regime:
    """One network regime. ``capacity``/``latency``/``buffer`` are per edge of ``topo``."""

    name: str
    topo: Topology
    capacity: np.ndarray        # [m] int packets/tick
    latency: np.ndarray         # [m] int ticks
    buffer: np.ndarray          # [m] int packets
    demand: np.ndarray          # [n, n] relative demand
    demand_scale: float         # packets/tick per demand unit
    family: str                 # base regime this one derives from (fixes normalisers)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def nodes(self) -> list[str]:
        return list(self.topo.nodes)

    def node_index(self) -> dict[str, int]:
        return {v: i for i, v in enumerate(self.topo.nodes)}

    def edge_names(self) -> list[tuple[str, str]]:
        """Each edge as a sorted pair of node names (comparable across regimes)."""
        nd = self.topo.nodes
        return [tuple(sorted((nd[a], nd[b]))) for a, b in self.topo.edges]

    def graph(self) -> nx.Graph:
        return self.topo.to_networkx()

    def to_instance(self) -> NetworkInstance:
        prov = dict(self.topo.provenance)
        prov.update({"regime": self.name, "family": self.family})
        return instance_from_arrays(self.name, self.nodes, self.topo.edges, self.capacity, self.latency,
                                    self.buffer, self.demand, prov, demand_scale=self.demand_scale)

    def copy(self, name: str | None = None, **changes) -> "Regime":
        """Shallow-safe copy (arrays copied) with optional field replacements."""
        d = dict(name=name or self.name, topo=self.topo, capacity=self.capacity.copy(),
                 latency=self.latency.copy(), buffer=self.buffer.copy(), demand=self.demand.copy(),
                 demand_scale=self.demand_scale, family=self.family, meta=dict(self.meta))
        d.update(changes)
        return Regime(**d)

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        """Write ``<path>.npz`` (arrays) and ``<path>.json`` (topology, metadata).

        The suffixes are appended, not substituted: regime names contain dots (``_rmL0.05``).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_with(path, ".npz"), capacity=self.capacity, latency=self.latency,
                            buffer=self.buffer, demand=self.demand.astype(np.float64))
        t = self.topo
        meta = {"name": self.name, "family": self.family, "demand_scale": self.demand_scale, "meta": self.meta,
                "topo": {"name": t.name, "nodes": t.nodes, "edges": [list(e) for e in t.edges],
                         "lonlat": t.lonlat, "capacity": t.capacity, "provenance": t.provenance}}
        _with(path, ".json").write_text(json.dumps(meta, indent=1, default=_json_default))

    @staticmethod
    def load(path: Path) -> "Regime":
        path = Path(path)
        meta = json.loads(_with(path, ".json").read_text())
        z = np.load(_with(path, ".npz"))
        td = meta["topo"]
        topo = Topology(name=td["name"], nodes=td["nodes"], edges=[tuple(e) for e in td["edges"]],
                        lonlat=[tuple(x) for x in td["lonlat"]] if td.get("lonlat") else None,
                        capacity=td.get("capacity"), provenance=td.get("provenance", {}))
        return Regime(name=meta["name"], topo=topo, capacity=z["capacity"], latency=z["latency"],
                      buffer=z["buffer"], demand=z["demand"], demand_scale=meta["demand_scale"],
                      family=meta["family"], meta=meta["meta"])


def _with(path: Path, suffix: str) -> Path:
    return path.parent / (path.name + suffix)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def regime_from_instance(inst: NetworkInstance, topo: Topology, family: str, demand_scale: float,
                         meta: dict | None = None) -> Regime:
    """Wrap a built instance (arc k < m is edge k) as a Regime."""
    m = topo.m
    return Regime(name=inst.name, topo=topo, capacity=inst.capacity[:m].copy(), latency=inst.latency[:m].copy(),
                  buffer=inst.buffer[:m].copy(), demand=inst.demand.copy(), demand_scale=float(demand_scale),
                  family=family, meta=dict(meta or {}, provenance=inst.provenance))


def make_base_regime(topo: Topology, demand: np.ndarray, attr: AttributeConfig, target_max_util: float,
                     seed: int, family: str | None = None, meta: dict | None = None) -> Regime:
    """Build a base regime and fix its absolute load so the busiest link sits at
    ``target_max_util`` on the intact network."""
    rng = np.random.default_rng(seed)
    inst = build_instance(topo, demand, attr, rng)
    scale = calibrate_scale(inst, np.ones(inst.num_arcs, dtype=bool), target_max_util)
    fam = family or topo.name
    m = {"shift": "none", "base_target_max_util": target_max_util, "attr_seed": seed,
         "capacity_max": attr.capacity_max}
    m.update(meta or {})
    return regime_from_instance(inst, topo, fam, scale, m)


def family_norms(base: Regime, headroom: float = 2.0) -> dict:
    """Fixed observation/reward normalisers for every regime of a family.

    Capacity and latency get ``headroom`` so that an S2 upgrade or a slower link still
    maps below 1 (features are clipped at 1 otherwise). Degree uses the base maximum with
    the same headroom (S1 link additions). The hop normaliser is that of the base regime
    under the headroom-scaled latency, so the reward weight on per-hop latency is identical
    across all regimes of the family.
    """
    n = feature_norms(base.to_instance())
    lat = n["latency"] * headroom
    return {"capacity": n["capacity"] * headroom, "latency": lat, "degree": n["degree"] * headroom,
            "hop": n["hop"] - n["latency"] + lat}
