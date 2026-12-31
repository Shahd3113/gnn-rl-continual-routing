"""S3 demand shifts: change which s–d pairs start episodes and how congested links are.
The reward function is unchanged (proposal §5.3).

Generators:
* ``mass_reassignment``: the gravity masses of ``fraction`` of the nodes are permuted
  among themselves (traffic moves between sites; total volume unchanged).
* ``hotspot``: demand to and from one region (a node and its neighbours) is multiplied by
  ``factor``; the total volume is renormalised to the base total, so a hotspot changes the
  *pattern*, not the overall load.
* ``load_level``: the absolute load is multiplied by ``factor`` (pattern unchanged).
* Natural demand shift (real traffic-matrix windows) lives in ``few.shifts.bases.tm_window_regime``.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from few.shifts.bases import node_masses
from few.shifts.regime import Regime


def _out(base: Regime, suffix: str, gen: str, params: dict, **changes) -> Regime:
    r = base.copy(name=f"{base.name}{suffix}", **changes)
    r.meta.update(shift="S3", generator=gen, params=params, parent=base.name)
    return r


def mass_reassignment(base: Regime, fraction: float, rng: np.random.Generator) -> Regime:
    """Permute the gravity masses of ``fraction`` of the nodes (at least two).

    The demand is rescaled entry-wise by the ratio of new to old masses of its endpoints,
    which keeps any non-gravity structure of a real matrix, then renormalised to the base total.
    """
    n = base.topo.n
    k = max(2, int(round(fraction * n)))
    m = node_masses(base.demand)
    m = np.where(m > 0, m, m[m > 0].min())
    nodes = rng.choice(n, size=k, replace=False)
    perm = nodes[np.roll(np.arange(k), 1)]          # cyclic shift: every chosen node changes
    new_m = m.copy()
    new_m[nodes] = m[perm]
    r = new_m / m
    d = base.demand * r[:, None] * r[None, :]
    d *= base.demand.sum() / d.sum()
    r = _out(base, f"_mass{fraction:g}", "mass_reassignment", {"fraction": fraction}, demand=d)
    r.meta["nodes"] = [base.nodes[i] for i in nodes]
    return r


def hotspot(base: Regime, factor: float, rng: np.random.Generator, radius: int = 1,
            center: int | None = None) -> Regime:
    """Multiply demand to/from a region (``center`` and nodes within ``radius`` hops) by ``factor``."""
    g = base.graph()
    c = int(rng.integers(base.topo.n)) if center is None else int(center)
    region = sorted(nx.single_source_shortest_path_length(g, c, cutoff=radius))
    in_region = np.zeros(base.topo.n, dtype=bool)
    in_region[region] = True
    touches = in_region[:, None] | in_region[None, :]     # pairs with an endpoint in the region
    d = np.where(touches, base.demand * factor, base.demand)
    d *= base.demand.sum() / d.sum()
    r = _out(base, f"_hot{factor:g}c{c}", "hotspot", {"factor": factor, "radius": radius, "center": c}, demand=d)
    r.meta["region"] = [base.nodes[i] for i in region]
    return r


def load_level(base: Regime, factor: float, rng: np.random.Generator | None = None) -> Regime:
    """Multiply the absolute background load by ``factor``."""
    return _out(base, f"_load{factor:g}", "load_level", {"factor": factor},
                demand_scale=base.demand_scale * factor)


S3_GENERATORS = {"mass_reassignment": mass_reassignment, "hotspot": hotspot, "load_level": load_level}
