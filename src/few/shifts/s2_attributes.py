"""S2 link-attribute shifts: same topology, different service rates and delays (proposal §5.3).

Generators (each changes a ``fraction`` of the links):
* ``capacity_redraw``: new capacities drawn from another distribution (uniform or heavy-tailed).
* ``capacity_degree``: the existing capacities are re-arranged so that they correlate
  (``corr``) or anti-correlate (``anti``) with the endpoints' degrees. The capacity
  *distribution* is unchanged; only which link gets which capacity changes.
* ``latency_rescale``: latencies multiplied by a factor (a latency-range change).
* ``capacity_upgrade``: the most utilised links (under the regime's own background load)
  get ``factor`` × capacity. A simulated operator upgrade (proposal "natural source").
"""
from __future__ import annotations

import numpy as np

from few.env.network import arrival_rates
from few.shifts.regime import Regime

# Capacity distributions, as multiples of the family's capacity_max.
CAPACITY_DISTS = {
    "uniform": ((0.25, 0.5, 1.0), (1 / 3, 1 / 3, 1 / 3)),
    "heavy": ((0.125, 0.25, 0.5, 1.0), (0.4, 0.3, 0.2, 0.1)),
}


def _pick(base: Regime, fraction: float, rng: np.random.Generator) -> np.ndarray:
    m = base.topo.m
    k = int(round(fraction * m))
    return np.sort(rng.choice(m, size=k, replace=False)) if k else np.zeros(0, dtype=np.int64)


def _out(base: Regime, suffix: str, gen: str, params: dict, changed: np.ndarray, **arrays) -> Regime:
    r = base.copy(name=f"{base.name}{suffix}", **arrays)
    r.meta.update(shift="S2", generator=gen, params=params, parent=base.name,
                  achieved_fraction=float(len(changed) / max(1, base.topo.m)), changed_edges=changed.tolist())
    return r


def capacity_redraw(base: Regime, fraction: float, rng: np.random.Generator, dist: str = "heavy",
                    capacity_max: int | None = None) -> Regime:
    """Redraw the capacity of ``fraction`` of the links from ``dist``."""
    cmax = capacity_max or int(base.meta.get("capacity_max", base.capacity.max()))
    mult, p = CAPACITY_DISTS[dist]
    values = np.maximum(1, np.round(np.asarray(mult) * cmax)).astype(np.int64)
    idx = _pick(base, fraction, rng)
    cap = base.capacity.copy()
    cap[idx] = rng.choice(values, size=idx.size, p=p)
    return _out(base, f"_cap{dist}{fraction:g}", "capacity_redraw", {"fraction": fraction, "dist": dist},
                idx, capacity=cap)


def capacity_degree(base: Regime, fraction: float, rng: np.random.Generator, mode: str = "anti") -> Regime:
    """Re-assign the capacities of ``fraction`` of the links by endpoint degree."""
    idx = _pick(base, fraction, rng)
    deg = np.bincount(np.asarray(base.topo.edges).ravel(), minlength=base.topo.n)
    e = np.asarray(base.topo.edges)
    score = deg[e[idx, 0]] + deg[e[idx, 1]] + rng.random(idx.size) * 1e-3   # random tie-break
    vals = np.sort(base.capacity[idx])
    order = np.argsort(score)                       # low degree first
    cap = base.capacity.copy()
    cap[idx[order]] = vals if mode == "corr" else vals[::-1]
    return _out(base, f"_capdeg{mode}{fraction:g}", "capacity_degree", {"fraction": fraction, "mode": mode},
                idx, capacity=cap)


def latency_rescale(base: Regime, fraction: float, rng: np.random.Generator, factor: float = 2.0) -> Regime:
    """Multiply the latency of ``fraction`` of the links by ``factor`` (rounded, ≥ 1 tick)."""
    idx = _pick(base, fraction, rng)
    lat = base.latency.copy()
    lat[idx] = np.maximum(1, np.round(lat[idx] * factor)).astype(np.int64)
    return _out(base, f"_lat{factor:g}x{fraction:g}", "latency_rescale", {"fraction": fraction, "factor": factor},
                idx, latency=lat)


def capacity_upgrade(base: Regime, fraction: float, rng: np.random.Generator, factor: float = 2.0) -> Regime:
    """Multiply the capacity of the ``fraction`` most utilised links (both directions' max
    utilisation under the regime's background load) by ``factor``. ``rng`` breaks ties."""
    inst = base.to_instance()
    lam, _ = arrival_rates(inst, np.ones(inst.num_arcs, dtype=bool), 0.0)
    m = base.topo.m
    util = np.maximum(lam[:m] / inst.capacity[:m], lam[m:] / inst.capacity[m:]) + rng.random(m) * 1e-9
    k = int(round(fraction * m))
    idx = np.sort(np.argsort(-util)[:k])
    cap = base.capacity.copy()
    cap[idx] = np.maximum(1, np.round(cap[idx] * factor)).astype(np.int64)
    return _out(base, f"_upg{factor:g}x{fraction:g}", "capacity_upgrade", {"fraction": fraction, "factor": factor},
                idx, capacity=cap)


S2_GENERATORS = {"capacity_redraw": capacity_redraw, "capacity_degree": capacity_degree,
                 "latency_rescale": latency_rescale, "capacity_upgrade": capacity_upgrade}
