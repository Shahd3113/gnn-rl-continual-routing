"""Descriptive shift measures reported next to M (proposal §5.4, item 2).

All comparisons align regimes by node names, so they are valid when nodes are removed or
added.

* S1: graph edit fraction (nodes and edges: |symmetric difference| / |union|) and the
  Laplacian spectral distance. # DEVIATION: graphs of different sizes have spectra of
  different lengths, so the spectral distance is the 1-Wasserstein distance between the
  eigenvalue distributions of the normalised Laplacians (in [0, 2]) rather than an L2
  distance between sorted eigenvalue vectors.
* S2: 1-Wasserstein distance between per-link capacity distributions (and latency), plus
  the fraction of shared links whose capacity / latency changed (W1 is blind to a
  re-arrangement of the same values).
* S3: total-variation distance between the normalised demand distributions over ordered
  node pairs, and the ratio of total absolute load (scale × total demand).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.stats import wasserstein_distance

from few.shifts.regime import Regime


def edit_fractions(old: Regime, new: Regime) -> dict:
    n0, n1 = set(old.nodes), set(new.nodes)
    e0, e1 = set(old.edge_names()), set(new.edge_names())
    return {"node_edit_fraction": len(n0 ^ n1) / max(1, len(n0 | n1)),
            "edge_edit_fraction": len(e0 ^ e1) / max(1, len(e0 | e1))}


def laplacian_spectrum(r: Regime) -> np.ndarray:
    lap = nx.normalized_laplacian_matrix(r.graph()).toarray()
    return np.linalg.eigvalsh(lap)


def spectral_distance(old: Regime, new: Regime) -> float:
    return float(wasserstein_distance(laplacian_spectrum(old), laplacian_spectrum(new)))


def attribute_distances(old: Regime, new: Regime) -> dict:
    a0 = dict(zip(old.edge_names(), zip(old.capacity, old.latency)))
    a1 = dict(zip(new.edge_names(), zip(new.capacity, new.latency)))
    shared = sorted(set(a0) & set(a1))
    cap_changed = np.mean([a0[k][0] != a1[k][0] for k in shared]) if shared else 0.0
    lat_changed = np.mean([a0[k][1] != a1[k][1] for k in shared]) if shared else 0.0
    return {"capacity_w1": float(wasserstein_distance(old.capacity, new.capacity)),
            "latency_w1": float(wasserstein_distance(old.latency, new.latency)),
            "capacity_changed_fraction": float(cap_changed), "latency_changed_fraction": float(lat_changed)}


def demand_distances(old: Regime, new: Regime) -> dict:
    names = sorted(set(old.nodes) | set(new.nodes))
    idx = {v: i for i, v in enumerate(names)}

    def embed(r: Regime) -> np.ndarray:
        d = np.zeros((len(names), len(names)))
        k = np.array([idx[v] for v in r.nodes])
        d[np.ix_(k, k)] = r.demand
        return d

    p, q = embed(old), embed(new)
    tv = 0.5 * np.abs(p / p.sum() - q / q.sum()).sum()
    load_ratio = (new.demand_scale * new.demand.sum()) / (old.demand_scale * old.demand.sum())
    return {"demand_tv": float(tv), "load_ratio": float(load_ratio)}


def describe_shift(old: Regime, new: Regime) -> dict:
    """All descriptive measures for old → new."""
    out = edit_fractions(old, new)
    out["spectral_w1"] = spectral_distance(old, new)
    out.update(attribute_distances(old, new))
    out.update(demand_distances(old, new))
    return out
