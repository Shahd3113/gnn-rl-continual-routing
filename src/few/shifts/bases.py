"""Base regimes for every data source, and gravity-model calibration (proposal §5.1).

* Abilene / GÉANT / Germany50: real topology; demand = mean of the valid traffic matrices
  of the *training* split (or of a time window, for natural demand shift).
* Topology Zoo networks: gravity-model demand with lognormal node masses whose spread
  is calibrated on the Abilene and GÉANT training splits.
* AS-733 subgraphs: one regime per daily snapshot. Attributes and gravity masses are
  derived from a hash of the edge / node name, so a link or AS keeps the same capacity,
  latency and mass on every day it exists. Day-to-day changes are therefore pure
  topology change (S1), not attribute or demand noise.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from few.data.topology import Topology
from few.env.network import AttributeConfig, calibrate_scale, instance_from_arrays
from few.shifts.regime import Regime, make_base_regime, regime_from_instance

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
GRAVITY_CALIBRATION = ROOT / "configs" / "shifts" / "gravity_calibration.json"
REAL_TM = ("abilene", "geant", "germany50")
CALIBRATION_SOURCES = ("abilene", "geant")


# ---------------------------------------------------------------------- traffic matrices
def load_tm(name: str) -> dict:
    """Arrays of a processed traffic-matrix file (tm, timestamps, valid, split indices)."""
    z = np.load(PROCESSED / "traffic" / f"{name}_tm.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def mean_tm(name: str, idx: np.ndarray) -> np.ndarray:
    """Mean of the *valid* matrices among indices ``idx``."""
    z = load_tm(name)
    idx = np.asarray(idx)
    idx = idx[z["valid"][idx]]
    if idx.size == 0:
        raise ValueError(f"no valid traffic matrices in the requested range for {name}")
    return z["tm"][idx].mean(axis=0).astype(float)


def node_masses(d: np.ndarray) -> np.ndarray:
    """Gravity masses estimated from a demand matrix: mean of out- and in-traffic per node."""
    return 0.5 * (d.sum(axis=1) + d.sum(axis=0))


# ---------------------------------------------------------------------- gravity calibration
def calibrate_gravity(sources=CALIBRATION_SOURCES, split: str = "train") -> dict:
    """Fit the lognormal spread of gravity masses on real training-split traffic.

    For each source, masses come from the mean training matrix; sigma is the standard
    deviation of log mass (masses normalised to mean 1). The calibrated sigma is the mean
    over sources. Also reports how well a pure gravity model explains each mean matrix
    (Pearson correlation of log D_sd with log m_s m_d over non-zero entries).
    """
    per = {}
    for name in sources:
        z = load_tm(name)
        d = mean_tm(name, z[f"{split}_idx"])
        np.fill_diagonal(d, 0.0)
        m = node_masses(d)
        m = m[m > 0] / m[m > 0].mean()
        full_m = node_masses(d)
        nz = (d > 0) & (full_m[:, None] > 0) & (full_m[None, :] > 0)
        fit = np.corrcoef(np.log(d[nz]), np.log(np.outer(full_m, full_m)[nz]))[0, 1]
        per[name] = {"sigma_log_mass": float(np.log(m).std()), "nodes": int(m.size),
                     "gravity_log_corr": float(fit), "matrices_used": int(z["valid"][z[f"{split}_idx"]].sum())}
    sigma = float(np.mean([v["sigma_log_mass"] for v in per.values()]))
    return {"sigma_log_mass": sigma, "split": split, "sources": per,
            "note": "masses ~ lognormal(0, sigma); fitted on training splits only"}


def gravity_sigma(default: float = 1.0) -> float:
    """Calibrated sigma if ``configs/shifts/gravity_calibration.json`` exists, else ``default``."""
    if GRAVITY_CALIBRATION.exists():
        return float(json.loads(GRAVITY_CALIBRATION.read_text())["sigma_log_mass"])
    return default


def gravity_from_masses(mass: np.ndarray) -> np.ndarray:
    d = np.outer(mass, mass)
    np.fill_diagonal(d, 0.0)
    return d


# ---------------------------------------------------------------------- base regimes
def base_regime(name: str, attr: AttributeConfig, target_max_util: float, seed: int = 0,
                split: str = "train") -> Regime:
    """Base regime of a processed topology (``abilene``, ``geant``, ``germany50`` or a Zoo name)."""
    topo = Topology.load(PROCESSED / "topologies" / f"{name}.json")
    if name in REAL_TM:
        z = load_tm(name)
        demand = mean_tm(name, z[f"{split}_idx"])
        dprov = f"real TM, mean over the valid {split}-split matrices"
    else:
        sigma = gravity_sigma()
        mass = np.random.default_rng([seed, 7]).lognormal(0.0, sigma, size=topo.n)
        demand = gravity_from_masses(mass)
        dprov = f"synthetic gravity model, lognormal(0, {sigma:.3f}) masses (calibrated sigma)"
    return make_base_regime(topo, demand, attr, target_max_util, seed, family=name,
                            meta={"demand": dprov, "source": name})


def tm_window_regime(base: Regime, name: str, start: int, width: int) -> Regime:
    """Natural demand regime (S3): mean of valid TMs in [start, start + width) of the series."""
    z = load_tm(name)
    idx = np.arange(start, min(start + width, z["tm"].shape[0]))
    d = mean_tm(name, idx)
    ts = z["timestamps"]
    r = base.copy(name=f"{base.family}_tm{start}w{width}", demand=d)
    r.meta.update(shift="S3", generator="tm_window", params={"start": int(start), "width": int(width)},
                  window=[str(ts[idx[0]]), str(ts[idx[-1]])], parent=base.name)
    return r


# ---------------------------------------------------------------------- AS-733
def _stable_rng(*keys) -> np.random.Generator:
    """RNG seeded from strings/ints, identical across runs and processes."""
    words = [zlib.crc32(str(k).encode()) for k in keys]
    return np.random.default_rng(words)


def load_as733_series(series_seed: int) -> dict:
    z = np.load(PROCESSED / "as733" / f"as733_seed{series_seed}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def as733_topology(series: dict, day: int, series_seed: int) -> Topology:
    """Topology of one AS-733 subgraph snapshot; node names are AS numbers."""
    e = series["edges"][series["offsets"][day]:series["offsets"][day + 1]]
    names = sorted({int(x) for x in e.ravel()})
    idx = {v: i for i, v in enumerate(names)}
    edges = sorted({(min(idx[int(a)], idx[int(b)]), max(idx[int(a)], idx[int(b)])) for a, b in e})
    return Topology(name=f"as733s{series_seed}_d{day}", nodes=[str(v) for v in names], edges=edges,
                    provenance={"source": "SNAP AS-733 (BFS subgraph)", "date": str(series["dates"][day])})


def as733_regime(series_seed: int, day: int, attr: AttributeConfig, family_seed: int = 0,
                 demand_scale: float | None = None, target_max_util: float = 0.6,
                 series: dict | None = None) -> Regime:
    """Regime for one AS-733 day with name-stable attributes and masses.

    If ``demand_scale`` is None it is calibrated on this snapshot (use that for the
    family's base day and pass the same scale to later days).
    """
    series = series or load_as733_series(series_seed)
    topo = as733_topology(series, day, series_seed)
    choices = np.asarray(attr.capacity_uniform_choices)
    lo, hi = attr.latency_uniform_range
    cap, lat = [], []
    for a, b in topo.edges:
        key = tuple(sorted((topo.nodes[a], topo.nodes[b])))
        r = _stable_rng("edge", family_seed, *key)
        cap.append(int(r.choice(choices)))
        lat.append(int(r.integers(lo, hi + 1)))
    sigma = gravity_sigma()
    mass = np.array([_stable_rng("mass", family_seed, v).lognormal(0.0, sigma) for v in topo.nodes])
    demand = gravity_from_masses(mass)
    buf = np.full(topo.m, attr.buffer_packets, dtype=np.int64)
    prov = {"capacity": f"synthetic uniform over {tuple(attr.capacity_uniform_choices)}, stable per AS pair",
            "latency": f"synthetic uniform integer ticks in [{lo}, {hi}], stable per AS pair",
            "demand": f"synthetic gravity, lognormal(0, {sigma:.3f}) masses stable per AS"}
    inst = instance_from_arrays(topo.name, topo.nodes, topo.edges, cap, lat, buf, demand, prov)
    if demand_scale is None:
        demand_scale = calibrate_scale(inst, np.ones(inst.num_arcs, dtype=bool), target_max_util)
    fam = f"as733s{series_seed}"
    return regime_from_instance(inst, topo, fam, demand_scale,
                                {"shift": "none", "source": "as733", "series_seed": series_seed, "day": int(day),
                                 "date": str(series["dates"][day]), "base_target_max_util": target_max_util})
