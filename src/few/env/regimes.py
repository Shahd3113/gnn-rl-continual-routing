"""Build a base regime (topology + attributes + demand) from processed data."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from few.data.topology import Topology
from few.env.network import AttributeConfig, NetworkInstance, build_instance

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
REAL_TM = {"abilene", "geant", "germany50"}


def gravity_demand(topo: Topology, rng: np.random.Generator) -> np.ndarray:
    """Synthetic gravity-model demand: D_sd proportional to m_s * m_d with lognormal masses.

    # DEVIATION (pending): proposal §5.1 asks for gravity models *calibrated on
    # Abilene/GEANT statistics*. Calibration belongs to the shift generators (Phase 2);
    # here the masses are lognormal(0, 1) and labelled synthetic.
    """
    mass = rng.lognormal(0.0, 1.0, size=topo.n)
    d = np.outer(mass, mass)
    np.fill_diagonal(d, 0.0)
    return d


def base_demand(name: str, topo: Topology, split: str, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Mean demand over the valid matrices of a chronological split (real TM), else gravity."""
    if name in REAL_TM:
        z = np.load(PROCESSED / "traffic" / f"{name}_tm.npz")
        idx = z[f"{split}_idx"]
        idx = idx[z["valid"][idx]]
        return z["tm"][idx].mean(axis=0).astype(float), f"real TM, mean over {len(idx)} valid {split} matrices"
    return gravity_demand(topo, rng), "synthetic gravity model (lognormal masses)"


def load_regime(name: str, attr: AttributeConfig | None = None, split: str = "train",
                seed: int = 0) -> NetworkInstance:
    """Base regime for a processed topology name (e.g. ``"abilene"``, ``"gtsce"``)."""
    topo = Topology.load(PROCESSED / "topologies" / f"{name}.json")
    rng = np.random.default_rng(seed)
    demand, dprov = base_demand(name, topo, split, rng)
    inst = build_instance(topo, demand, attr or AttributeConfig(), rng)
    inst.provenance["demand"] = dprov
    return inst
