"""Deterministic regeneration of calibrated regimes (the regime library without its files).

The Phase 2 calibration saves every regime under ``results/shift_calibration/<run>/regimes``,
which is gitignored (too large). Every regime is a deterministic function of the calibration
config, the base setting, the topology, the generator, the magnitude and the repetition, so
later phases rebuild the regimes they need from a ``magnitudes.csv`` row instead.
``scripts/calibrate_shifts.py`` uses the same functions, so both paths give identical regimes.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

from few.env.network import AttributeConfig
from few.shifts.bases import as733_regime, base_regime, load_as733_series, tm_window_regime
from few.shifts.regime import Regime
from few.shifts.s1_topology import S1_GENERATORS
from few.shifts.s2_attributes import S2_GENERATORS
from few.shifts.s3_demand import S3_GENERATORS

GENERATORS = {"S1": S1_GENERATORS, "S2": S2_GENERATORS, "S3": S3_GENERATORS}


def crc_key(*parts) -> list[int]:
    """Seed key from arbitrary parts (stable across processes and Python versions)."""
    return [zlib.crc32(str(p).encode()) for p in parts]


def attr_for(setting: dict) -> AttributeConfig:
    """Attribute config of a base setting (``capacity_max``)."""
    c = int(setting["capacity_max"])
    return AttributeConfig(capacity_max=c, capacity_uniform_choices=tuple(sorted({max(1, c // 4), max(1, c // 2), c})))


def setting_base(setting: dict, topo: str, seed: int) -> Regime:
    """Base regime of one training topology under one base setting."""
    return base_regime(topo, attr_for(setting), setting["target_max_util"], seed=seed)


def split_spec(spec: dict) -> tuple[str, dict]:
    """A generator spec has one list-valued knob (the magnitude) and fixed parameters."""
    knob = next(k for k, v in spec.items() if isinstance(v, list))
    return knob, {k: v for k, v in spec.items() if k != knob}


def controlled_regime(base: Regime, stype: str, gname: str, spec: dict, value_index: int, rep: int,
                      seed: int, setting_name: str, topo: str) -> Regime:
    """Apply one generator at one magnitude with the calibration's random key."""
    knob, fixed = split_spec(spec)
    rng = np.random.default_rng(crc_key(seed, setting_name, topo, gname, value_index, rep))
    new = GENERATORS[stype][gname](base, rng=rng, **{knob: spec[knob][value_index], **fixed})
    new.name = f"{new.name}_r{rep}"
    return new


def regime_from_row(row: dict, cal_cfg: dict, base: Regime) -> Regime:
    """Rebuild the controlled regime of a calibration ``magnitudes.csv`` row."""
    if row["kind"] != "controlled":
        raise ValueError(f"only controlled rows can be rebuilt this way, got {row['kind']!r}")
    spec = cal_cfg["generator_sets"]["full"][row["shift"]][row["generator"]]
    knob, _ = split_spec(spec)
    values = np.asarray(spec[knob], dtype=float)
    hits = np.flatnonzero(np.isclose(values, float(row["magnitude_param"])))
    if hits.size != 1:
        raise ValueError(f"magnitude {row['magnitude_param']} not in {spec}")
    new = controlled_regime(base, row["shift"], row["generator"], spec, int(hits[0]), int(row["rep"]),
                            int(cal_cfg["seed"]), row["setting"], row["family"])
    if new.name != row["new"]:
        raise RuntimeError(f"rebuilt regime {new.name!r} does not match the calibration row {row['new']!r}")
    return new


def params_of(row: dict) -> dict:
    """Generator parameters recorded in a calibration row."""
    return json.loads(row["params"]) if isinstance(row.get("params"), str) else {}


__all__ = ["GENERATORS", "attr_for", "controlled_regime", "crc_key", "params_of", "regime_from_row",
           "setting_base", "split_spec", "as733_regime", "load_as733_series", "tm_window_regime"]
