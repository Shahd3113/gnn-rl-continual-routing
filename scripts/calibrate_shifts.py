"""Phase 2: generate shifted regimes and calibrate the stale-routing magnitude M.

For every base setting (capacity scale × load) and training topology, every shift
generator is applied at each configured magnitude with several generator seeds. For each
resulting regime the script measures M (local-repair and drop variants, proposal §5.4)
and the descriptive measures, and saves the regime itself (the regime library). Natural
shifts are measured too: real traffic-matrix windows (S3) and AS-733 snapshots (S1).
Magnitude bins (small / medium / large) are set per base setting from the pooled M of the
controlled shifts.

Usage:
    python scripts/calibrate_shifts.py --variant smoke
    python scripts/calibrate_shifts.py                 # full grid (about 30–60 min on 4 cores)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from few.env.network import AttributeConfig
from few.env.routing_env import EnvConfig
from few.eval.harness import eval_seeds
from few.shifts import bases
from few.shifts.bases import as733_regime, base_regime, load_as733_series, load_tm, tm_window_regime
from few.shifts.descriptive import describe_shift
from few.shifts.regime import Regime, family_norms
from few.shifts.s1_topology import S1_GENERATORS
from few.shifts.s2_attributes import S2_GENERATORS
from few.shifts.s3_demand import S3_GENERATORS
from few.shifts.stale_routing import FrozenTable, stale_routing_magnitude
from few.utils.runlog import finish_run, load_config, make_run_dir, set_seeds

GENERATORS = {"S1": S1_GENERATORS, "S2": S2_GENERATORS, "S3": S3_GENERATORS}


def _key(*parts) -> list[int]:
    return [zlib.crc32(str(p).encode()) for p in parts]


def attr_for(setting: dict) -> AttributeConfig:
    c = int(setting["capacity_max"])
    return AttributeConfig(capacity_max=c, capacity_uniform_choices=tuple(sorted({max(1, c // 4), max(1, c // 2), c})))


def _row(setting, family, old: Regime, new: Regime, kind: str, extra: dict, mag: dict, t0: float) -> dict:
    meta = new.meta
    row = {"setting": setting["name"], "family": family, "kind": kind, "shift": meta.get("shift", "none"),
           "generator": meta.get("generator", "none"), "params": json.dumps(meta.get("params", {}), sort_keys=True),
           "old": old.name, "new": new.name, "n_old": old.topo.n, "n_new": new.topo.n,
           "m_old": old.topo.m, "m_new": new.topo.m,
           "achieved_fraction": meta.get("achieved_fraction", np.nan)}
    row.update(extra)
    row.update(mag)
    row.update(describe_shift(old, new))
    row["seconds"] = round(time.time() - t0, 2)
    return row


def _measure(old, new, seeds, cfg, table):
    return stale_routing_magnitude(old, new, seeds, cfg, table=table)


# ---------------------------------------------------------------------- tasks
def task_controlled(args) -> list[dict]:
    cfg, setting, topo, out_dir = args
    seed = int(cfg["seed"])
    base = base_regime(topo, attr_for(setting), setting["target_max_util"], seed=seed)
    base.save(out_dir / setting["name"] / topo / "base")
    ecfg = EnvConfig(norms=family_norms(base))
    seeds = eval_seeds(cfg["episodes"], block=cfg["eval_block"])
    table = FrozenTable.build(base, seed=seed)
    rows = []
    t0 = time.time()
    rows.append(_row(setting, topo, base, base, "control", {"rep": 0},
                     _measure(base, base, seeds, ecfg, table), t0))
    gens = cfg["generator_sets"][cfg["generator_set"]]
    for stype, specs in gens.items():
        for gname, spec in specs.items():
            knob = next(k for k, v in spec.items() if isinstance(v, list))
            fixed = {k: v for k, v in spec.items() if k != knob}
            for pi, val in enumerate(spec[knob]):
                for rep in range(int(cfg["reps"])):
                    t0 = time.time()
                    rng = np.random.default_rng(_key(seed, setting["name"], topo, gname, pi, rep))
                    new = GENERATORS[stype][gname](base, rng=rng, **{knob: val, **fixed})
                    new.name = f"{new.name}_r{rep}"
                    new.save(out_dir / setting["name"] / topo / new.name)
                    rows.append(_row(setting, topo, base, new, "controlled", {"rep": rep, "magnitude_param": val},
                                     _measure(base, new, seeds, ecfg, table), t0))
    return rows


def _window_indices(ts: np.ndarray, t0: np.datetime64, hours: float) -> np.ndarray:
    lo = np.searchsorted(ts, t0)
    hi = np.searchsorted(ts, t0 + np.timedelta64(int(hours * 60), "m"))
    return np.arange(lo, hi)


def task_tm_windows(args) -> list[dict]:
    cfg, setting, topo, out_dir = args
    nat = cfg["natural"]["tm_windows"]
    seed = int(cfg["seed"])
    base = base_regime(topo, attr_for(setting), setting["target_max_util"], seed=seed)
    ecfg = EnvConfig(norms=family_norms(base))
    seeds = eval_seeds(cfg["episodes"], block=cfg["eval_block"])
    z = load_tm(topo)
    ts = z["timestamps"].astype("datetime64[m]")
    train = z["train_idx"]
    t_lo, t_hi = ts[train[0]], ts[train[-1]]
    span = np.timedelta64(int((max(nat["delta_hours"]) + nat["width_hours"]) * 60), "m")
    refs = np.linspace(0, 1, nat["references"] + 2)[1:-1]
    rows = []
    for ri, frac in enumerate(refs):
        r0 = t_lo + ((t_hi - span - t_lo) * frac).astype("timedelta64[m]")
        w_old = _window_indices(ts, r0, nat["width_hours"])
        try:
            old = tm_window_regime(base, topo, int(w_old[0]), len(w_old))
        except (ValueError, IndexError) as e:
            rows.append({"setting": setting["name"], "family": topo, "kind": "natural_tm", "skipped": str(e)})
            continue
        old.save(out_dir / setting["name"] / topo / old.name)
        table = FrozenTable.build(old, seed=seed)
        for dh in nat["delta_hours"]:
            t0 = time.time()
            w_new = _window_indices(ts, r0 + np.timedelta64(int(dh * 60), "m"), nat["width_hours"])
            if w_new.size == 0 or w_new[-1] > train[-1]:
                continue
            try:
                new = tm_window_regime(base, topo, int(w_new[0]), len(w_new))
            except ValueError as e:
                rows.append({"setting": setting["name"], "family": topo, "kind": "natural_tm", "skipped": str(e)})
                continue
            new.save(out_dir / setting["name"] / topo / new.name)
            rows.append(_row(setting, topo, old, new, "natural_tm",
                             {"rep": ri, "magnitude_param": dh, "window_old": old.meta["window"][0],
                              "window_new": new.meta["window"][0]},
                             _measure(old, new, seeds, ecfg, table), t0))
    return rows


def task_as733(args) -> list[dict]:
    cfg, setting, series_seed, out_dir = args
    nat = cfg["natural"]["as733"]
    seed = int(cfg["seed"])
    attr = attr_for(setting)
    series = load_as733_series(series_seed)
    train = series["train_idx"]
    valid = series["valid"]
    max_d = max(nat["delta_days"])
    starts = [d for d in train if valid[d] and d + max_d <= train[-1]]
    picks = [starts[int(i)] for i in np.linspace(0, len(starts) - 1, nat["references"]).round()]
    fam_base = as733_regime(series_seed, picks[0], attr, family_seed=seed,
                            target_max_util=setting["target_max_util"], series=series)
    scale = fam_base.demand_scale
    ecfg = EnvConfig(norms=family_norms(fam_base))
    seeds = eval_seeds(cfg["episodes"], block=cfg["eval_block"])
    fam = fam_base.family
    rows = []
    for ri, d0 in enumerate(picks):
        old = as733_regime(series_seed, d0, attr, family_seed=seed, demand_scale=scale, series=series)
        old.save(out_dir / setting["name"] / fam / old.name)
        table = FrozenTable.build(old, seed=seed)
        for dd in nat["delta_days"]:
            d1 = d0 + dd
            while d1 <= train[-1] and not valid[d1]:
                d1 += 1
            if d1 > train[-1]:
                continue
            t0 = time.time()
            new = as733_regime(series_seed, d1, attr, family_seed=seed, demand_scale=scale, series=series)
            new.meta.update(shift="S1", generator="as733_snapshot", params={"delta_days": int(d1 - d0)}, parent=old.name)
            new.save(out_dir / setting["name"] / fam / new.name)
            rows.append(_row(setting, fam, old, new, "natural_as733", {"rep": ri, "magnitude_param": int(d1 - d0)},
                             _measure(old, new, seeds, ecfg, table), t0))
    return rows


def _run(task):
    fn, args = task
    return fn(args)


# ---------------------------------------------------------------------- bins
def make_bins(df: pd.DataFrame) -> dict:
    """Tertile edges of M over the controlled shifts, per base setting."""
    out = {}
    for s, g in df[df["kind"] == "controlled"].groupby("setting"):
        q1, q2 = np.quantile(g["M"], [1 / 3, 2 / 3])
        out[s] = {"edges": [float(q1), float(q2)], "n": int(len(g)),
                  "labels": ["small: M <= edge0", "medium: edge0 < M <= edge1", "large: M > edge1"]}
    return out


def bin_label(m: float, edges) -> str:
    return "small" if m <= edges[0] else ("medium" if m <= edges[1] else "large")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/shift_calibration.yaml")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config), args.variant)
    seed = int(cfg["seed"])
    set_seeds(seed)
    run = make_run_dir("shift_calibration", cfg, seed)
    t_start = time.time()

    # Gravity calibration (training splits only); written once to configs/, copied to the run.
    if not bases.GRAVITY_CALIBRATION.exists():
        bases.GRAVITY_CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        bases.GRAVITY_CALIBRATION.write_text(json.dumps(bases.calibrate_gravity(), indent=1))
    shutil.copy(bases.GRAVITY_CALIBRATION, run / "gravity_calibration.json")

    lib = run / "regimes"
    tasks = []
    for st in cfg["base_settings"]:
        for topo in cfg["topologies"]:
            tasks.append((task_controlled, (cfg, st, topo, lib)))
        for topo in cfg["natural"]["tm_windows"]["topologies"]:
            tasks.append((task_tm_windows, (cfg, st, topo, lib)))
        for ser in cfg["natural"]["as733"]["series"]:
            tasks.append((task_as733, (cfg, st, int(ser), lib)))
    rows = []
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        for res in ex.map(_run, tasks):
            rows += res
            print(f"  done {len(res)} rows ({res[0]['setting'] if res else '-'} {res[0]['family'] if res else '-'})", flush=True)
    df = pd.DataFrame(rows)
    bins = make_bins(df)
    df["bin"] = [bin_label(m, bins[s]["edges"]) if s in bins and np.isfinite(m) else ""
                 for s, m in zip(df["setting"], df.get("M", pd.Series(np.nan, index=df.index)))]
    df.to_csv(run / "magnitudes.csv", index=False)
    (run / "bins.json").write_text(json.dumps(bins, indent=1))

    # Summary: M by setting × shift type (controlled), and bin occupancy.
    ctl = df[df["kind"] == "controlled"]
    by_type = ctl.groupby(["setting", "shift"])["M"].describe()[["count", "mean", "min", "50%", "max"]]
    by_type.to_csv(run / "summary_by_type.csv")
    occ = ctl.groupby(["setting", "shift", "bin"]).size().unstack(fill_value=0)
    occ.to_csv(run / "bin_occupancy.csv")
    by_gen = ctl.groupby(["setting", "shift", "generator", "magnitude_param"])["M"].agg(["mean", "std", "count"])
    by_gen.to_csv(run / "summary_by_generator.csv")
    nat = df[df["kind"].str.startswith("natural")]
    if len(nat) and "M" in nat:
        nat.groupby(["setting", "family", "magnitude_param"])["M"].agg(["mean", "count"]).to_csv(run / "summary_natural.csv")
    control = df[df["kind"] == "control"][["setting", "family", "M", "M_drop"]]
    print(by_type.round(3).to_string())
    print(occ.to_string())
    print("control (identity shift) M:\n", control.round(4).to_string(index=False))
    finish_run(run, {"rows": int(len(df)), "seconds": round(time.time() - t_start, 1), "bins": bins})
    print("results:", run)


if __name__ == "__main__":
    main()
