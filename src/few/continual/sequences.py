"""Stage sequences for Part A (proposal §5.5): Q-S1, Q-S2, Q-S3, Q-MIX, Q-NAT-D, Q-NAT-T.

A sequence is a list of regimes R_0, R_1, ..., R_K of one family. R_0 is the base regime the
policy was pre-trained on.

Controlled sequences (Q-S1/Q-S2/Q-S3) take their stages from the Phase 2 calibration
library. Every stage is a shift of R_0 whose stale-routing magnitude M(R_0 → R_j) falls in the
same magnitude bin, so the three shift types are compared at matched magnitude.
# DEVIATION: the proposal does not say whether stages chain (R_j = shift(R_{j-1})) or branch
# from R_0. Chained removals would erode the topology stage after stage and drift out of the
# magnitude bin, so stages here branch from R_0 ("star" design). M between consecutive stages
# is measured and reported as well.
Q-MIX applies one S1, one S2 and one S3 generator to R_0 at every stage ("all types change").
Q-NAT-D: R_0 = base (mean train-split TM), then real 1-hour TM windows one week apart.
Q-NAT-T: AS-733 snapshots ``spacing_days`` apart, R_0 = the first snapshot.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from few.env.routing_env import EnvConfig
from few.eval.harness import CALIBRATION_BLOCK, eval_seeds
from few.shifts.bases import as733_regime, load_as733_series, load_tm, tm_window_regime
from few.shifts.descriptive import describe_shift
from few.shifts.library import GENERATORS, attr_for, crc_key, regime_from_row, setting_base, split_spec
from few.shifts.regime import Regime, family_norms
from few.shifts.stale_routing import FrozenTable, stale_routing_magnitude


@dataclass
class StageSequence:
    """An ordered list of regimes plus per-stage metadata."""

    name: str                      # e.g. "Q-S1"
    family: str                    # topology family (fixes the normalisers)
    regimes: list[Regime]
    stages: list[dict] = field(default_factory=list)

    def save(self, d: Path) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        for j, r in enumerate(self.regimes):
            r.save(d / f"stage{j}")
        (d / "sequence.json").write_text(json.dumps({"name": self.name, "family": self.family,
                                                     "stages": self.stages}, indent=1, default=str))

    @staticmethod
    def load(d: Path) -> "StageSequence":
        d = Path(d)
        meta = json.loads((d / "sequence.json").read_text())
        regs = [Regime.load(d / f"stage{j}") for j in range(len(meta["stages"]))]
        return StageSequence(meta["name"], meta["family"], regs, meta["stages"])


# ---------------------------------------------------------------------- selection
def select_rows(mags: pd.DataFrame, topo: str, setting: str, stype: str, bin_name: str, n: int,
                target: float, max_per_generator: int = 3) -> pd.DataFrame:
    """Pick ``n`` calibrated regimes of one shift type in one bin, closest in M to ``target``.

    Every stage must be a different regime. Some generators ignore their random seed
    (``load_level``; ``capacity_degree`` at fraction 1), so repetitions can be identical:
    duplicates are detected as equal (generator, magnitude, M) and skipped. Regimes inside
    the bin come first; if the bin holds fewer than ``n`` distinct regimes, the nearest-M
    distinct regimes of the same type outside the bin fill the gap (their actual bin is
    recorded per stage). At most ``max_per_generator`` per generator, relaxed if needed.
    """
    c = mags[(mags["kind"] == "controlled") & (mags["family"] == topo) & (mags["setting"] == setting)
             & (mags["shift"] == stype)].copy()
    c["dist"] = (c["M"] - target).abs()
    c["out_of_bin"] = c["bin"] != bin_name
    c = c.sort_values(["out_of_bin", "dist", "new"])
    for cap in (max_per_generator, n):
        picked, count, seen = [], {}, set()
        for i, r in c.iterrows():
            ident = (r["generator"], float(r["magnitude_param"]), round(float(r["M"]), 9))
            if ident in seen or count.get(r["generator"], 0) >= cap:
                continue
            picked.append(i)
            seen.add(ident)
            count[r["generator"]] = count.get(r["generator"], 0) + 1
            if len(picked) == n:
                return c.loc[picked]
    raise ValueError(f"fewer than {n} distinct {stype} regimes for {topo}/{setting}")


def bin_target(mags: pd.DataFrame, topo: str, setting: str, bin_name: str) -> float:
    """Common M target per topology: the median M of the bin over all controlled types."""
    c = mags[(mags["kind"] == "controlled") & (mags["family"] == topo) & (mags["setting"] == setting)
             & (mags["bin"] == bin_name)]
    return float(c["M"].median())


# ---------------------------------------------------------------------- builders
def controlled_sequence(name: str, stype: str, topo: str, setting: dict, cal_cfg: dict, mags: pd.DataFrame,
                        n_shifts: int, bin_name: str, order_seed: int) -> StageSequence:
    """Q-S1 / Q-S2 / Q-S3: ``n_shifts`` calibrated regimes of one type, all in ``bin_name``."""
    base = setting_base(setting, topo, int(cal_cfg["seed"]))
    target = bin_target(mags, topo, setting["name"], bin_name)
    rows = select_rows(mags, topo, setting["name"], stype, bin_name, n_shifts, target)
    rows = rows.iloc[np.random.default_rng(crc_key(order_seed, name, topo)).permutation(len(rows))]
    regs = [base]
    stages = [{"stage": 0, "regime": base.name, "shift": "none"}]
    for j, (_, r) in enumerate(rows.iterrows(), start=1):
        regs.append(regime_from_row(r.to_dict(), cal_cfg, base))
        stages.append({"stage": j, "regime": r["new"], "shift": stype, "generator": r["generator"],
                       "magnitude_param": float(r["magnitude_param"]), "rep": int(r["rep"]),
                       "M_calibration": float(r["M"]), "bin": r["bin"], "bin_requested": bin_name,
                       "bin_target_M": target})
    return StageSequence(name, topo, regs, stages)


def mix_sequence(name: str, topo: str, setting: dict, cal_cfg: dict, mags: pd.DataFrame, n_shifts: int,
                 bin_name: str, order_seed: int) -> StageSequence:
    """Q-MIX: at stage j, the j-th selected S1, S2 and S3 generators are applied to R_0 in turn."""
    seed = int(cal_cfg["seed"])
    base = setting_base(setting, topo, seed)
    target = bin_target(mags, topo, setting["name"], bin_name)
    picks = {t: select_rows(mags, topo, setting["name"], t, bin_name, n_shifts, target) for t in ("S1", "S2", "S3")}
    regs, stages = [base], [{"stage": 0, "regime": base.name, "shift": "none"}]
    gens = cal_cfg["generator_sets"]["full"]
    for j in range(n_shifts):
        r, parts = base, []
        for t in ("S1", "S2", "S3"):
            row = picks[t].iloc[j]
            spec = gens[t][row["generator"]]
            knob, fixed = split_spec(spec)
            rng = np.random.default_rng(crc_key(order_seed, name, topo, j, t))
            r = GENERATORS[t][row["generator"]](r, rng=rng, **{knob: float(row["magnitude_param"]), **fixed})
            parts.append(f"{row['generator']}={row['magnitude_param']}")
        r = r.copy(name=f"{topo}_mix{j + 1}")
        r.meta.update(shift="MIX", generator="+".join(parts), parent=base.name)
        regs.append(r)
        stages.append({"stage": j + 1, "regime": r.name, "shift": "MIX", "generator": "+".join(parts), "bin": "composed"})
    return StageSequence(name, topo, regs, stages)


def chain_sequence(name: str, stype: str, topo: str, setting: dict, cal_cfg: dict, mags: pd.DataFrame,
                   n_shifts: int, bin_name: str, order_seed: int, base: Regime | None = None) -> StageSequence:
    """Revision R3 (docs/research/REVISION_PROTOCOL.md): cumulative drift, R_j = g_j(R_{j-1}).

    The controlled sequences (Q-S1/S2/S3/MIX) are a star: every stage is one calibrated shift of R_0, so the
    distance from R_0 does not grow along the sequence. Here each stage applies one more calibrated generator
    (chosen exactly as in ``controlled_sequence``, from ``bin_name``) to the PREVIOUS regime, so changes
    accumulate. ``stype`` "MIX" cycles S1, S2, S3, S1, S2 (one generator per stage). The magnitude parameter is
    the calibration row's; its calibration M was measured from R_0 and is recorded for reference only: the
    sequence's own M(R_0 -> R_j) and M(R_{j-1} -> R_j) come from ``measure_sequence``.
    """
    seed = int(cal_cfg["seed"])
    if base is None:              # else: R_0 as saved by an earlier run (identical; needs no data/processed)
        base = setting_base(setting, topo, seed)
    target = bin_target(mags, topo, setting["name"], bin_name)
    gens = cal_cfg["generator_sets"]["full"]
    if stype == "MIX":
        types = [("S1", "S2", "S3")[j % 3] for j in range(n_shifts)]
        picks = {t: select_rows(mags, topo, setting["name"], t, bin_name, n_shifts, target) for t in ("S1", "S2", "S3")}
        used = {t: 0 for t in picks}
        rows = []
        for t in types:
            rows.append(picks[t].iloc[used[t]])
            used[t] += 1
    else:
        types = [stype] * n_shifts
        sel = select_rows(mags, topo, setting["name"], stype, bin_name, n_shifts, target)
        sel = sel.iloc[np.random.default_rng(crc_key(order_seed, name, topo)).permutation(len(sel))]
        rows = [r for _, r in sel.iterrows()]
    regs, stages = [base], [{"stage": 0, "regime": base.name, "shift": "none"}]
    r = base
    for j, (t, row) in enumerate(zip(types, rows), start=1):
        knob, fixed = split_spec(gens[t][row["generator"]])
        rng = np.random.default_rng(crc_key(order_seed, name, topo, j, t, "chain"))
        r = GENERATORS[t][row["generator"]](r, rng=rng, **{knob: float(row["magnitude_param"]), **fixed})
        r = r.copy(name=f"{topo}_{name.lower()}_{j}")
        r.meta.update(shift=t, generator=row["generator"], parent=regs[-1].name, chain=True)
        regs.append(r)
        stages.append({"stage": j, "regime": r.name, "shift": t, "generator": row["generator"],
                       "magnitude_param": float(row["magnitude_param"]), "parent": regs[-2].name,
                       "M_calibration_from_R0": float(row["M"]), "bin_requested": bin_name, "cumulative": True})
    return StageSequence(name, topo, regs, stages)


def natural_demand_sequence(name: str, topo: str, setting: dict, seed: int, n_shifts: int,
                            width_hours: float, spacing_hours: float, start_frac: float = 0.0) -> StageSequence:
    """Q-NAT-D: base regime, then 1-hour real TM windows ``spacing_hours`` apart (train split)."""
    base = setting_base(setting, topo, seed)
    z = load_tm(topo)
    ts = z["timestamps"].astype("datetime64[m]")
    train = z["train_idx"]
    t_lo, t_hi = ts[train[0]], ts[train[-1]]
    t0 = t_lo + ((t_hi - t_lo) * start_frac).astype("timedelta64[m]")
    regs, stages = [base], [{"stage": 0, "regime": base.name, "shift": "none"}]
    j, k = 1, 0
    while j <= n_shifts:
        start = t0 + np.timedelta64(int(((j - 1) * spacing_hours + k) * 60), "m")
        lo = int(np.searchsorted(ts, start))
        hi = int(np.searchsorted(ts, start + np.timedelta64(int(width_hours * 60), "m")))
        if hi > train[-1]:
            raise ValueError(f"{name}: windows run past the training split of {topo}")
        try:
            r = tm_window_regime(base, topo, lo, hi - lo)
        except ValueError:          # all-zero window (GÉANT gaps): move one hour later
            k += 1
            continue
        regs.append(r)
        stages.append({"stage": j, "regime": r.name, "shift": "S3", "generator": "tm_window",
                       "window": r.meta["window"], "hours_after_first": (j - 1) * spacing_hours + k})
        j += 1
    return StageSequence(name, topo, regs, stages)


def as733_sequence(name: str, series_seed: int, setting: dict, seed: int, n_shifts: int,
                   spacing_days: int, first_day: int = 0) -> StageSequence:
    """Q-NAT-T: AS-733 snapshots ``spacing_days`` apart inside the training split."""
    series = load_as733_series(series_seed)
    valid, train = series["valid"], series["train_idx"]
    attr = attr_for(setting)

    def valid_from(d: int) -> int:
        while d <= train[-1] and not valid[d]:
            d += 1
        if d > train[-1]:
            raise ValueError(f"{name}: snapshot past the training split")
        return d

    d0 = valid_from(first_day)
    r0 = as733_regime(series_seed, d0, attr, family_seed=seed, target_max_util=setting["target_max_util"], series=series)
    regs, stages = [r0], [{"stage": 0, "regime": r0.name, "shift": "none", "day": d0}]
    for j in range(1, n_shifts + 1):
        d = valid_from(d0 + j * spacing_days)
        r = as733_regime(series_seed, d, attr, family_seed=seed, demand_scale=r0.demand_scale, series=series)
        r.meta.update(shift="S1", generator="as733_snapshot", params={"delta_days": int(d - d0)}, parent=r0.name)
        regs.append(r)
        stages.append({"stage": j, "regime": r.name, "shift": "S1", "generator": "as733_snapshot", "day": d})
    return StageSequence(name, r0.family, regs, stages)


# ---------------------------------------------------------------------- magnitudes
def measure_sequence(seq: StageSequence, episodes: int, table_seed: int) -> pd.DataFrame:
    """M(R_0 → R_j) and M(R_{j-1} → R_j) for every stage, with the calibration protocol
    (calibration seed block, local repair, queue-aware reference, family normalisers)."""
    ecfg = EnvConfig(norms=family_norms(seq.regimes[0]))
    seeds = eval_seeds(episodes, block=CALIBRATION_BLOCK)
    t0 = FrozenTable.build(seq.regimes[0], seed=table_seed)
    rows = []
    for j in range(1, len(seq.regimes)):
        new, prev = seq.regimes[j], seq.regimes[j - 1]
        m0 = stale_routing_magnitude(seq.regimes[0], new, seeds, ecfg, table=t0)
        mp = m0 if j == 1 else stale_routing_magnitude(prev, new, seeds, ecfg, table_seed=table_seed)
        row = {"sequence": seq.name, "family": seq.family, "stage": j, "regime": new.name,
               "M_from_base": m0["M"], "M_drop_from_base": m0["M_drop"], "M_from_prev": mp["M"],
               "new_max_util": m0["new_max_util"], "new_mean_util": m0["new_mean_util"]}
        row.update({f"desc_{k}": v for k, v in describe_shift(seq.regimes[0], new).items()})
        rows.append(row)
    return pd.DataFrame(rows)
