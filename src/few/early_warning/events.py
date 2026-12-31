"""Shift events for the Forgetting Early Warning (proposal §7.1).

A *shift event* is (current policy π with its training history, new regime R_new).

Histories (``h`` = number of regimes the policy has been trained on):
* ``h = 1``: the Phase 2 single-regime policy (trained on the base regime R_0 only).
* ``h = 3`` / ``h = 5``: the Phase 3 policy of one Q-MIX sequence run with DFR, after 2 / 4
  adapted stages (trained on R_0..R_2 / R_0..R_4). The Phase 3 sweep saved only final
  models, so these checkpoints are rebuilt by re-running that (deterministic) job and saving
  the model after the stage; the rebuilt accuracy matrix is checked against the sweep's.
  # DEVIATION: the proposal says "policies that have completed 1, 3 and 5 stages of a
  # sequence" without fixing the sequence or the method. Here h counts the regimes trained
  # on, h = 1 is the single-regime policy (the proposal contrasts history-transfer with
  # "a predictor trained only on single-regime policies"), and the longer histories come
  # from Q-MIX (all shift types change) adapted with DFR, the replay rule FEW's actions use.

New regimes:
* controlled: regimes of the Phase 2 calibration library (shifts of R_0), drawn per
  (shift type × magnitude bin), several draws each;
* natural (Abilene, GÉANT): real traffic-matrix windows from the calibration's natural rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from few.baselines.dijkstra import QueueAwareDijkstra
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import FEATURE_BLOCK, TEST_BLOCK, VALIDATION_BLOCK, eval_seeds, run_episodes
from few.shifts.bases import tm_window_regime
from few.shifts.library import crc_key, regime_from_row, setting_base
from few.shifts.regime import Regime, family_norms

SHIFT_TYPES = ("S1", "S2", "S3")
BINS = ("small", "medium", "large")


@dataclass
class EventSpec:
    """One new regime R_new for one topology family (the policy side is the history)."""

    event_id: str          # e.g. "geant_e07"
    family: str
    kind: str              # "controlled" or "natural_tm"
    shift: str             # S1 / S2 / S3
    bin: str               # calibration magnitude bin of M(R_0 -> R_new)
    regime: str            # calibration name of R_new
    M_base: float          # calibration M(R_0 -> R_new)
    order: int             # chronological rank for natural events (-1 for controlled)
    row: dict              # the calibration row (to rebuild the regime)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["row"] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.row.items()}
        return d


def _distinct(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop calibration rows that rebuild to the same regime (seed-free generators)."""
    key = rows["generator"].astype(str) + "|" + rows["magnitude_param"].astype(str) + "|" + rows["M"].round(9).astype(str)
    return rows.loc[~key.duplicated()]


def select_events(mags: pd.DataFrame, family: str, setting: str, per_type_bin: int, natural: int,
                  target_events: int | None, seed: int) -> list[EventSpec]:
    """Pick the event regimes of one family, deterministically.

    Controlled: up to ``per_type_bin`` distinct regimes per (shift type, bin), drawn at random
    (seeded) with at most ``ceil(per_type_bin / 2)`` per generator where possible. Natural:
    ``natural`` traffic-matrix windows spread evenly in time (more if ``target_events`` is not
    reached, because some bins hold fewer regimes than requested).
    """
    out: list[EventSpec] = []
    c = mags[(mags["kind"] == "controlled") & (mags["family"] == family) & (mags["setting"] == setting)]
    for t in SHIFT_TYPES:
        for b in BINS:
            rows = _distinct(c[(c["shift"] == t) & (c["bin"] == b)])
            if rows.empty:
                continue
            rows = rows.iloc[np.random.default_rng(crc_key(seed, family, t, b)).permutation(len(rows))]
            cap = int(np.ceil(per_type_bin / 2))
            picked, count = [], {}
            for relax in (False, True):
                for i, r in rows.iterrows():
                    if len(picked) == per_type_bin:
                        break
                    if i in picked or (not relax and count.get(r["generator"], 0) >= cap):
                        continue
                    picked.append(i)
                    count[r["generator"]] = count.get(r["generator"], 0) + 1
            for i in picked:
                r = rows.loc[i]
                out.append(EventSpec("", family, "controlled", t, r["bin"], r["new"], float(r["M"]), -1, r.to_dict()))
    nat = mags[(mags["kind"] == "natural_tm") & (mags["family"] == family) & (mags["setting"] == setting)
               & mags["params"].notna() & mags["new"].notna()]          # skip rows the calibration skipped
    nat = nat.sort_values("window_new")
    n_nat = natural
    if target_events is not None:
        n_nat = max(n_nat, target_events - len(out))
    n_nat = min(n_nat, len(nat))
    if n_nat > 0:
        pos = np.unique(np.linspace(0, len(nat) - 1, n_nat).round().astype(int))
        for rank, i in enumerate(pos):
            r = nat.iloc[i]
            out.append(EventSpec("", family, "natural_tm", "S3", r["bin"], r["new"], float(r["M"]), rank, r.to_dict()))
    for k, e in enumerate(out):
        e.event_id = f"{family}_e{k:02d}"
    return out


def build_event_regime(spec: EventSpec, cal_cfg: dict, base: Regime) -> Regime:
    """Rebuild R_new exactly as the calibration produced it."""
    if spec.kind == "controlled":
        return regime_from_row(spec.row, cal_cfg, base)
    if spec.kind == "natural_tm":
        p = json.loads(spec.row["params"])
        r = tm_window_regime(base, spec.family, int(p["start"]), int(p["width"]))
        if r.name != spec.regime:
            raise RuntimeError(f"rebuilt {r.name} != {spec.regime}")
        return r
    raise ValueError(spec.kind)


def event_env_config(base: Regime, k_hops: int, fdist: bool) -> EnvConfig:
    """Environment settings shared by every regime of a family (normalisers fixed by R_0)."""
    return EnvConfig(k_hops=k_hops, p_fail=0.0, use_distance_feature=fdist, norms=family_norms(base))


def regime_refs(reg: Regime, env_cfg: EnvConfig, n_test: int, n_val: int, n_feat: int) -> dict[str, pd.DataFrame]:
    """Queue-aware Dijkstra on the label (test), probe (validation) and feature seed blocks."""
    env = RoutingEnv(reg.to_instance(), env_cfg)
    pol = QueueAwareDijkstra()
    return {"test": run_episodes(env, pol, eval_seeds(n_test, TEST_BLOCK)),
            "val": run_episodes(env, pol, eval_seeds(n_val, VALIDATION_BLOCK)),
            "feat": run_episodes(env, pol, eval_seeds(n_feat, FEATURE_BLOCK))}


def save_refs(refs: dict[str, pd.DataFrame], d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for k, df in refs.items():
        df.to_csv(d / f"ref_{k}.csv", index=False)


def load_refs(d: Path) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(d / f"ref_{k}.csv") for k in ("test", "val", "feat")}


def base_of(cfg: dict, family: str) -> Regime:
    return setting_base(cfg["setting"], family, int(cfg["regime_seed"]))
