"""Triage actions applied to a copy of the policy, and the labels they produce (proposal §7.1, §7.4).

Actions:
* ``keep``: no update. y_G = y_F = c = 0 by definition (no run needed).
* ``adapt``: fine-tuning on R_new with DFR replay of the history regimes (25% replay).
* ``retrain``: a longer run with DFR at 50% replay, starting from the current weights.

Each action is one PPO stage on R_new with the Phase 3 machinery: fresh Adam, linear LR decay,
a fixed share of the 16 environment slots replaying stored scenarios of the history regimes,
DFR choosing the regime by drift M(R_k → R_new) and by forgetting measured on probe episodes.
# DEVIATION: 20k and 100k steps are rounded to whole PPO updates of 16 × 128 steps:
# 20,480 (10 updates) and 100,352 (49 updates).

Labels (all on the test seed block; zero-shot *features* use the disjoint feature block):
* y_G(a) = P_norm(R_new | after a) − P_norm(R_new | before)
* y_F(a) = mean over history regimes k of [P_norm(R_k | before) − P_norm(R_k | after a)]
* c(a)   = environment steps used by a
P_norm is ``p_norm_combined`` (delivery ratio × paired latency ratio) against queue-aware
Dijkstra on the same seeds, as in Phase 3.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch.nn as nn

from few.continual.memory import ReplayEnv, ScenarioMemory, dfr_probabilities, scenario_seed
from few.continual.runner import _Evaluator
from few.continual.sequences import StageSequence
from few.env.routing_env import EnvConfig, RoutingEnv
from few.policies.ppo import PPOConfig, VecRouting, train_ppo
from few.shifts.library import crc_key
from few.shifts.regime import Regime
from few.utils.runlog import set_seeds

ACTION_SEED_BASE = 1000      # environment seeds of action runs: (1000 + 10·seed)·1000 + i
MEMORY_RUN_OFFSET = 10       # scenario seeds of the history memory: scenario_seed(10 + seed, k, i)


@dataclass
class ActionConfig:
    steps: int
    replay_fraction: float
    budget: int = 160
    scenarios_per_regime: int = 2000
    lam_d: float = 0.5
    lam_f: float = 0.5
    tau: float = 5.0
    floor: float = 0.05
    refresh_updates: int = 5
    probe_episodes: int = 30
    num_envs: int = 16
    num_steps: int = 128

    def to_dict(self) -> dict:
        return asdict(self)


class RegimeSet:
    """History regimes R_0..R_{h-1} plus R_new (last), with their Dijkstra references.

    Wraps the Phase 3 evaluator so labels use exactly the same scoring code as the A matrix.
    """

    def __init__(self, history: list[Regime], new: Regime, refs: list[dict], env_cfg: EnvConfig,
                 width: int = 32, device="cpu"):
        self.history, self.new = history, new
        self.regimes = history + [new]
        self.env_cfg = env_cfg
        seq = StageSequence("event", history[0].family, self.regimes)
        self.ev = _Evaluator(seq, env_cfg, dict(enumerate(refs)), width, device)

    @property
    def h(self) -> int:
        return len(self.history)

    def score(self, model: nn.Module, k: int, split: str, n: int | None = None) -> dict:
        return self.ev.score(model, k, split, n)

    def score_all(self, model: nn.Module, split: str = "test") -> dict[int, float]:
        return {k: self.score(model, k, split)["p_norm_combined"] for k in range(len(self.regimes))}


def run_action(model: nn.Module, rs: RegimeSet, drift: dict[int, float], acfg: ActionConfig, seed: int,
               key: tuple, device="cpu") -> dict:
    """Apply one non-trivial action to ``model`` (in place: pass a copy). Returns training logs."""
    set_seeds(int(crc_key(*key, seed, "torch")[0] % 2**31))
    h, new_idx = rs.h, rs.h
    insts = rs.ev.insts
    memory = ScenarioMemory(acfg.budget, "per_regime", np.random.default_rng(crc_key(*key, seed, "memory")))
    for k in range(h):
        for i in range(acfg.scenarios_per_regime):
            memory.add(k, scenario_seed(MEMORY_RUN_OFFSET + seed, k, i))
    rng = np.random.default_rng(crc_key(*key, seed, "sampler"))
    best: dict[int, float] = {}
    probs: dict[int, float] = {}
    dfr_log = []

    def probe(update: int) -> None:
        cur = {k: rs.score(model, k, "val", acfg.probe_episodes)["p_norm_combined"] for k in range(h)}
        for k, v in cur.items():
            best[k] = max(best.get(k, -np.inf), v)
        forget = {k: best[k] - cur[k] for k in cur}
        probs.clear()
        probs.update(dfr_probabilities(drift, forget, acfg.lam_d, acfg.lam_f, acfg.tau, acfg.floor))
        for k in range(h):
            dfr_log.append({"update": update, "regime": k, "drift": drift[k], "probe": cur[k], "best": best[k],
                            "forgetting": forget[k], "p": probs[k]})

    probe(0)

    def sampler():
        ks = sorted(probs)
        k = int(rng.choice(ks, p=np.array([probs[x] for x in ks])))
        return memory.sample_from(k)

    n_rep = max(1, int(round(acfg.replay_fraction * acfg.num_envs)))
    n_cur = acfg.num_envs - n_rep
    slots: list[ReplayEnv] = []

    def make_env(i: int):
        if i < n_cur:
            return RoutingEnv(insts[new_idx], rs.env_cfg)
        slot = ReplayEnv({k: RoutingEnv(insts[k], rs.env_cfg) for k in range(h)}, sampler)
        slots.append(slot)
        return slot

    pcfg = PPOConfig(total_steps=acfg.steps, num_envs=acfg.num_envs, num_steps=acfg.num_steps, eval_every_updates=0)
    vec = VecRouting(make_env, pcfg.num_envs, seed=ACTION_SEED_BASE + 10 * seed)

    def on_update(update: int, num_updates: int, row: dict) -> None:
        if update % acfg.refresh_updates == 0 and update < num_updates:
            probe(update)

    t0 = time.time()
    logs = train_ppo(model, vec, pcfg, device, on_update=on_update)
    counts: dict[int, int] = {}
    for s in slots:
        for k, c in s.counts.items():
            counts[k] = counts.get(k, 0) + c
    return {"train_log": pd.DataFrame(logs), "dfr_log": pd.DataFrame(dfr_log), "replay_counts": counts,
            "steps": int(logs[-1]["global_step"]), "train_seconds": round(time.time() - t0, 1)}


def labels_from_scores(before: dict[int, float], after: dict[int, float], h: int) -> dict:
    """y_G and y_F from P_norm on every regime before and after an action (index h = R_new)."""
    drops = [before[k] - after[k] for k in range(h)]
    return {"y_G": after[h] - before[h], "y_F": float(np.mean(drops)),
            "p_new_before": before[h], "p_new_after": after[h],
            **{f"p_old{k}_before": before[k] for k in range(h)}, **{f"p_old{k}_after": after[k] for k in range(h)}}
