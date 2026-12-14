"""Scenario memory, replay environments and the DFR sampler (proposal §6.2–6.3).

A *scenario* is (regime index, scenario seed). Replaying it re-runs the **current** policy
in the simulator on that regime, with the seed fixing the packet's (s, d), the warm-up
queues and the background arrivals, so PPO stays on-policy.

# DEVIATION: training-mode episodes are not individually reproducible (the network keeps
# running between packets), so a stored scenario is an independent, seeded episode of the
# regime (evaluation-style reset with warm-up) whose seed comes from a reserved training
# range: ``scenario_seed`` below lies in [5,000,000, 10,000,000), disjoint from the
# environment training seeds (< 5,000,000 for seed < 5,000) and from every evaluation seed
# (>= 10,000,000). Each regime contributes one scenario per training episode it was
# trained on, and the memory keeps them by reservoir sampling.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from few.env.routing_env import RoutingEnv
from few.eval.harness import EVAL_SEED_OFFSET

SCENARIO_SEED_BASE = 5_000_000


def scenario_seed(run_seed: int, regime: int, k: int) -> int:
    """Seed of the k-th scenario of a regime within one run (reserved training range)."""
    if not (0 <= run_seed < 20 and 0 <= regime < 12 and 0 <= k < 20_000):
        raise ValueError("scenario index outside the reserved range")
    s = SCENARIO_SEED_BASE + run_seed * 250_000 + regime * 20_000 + k
    assert s < EVAL_SEED_OFFSET
    return s


class ScenarioMemory:
    """Fixed budget of stored scenarios.

    ``mode="uniform"``: one reservoir over the whole stream of scenarios (each scenario
    ever seen is kept with equal probability), sampled uniformly.
    ``mode="per_regime"``: one reservoir per regime, each holding ``budget // K`` scenarios
    when K regimes have been seen (older reservoirs are subsampled when K grows); used by
    DFR, which chooses the regime first.
    """

    def __init__(self, budget: int, mode: str, rng: np.random.Generator):
        if mode not in ("uniform", "per_regime"):
            raise ValueError(mode)
        self.budget, self.mode, self.rng = int(budget), mode, rng
        self.items: list[tuple[int, int]] = []           # uniform: (regime, seed)
        self.n_seen = 0
        self.by_regime: dict[int, list[int]] = {}         # per_regime: regime -> seeds
        self.seen_by_regime: dict[int, int] = {}

    # ------------------------------------------------------------------ writes
    def add(self, regime: int, seed: int) -> None:
        if self.mode == "uniform":
            self.n_seen += 1
            if len(self.items) < self.budget:
                self.items.append((regime, seed))
            else:
                j = int(self.rng.integers(0, self.n_seen))
                if j < self.budget:
                    self.items[j] = (regime, seed)
            return
        if regime not in self.by_regime:
            self.by_regime[regime] = []
            self.seen_by_regime[regime] = 0
            self._rebalance()
        cap = self._cap()
        res = self.by_regime[regime]
        self.seen_by_regime[regime] += 1
        if len(res) < cap:
            res.append(seed)
        else:
            j = int(self.rng.integers(0, self.seen_by_regime[regime]))
            if j < cap:
                res[j] = seed

    def _cap(self) -> int:
        return max(1, self.budget // max(1, len(self.by_regime)))

    def _rebalance(self) -> None:
        cap = self._cap()
        for k, res in self.by_regime.items():
            if len(res) > cap:
                keep = self.rng.choice(len(res), size=cap, replace=False)
                self.by_regime[k] = [res[i] for i in sorted(keep)]

    # ------------------------------------------------------------------ reads
    def regimes(self) -> list[int]:
        if self.mode == "uniform":
            return sorted({r for r, _ in self.items})
        return sorted(k for k, v in self.by_regime.items() if v)

    def size(self) -> int:
        return len(self.items) if self.mode == "uniform" else sum(len(v) for v in self.by_regime.values())

    def sample_uniform(self) -> tuple[int, int]:
        return self.items[int(self.rng.integers(0, len(self.items)))]

    def sample_from(self, regime: int) -> tuple[int, int]:
        res = self.by_regime[regime]
        return regime, res[int(self.rng.integers(0, len(res)))]


def dfr_probabilities(drift: dict[int, float], forgetting: dict[int, float], lam_d: float = 0.5,
                      lam_f: float = 0.5, tau: float = 5.0, floor: float = 0.05) -> dict[int, float]:
    """DFR regime probabilities: p(k) ∝ exp(τ·w_k), w_k = λ_d·norm(d_k) + λ_f·norm(f_k), floor on every regime.

    # DEVIATION: norm() is division by the maximum over stored regimes (0 if all are 0);
    # min-max scaling would be undefined with one stored regime. τ = 5 (the proposal leaves
    # τ to validation tuning, which is outside the course scope). The floor is applied and
    # the probabilities renormalised once, so every regime keeps at least about ``floor``.
    """
    ks = sorted(drift)
    if not ks:
        return {}

    def norm(v: dict[int, float]) -> np.ndarray:
        x = np.array([max(0.0, float(v.get(k, 0.0))) for k in ks])
        return x / x.max() if x.max() > 0 else np.zeros_like(x)

    w = lam_d * norm(drift) + lam_f * norm(forgetting)
    p = np.exp(tau * (w - w.max()))
    p /= p.sum()
    p = np.maximum(p, floor)
    p /= p.sum()
    return {k: float(pk) for k, pk in zip(ks, p)}


class ReplayEnv:
    """An environment slot that plays stored scenarios of past regimes.

    Each reset draws a scenario from ``sampler`` and runs it as an independent seeded episode
    on that regime's environment. It exposes the subset of the Gymnasium API that
    ``VecRouting`` uses.
    """

    def __init__(self, envs: dict[int, RoutingEnv], sampler: Callable[[], tuple[int, int]]):
        self.envs, self.sampler = envs, sampler
        self.current: RoutingEnv | None = None
        self.regime: int | None = None
        self.counts: dict[int, int] = {}

    def reset(self, seed: int | None = None, options: dict | None = None):
        k, sd = self.sampler()
        self.regime, self.current = k, self.envs[k]
        self.counts[k] = self.counts.get(k, 0) + 1
        return self.current.reset(seed=sd, options={"eval": True})

    def step(self, action: int):
        return self.current.step(action)
