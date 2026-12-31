"""Batched greedy evaluation of a neural policy (same results as ``harness.run_episodes``).

Evaluation episodes are independent and fully determined by their seed (fresh queues,
warm-up and random streams on every ``reset(seed, eval=True)``), so they can run side by
side in several copies of the environment while one batched forward pass picks the greedy
action for all of them. The per-episode rows are identical to the sequential harness; only
the wall time differs (tested in ``tests/test_continual.py``).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from few.env.routing_env import RoutingEnv
from few.policies.batching import Step, collate


def run_episodes_batched(make_env: Callable[[], RoutingEnv], model: nn.Module, seeds: list[int],
                         device="cpu", width: int = 32, envs: list[RoutingEnv] | None = None) -> pd.DataFrame:
    """Greedy episodes of ``model`` on the given evaluation seeds, ``width`` at a time.

    ``envs`` may pass pre-built environment copies (re-used across calls to save setup time).
    """
    envs = envs if envs is not None else [make_env() for _ in range(min(width, len(seeds)))]
    rows: dict[int, dict] = {}
    queue = list(seeds)
    slot_seed: list[int | None] = [None] * len(envs)
    slot_ret = np.zeros(len(envs))
    slot_step: list[Step | None] = [None] * len(envs)

    def start(i: int) -> None:
        """Start the next queued seed in slot i (skipping dead-on-arrival packets)."""
        while queue:
            sd = queue.pop(0)
            obs, info = envs[i].reset(seed=sd, options={"eval": True})
            if info.get("dead_on_arrival", False):
                rows[sd] = _row(envs[i], sd, "dead_on_arrival", 0.0)
                continue
            slot_seed[i], slot_ret[i], slot_step[i] = sd, 0.0, Step.from_env(obs, info)
            return
        slot_seed[i], slot_step[i] = None, None

    for i in range(len(envs)):
        start(i)
    model.eval()
    while any(s is not None for s in slot_seed):
        active = [i for i, s in enumerate(slot_seed) if s is not None]
        with torch.no_grad():
            logits, _ = model(collate([slot_step[i] for i in active], device))
            acts = logits.argmax(-1).cpu().numpy()
        for i, a in zip(active, acts):
            obs, r, term, trunc, info = envs[i].step(int(a))
            slot_ret[i] += r
            if term or trunc:
                rows[slot_seed[i]] = _row(envs[i], slot_seed[i], info["outcome"], slot_ret[i])
                start(i)
            else:
                slot_step[i] = Step.from_env(obs, info)
    return pd.DataFrame([rows[s] for s in seeds])


def _row(env: RoutingEnv, sd: int, outcome: str, ret: float) -> dict:
    return {"seed": sd, "src": env.src, "dst": env.dst, "outcome": outcome,
            "delivered": outcome == "delivered", "hops": env.hops,
            "latency_ticks": env.latency_ticks if outcome == "delivered" else np.nan,
            "return": ret, "n_failed_links": int(len(env.failed_edges))}
