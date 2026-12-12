"""Measure environment steps per second (training mode, single process).

The GNN forward pass is not included: policies are built in Phase 2. The random policy
measures the environment alone; queue-aware Dijkstra adds one Dijkstra per step.

Usage:
    python scripts/benchmark_throughput.py --config configs/experiments/throughput.yaml --variant smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from few.baselines.dijkstra import QueueAwareDijkstra, RandomValid
from few.env.network import AttributeConfig
from few.env.regimes import load_regime
from few.env.routing_env import EnvConfig, RoutingEnv
from few.utils.runlog import finish_run, load_config, make_run_dir, set_seeds


def bench(env: RoutingEnv, policy, steps: int, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    n_ep, t_obs, done_steps = 0, 0.0, 0
    t0 = time.perf_counter()
    while done_steps < steps:
        if not info["action_mask"].any():
            obs, info = env.reset(); n_ep += 1
            continue
        a = policy(env, obs, info)
        obs, r, term, trunc, info = env.step(a)
        done_steps += 1
        if term or trunc:
            obs, info = env.reset(); n_ep += 1
    dt = time.perf_counter() - t0
    # observation building cost alone
    t1 = time.perf_counter()
    for _ in range(200):
        env._observe()
    t_obs = (time.perf_counter() - t1) / 200
    return {"steps": done_steps, "seconds": dt, "steps_per_s": done_steps / dt, "episodes": n_ep,
            "mean_ep_len": done_steps / max(n_ep, 1), "obs_ms": 1000 * t_obs,
            "mean_obs_nodes": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/throughput.yaml")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config), args.variant)
    seed = int(cfg["seed"]); set_seeds(seed)
    run = make_run_dir("throughput", cfg, seed)
    rows = []
    for topo in cfg["topologies"]:
        cm = cfg["capacity_max"]
        inst = load_regime(topo, AttributeConfig(capacity_max=cm, capacity_uniform_choices=tuple(sorted({max(1, cm // 4), max(1, cm // 2), cm}))), seed=seed)
        for k in cfg["k_hops"]:
            for pname in cfg["policies"]:
                env = RoutingEnv(inst, EnvConfig(k_hops=k, target_max_util=cfg["load"], use_distance_feature=True))
                pol = RandomValid(seed) if pname == "random_valid" else QueueAwareDijkstra()
                r = bench(env, pol, cfg["steps"], seed)
                sizes = []
                o, inf = env.reset(seed=seed + 1)
                for _ in range(50):
                    o, inf = env.reset(); sizes.append(o.nodes.shape[0])
                r.update(topology=topo, nodes=inst.n, arcs=inst.num_arcs, k_hops=k, policy=pname,
                         mean_obs_nodes=float(np.mean(sizes)))
                rows.append(r)
                print(f"{topo:10s} k={k} {pname:22s} {r['steps_per_s']:8.0f} steps/s  obs {r['obs_ms']:.3f} ms  "
                      f"ep_len {r['mean_ep_len']:.1f}  obs_nodes {r['mean_obs_nodes']:.0f}")
    df = pd.DataFrame(rows)
    df.to_csv(run / "throughput.csv", index=False)
    finish_run(run, {"summary": {"min_steps_per_s": float(df.steps_per_s.min()), "max_steps_per_s": float(df.steps_per_s.max())}})
    print("results:", run)


if __name__ == "__main__":
    main()
