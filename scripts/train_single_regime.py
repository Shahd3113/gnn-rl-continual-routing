"""Phase 2: train single-regime routing policies and test them against Dijkstra.

For each (topology, method, seed): build the base regime, train (PPO or DAgger imitation)
on training-mode environments, log a validation curve on validation seeds, then test the
greedy policy on held-out test seeds. Queue-aware Dijkstra, static Dijkstra and random see
the same test scenarios (common random numbers). Outputs per run, under
``results/single_regime/<run_id>/<topology>/<method>/seed<k>/``: ``train_log.csv``,
``test_episodes.csv``, ``summary.json``, ``model.pt``; plus ``summary.csv`` for the whole sweep.

Usage:
    python scripts/train_single_regime.py --variant smoke
    python scripts/train_single_regime.py
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from few.baselines.dijkstra import QueueAwareDijkstra, RandomValid, StaticDijkstra
from few.env.network import AttributeConfig
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import (TEST_BLOCK, VALIDATION_BLOCK, eval_seeds, p_norm, p_norm_paired, run_episodes,
                              summarize)
from few.policies.encoders import build_model
from few.policies.imitation import ImitationConfig, train_imitation
from few.policies.ppo import ModelPolicy, PPOConfig, VecRouting, train_ppo
from few.shifts.bases import base_regime
from few.shifts.regime import family_norms
from few.utils.runlog import finish_run, load_config, make_run_dir, set_seeds


def attr_for(setting: dict) -> AttributeConfig:
    c = int(setting["capacity_max"])
    return AttributeConfig(capacity_max=c, capacity_uniform_choices=tuple(sorted({max(1, c // 4), max(1, c // 2), c})))


def pick_device(name: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def setup(cfg: dict, topo: str, fdist: bool):
    st = cfg["base_setting"]
    base = base_regime(topo, attr_for(st), st["target_max_util"], seed=int(cfg["regime_seed"]))
    env_cfg = EnvConfig(k_hops=int(cfg["env"]["k_hops"]), p_fail=float(cfg["env"]["p_fail"]),
                        use_distance_feature=fdist, norms=family_norms(base))
    return base, env_cfg


def run_one(job: tuple) -> dict:
    cfg, topo, method, seed, out_root = job
    torch.set_num_threads(int(cfg["torch_threads"]))
    set_seeds(int(seed))
    device = pick_device(cfg["device"])
    out = Path(out_root) / topo / method["name"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    base, env_cfg = setup(cfg, topo, bool(method["fdist"]))
    inst = base.to_instance()
    node_dim = 6 if method["fdist"] else 5
    model = build_model(method["encoder"], node_dim, hidden=int(cfg["model"]["hidden"]),
                        layers=int(cfg["env"]["k_hops"]))
    val_env = RoutingEnv(inst, env_cfg)
    val_seeds = eval_seeds(int(cfg["eval"]["val_episodes"]), block=VALIDATION_BLOCK)
    val_ref = run_episodes(val_env, QueueAwareDijkstra(), val_seeds)

    def evaluate(m) -> dict:
        df = run_episodes(val_env, ModelPolicy(m, device), val_seeds)
        s, pp = summarize(df), p_norm_paired(df, val_ref)
        return {"delivery": s["delivery_rate"], "return": s["mean_return"], "p_norm_delivery": pp["p_norm_delivery"],
                "p_norm_latency_paired": pp["p_norm_latency_paired"], "p_norm_combined": pp["p_norm_combined"]}

    t0 = time.time()
    if method["trainer"] == "ppo":
        pcfg = PPOConfig(**cfg["ppo"])
        vec = VecRouting(lambda i: RoutingEnv(inst, env_cfg), pcfg.num_envs, seed=int(seed))
        logs = train_ppo(model, vec, pcfg, device, evaluate=evaluate)
        train_cfg = pcfg.to_dict()
    else:
        icfg = ImitationConfig(**cfg["imitation"])
        vec = VecRouting(lambda i: RoutingEnv(inst, env_cfg), 16, seed=int(seed))
        logs = train_imitation(model, vec, icfg, seed=int(seed), device=device, evaluate=evaluate)
        train_cfg = icfg.to_dict()
    train_seconds = time.time() - t0
    pd.DataFrame(logs).to_csv(out / "train_log.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "encoder": method["encoder"], "node_dim": node_dim,
                "hidden": int(cfg["model"]["hidden"]), "layers": int(cfg["env"]["k_hops"])}, out / "model.pt")

    # ---- test: same seeds for every policy (CRN)
    test_env = RoutingEnv(inst, env_cfg)
    seeds = eval_seeds(int(cfg["eval"]["test_episodes"]), block=TEST_BLOCK)
    dfs = {"policy": run_episodes(test_env, ModelPolicy(model.to(device).eval(), device), seeds),
           "dijkstra_queue_aware": run_episodes(test_env, QueueAwareDijkstra(), seeds),
           "dijkstra_static": run_episodes(test_env, StaticDijkstra(), seeds),
           "random_valid": run_episodes(test_env, RandomValid(int(seed)), seeds)}
    pd.concat([d.assign(agent=k) for k, d in dfs.items()]).to_csv(out / "test_episodes.csv", index=False)
    ref = dfs["dijkstra_queue_aware"]
    row = {"topology": topo, "method": method["name"], "encoder": method["encoder"], "fdist": bool(method["fdist"]),
           "trainer": method["trainer"], "seed": int(seed), "train_seconds": round(train_seconds, 1),
           "env_steps": int(logs[-1].get("global_step", logs[-1].get("env_steps", 0))),
           "params": int(sum(p.numel() for p in model.parameters())), "device": device}
    if method["trainer"] == "ppo":
        row["train_sps"] = float(logs[-1]["sps"])
        row["rollout_sps"] = float(np.mean([l["rollout_sps"] for l in logs]))
    for k, d in dfs.items():
        s = summarize(d)
        pp = p_norm_paired(d, ref)
        row.update({f"{k}_delivery": s["delivery_rate"], f"{k}_latency": s["mean_latency_ticks"],
                    f"{k}_return": s["mean_return"], f"{k}_p_norm_delivery": pp["p_norm_delivery"],
                    f"{k}_p_norm_latency_paired": pp["p_norm_latency_paired"],
                    f"{k}_p_norm_latency_unpaired": p_norm(s, summarize(ref))["p_norm_latency"],
                    f"{k}_p_norm_combined": pp["p_norm_combined"]})
    (out / "summary.json").write_text(json.dumps({"row": row, "train_config": train_cfg,
                                                  "env_config": env_cfg.__dict__, "regime": base.name,
                                                  "regime_meta": base.meta}, indent=1, default=str))
    print(f"  {topo:10s} {method['name']:22s} seed{seed}: P_norm del {row['policy_p_norm_delivery']:.3f} "
          f"lat {row['policy_p_norm_latency_paired']:.3f}  ({train_seconds:.0f}s)", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/single_regime.yaml")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config), args.variant)
    set_seeds(int(cfg["seeds"][0]))
    run = make_run_dir("single_regime", cfg, int(cfg["seeds"][0]))
    jobs = [(cfg, t, m, s, str(run)) for t in cfg["topologies"] for m in cfg["methods"] for s in cfg["seeds"]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        rows = list(ex.map(run_one, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(run / "summary.csv", index=False)
    cols = ["policy_p_norm_delivery", "policy_p_norm_latency_paired", "policy_p_norm_combined",
            "dijkstra_static_p_norm_combined", "random_valid_p_norm_combined"]
    agg = df.groupby(["topology", "method"])[cols].agg(["mean", "std"])
    agg.to_csv(run / "summary_by_method.csv")
    print(agg.round(3).to_string())
    finish_run(run, {"runs": len(df), "seconds": round(time.time() - t0, 1)})
    print("results:", run)


if __name__ == "__main__":
    main()
