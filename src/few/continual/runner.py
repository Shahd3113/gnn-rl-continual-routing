"""Run one policy through one stage sequence with one continual method (E2/E4).

Methods (proposal §6.2, course scope):
* ``ft``      sequential fine-tuning: PPO on the new regime only;
* ``uniform`` fine-tuning + uniform reservoir replay;
* ``dfr``     fine-tuning + drift- and forgetting-aware replay (§6.3);
* ``pr``      periodic retraining from scratch (assignment baseline, added in the final phase):
  every ``pr_period`` stages the network is re-initialised and trained with PPO for
  ``pr_steps`` on a balanced mixture of all regimes seen so far (past regimes are played as
  seeded scenarios from an unbounded memory); in the other stages it is deployed unchanged.

Every stage has the same environment-step budget for all methods; replay episodes are
part of that budget (a fixed share of the environment slots plays stored scenarios).
After each stage the policy is tested on the test seeds of *every* regime of the sequence,
which gives the accuracy matrix A (rows: regimes, columns: stages).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from few.continual.memory import ReplayEnv, ScenarioMemory, dfr_probabilities, scenario_seed
from few.continual.metrics import adaptation_speed, summary_metrics
from few.continual.sequences import StageSequence
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.batched import run_episodes_batched
from few.eval.harness import TEST_BLOCK, VALIDATION_BLOCK, eval_seeds, p_norm_paired, summarize
from few.policies.ppo import PPOConfig, VecRouting, train_ppo
from few.shifts.library import crc_key
from few.utils.runlog import set_seeds

METHODS = ("ft", "uniform", "dfr", "pr")


@dataclass
class ContinualConfig:
    method: str = "ft"
    stage_steps: int = 40_960
    replay_fraction: float = 0.25          # share of environment slots that replay (DFR 🟡 default)
    budget: int = 160                      # stored scenarios in total
    scenarios_per_stage: int = 2_000       # stream length each regime contributes to the memory
    lam_d: float = 0.5
    lam_f: float = 0.5
    tau: float = 5.0
    floor: float = 0.05
    refresh_updates: int = 5               # DFR: re-probe past regimes every this many updates
    probe_episodes: int = 30               # DFR probe set per regime (validation seeds)
    test_episodes: int = 200               # A-matrix test set per regime
    val_episodes: int = 50                 # adaptation curve on the current regime
    eval_every_updates: int = 2
    eval_width: int = 32
    pr_period: int = 2                     # PR: retrain at stages j with j % pr_period == 0
    pr_steps: int = 300_000                # PR: from-scratch budget (= Phase 2 stage-0 budget)
    pr_eval_every_updates: int = 10        # PR: validation period during a retrain
    # Revision R5 (docs/research/REVISION_PROTOCOL.md): one-factor variants of PR. Defaults = original PR.
    pr_reinit: bool = True                 # False: keep training the current weights at a retrain stage
    pr_memory: str = "unbounded"           # "reservoir": PR replays from the same 160-scenario reservoir as uniform
    ppo: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def env_config_for(seq: StageSequence, k_hops: int, fdist: bool, reward_mode: str = "default") -> EnvConfig:
    from few.shifts.regime import family_norms
    return EnvConfig(k_hops=k_hops, p_fail=0.0, use_distance_feature=fdist, norms=family_norms(seq.regimes[0]),
                     reward_mode=reward_mode)


def reference_frames(seq: StageSequence, env_cfg: EnvConfig, test_n: int, val_n: int) -> dict:
    """Queue-aware Dijkstra on every regime's test and validation seeds (P_norm references)."""
    from few.baselines.dijkstra import QueueAwareDijkstra
    from few.eval.harness import run_episodes
    out = {}
    for j, r in enumerate(seq.regimes):
        env = RoutingEnv(r.to_instance(), env_cfg)
        out[j] = {"test": run_episodes(env, QueueAwareDijkstra(), eval_seeds(test_n, TEST_BLOCK)),
                  "val": run_episodes(env, QueueAwareDijkstra(), eval_seeds(val_n, VALIDATION_BLOCK))}
    return out


class _Evaluator:
    """Batched greedy evaluation of a model on any regime of the sequence, against Dijkstra."""

    def __init__(self, seq: StageSequence, env_cfg: EnvConfig, refs: dict, width: int, device):
        self.insts = [r.to_instance() for r in seq.regimes]
        self.env_cfg, self.refs, self.width, self.device = env_cfg, refs, width, device
        self._envs: dict[int, list[RoutingEnv]] = {}

    def envs(self, k: int) -> list[RoutingEnv]:
        if k not in self._envs:
            self._envs[k] = [RoutingEnv(self.insts[k], self.env_cfg) for _ in range(self.width)]
        return self._envs[k]

    def score(self, model: nn.Module, k: int, split: str, n: int | None = None) -> dict:
        ref = self.refs[k][split]
        seeds = list(ref["seed"])[: n or len(ref)]
        df = run_episodes_batched(None, model, seeds, self.device, envs=self.envs(k))
        pp = p_norm_paired(df, ref.iloc[: len(seeds)])
        s = summarize(df)
        return {"p_norm_combined": pp["p_norm_combined"], "p_norm_delivery": pp["p_norm_delivery"],
                "p_norm_latency_paired": pp["p_norm_latency_paired"], "delivery": s["delivery_rate"],
                "return": s["mean_return"]}


def run_sequence(seq: StageSequence, model: nn.Module, cfg: ContinualConfig, run_seed: int, env_cfg: EnvConfig,
                 refs: dict, m_pairs: pd.DataFrame | None, device="cpu", log=print, on_stage_end=None,
                 model_factory=None) -> dict:
    """Train ``model`` through stages 1..K of ``seq`` with ``cfg.method``; return logs and metrics.

    ``on_stage_end(j, model)`` (optional) is called after stage j is trained and tested; Phase 4
    uses it to save intermediate policies. It must not touch any random state.
    ``model_factory()`` (required for ``pr``) returns a freshly initialised network of the
    same architecture; its weights are copied into ``model`` at each retrain.
    """
    if cfg.method not in METHODS:
        raise ValueError(cfg.method)
    if cfg.method == "pr" and model_factory is None and cfg.pr_reinit:
        raise ValueError("method 'pr' needs model_factory")
    if cfg.pr_memory not in ("unbounded", "reservoir"):
        raise ValueError(f"pr_memory {cfg.pr_memory!r}")
    if cfg.method != "pr" and (not cfg.pr_reinit or cfg.pr_memory != "unbounded"):
        raise ValueError("pr_reinit / pr_memory apply to method 'pr' only")
    set_seeds(run_seed)
    K = len(seq.regimes) - 1
    ev = _Evaluator(seq, env_cfg, refs, cfg.eval_width, device)
    insts = ev.insts
    model.to(device)
    t_start = time.time()

    a_rows = []

    def test_all(stage: int) -> None:
        for i in range(K + 1):
            a_rows.append({"regime": i, "stage": stage, **ev.score(model, i, "test")})

    test_all(0)
    memory = None
    if cfg.method in ("uniform", "dfr") or (cfg.method == "pr" and cfg.pr_memory == "reservoir"):
        memory = ScenarioMemory(cfg.budget, "per_regime" if cfg.method == "dfr" else "uniform",
                                np.random.default_rng(crc_key(run_seed, seq.name, seq.family, cfg.method, "memory")))
        for k in range(cfg.scenarios_per_stage):
            memory.add(0, scenario_seed(run_seed, 0, k))

    if cfg.method == "pr":
        pcfg = PPOConfig(**{**cfg.ppo, "total_steps": cfg.pr_steps, "eval_every_updates": cfg.pr_eval_every_updates})
    else:
        pcfg = PPOConfig(**{**cfg.ppo, "total_steps": cfg.stage_steps, "eval_every_updates": cfg.eval_every_updates})
    train_logs, curves, dfr_log, replay_counts = [], [], [], []
    best_probe: dict[int, float] = {}
    steps_by_stage: dict[int, int] = {}

    def finish_stage(j: int) -> None:
        test_all(j)
        if on_stage_end is not None:
            on_stage_end(j, model)
        if memory is not None:
            for k in range(cfg.scenarios_per_stage):
                memory.add(j, scenario_seed(run_seed, j, k))
        log(f"    stage {j}/{K}: A[j,j]={a_rows[-(K + 1) + j]['p_norm_combined']:.3f} "
            f"A[0,j]={a_rows[-(K + 1)]['p_norm_combined']:.3f}")

    for j in range(1, K + 1):
        set_seeds(run_seed * 100 + j)
        if cfg.method == "pr" and j % cfg.pr_period != 0:
            # deployed unchanged: no training in this stage
            curves.append({"stage": j, "update": 0, "step": 0, **ev.score(model, j, "val")})
            steps_by_stage[j] = 0
            finish_stage(j)
            continue
        if cfg.method == "pr":
            if cfg.pr_reinit:
                fresh = model_factory()
                model.load_state_dict(fresh.state_dict())
            # same mixture with or without re-initialisation (R5: one factor at a time)
            n_rep = pcfg.num_envs - max(1, int(round(pcfg.num_envs / (j + 1))))
        else:
            n_rep = 0 if cfg.method == "ft" else max(1, int(round(cfg.replay_fraction * pcfg.num_envs)))
        n_cur = pcfg.num_envs - n_rep
        probs: dict[int, float] = {}
        rng = np.random.default_rng(crc_key(run_seed, seq.name, seq.family, cfg.method, j, "sampler"))

        def probe_and_update(update: int) -> None:
            cur = {k: ev.score(model, k, "val", cfg.probe_episodes)["p_norm_combined"] for k in range(j)}
            for k, v in cur.items():
                best_probe[k] = max(best_probe.get(k, -np.inf), v)
            forget = {k: best_probe[k] - cur[k] for k in cur}
            drift = {k: float(m_pairs.loc[(k, j), "M"]) for k in range(j)}
            probs.clear()
            probs.update(dfr_probabilities(drift, forget, cfg.lam_d, cfg.lam_f, cfg.tau, cfg.floor))
            for k in range(j):
                dfr_log.append({"stage": j, "update": update, "regime": k, "drift": drift[k], "probe": cur[k],
                                "best": best_probe[k], "forgetting": forget[k], "p": probs[k]})

        if cfg.method == "dfr":
            probe_and_update(0)

        def sampler():
            if cfg.method == "pr" and cfg.pr_memory == "reservoir":
                return memory.sample_uniform()
            if cfg.method == "pr":           # unbounded memory: any scenario of any past regime
                k = int(rng.integers(0, j))
                return k, scenario_seed(run_seed, k, int(rng.integers(0, cfg.scenarios_per_stage)))
            if cfg.method == "uniform":
                return memory.sample_uniform()
            ks = sorted(probs)
            k = int(rng.choice(ks, p=np.array([probs[x] for x in ks])))
            return memory.sample_from(k)

        replay_slots: list[ReplayEnv] = []

        def make_env(i: int):
            if i < n_cur:
                return RoutingEnv(insts[j], env_cfg)
            slot = ReplayEnv({k: RoutingEnv(insts[k], env_cfg) for k in range(j)}, sampler)
            replay_slots.append(slot)
            return slot

        vec = VecRouting(make_env, pcfg.num_envs, seed=run_seed * 100 + j)

        def evaluate(m) -> dict:
            return ev.score(m, j, "val")

        def on_update(update: int, num_updates: int, row: dict) -> None:
            if cfg.method == "dfr" and update % cfg.refresh_updates == 0 and update < num_updates:
                probe_and_update(update)

        c0 = evaluate(model)
        curves.append({"stage": j, "update": 0, "step": 0, **c0})
        logs = train_ppo(model, vec, pcfg, device, on_update=on_update, evaluate=evaluate)
        for row in logs:
            row["stage"] = j
            if "val_p_norm_combined" in row:
                curves.append({"stage": j, "update": row["update"], "step": row["global_step"],
                               **{k[4:]: v for k, v in row.items() if k.startswith("val_")}})
        train_logs += logs
        steps_by_stage[j] = int(max((r.get("global_step", 0) for r in logs), default=0))
        for slot in replay_slots:
            for k, c in slot.counts.items():
                replay_counts.append({"stage": j, "regime": k, "episodes": c})
        finish_stage(j)

    A_long = pd.DataFrame(a_rows)
    A = A_long.pivot(index="regime", columns="stage", values="p_norm_combined").to_numpy()
    A_del = A_long.pivot(index="regime", columns="stage", values="p_norm_delivery").to_numpy()
    curves_df = pd.DataFrame(curves)
    speeds = {f"adapt_steps_stage{j}": adaptation_speed(curves_df[curves_df.stage == j]) for j in range(1, K + 1)}
    speeds_c = {f"adapt_steps_combined_stage{j}": adaptation_speed(curves_df[curves_df.stage == j], "p_norm_combined")
                for j in range(1, K + 1)}
    metrics = summary_metrics(A)
    metrics.update({f"{k}_delivery": v for k, v in summary_metrics(A_del).items()})
    if cfg.method == "pr":                   # no adaptation in deploy-only stages: speed undefined
        for j in range(1, K + 1):
            if steps_by_stage[j] == 0:
                speeds[f"adapt_steps_stage{j}"] = speeds_c[f"adapt_steps_combined_stage{j}"] = float("nan")
    metrics["adapt_steps_mean"] = float(np.nanmean(list(speeds.values())))
    metrics["adapt_steps_combined_mean"] = float(np.nanmean(list(speeds_c.values())))
    metrics.update(speeds)
    metrics.update(speeds_c)
    metrics["env_steps_total"] = int(sum(steps_by_stage.values()))
    metrics["stored_scenarios"] = (memory.size() if memory is not None
                                   else (K + 1) * cfg.scenarios_per_stage if cfg.method == "pr" else 0)  # pr: unbounded
    metrics["seconds"] = round(time.time() - t_start, 1)
    return {"A_long": A_long, "train_log": pd.DataFrame(train_logs), "curves": curves_df,
            "dfr_log": pd.DataFrame(dfr_log), "replay_counts": pd.DataFrame(replay_counts), "metrics": metrics}


def save_model(model: nn.Module, meta: dict, path: Path) -> None:
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_model(path: Path, device="cpu") -> tuple[nn.Module, dict]:
    from few.policies.encoders import build_model
    ck = torch.load(path, map_location=device)
    m = build_model(ck["encoder"], ck["node_dim"], hidden=ck["hidden"], layers=ck["layers"])
    m.load_state_dict(ck["state_dict"])
    return m, {k: v for k, v in ck.items() if k != "state_dict"}
