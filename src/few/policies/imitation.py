"""GNN-based non-RL baseline: GraphSAGE trained to imitate queue-aware Dijkstra (proposal §8).

Training uses DAgger (Ross et al., 2011). Iteration 0 is plain behaviour cloning, where the
expert drives. In iteration i ≥ 1 the executed action comes from the expert with
probability beta**i and from the student otherwise. Every visited state is labelled with
the expert's action and added to the aggregate dataset, and the student is refit by masked
cross-entropy. The student sees only its local observation (the k-hop subgraph); the expert
sees the whole network and its queues, so a perfect copy is not always possible.

# DEVIATION: the proposal says "trained by imitation" without naming the method. DAgger is
# used rather than plain behaviour cloning because a cloned policy that leaves the expert's
# state distribution has no labels to recover from. ``iterations=1`` gives plain behaviour cloning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from few.baselines.dijkstra import QueueAwareDijkstra
from few.policies.batching import Step, collate
from few.policies.ppo import VecRouting, act


@dataclass
class ImitationConfig:
    iterations: int = 6
    steps_per_iteration: int = 20_000     # environment steps collected per DAgger iteration
    beta: float = 0.5                     # expert mixing probability = beta ** iteration
    epochs: int = 4
    batch_size: int = 256
    lr: float = 1e-3
    max_dataset: int = 200_000            # keep the most recent states if exceeded

    def to_dict(self) -> dict:
        return asdict(self)


def collect(vec: VecRouting, model: nn.Module, expert, steps: int, beta_i: float,
            rng: np.random.Generator, device) -> tuple[list[Step], list[int], dict]:
    """Roll out the mixture policy; label every visited state with the expert action."""
    obs_out, lab_out = [], []
    n = len(vec.envs)
    for _ in range(max(1, steps // n)):
        cur = list(vec.cur)
        expert_a = np.array([expert(env, None, _info_of(env)) for env in vec.envs])
        student_a, _, _ = act(model, cur, device, greedy=False)
        use_expert = rng.random(n) < beta_i
        a = np.where(use_expert, expert_a, student_a)
        obs_out += cur
        lab_out += expert_a.tolist()
        vec.step(a)
    eps = vec.pop_finished()
    return obs_out, lab_out, {"episodes": len(eps),
                              "delivery": float(np.mean([e["delivered"] for e in eps])) if eps else float("nan")}


def _info_of(env) -> dict:
    """The parts of ``info`` the expert needs (current action mask)."""
    return {"action_mask": env.action_mask()}


def fit(model: nn.Module, obs: list[Step], labels: list[int], cfg: ImitationConfig,
        opt: torch.optim.Optimizer, rng: np.random.Generator, device) -> dict:
    """Masked cross-entropy over the student's action logits."""
    model.train()
    y = torch.as_tensor(np.asarray(labels), device=device)
    idx = np.arange(len(obs))
    losses, accs = [], []
    for _ in range(cfg.epochs):
        rng.shuffle(idx)
        for s in range(0, len(idx), cfg.batch_size):
            mb = idx[s:s + cfg.batch_size]
            logits, _ = model(collate([obs[i] for i in mb], device))
            loss = F.cross_entropy(logits, y[mb])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            accs.append((logits.argmax(-1) == y[mb]).float().mean().item())
    return {"loss": float(np.mean(losses[-50:])), "train_acc": float(np.mean(accs[-50:]))}


def train_imitation(model: nn.Module, vec: VecRouting, cfg: ImitationConfig, seed: int, device="cpu",
                    evaluate=None, on_iter=None) -> list[dict]:
    """DAgger loop; returns one log row per iteration."""
    model.to(device)
    rng = np.random.default_rng(seed)
    expert = QueueAwareDijkstra()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    data_obs: list[Step] = []
    data_lab: list[int] = []
    logs, env_steps = [], 0
    for it in range(cfg.iterations):
        beta_i = cfg.beta ** it
        model.eval()
        o, l, roll = collect(vec, model, expert, cfg.steps_per_iteration, beta_i, rng, device)
        env_steps += len(o)
        data_obs += o
        data_lab += l
        if len(data_obs) > cfg.max_dataset:
            data_obs, data_lab = data_obs[-cfg.max_dataset:], data_lab[-cfg.max_dataset:]
        stats = fit(model, data_obs, data_lab, cfg, opt, rng, device)
        row = {"iteration": it, "beta": beta_i, "env_steps": env_steps, "dataset": len(data_obs),
               "rollout_delivery": roll["delivery"], **stats}
        if evaluate is not None:
            model.eval()
            row.update({f"val_{k}": v for k, v in evaluate(model).items()})
        logs.append(row)
        if on_iter:
            on_iter(it, row)
    return logs
