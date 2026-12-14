"""CleanRL-style PPO for graph routing policies, in one file (proposal §6, stack rule).

Follows CleanRL's ``ppo.py`` structure: N synchronous environments, rollouts of T steps,
GAE(λ), K epochs of minibatch updates with the clipped surrogate, clipped value loss,
entropy bonus, global-norm gradient clipping, advantage normalisation, linear LR decay.
Differences from CleanRL, all forced by the graph observations:
* observations are variable-size subgraphs, stored as ``Step`` objects and re-batched per
  minibatch with ``collate``;
* the action space is "one of the current node's neighbours", a masked categorical whose
  width is padded to the largest out-degree in the batch.

Environments run in *training mode*: the network keeps running between episodes, and each
environment copy has its own training seed (below the evaluation seed range).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from few.env.routing_env import RoutingEnv
from few.eval.harness import EVAL_SEED_OFFSET
from few.policies.batching import Step, collate


@dataclass
class PPOConfig:
    total_steps: int = 300_000
    num_envs: int = 16
    num_steps: int = 128              # rollout length per environment
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    target_kl: float | None = None
    eval_every_updates: int = 10      # validation evaluation period (0 = never)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- vectorised envs
class VecRouting:
    """N copies of a routing environment stepped in lock-step with automatic reset."""

    def __init__(self, make_env: Callable[[int], RoutingEnv], num_envs: int, seed: int):
        if seed * 1000 + num_envs >= EVAL_SEED_OFFSET:
            raise ValueError("training seeds would overlap the evaluation seed range")
        self.envs = [make_env(i) for i in range(num_envs)]
        self.cur: list[Step] = []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=seed * 1000 + i)
            self.cur.append(self._ensure_valid(env, obs, info))
        self.ep_returns = np.zeros(num_envs)
        self.ep_lens = np.zeros(num_envs, dtype=np.int64)
        self.finished: list[dict] = []

    @staticmethod
    def _ensure_valid(env, obs, info) -> Step:
        while not info["action_mask"].any():     # source cut off by failures: draw another packet
            obs, info = env.reset()
        return Step.from_env(obs, info)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rewards = np.zeros(len(self.envs), np.float32)
        dones = np.zeros(len(self.envs), np.float32)
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            obs, r, term, trunc, info = env.step(int(a))
            rewards[i] = r
            self.ep_returns[i] += r
            self.ep_lens[i] += 1
            if term or trunc:
                dones[i] = 1.0
                self.finished.append({"return": self.ep_returns[i], "length": int(self.ep_lens[i]),
                                      "delivered": bool(info.get("delivered", False)), "outcome": info.get("outcome")})
                self.ep_returns[i], self.ep_lens[i] = 0.0, 0
                obs, info = env.reset()
            self.cur[i] = self._ensure_valid(env, obs, info)
        return rewards, dones

    def pop_finished(self) -> list[dict]:
        out, self.finished = self.finished, []
        return out


# ---------------------------------------------------------------------- PPO
def act(model: nn.Module, steps: list[Step], device, greedy: bool = False):
    """Sample (or argmax) actions for a list of observations."""
    with torch.no_grad():
        logits, value = model(collate(steps, device))
        dist = Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a.cpu().numpy(), dist.log_prob(a).cpu().numpy(), value.cpu().numpy()


def train_ppo(model: nn.Module, vec: VecRouting, cfg: PPOConfig, device="cpu",
              on_update: Callable[[int, int, dict], None] | None = None,
              evaluate: Callable[[nn.Module], dict] | None = None) -> list[dict]:
    """Run PPO; returns one log row per update (training statistics and optional validation)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    n, t_len = cfg.num_envs, cfg.num_steps
    batch_size = n * t_len
    mb_size = batch_size // cfg.num_minibatches
    num_updates = max(1, cfg.total_steps // batch_size)
    logs, global_step, t0 = [], 0, time.time()
    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)
        obs_buf: list[list[Step]] = []
        act_buf = np.zeros((t_len, n), np.int64)
        logp_buf = np.zeros((t_len, n), np.float32)
        val_buf = np.zeros((t_len, n), np.float32)
        rew_buf = np.zeros((t_len, n), np.float32)
        done_buf = np.zeros((t_len, n), np.float32)
        t_roll = time.time()
        model.eval()
        for t in range(t_len):
            steps = list(vec.cur)
            obs_buf.append(steps)
            a, lp, v = act(model, steps, device)
            act_buf[t], logp_buf[t], val_buf[t] = a, lp, v
            rew_buf[t], done_buf[t] = vec.step(a)
            global_step += n
        _, _, next_val = act(model, list(vec.cur), device)
        t_roll = time.time() - t_roll

        # GAE. done_buf[t] = 1 means the episode ended at step t (no bootstrap past it).
        adv = np.zeros_like(rew_buf)
        last = np.zeros(n, np.float32)
        for t in reversed(range(t_len)):
            nv = next_val if t == t_len - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * nv * nonterm - val_buf[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + val_buf

        flat_obs = [s for row in obs_buf for s in row]
        b_act = torch.as_tensor(act_buf.reshape(-1), device=device)
        b_logp = torch.as_tensor(logp_buf.reshape(-1), device=device)
        b_adv = torch.as_tensor(adv.reshape(-1), device=device)
        b_ret = torch.as_tensor(ret.reshape(-1), device=device)
        b_val = torch.as_tensor(val_buf.reshape(-1), device=device)

        model.train()
        idx = np.arange(batch_size)
        clipfracs, stats = [], {}
        t_upd = time.time()
        for epoch in range(cfg.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, batch_size, mb_size):
                mb = idx[start:start + mb_size]
                g = collate([flat_obs[i] for i in mb], device)
                logits, newv = model(g)
                dist = Categorical(logits=logits)
                newlogp = dist.log_prob(b_act[mb])
                entropy = dist.entropy().mean()
                ratio = (newlogp - b_logp[mb]).exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (newlogp - b_logp[mb])).mean()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                mb_adv = b_adv[mb]
                if cfg.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                if cfg.clip_vloss:
                    v_clip = b_val[mb] + torch.clamp(newv - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((newv - b_ret[mb]) ** 2, (v_clip - b_ret[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newv - b_ret[mb]) ** 2).mean()
                loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
            if cfg.target_kl is not None and approx_kl.item() > cfg.target_kl:
                break
        t_upd = time.time() - t_upd
        y_pred, y_true = b_val.cpu().numpy(), b_ret.cpu().numpy()
        var_y = np.var(y_true)
        eps = vec.pop_finished()
        row = {"update": update, "global_step": global_step, "lr": opt.param_groups[0]["lr"],
               "pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": entropy.item(),
               "approx_kl": approx_kl.item(), "clipfrac": float(np.mean(clipfracs)), "grad_norm": float(gnorm),
               "explained_var": float(1 - np.var(y_true - y_pred) / var_y) if var_y > 0 else float("nan"),
               "episodes": len(eps),
               "train_return": float(np.mean([e["return"] for e in eps])) if eps else float("nan"),
               "train_delivery": float(np.mean([e["delivered"] for e in eps])) if eps else float("nan"),
               "train_ep_len": float(np.mean([e["length"] for e in eps])) if eps else float("nan"),
               "rollout_sps": batch_size / max(t_roll, 1e-9), "update_seconds": t_upd,
               "sps": global_step / (time.time() - t0)}
        if evaluate is not None and cfg.eval_every_updates and (update % cfg.eval_every_updates == 0 or update == num_updates):
            model.eval()
            row.update({f"val_{k}": v for k, v in evaluate(model).items()})
        logs.append(row)
        if on_update:
            on_update(update, num_updates, row)
    return logs


# ---------------------------------------------------------------------- harness adapter
class ModelPolicy:
    """Use a trained model as ``policy(env, obs, info) -> action`` in the evaluation harness."""

    def __init__(self, model: nn.Module, device="cpu", greedy: bool = True, name: str = "model"):
        self.model, self.device, self.greedy, self.name = model, device, greedy, name

    def __call__(self, env, obs, info) -> int:
        a, _, _ = act(self.model, [Step.from_env(obs, info)], self.device, greedy=self.greedy)
        return int(a[0])
