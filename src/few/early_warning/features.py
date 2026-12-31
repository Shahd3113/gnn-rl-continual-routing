"""Pre-update features of a shift event (proposal §7.2). No parameter of the policy is changed.

Groups (column prefixes):
* ``d_``   shift descriptors, no rollouts: stale-routing M from the current regime (the last
  history regime), from R_0 and averaged over the history; edit fractions, spectral distance,
  capacity / latency W1, demand TV and load ratio (current → new).
* ``b_``   behaviour: zero-shot P_norm (combined, delivery, latency) on R_new, the zero-shot
  drop from the current regime, action-entropy change, disagreement with queue-aware Dijkstra.
* ``r_``   representation: similarity of the embedding covariance of old and new states,
  Mahalanobis OOD score of new embeddings under the old ones, normalised mean shift.
* ``g_``   gradient interference: cosine between the PPO policy gradient on an R_new batch and
  on an old-regime batch, and their norm ratio (one backward pass each, no step).
* ``v_``   value: TD error and explained variance on R_new, TD ratio new / old.
* ``p_``   second tier (reported separately, costs a little training): 5 gradient steps on a
  *copy*, then KL(π₀‖π) on R_new states, gain on R_new and drop on old regimes.

Seeds: evaluation episodes use the FEATURE block (disjoint from the TEST block of the labels
and the VALIDATION block of DFR probes); stochastic rollouts use the reserved training seeds
``FEATURE_ENV_SEED`` (environment seeds 3,000,000+), disjoint from every action run.
M uses the calibration block, as everywhere else in the project.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from few.baselines.dijkstra import QueueAwareDijkstra
from few.early_warning.actions import RegimeSet
from few.env.routing_env import RoutingEnv
from few.eval.harness import CALIBRATION_BLOCK, FEATURE_BLOCK, eval_seeds, p_norm_paired
from few.policies.batching import Step, collate
from few.policies.ppo import VecRouting
from few.shifts.descriptive import describe_shift
from few.shifts.regime import Regime
from few.shifts.stale_routing import FrozenTable, stale_routing_magnitude
from few.utils.runlog import set_seeds

FEATURE_ENV_SEED = 3000
FEATURE_GROUPS = ("d", "b", "r", "g", "v")       # zero-update tier
PROBE_GROUP = "p"                                # cheap-probe tier


# ---------------------------------------------------------------------- descriptors
def drift_and_descriptors(history: list[Regime], new: Regime, env_cfg, episodes: int, table_seed: int) -> tuple[dict, dict]:
    """M(R_k → R_new) for every history regime (DFR drift) and the descriptor features."""
    seeds = eval_seeds(episodes, CALIBRATION_BLOCK)
    drift = {}
    for k, r in enumerate(history):
        m = stale_routing_magnitude(r, new, seeds, env_cfg, table=FrozenTable.build(r, seed=table_seed),
                                    variants=("repair",))
        drift[k] = float(m["M"])
    feats = {"d_M_cur": drift[len(history) - 1], "d_M_base": drift[0], "d_M_hist_mean": float(np.mean(list(drift.values())))}
    feats.update({f"d_{k}": v for k, v in describe_shift(history[-1], new).items()})
    return drift, feats


# ---------------------------------------------------------------------- greedy rollouts
def greedy_rollouts(model: nn.Module, inst, env_cfg, seeds: list[int], dijkstra: bool) -> tuple[list, list[Step], list[bool]]:
    """Greedy episodes on fixed seeds; returns episode rows, every visited state, and per state
    whether the policy's choice equals queue-aware Dijkstra's (if ``dijkstra``)."""
    env = RoutingEnv(inst, env_cfg)
    ref = QueueAwareDijkstra()
    rows, states, agree = [], [], []
    model.eval()
    for sd in seeds:
        obs, info = env.reset(seed=sd, options={"eval": True})
        ret, done, outcome = 0.0, bool(info.get("dead_on_arrival", False)), "dead_on_arrival"
        while not done:
            st = Step.from_env(obs, info)
            with torch.no_grad():
                logits, _ = model(collate([st]))
            a = int(logits.argmax(-1)[0])
            states.append(st)
            if dijkstra:
                agree.append(a == ref(env, obs, info))
            obs, r, term, trunc, info = env.step(a)
            ret += r
            done = term or trunc
            if done:
                outcome = info["outcome"]
        rows.append({"seed": sd, "outcome": outcome, "delivered": outcome == "delivered", "hops": env.hops,
                     "latency_ticks": env.latency_ticks if outcome == "delivered" else np.nan, "return": ret})
    return rows, states, agree


def _p_norm(rows: list, ref) -> dict:
    import pandas as pd
    return p_norm_paired(pd.DataFrame(rows), ref.iloc[: len(rows)])


def _entropy_and_embed(model: nn.Module, states: list[Step], chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    ents, embs = [], []
    with torch.no_grad():
        for i in range(0, len(states), chunk):
            g = collate(states[i:i + chunk])
            logits, _ = model(g)
            ents.append(Categorical(logits=logits).entropy().numpy())
            if hasattr(model, "embed"):
                embs.append(model.embed(g)[g.center].numpy())
    return np.concatenate(ents), (np.concatenate(embs) if embs else np.zeros((0, 0)))


def representation_features(e_old: np.ndarray, e_new: np.ndarray, seed: int = 0) -> dict:
    """Covariance alignment, Mahalanobis OOD ratio and normalised mean shift.

    # DEVIATION: linear CKA compares two representations of the *same* inputs; here the inputs
    # differ (old vs new states, same network). The analogue used is the alignment of the two
    # centred covariance matrices, tr(C_o C_n) / (‖C_o‖_F ‖C_n‖_F), which equals 1 when the
    # embedding distributions share their second-moment structure.
    """
    if e_old.size == 0 or e_new.size == 0:
        return {"r_cov_alignment": np.nan, "r_mahalanobis_ratio": np.nan, "r_mean_shift": np.nan}
    from sklearn.covariance import LedoitWolf
    co = np.cov(e_old, rowvar=False)
    cn = np.cov(e_new, rowvar=False)
    align = float(np.trace(co @ cn) / (np.linalg.norm(co) * np.linalg.norm(cn) + 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(e_old))
    fit, hold = e_old[idx[: len(idx) // 2]], e_old[idx[len(idx) // 2:]]
    lw = LedoitWolf().fit(fit)
    m_new = float(np.mean(lw.mahalanobis(e_new)))
    m_hold = float(np.mean(lw.mahalanobis(hold)))
    shift = float(np.linalg.norm(e_new.mean(0) - e_old.mean(0)) / np.sqrt(np.trace(co) + 1e-12))
    return {"r_cov_alignment": align, "r_mahalanobis_ratio": m_new / max(m_hold, 1e-12), "r_mean_shift": shift}


# ---------------------------------------------------------------------- stochastic batches
def rollout_batch(model: nn.Module, make_env, num_envs: int, steps: int, seed: int, gamma: float = 0.99,
                  lam: float = 0.95) -> dict:
    """On-policy batch (stochastic actions) with GAE advantages, as PPO would collect it."""
    vec = VecRouting(make_env, num_envs, seed=seed)
    obs, acts, logps, vals, rews, dones = [], [], [], [], [], []
    model.eval()
    for _ in range(steps):
        cur = list(vec.cur)
        with torch.no_grad():
            logits, v = model(collate(cur))
            dist = Categorical(logits=logits)
            a = dist.sample()
        obs.append(cur)
        acts.append(a.numpy())
        logps.append(dist.log_prob(a).numpy())
        vals.append(v.numpy())
        r, d = vec.step(a.numpy())
        rews.append(r)
        dones.append(d)
    with torch.no_grad():
        _, nv = model(collate(list(vec.cur)))
    vals, rews, dones = np.array(vals), np.array(rews), np.array(dones)
    adv = np.zeros_like(rews)
    last = np.zeros(num_envs, np.float32)
    td = np.zeros_like(rews)
    for t in reversed(range(steps)):
        nxt = nv.numpy() if t == steps - 1 else vals[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rews[t] + gamma * nxt * nonterm - vals[t]
        td[t] = delta
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return {"obs": [s for row in obs for s in row], "act": np.array(acts).reshape(-1),
            "logp": np.array(logps).reshape(-1), "val": vals.reshape(-1), "adv": adv.reshape(-1),
            "ret": (adv + vals).reshape(-1), "td": td.reshape(-1)}


def _flat_grad(model: nn.Module, loss: torch.Tensor) -> np.ndarray:
    model.zero_grad()
    loss.backward()
    g = [p.grad.reshape(-1) if p.grad is not None else torch.zeros(p.numel()) for p in model.parameters()]
    model.zero_grad()
    return torch.cat(g).detach().numpy().copy()


def policy_and_value_grads(model: nn.Module, b: dict) -> tuple[np.ndarray, np.ndarray]:
    """PPO policy-gradient (surrogate at ratio 1) and value-loss gradients; no optimiser step."""
    g = collate(b["obs"])
    adv = torch.as_tensor(b["adv"])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logits, v = model(g)
    logp = Categorical(logits=logits).log_prob(torch.as_tensor(b["act"]))
    g_pg = _flat_grad(model, -(adv * logp).mean())
    logits, v = model(g)
    g_v = _flat_grad(model, 0.5 * ((v - torch.as_tensor(b["ret"])) ** 2).mean())
    return g_pg, g_v


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _explained_var(pred: np.ndarray, target: np.ndarray) -> float:
    v = np.var(target)
    return float(1 - np.var(target - pred) / v) if v > 0 else float("nan")


# ---------------------------------------------------------------------- cheap probe
def cheap_probe(model: nn.Module, b_new: dict, rs: RegimeSet, n_new: int, n_old: int, steps: int = 5,
                lr: float = 3e-4, clip: float = 0.2) -> dict:
    """Second tier: ``steps`` PPO minibatch steps on a copy, then KL(π₀‖π), gain and drop."""
    m1 = copy.deepcopy(model)
    opt = torch.optim.Adam(m1.parameters(), lr=lr, eps=1e-5)
    n = len(b_new["obs"])
    idx = np.random.default_rng(0).permutation(n)
    mb = n // 4
    adv_all = torch.as_tensor(b_new["adv"])
    for s in range(steps):
        sel = idx[(s % 4) * mb:(s % 4 + 1) * mb]
        g = collate([b_new["obs"][i] for i in sel])
        logits, v = m1(g)
        dist = Categorical(logits=logits)
        lp = dist.log_prob(torch.as_tensor(b_new["act"][sel]))
        ratio = (lp - torch.as_tensor(b_new["logp"][sel])).exp()
        a = adv_all[sel]
        a = (a - a.mean()) / (a.std() + 1e-8)
        pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
        loss = pg + 0.5 * 0.5 * ((v - torch.as_tensor(b_new["ret"][sel])) ** 2).mean() - 0.01 * dist.entropy().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m1.parameters(), 0.5)
        opt.step()
    with torch.no_grad():
        g = collate(b_new["obs"][:2048])
        l0, _ = model(g)
        l1, _ = m1(g)
        p0 = torch.softmax(l0, -1)
        kl = (p0 * (torch.log_softmax(l0, -1) - torch.log_softmax(l1, -1))).sum(-1)
        kl = float(kl[g.mask.any(-1)].mean())
    h = rs.h
    new_b = rs.score(model, h, "feat", n_new)["p_norm_combined"]
    new_a = rs.score(m1, h, "feat", n_new)["p_norm_combined"]
    drops = [rs.score(model, k, "feat", n_old)["p_norm_combined"] - rs.score(m1, k, "feat", n_old)["p_norm_combined"]
             for k in range(h)]
    return {"p_kl": kl, "p_gain_new": new_a - new_b, "p_drop_old": float(np.mean(drops))}


# ---------------------------------------------------------------------- all features
def event_features(model: nn.Module, rs: RegimeSet, refs_feat: list, cfg: dict, seed: int = 0) -> dict:
    """Behaviour, representation, gradient, value and probe features of one (policy, R_new) event.

    ``refs_feat[k]`` is queue-aware Dijkstra on the feature block of regime k (k = h is R_new).
    """
    set_seeds(seed)
    h = rs.h
    insts = rs.ev.insts
    n_new, n_old = int(cfg["episodes"]), int(cfg["old_episodes_per_regime"])
    rows_new, st_new, agree_new = greedy_rollouts(model, insts[h], rs.env_cfg, eval_seeds(n_new, FEATURE_BLOCK), True)
    pn = _p_norm(rows_new, refs_feat[h])
    rows_cur, _, _ = greedy_rollouts(model, insts[h - 1], rs.env_cfg, eval_seeds(n_new, FEATURE_BLOCK), False)
    pc = _p_norm(rows_cur, refs_feat[h - 1])
    st_old, agree_old = [], []
    for k in range(h):
        _, s, a = greedy_rollouts(model, insts[k], rs.env_cfg, eval_seeds(n_old, FEATURE_BLOCK), True)
        st_old += s
        agree_old += a
    ent_new, emb_new = _entropy_and_embed(model, st_new)
    ent_old, emb_old = _entropy_and_embed(model, st_old)
    f = {"b_zs_p_norm": pn["p_norm_combined"], "b_zs_delivery": pn["p_norm_delivery"],
         "b_zs_latency": pn["p_norm_latency_paired"], "b_zs_drop": pc["p_norm_combined"] - pn["p_norm_combined"],
         "b_entropy_new": float(ent_new.mean()) if ent_new.size else np.nan,
         "b_entropy_change": float(ent_new.mean() - ent_old.mean()) if ent_new.size and ent_old.size else np.nan,
         "b_dijkstra_disagree": float(1 - np.mean(agree_new)) if agree_new else np.nan,
         "b_dijkstra_disagree_change": float(np.mean(agree_old) - np.mean(agree_new)) if agree_new and agree_old else np.nan}
    f.update(representation_features(emb_old, emb_new, seed))

    ne, ns = int(cfg["grad_envs"]), int(cfg["grad_steps"])
    b_new = rollout_batch(model, lambda i: RoutingEnv(insts[h], rs.env_cfg), ne, ns, FEATURE_ENV_SEED)
    b_old = rollout_batch(model, lambda i: RoutingEnv(insts[i % h], rs.env_cfg), ne, ns, FEATURE_ENV_SEED + 1)
    gp_new, gv_new = policy_and_value_grads(model, b_new)
    gp_old, gv_old = policy_and_value_grads(model, b_old)
    f.update({"g_pg_cos": _cos(gp_new, gp_old), "g_pg_norm_ratio": float(np.linalg.norm(gp_new) / (np.linalg.norm(gp_old) + 1e-12)),
              "g_v_cos": _cos(gv_new, gv_old), "g_v_norm_ratio": float(np.linalg.norm(gv_new) / (np.linalg.norm(gv_old) + 1e-12))})
    td_new, td_old = float(np.mean(np.abs(b_new["td"]))), float(np.mean(np.abs(b_old["td"])))
    f.update({"v_td_new": td_new, "v_td_ratio": td_new / max(td_old, 1e-12),
              "v_explained_var_new": _explained_var(b_new["val"], b_new["ret"])})
    if cfg.get("probe", True):
        f.update(cheap_probe(model, b_new, rs, int(cfg["probe_new_episodes"]), int(cfg["probe_old_episodes"]),
                             int(cfg["probe_steps"])))
    return f
