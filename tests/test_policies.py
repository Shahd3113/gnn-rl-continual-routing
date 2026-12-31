"""Observation batching, encoders, PPO and imitation on a toy network."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from few.baselines.dijkstra import QueueAwareDijkstra
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import eval_seeds, run_episodes, summarize
from few.policies.batching import Step, collate
from few.policies.encoders import build_model
from few.policies.imitation import ImitationConfig, train_imitation
from few.policies.ppo import ModelPolicy, PPOConfig, VecRouting, train_ppo


def _steps(env, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    obs, info = env.reset(seed=seed)
    while len(out) < n:
        out.append(Step.from_env(obs, info))
        obs, r, term, _, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        if term:
            obs, info = env.reset()
    return out


def test_collate_finds_the_right_arc_features(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(k_hops=2))
    steps = _steps(env, 20)
    g = collate(steps)
    assert g.num_graphs == 20 and g.x.shape[0] == sum(s.x.shape[0] for s in steps)
    for i, s in enumerate(steps):
        for k in np.flatnonzero(s.mask):
            row = np.flatnonzero((s.links[:, 0] == s.center) & (s.links[:, 1] == s.action_nodes[k]))[0]
            assert np.allclose(g.act_edge[i, k].numpy(), s.edge_attr[row])


@pytest.mark.parametrize("kind", ["sage", "gat", "mlp"])
def test_models_mask_and_differentiate(ring6_inst, kind):
    torch.manual_seed(0)
    env = RoutingEnv(ring6_inst, EnvConfig(k_hops=2, use_distance_feature=True))
    g = collate(_steps(env, 12))
    m = build_model(kind, 6)
    logits, value = m(g)
    assert logits.shape == g.mask.shape and value.shape == (12,)
    assert (logits[~g.mask] < -1e8).all() and torch.isfinite(logits[g.mask]).all()
    probs = torch.softmax(logits, -1)
    assert torch.allclose(probs.sum(-1), torch.ones(12)) and (probs[~g.mask] < 1e-6).all()
    (logits[g.mask].sum() + value.sum()).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_mlp_ignores_nodes_beyond_neighbours(ring6_inst):
    """Neighbour-MLP must not see information from non-neighbour nodes (no message passing)."""
    torch.manual_seed(0)
    env = RoutingEnv(ring6_inst, EnvConfig(k_hops=2))
    s = _steps(env, 1)[0]
    m = build_model("mlp", 5)
    far = [i for i in range(s.x.shape[0]) if i != s.center and i not in set(s.action_nodes[s.mask])]
    assert far, "toy observation should contain a non-neighbour node"
    s2 = Step(**{**s.__dict__, "x": s.x.copy()})
    s2.x[far] = 1.0
    l1, _ = m(collate([s]))
    l2, _ = m(collate([s2]))
    assert torch.allclose(l1, l2)


def test_vec_training_seeds_stay_below_eval_range(ring6_inst):
    with pytest.raises(ValueError):
        VecRouting(lambda i: RoutingEnv(ring6_inst, EnvConfig()), 4, seed=10_000)


def test_ppo_runs_and_is_reproducible(ring6_inst):
    def run():
        torch.manual_seed(0); np.random.seed(0)
        vec = VecRouting(lambda i: RoutingEnv(ring6_inst, EnvConfig(k_hops=2)), 4, seed=0)
        m = build_model("sage", 5)
        logs = train_ppo(m, vec, PPOConfig(total_steps=4 * 32 * 2, num_envs=4, num_steps=32, eval_every_updates=0))
        return logs, m
    l1, m1 = run()
    l2, m2 = run()
    assert len(l1) == 2 and all(np.isfinite(r["pg_loss"]) and np.isfinite(r["v_loss"]) for r in l1)
    for p, q in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p, q)


def test_imitation_learns_shortest_paths_on_idle_ring(ring6_inst):
    torch.manual_seed(0); np.random.seed(0)
    cfg = EnvConfig(k_hops=3, target_max_util=0.0, use_distance_feature=True)
    vec = VecRouting(lambda i: RoutingEnv(ring6_inst, cfg), 8, seed=0)
    m = build_model("sage", 6, layers=3)
    logs = train_imitation(m, vec, ImitationConfig(iterations=2, steps_per_iteration=1500, epochs=8), seed=0)
    assert logs[-1]["train_acc"] > 0.9
    env = RoutingEnv(ring6_inst, cfg)
    s = summarize(run_episodes(env, ModelPolicy(m.eval()), eval_seeds(60)))
    ref = summarize(run_episodes(env, QueueAwareDijkstra(), eval_seeds(60)))
    assert s["delivery_rate"] == 1.0
    assert s["mean_latency_ticks"] <= 1.1 * ref["mean_latency_ticks"]
