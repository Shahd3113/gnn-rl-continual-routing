"""Queue model, background routing, environment semantics and baselines."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_topo
from few.baselines.dijkstra import QueueAwareDijkstra, RandomValid, StaticDijkstra
from few.env.network import AttributeConfig, alive_arc_mask, background_arc_load, build_instance
from few.env.queues import ArrivalStream, QueueState, hop_ticks
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import eval_seeds, run_episodes, summarize


# ----------------------------------------------------------------- queues
def test_queue_update_and_buffer_drop():
    qs = QueueState(capacity=np.array([2]), buffer=np.array([3]))
    qs.advance(np.array([[5]]))          # 5 arrive, 2 served -> 3 left, fits buffer
    assert qs.q[0] == 3 and qs.drops[0] == 0
    qs.advance(np.array([[4]]))          # 3+4-2 = 5 > 3 -> 2 dropped
    assert qs.q[0] == 3 and qs.drops[0] == 2
    qs.advance(np.array([[0], [0]]))     # drains 2 per tick
    assert qs.q[0] == 0


def test_hop_ticks():
    assert hop_ticks(q=0, a=0, c=4, latency=3) == 3     # served in the tick it arrives
    assert hop_ticks(q=3, a=1, c=4, latency=3) == 4     # 4 packets ahead fill this tick's 4 slots
    assert hop_ticks(q=2, a=1, c=4, latency=3) == 3


def test_arrival_stream_independent_of_consumption():
    rates = np.array([0.5, 2.0, 0.1])
    a = ArrivalStream(rates, 123, chunk=7)
    b = ArrivalStream(rates, 123, chunk=7)
    xa = np.concatenate([a.next(k) for k in (1, 3, 10, 2, 30)])
    xb = np.concatenate([b.next(k) for k in (46,)])
    assert np.array_equal(xa, xb)


# ----------------------------------------------------------------- background routing
def test_background_load_on_line():
    # line 0-1-2: demand 0->2 of 1 unit crosses arcs 0->1 and 1->2
    t = make_topo([(0, 1), (1, 2)])
    d = np.zeros((3, 3)); d[0, 2] = 1.0; d[2, 1] = 2.0
    inst = build_instance(t, d, AttributeConfig(capacity_mode="uniform", latency_mode="uniform"),
                          np.random.default_rng(0))
    load, unr = background_arc_load(inst, np.ones(inst.num_arcs, dtype=bool))
    assert unr == 0.0
    assert load[inst.arc_id[0, 1]] == 1.0 and load[inst.arc_id[1, 2]] == 1.0
    assert load[inst.arc_id[2, 1]] == 2.0 and load[inst.arc_id[1, 0]] == 0.0


def test_failure_mask_kills_both_directions(ring6_inst):
    alive = alive_arc_mask(ring6_inst, np.array([0]))
    assert (~alive).sum() == 2


# ----------------------------------------------------------------- environment
def _rollout(env, policy, seed):
    obs, info = env.reset(seed=seed, options={"eval": True})
    traj = [(env.cur, tuple(env.queues.q))]
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(env, obs, info))
        traj.append((env.cur, tuple(env.queues.q), round(r, 9)))
        done = term or trunc
    return traj


def test_deterministic_replay(ring6_inst):
    env1 = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.8, p_fail=0.1))
    env2 = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.8, p_fail=0.1))
    for s in range(20):
        assert _rollout(env1, StaticDijkstra(), s) == _rollout(env2, StaticDijkstra(), s)


def test_common_random_numbers_across_policies(ring6_inst):
    """Two policies on the same eval seed see the same (s,d), failures and per-tick arrivals."""
    env = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.8, p_fail=0.2))
    for s in eval_seeds(10):
        env.reset(seed=s, options={"eval": True})
        sd1, f1, arr1 = (env.src, env.dst), env.failed_edges.copy(), env.stream.next(40)
        env.reset(seed=s, options={"eval": True})
        env.step(int(np.flatnonzero(env.action_mask())[0])) if env.action_mask().any() else None
        sd2, f2 = (env.src, env.dst), env.failed_edges.copy()
        env.reset(seed=s, options={"eval": True})
        arr2 = env.stream.next(40)
        assert sd1 == sd2 and np.array_equal(f1, f2) and np.array_equal(arr1, arr2)


def test_mask_excludes_visited_and_failed(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.3))
    obs, info = env.reset(seed=0, options={"eval": True, "sd": (0, 2)})
    arcs = ring6_inst.out_arcs_of(0)
    assert info["action_mask"][:arcs.size].all()
    # go 0 -> 1 then 1's action back to 0 must be masked
    a = int(np.flatnonzero(ring6_inst.dst[arcs] == 1)[0])
    obs, r, term, trunc, info = env.step(a)
    back = int(np.flatnonzero(ring6_inst.dst[ring6_inst.out_arcs_of(1)] == 0)[0])
    assert not info["action_mask"][back]
    # failed links are never offered
    env2 = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.3, p_fail=0.5))
    for s in range(30):
        obs, info = env2.reset(seed=s, options={"eval": True})
        arcs = ring6_inst.out_arcs_of(env2.cur)
        assert not (info["action_mask"][:arcs.size] & ~env2.alive[arcs]).any()


def test_invalid_action_raises(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig())
    env.reset(seed=0, options={"eval": True, "sd": (0, 2)})
    with pytest.raises(ValueError):
        env.step(env.max_deg + 1)


def test_reward_on_idle_network():
    """No background load: delivery reward = 1 - 0.01 h (q = 0), hop reward = -0.02."""
    t = make_topo([(0, 1), (1, 2)])
    d = np.zeros((3, 3)); d[0, 2] = 1.0
    inst = build_instance(t, d, AttributeConfig(capacity_mode="uniform", capacity_uniform_choices=(4,),
                                                latency_mode="uniform", latency_uniform_range=(2, 2)),
                          np.random.default_rng(0))
    env = RoutingEnv(inst, EnvConfig(target_max_util=0.0, warmup_ticks=0))
    obs, info = env.reset(seed=0, options={"eval": True, "sd": (0, 2)})
    _, r1, term, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert not term and r1 == pytest.approx(-0.02)
    _, r2, term, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert term and info["delivered"]
    assert r2 == pytest.approx(1.0 - 0.01 * 2 / env.hop_norm)     # hop = 0 wait + latency 2
    assert env.latency_ticks == 4


def test_hmax_terminates(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(hmax_cap=1, target_max_util=0.2))
    obs, info = env.reset(seed=0, options={"eval": True, "sd": (1, 4)})
    _, r, term, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert term and (info["outcome"] in ("hmax", "delivered"))
    if info["outcome"] == "hmax":
        assert r == -1.0


def test_observation_structure(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(k_hops=1, use_distance_feature=True))
    obs, info = env.reset(seed=3, options={"eval": True, "sd": (0, 2)})
    assert obs.nodes.shape[1] == 6 and obs.edges.shape[1] == 3
    assert obs.nodes[info["center"], 0] == 1.0
    # every valid action points at a node inside the observation
    an = info["action_nodes"][info["action_mask"]]
    assert (an >= 0).all() and (an < obs.nodes.shape[0]).all()
    # 1-hop subgraph of node 0 in ring6 = {0, 1, 5, 3}
    assert set(info["node_ids"].tolist()) == {0, 1, 3, 5}
    assert np.isfinite(obs.nodes).all() and (obs.nodes >= 0).all() and (obs.nodes <= 1).all()


# ----------------------------------------------------------------- baselines
def test_dijkstra_variants_agree_on_idle_network(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.0))
    seeds = eval_seeds(30)
    a = summarize(run_episodes(env, StaticDijkstra(), seeds))
    b = summarize(run_episodes(env, QueueAwareDijkstra(), seeds))
    assert a["delivery_rate"] == b["delivery_rate"] == 1.0
    assert a["mean_latency_ticks"] == pytest.approx(b["mean_latency_ticks"])


def test_dijkstra_beats_random(ring6_inst):
    env = RoutingEnv(ring6_inst, EnvConfig(target_max_util=0.7))
    seeds = eval_seeds(60)
    d = summarize(run_episodes(env, QueueAwareDijkstra(), seeds))
    r = summarize(run_episodes(env, RandomValid(0), seeds))
    assert d["mean_return"] > r["mean_return"]
