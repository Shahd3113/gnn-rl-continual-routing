"""Shortest-path baselines (proposal §8). They read the full network state (privileged).

Both policies have the signature ``policy(env, obs, info) -> action``.
"""
from __future__ import annotations

import numpy as np

from few.env.network import shortest_paths
from few.env.routing_env import RoutingEnv


def _first_hop_action(env: RoutingEnv, pred_row: np.ndarray, target: int) -> int | None:
    """Walk predecessors back from ``target`` to the current node; return the action index."""
    v, cur = target, env.cur
    if pred_row[v] < 0 and v != cur:
        return None
    while pred_row[v] != cur:
        v = int(pred_row[v])
        if v < 0:
            return None
    arcs = env.inst.out_arcs_of(cur)
    hit = np.flatnonzero(env.inst.dst[arcs] == v)
    return int(hit[0]) if hit.size else None


def _fallback(env: RoutingEnv, info: dict, cost: np.ndarray) -> int:
    """Cheapest valid action when no path to the destination exists."""
    mask = info["action_mask"]
    arcs = env.inst.out_arcs_of(env.cur)
    c = np.full(env.max_deg, np.inf)
    c[:arcs.size] = cost[arcs]
    c[~mask] = np.inf
    return int(np.argmin(c))


class StaticDijkstra:
    """Shortest path by static cost (latency + 1 service tick) on the alive graph.

    Routes are recomputed only when the failure set changes (cached).
    Visited nodes are excluded, so the packet never loops.
    """

    name = "dijkstra_static"

    def __call__(self, env: RoutingEnv, obs, info) -> int:
        cost = env.inst.static_cost()
        alive = env.alive & ~env.visited[env.inst.dst]
        _, pred = shortest_paths(env.inst, cost, alive, sources=[env.cur])
        act = _first_hop_action(env, pred[0], env.dst)
        return act if act is not None and info["action_mask"][act] else _fallback(env, info, cost)


class QueueAwareDijkstra:
    """Re-plans at every hop with cost = expected hop ticks given current queues.

    cost(arc) = q / c + latency (expected wait behind the current queue plus propagation);
    arcs with a full buffer are excluded (a packet sent there would be dropped).
    It sees queue lengths but not future arrivals. This is the normaliser for P_norm.
    """

    name = "dijkstra_queue_aware"

    def __call__(self, env: RoutingEnv, obs, info) -> int:
        inst = env.inst
        q = env.queues.q
        cost = q / inst.capacity + inst.latency
        full = q >= inst.buffer
        alive = env.alive & ~env.visited[inst.dst] & ~full
        _, pred = shortest_paths(inst, cost, alive, sources=[env.cur])
        act = _first_hop_action(env, pred[0], env.dst)
        if act is not None and info["action_mask"][act]:
            return act
        return _fallback(env, info, np.where(full, 1e9, cost))


class RandomValid:
    """Uniform over valid actions (sanity baseline); seeded for reproducibility."""

    name = "random_valid"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: RoutingEnv, obs, info) -> int:
        return int(self.rng.choice(np.flatnonzero(info["action_mask"])))
