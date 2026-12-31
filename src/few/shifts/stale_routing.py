"""Stale-routing degradation: the policy-independent shift magnitude M (proposal §5.4).

1. On the old regime, compute queue-aware Dijkstra routes and *freeze* them as a next-hop
   table. Queue-aware costs need queue lengths; a frozen table uses the old regime's
   time-averaged queues: cost(arc) = mean_queue / capacity + latency.
2. Evaluate the frozen table on the new regime with the same evaluation scenarios
   (common random numbers) as queue-aware Dijkstra re-planned on the new regime.
3. M = 1 − P_norm(frozen table, new regime).

Missing next hops (removed link/node, or a node already visited after a detour):
* ``repair`` (main measure): take the shortest detour, by current queue-aware costs, to the
  next node of the original frozen path that is still reachable; then resume the frozen
  route. If no such node is reachable, take the shortest path to the destination.
* ``drop``: the packet is dropped at the missing link (reported alongside).
Added nodes: a packet *at* a new node first goes to the nearest old node; a packet *for* a
new destination follows the frozen route to the old node nearest to that destination
(its proxy), then the shortest path from there.

Because the MDP masks visited nodes, a frozen route can lead a packet into a region from
which the destination is reachable only by revisiting a node; local repair then cannot
help and the packet is dropped (dead end). This is part of the stale-routing cost.

# DEVIATION: the proposal does not say which P_norm metric defines M. Delivery alone
# barely moves under local repair, and latency alone ignores drops. The main measure here
# is M = 1 − P_norm_delivery × P_norm_latency_paired, where the latency ratio is taken over
# the evaluation episodes that both the frozen table and re-planned Dijkstra delivered
# (paired by seed; an unpaired ratio rewards dropping long-distance packets). The
# delivery-only and latency-only parts are recorded next to it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from few.env.network import arrival_rates, shortest_paths
from few.env.queues import ArrivalStream, QueueState
from few.env.routing_env import EnvConfig, RoutingEnv
from few.baselines.dijkstra import QueueAwareDijkstra
from few.eval.harness import p_norm, p_norm_paired, run_episodes, summarize
from few.shifts.regime import Regime


# ---------------------------------------------------------------------- frozen table
def mean_queues(inst, ticks: int, seed: int, warmup: int = 200) -> np.ndarray:
    """Time-averaged queue length per arc under the regime's own background load."""
    alive = np.ones(inst.num_arcs, dtype=bool)
    lam, _ = arrival_rates(inst, alive, 0.6)
    qs = QueueState(inst.capacity, inst.buffer)
    st = ArrivalStream(lam, seed)
    qs.advance(st.next(warmup), alive)
    acc = np.zeros(inst.num_arcs)
    for _ in range(ticks):
        qs.advance(st.next(1), alive)
        acc += qs.q
    return acc / ticks


def first_hops(pred: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """next_hop[s, d] from a Dijkstra predecessor matrix (−1 if unreachable or s == d)."""
    n = pred.shape[0]
    nh = -np.ones((n, n), dtype=np.int64)
    rows = np.arange(n)
    order = np.argsort(np.where(np.isfinite(dist), dist, np.inf), axis=1, kind="stable")  # nearest first
    for k in range(n):
        v = order[:, k]
        p = pred[rows, v]
        ok = (p >= 0) & np.isfinite(dist[rows, v])
        direct = ok & (p == rows)
        nh[rows[direct], v[direct]] = v[direct]
        via = ok & ~direct
        nh[rows[via], v[via]] = nh[rows[via], p[via]]
    return nh


@dataclass
class FrozenTable:
    """Next-hop table frozen on a regime, indexed by that regime's node indices."""

    nodes: list[str]
    next_hop: np.ndarray      # [n, n]
    cost: np.ndarray          # per-arc cost used (for reference)

    @staticmethod
    def build(regime: Regime, seed: int = 0, ticks: int = 2000) -> "FrozenTable":
        inst = regime.to_instance()
        q = mean_queues(inst, ticks, seed)
        cost = q / inst.capacity + inst.latency
        dist, pred = shortest_paths(inst, cost, np.ones(inst.num_arcs, dtype=bool))
        return FrozenTable(nodes=list(regime.nodes), next_hop=first_hops(pred, dist), cost=cost)

    def path(self, s: int, d: int) -> list[int]:
        """Frozen path from s to d in table indices (just [s] if unreachable)."""
        out, v = [s], s
        while v != d and self.next_hop[v, d] >= 0 and len(out) <= len(self.nodes):
            v = int(self.next_hop[v, d])
            out.append(v)
        return out


# ---------------------------------------------------------------------- policy on the new regime
class FrozenTablePolicy:
    """Routes with a frozen table on a (possibly different) regime; ``variant`` is
    ``"repair"`` or ``"drop"``. Signature ``policy(env, obs, info) -> action``."""

    def __init__(self, table: FrozenTable, env: RoutingEnv, variant: str = "repair"):
        assert variant in ("repair", "drop")
        self.t, self.env, self.variant = table, env, variant
        new_nodes = env.inst.nodes
        old_idx = {v: i for i, v in enumerate(table.nodes)}
        self.to_old = np.array([old_idx.get(v, -1) for v in new_nodes], dtype=np.int64)
        new_idx = {v: i for i, v in enumerate(new_nodes)}
        self.to_new = np.array([new_idx.get(v, -1) for v in table.nodes], dtype=np.int64)
        self.name = f"frozen_{variant}"
        self.repair_target, self.proxy, self.proxy_reached = None, None, False

    # -- helpers on the current env state --------------------------------------------
    def _costs(self):
        env = self.env
        inst, q = env.inst, env.queues.q
        cost = q / inst.capacity + inst.latency
        alive = env.alive & ~env.visited[inst.dst] & (q < inst.buffer)
        return cost, alive

    def _sp_from_cur(self):
        cost, alive = self._costs()
        # allow leaving the current node even though it is visited
        dist, pred = shortest_paths(self.env.inst, cost, alive, sources=[self.env.cur])
        return dist[0], pred[0]

    def _action_to(self, nxt: int) -> int | None:
        env = self.env
        arcs = env.inst.out_arcs_of(env.cur)
        hit = np.flatnonzero(env.inst.dst[arcs] == nxt)
        if hit.size and env.action_mask()[hit[0]]:
            return int(hit[0])
        return None

    def _first_hop_towards(self, target: int, pred: np.ndarray) -> int | None:
        v = target
        if pred[v] < 0:
            return None
        while pred[v] != self.env.cur:
            v = int(pred[v])
            if v < 0:
                return None
        return self._action_to(v)

    def _fallback(self) -> int:
        """Shortest path to the destination by current costs; any valid action otherwise."""
        dist, pred = self._sp_from_cur()
        a = self._first_hop_towards(self.env.dst, pred)
        if a is None:
            ok = np.flatnonzero(self.env.action_mask())
            a = int(ok[0])
        return a

    # -- main --------------------------------------------------------------------------
    def __call__(self, env: RoutingEnv, obs, info) -> int:
        if info["hops"] == 0:               # new episode
            self.repair_target, self.proxy, self.proxy_reached = None, None, False
        cur, dst = env.cur, env.dst

        if self.repair_target is not None:
            if cur == self.repair_target:
                self.repair_target = None
            else:
                _, pred = self._sp_from_cur()
                a = self._first_hop_towards(self.repair_target, pred)
                self.repair_target = self.repair_target if a is not None else None
                return a if a is not None else self._fallback()

        # Destination unknown to the table: follow the frozen route to its proxy (the old
        # node nearest to the destination), then the shortest path from there.
        d_old = self.to_old[dst]
        if d_old < 0:
            if self.proxy is None:
                self.proxy = self._proxy_of(dst)
            if self.proxy < 0 or cur == self.proxy:
                self.proxy_reached = True
            if self.proxy_reached:
                return self._fallback()
            d_old = self.to_old[self.proxy]

        c_old = self.to_old[cur]
        if c_old < 0:                       # packet sits at a new node: go to the nearest old node
            return self._to_nearest_old()
        nh_old = self.t.next_hop[c_old, d_old]
        if nh_old >= 0:
            nh = self.to_new[nh_old]
            if nh >= 0:
                a = self._action_to(int(nh))
                if a is not None:
                    return a
        if self.variant == "drop":
            return -1                       # invalid action -> env drops the packet
        return self._repair(c_old, d_old)

    def _proxy_of(self, dst: int) -> int:
        """Old node nearest to ``dst`` by static cost (−1 if none is reachable)."""
        env = self.env
        dd, _ = shortest_paths(env.inst, env.inst.static_cost(), env.alive, sources=[dst])
        known = np.flatnonzero(self.to_old >= 0)
        known = known[np.isfinite(dd[0][known])]
        return int(known[np.argmin(dd[0][known])]) if known.size else -1

    def _to_nearest_old(self) -> int:
        dist, pred = self._sp_from_cur()
        known = np.flatnonzero((self.to_old >= 0) & np.isfinite(dist))
        known = known[known != self.env.cur]
        if known.size == 0:
            return self._fallback()
        tgt = int(known[np.argmin(dist[known])])
        self.repair_target = tgt
        a = self._first_hop_towards(tgt, pred)
        return a if a is not None else self._fallback()

    def _repair(self, c_old: int, d_old: int) -> int:
        """Detour to the next reachable node of the original frozen path, then resume."""
        dist, pred = self._sp_from_cur()
        for v_old in self.t.path(c_old, d_old)[1:]:
            v = self.to_new[v_old]
            if v >= 0 and v != self.env.cur and np.isfinite(dist[v]):
                a = self._first_hop_towards(int(v), pred)
                if a is not None:
                    self.repair_target = int(v)
                    return a
        return self._fallback()


# ---------------------------------------------------------------------- magnitude
def stale_routing_magnitude(old: Regime, new: Regime, seeds: list[int], env_cfg: EnvConfig,
                            table: FrozenTable | None = None, table_seed: int = 0,
                            variants=("repair", "drop")) -> dict:
    """M and its parts for old → new. Reference = queue-aware Dijkstra on ``new``, same seeds."""
    table = table or FrozenTable.build(old, seed=table_seed)
    cfg = EnvConfig(**{**env_cfg.__dict__, "invalid_action": "drop"})
    env = RoutingEnv(new.to_instance(), cfg)
    ref_df = run_episodes(env, QueueAwareDijkstra(), seeds)
    ref = summarize(ref_df)
    out = {"ref_delivery": ref["delivery_rate"], "ref_latency": ref["mean_latency_ticks"],
           "ref_return": ref["mean_return"], "episodes": len(seeds),
           "new_mean_util": env.rate_info.get("mean_util"), "new_max_util": env.rate_info.get("max_util"),
           "new_overloaded_arcs": env.rate_info.get("overloaded_arcs")}
    for var in variants:
        pol = FrozenTablePolicy(table, env, var)
        df = run_episodes(env, pol, seeds)
        s = summarize(df)
        pp = p_norm_paired(df, ref_df)
        out.update({f"{var}_delivery": s["delivery_rate"], f"{var}_latency": s["mean_latency_ticks"],
                    f"{var}_return": s["mean_return"],
                    f"{var}_p_norm_delivery": pp["p_norm_delivery"],
                    f"{var}_p_norm_latency_paired": pp["p_norm_latency_paired"],
                    f"{var}_p_norm_latency_unpaired": p_norm(s, ref)["p_norm_latency"],
                    f"{var}_dead_ends": int((df["outcome"] == "dead_end").sum()),
                    f"{var}_drops_other": int((~df["delivered"] & (df["outcome"] != "dead_end")).sum()),
                    f"M_{var}": 1.0 - pp["p_norm_combined"],
                    f"M_{var}_delivery": 1.0 - pp["p_norm_delivery"],
                    f"M_{var}_latency": 1.0 - (pp["p_norm_latency_paired"] if np.isfinite(pp["p_norm_latency_paired"]) else 0.0)})
    out["M"] = out["M_repair"] if "M_repair" in out else out[f"M_{variants[0]}"]
    return out
