"""Hop-by-hop packet routing MDP (proposal §4) as a Gymnasium environment.

One episode = one packet from s to d. One step = one hop chosen by the agent.
Background traffic keeps flowing in the queue simulator while the packet travels.

Observation: a ``gymnasium.spaces.GraphInstance`` of the k-hop subgraph around the
current node (alive links only). Action-masking data is in ``info``:
``info["action_mask"]`` (bool [max_out_degree]) and ``info["action_nodes"]``
(local node index in the observation of each action's next hop, -1 if absent).

Node features (in order):
    0 is_current, 1 is_destination, 2 degree / max_degree, 3 mean queue occupancy of
    out-arcs, 4 global mean link utilisation (same on every node), and optionally
    5 hop distance to destination / H_max (factor F-dist).
Edge features: capacity / capacity_max, latency / latency_max, queue / buffer.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from few.env.network import (NetworkInstance, alive_arc_mask, arrival_rates, feature_norms,
                             hop_diameter, shortest_paths)
from few.env.queues import ArrivalStream, QueueState, hop_ticks


@dataclass
class EnvConfig:
    """Environment settings (proposal §4, §5.2)."""

    k_hops: int = 2
    use_distance_feature: bool = False        # factor F-dist
    target_max_util: float = 0.6              # background load level (low/med/high e.g. 0.3/0.6/0.85)
    p_fail: float = 0.0                       # per-link failure probability, sampled at episode start
    failure_resample_every: int = 1           # episodes between failure re-draws in training mode
    warmup_ticks: int = 200                   # queue warm-up before an evaluation episode
    hmax_factor: int = 4                      # H_max = min(hmax_factor * diameter, hmax_cap)
    hmax_cap: int = 50
    # Reward weights, proposal §4.4
    r_deliver: float = 1.0
    w_latency_deliver: float = 0.01
    w_queue: float = 0.10
    r_hop: float = -0.02
    r_drop: float = -1.0
    # Reward variant. "default": the Phase 1-4 reward above (per-hop queue penalty; only the last hop's
    # latency enters the delivery reward). "latency": revision R1 (docs/research/REVISION_PROTOCOL.md), aligned
    # with the evaluation's latency term: every hop costs w_hop_latency * (hop ticks / per-hop normaliser),
    # hop ticks = queueing + propagation, so the undiscounted return of a delivered packet is
    # r_deliver - w_hop_latency * total_latency / hop_norm; a drop still costs r_drop. No queue or hop-count term.
    reward_mode: str = "default"
    w_hop_latency: float = 0.1
    invalid_action: str = "raise"             # "raise" | "drop"
    arrival_chunk: int = 256
    # Fixed normalisers {capacity, latency, degree, hop} (see ``network.feature_norms``).
    # None: taken from this instance (Phase 1 behaviour). Features are clipped to [0, 1].
    norms: dict | None = None


class RoutingEnv(gym.Env):
    """Single-packet routing environment on one regime (``NetworkInstance``)."""

    metadata = {"render_modes": []}

    def __init__(self, inst: NetworkInstance, cfg: EnvConfig | None = None):
        super().__init__()
        self.inst = inst
        self.cfg = cfg or EnvConfig()
        if self.cfg.reward_mode not in ("default", "latency"):
            raise ValueError(f"unknown reward_mode {self.cfg.reward_mode!r}")
        self.n_node_feat = 6 if self.cfg.use_distance_feature else 5
        self.max_deg = inst.max_out_degree()
        self.observation_space = spaces.Graph(
            node_space=spaces.Box(0.0, 1.0, shape=(self.n_node_feat,), dtype=np.float32),
            edge_space=spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32))
        self.action_space = spaces.Discrete(self.max_deg)
        self.diameter = hop_diameter(inst)
        self.h_max = min(self.cfg.hmax_factor * self.diameter, self.cfg.hmax_cap)
        # Normalisers. The per-hop latency normaliser is a hop behind a full buffer plus one
        # tick of arrivals at capacity (h is clipped to 1 when exceeded).
        norms = dict(feature_norms(inst))
        norms.update(self.cfg.norms or {})
        self.norms = norms
        self.cap_max, self.lat_max = norms["capacity"], norms["latency"]
        self.deg_norm, self.hop_norm = norms["degree"], norms["hop"]
        self.queues = QueueState(inst.capacity, inst.buffer)
        self._rates_cache: dict[tuple, tuple[np.ndarray, dict]] = {}
        self._episodes_since_failure = 10 ** 9
        self.failed_edges = np.zeros(0, dtype=np.int64)
        self.alive = np.ones(inst.num_arcs, dtype=bool)
        self.stream: ArrivalStream | None = None
        self._streams_seeded = False
        self.rate_info: dict = {}

    # ------------------------------------------------------------------ seeding
    def _seed_streams(self, seed: int | None) -> None:
        ss = np.random.SeedSequence(seed)
        req, fail, bg = ss.spawn(3)
        self.rng_req = np.random.default_rng(req)
        self.rng_fail = np.random.default_rng(fail)
        self._bg_seed = bg
        self._streams_seeded = True

    def _rates(self) -> tuple[np.ndarray, dict]:
        key = tuple(self.failed_edges.tolist())
        if key not in self._rates_cache:
            if len(self._rates_cache) > 256:
                self._rates_cache.clear()
            self._rates_cache[key] = arrival_rates(self.inst, self.alive, self.cfg.target_max_util)
        return self._rates_cache[key]

    def _draw_failures(self) -> None:
        m = self.inst.num_edges
        if self.cfg.p_fail > 0:
            self.failed_edges = np.flatnonzero(self.rng_fail.random(m) < self.cfg.p_fail).astype(np.int64)
        else:
            self.failed_edges = np.zeros(0, dtype=np.int64)
        self.alive = alive_arc_mask(self.inst, self.failed_edges)

    def _new_stream(self, bg_seed) -> None:
        lam, self.rate_info = self._rates()
        self.stream = ArrivalStream(lam, bg_seed, chunk=self.cfg.arrival_chunk)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start a new packet.

        ``options["eval"] = True`` gives an independent evaluation episode: fresh
        random streams from ``seed``, fresh queues, warm-up, and a fresh failure draw.
        Without it (training mode) the network keeps running between episodes.
        ``options["sd"] = (s, d)`` forces the source/destination pair.
        """
        super().reset(seed=seed)
        options = options or {}
        eval_mode = bool(options.get("eval", False))
        if seed is not None or not self._streams_seeded:
            self._seed_streams(seed)
        if eval_mode:
            self._draw_failures()
            self.queues.reset()
            self._new_stream(self._bg_seed)
            if self.cfg.warmup_ticks:
                self.queues.advance(self.stream.next(self.cfg.warmup_ticks), self.alive)
        else:
            self._episodes_since_failure += 1
            if self._episodes_since_failure >= self.cfg.failure_resample_every or self.stream is None:
                self._episodes_since_failure = 0
                self._draw_failures()
                bg = self._bg_seed.spawn(1)[0]
                fresh = self.stream is None
                self._new_stream(bg)
                if fresh and self.cfg.warmup_ticks:
                    self.queues.advance(self.stream.next(self.cfg.warmup_ticks), self.alive)
                else:
                    self.queues.q[~self.alive] = 0
        s, d = options.get("sd") or self._sample_sd()
        self.src, self.dst, self.cur = int(s), int(d), int(s)
        self.visited = np.zeros(self.inst.n, dtype=bool)
        self.visited[self.cur] = True
        self.hops, self.latency_ticks = 0, 0
        self._dist_to_dst = self._hop_dist_to(self.dst)
        obs, info = self._observe()
        if not info["action_mask"].any():  # isolated by failures: nothing to do
            info["dead_on_arrival"] = True
        return obs, info

    def _sample_sd(self) -> tuple[int, int]:
        p = self.inst.demand.ravel()
        k = int(self.rng_req.choice(p.size, p=p / p.sum()))
        return divmod(k, self.inst.n)

    def _hop_dist_to(self, d: int) -> np.ndarray:
        # Hop distance from every node to d over alive arcs (reverse graph).
        inst = self.inst
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        a = self.alive
        g = csr_matrix((np.ones(a.sum()), (inst.dst[a], inst.src[a])), shape=(inst.n, inst.n))
        return shortest_path(g, unweighted=True, indices=d)

    def action_mask(self) -> np.ndarray:
        arcs = self.inst.out_arcs_of(self.cur)
        mask = np.zeros(self.max_deg, dtype=bool)
        ok = self.alive[arcs] & ~self.visited[self.inst.dst[arcs]]
        mask[:arcs.size] = ok
        return mask

    def step(self, action: int):
        inst, cfg = self.inst, self.cfg
        arcs = inst.out_arcs_of(self.cur)
        mask = self.action_mask()
        if not (0 <= action < self.max_deg and mask[action]):
            if cfg.invalid_action == "raise":
                raise ValueError(f"invalid action {action} at node {self.cur}; mask={mask}")
            return self._terminal(cfg.r_drop, "invalid_action")
        a = int(arcs[action])
        q = int(self.queues.q[a])
        qn = q / float(inst.buffer[a])
        if q >= inst.buffer[a]:  # buffer full: the packet is dropped at this link
            return self._terminal(cfg.r_drop, "buffer_full", arc=a, q_norm=qn)
        arr = self.stream.next(1)                    # arrivals of the tick in which the packet joins
        t = hop_ticks(q, int(arr[0, a]), int(inst.capacity[a]), int(inst.latency[a]))
        self.queues.advance(arr, self.alive)
        if t > 1:
            self.queues.advance(self.stream.next(t - 1), self.alive)
        self.latency_ticks += t
        self.hops += 1
        self.cur = int(inst.dst[a])
        self.visited[self.cur] = True
        h = min(1.0, t / self.hop_norm)
        lat_cost = cfg.w_hop_latency * t / self.hop_norm          # used by reward_mode "latency" only
        if self.cur == self.dst:
            if cfg.reward_mode == "latency":
                r = cfg.r_deliver - lat_cost
            else:
                r = cfg.r_deliver - cfg.w_latency_deliver * h - cfg.w_queue * qn
            return self._terminal(r, "delivered", arc=a, q_norm=qn, hop_ticks=t)
        if self.hops >= self.h_max:
            return self._terminal(cfg.r_drop, "hmax", arc=a, q_norm=qn, hop_ticks=t)
        obs, info = self._observe()
        if not info["action_mask"].any():
            return self._terminal(cfg.r_drop, "dead_end", arc=a, q_norm=qn, hop_ticks=t)
        r = -lat_cost if cfg.reward_mode == "latency" else cfg.r_hop - cfg.w_queue * qn
        info.update(arc=a, q_norm=qn, hop_ticks=t)
        return obs, float(r), False, False, info

    def _terminal(self, r: float, outcome: str, **extra):
        obs, info = self._observe()
        info.update(outcome=outcome, delivered=outcome == "delivered", **extra)
        return obs, float(r), True, False, info

    # ------------------------------------------------------------------ observation
    def _khop_nodes(self) -> np.ndarray:
        inst, a = self.inst, self.alive
        seen = {self.cur}
        order = [self.cur]
        frontier = [self.cur]
        for _ in range(self.cfg.k_hops):
            nxt = []
            for u in frontier:
                arcs = inst.out_arcs_of(u)
                for v in inst.dst[arcs[a[arcs]]]:
                    v = int(v)
                    if v not in seen:
                        seen.add(v); order.append(v); nxt.append(v)
            frontier = nxt
        return np.asarray(order, dtype=np.int64)

    def _observe(self):
        inst = self.inst
        nodes = self._khop_nodes()
        local = -np.ones(inst.n, dtype=np.int64)
        local[nodes] = np.arange(nodes.size)
        # arcs with both ends in the subgraph and alive
        in_sub = (local[inst.src] >= 0) & (local[inst.dst] >= 0) & self.alive
        arcs = np.flatnonzero(in_sub)
        qn_arc = self.queues.q / inst.buffer
        x = np.zeros((nodes.size, self.n_node_feat), dtype=np.float32)
        x[local[self.cur], 0] = 1.0
        if local[self.dst] >= 0:
            x[local[self.dst], 1] = 1.0
        alive_deg = np.bincount(inst.src[self.alive], minlength=inst.n)
        x[:, 2] = np.minimum(alive_deg[nodes] / max(1.0, self.deg_norm), 1.0)
        occ_sum = np.bincount(inst.src[self.alive], weights=qn_arc[self.alive], minlength=inst.n)
        x[:, 3] = np.where(alive_deg[nodes] > 0, occ_sum[nodes] / np.maximum(alive_deg[nodes], 1), 0.0)
        x[:, 4] = self.queues.mean_util(self.alive)
        if self.cfg.use_distance_feature:
            dd = self._dist_to_dst[nodes]
            x[:, 5] = np.where(np.isfinite(dd), np.minimum(dd / self.h_max, 1.0), 1.0)
        ef = np.stack([np.minimum(inst.capacity[arcs] / self.cap_max, 1.0),
                       np.minimum(inst.latency[arcs] / self.lat_max, 1.0), qn_arc[arcs]], axis=1).astype(np.float32)
        links = np.stack([local[inst.src[arcs]], local[inst.dst[arcs]]], axis=1)
        obs = spaces.GraphInstance(nodes=x, edges=ef, edge_links=links)
        out = inst.out_arcs_of(self.cur)
        action_nodes = -np.ones(self.max_deg, dtype=np.int64)
        action_nodes[:out.size] = local[inst.dst[out]]
        mask = self.action_mask()
        action_nodes[~mask] = -1
        info = {"action_mask": mask, "action_nodes": action_nodes, "center": int(local[self.cur]),
                "node_ids": nodes, "cur": self.cur, "dst": self.dst, "hops": self.hops,
                "latency_ticks": self.latency_ticks}
        return obs, info

    # ------------------------------------------------------------------ privileged access for baselines
    def queue_lengths(self) -> np.ndarray:
        return self.queues.q.copy()
