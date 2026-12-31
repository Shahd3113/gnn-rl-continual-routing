"""Explicit packet-level reference simulator, used only to validate the fast queue model.

Every background packet is generated at its source, follows its static shortest path
hop by hop, waits in a per-arc FIFO queue (finite buffer, ``c`` packets served per
tick), then propagates for ``latency`` ticks. Within tick t, packets reaching a link
(from upstream or from their source) join first, then ``c`` packets are served; a
packet served in tick t reaches the next node in tick t + latency.

Probes follow fixed paths with the same hop rule as the fast simulator: a probe that
reaches a link in tick t with ``n`` packets queued (this tick's arrivals included) is
served in tick t + n // c. Probes are weightless, so the only difference from the fast
model is the background queue process itself (real multi-hop flows here, independent
Poisson arrivals per link there).

It is slow (pure Python) and meant for small topologies and short horizons.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from few.env.network import NetworkInstance, shortest_paths


def static_paths(inst: NetworkInstance, alive: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Arc-id path for every reachable (s, d) pair on static shortest paths."""
    dist, pred = shortest_paths(inst, inst.static_cost(), alive)
    paths = {}
    for s in range(inst.n):
        for d in range(inst.n):
            if s == d or not np.isfinite(dist[s, d]):
                continue
            nodes, v = [d], d
            while v != s:
                v = int(pred[s, v]); nodes.append(v)
            nodes.reverse()
            paths[(s, d)] = [int(inst.arc_id[a, b]) for a, b in zip(nodes[:-1], nodes[1:])]
    return paths


def run_reference(inst: NetworkInstance, demand_scale: float, probe_paths: list[list[int]],
                  ticks: int, warmup: int, seed: int, probe_every: int = 10) -> dict:
    """Simulate background packets plus probes; return probe delays and link statistics.

    ``demand_scale`` converts ``inst.demand`` (per s-d pair) into packets per tick,
    the same scale the fast simulator uses (``arrival_rates(...)[1]["scale"]``).
    """
    rng = np.random.default_rng(seed)
    alive = np.ones(inst.num_arcs, dtype=bool)
    paths = static_paths(inst, alive)
    pairs = list(paths.keys())
    rates = np.array([inst.demand[s, d] * demand_scale for s, d in pairs])
    queues = [deque() for _ in range(inst.num_arcs)]      # items: (path, hop_index, probe_id or -1, t0)
    in_flight: dict[int, list] = {}                         # tick -> packets arriving at next queue
    cap, lat, buf = inst.capacity, inst.latency, inst.buffer
    probe_delays = [[] for _ in probe_paths]
    q_samples = np.zeros(inst.num_arcs)
    drops = np.zeros(inst.num_arcs, dtype=np.int64)
    n_samples = 0
    probe_at: dict[int, list] = {}                         # tick -> probes reaching a link
    for t in range(ticks):
        # 1) packets whose propagation ends in this tick join their next queue
        for pkt in in_flight.pop(t, []):
            _join(queues, pkt, buf, drops)
        # 2) new background packets join their first queue
        counts = rng.poisson(rates)
        for idx in np.flatnonzero(counts):
            path = paths[pairs[idx]]
            for _ in range(counts[idx]):
                _join(queues, [path, 0, -1, t], buf, drops)
        # 3) probes reaching a link in this tick read their FIFO position behind everything
        #    already queued, including this tick's arrivals. Probes are weightless: they do
        #    not occupy a service slot (as in the fast model), so they cannot load the network.
        if t >= warmup and (t - warmup) % probe_every == 0:
            for i, p in enumerate(probe_paths):
                probe_at.setdefault(t, []).append((i, 0, t))
        for i, hop, t0 in probe_at.pop(t, []):
            a = probe_paths[i][hop]
            served = t + len(queues[a]) // int(cap[a])
            arrive = served + int(lat[a])
            if hop + 1 >= len(probe_paths[i]):
                probe_delays[i].append(arrive - t0)
            else:
                probe_at.setdefault(arrive, []).append((i, hop + 1, t0))
        # 4) serve every queue
        for a in range(inst.num_arcs):
            qa = queues[a]
            for _ in range(min(cap[a], len(qa))):
                pkt = qa.popleft()
                pkt[1] += 1
                arrive = t + int(lat[a])
                if pkt[1] < len(pkt[0]):            # not yet at its destination
                    in_flight.setdefault(arrive, []).append(pkt)
        if t >= warmup:
            q_samples += [len(qa) for qa in queues]     # end-of-tick backlog (same as fast model)
            n_samples += 1
    return {"probe_delays": [np.asarray(d, dtype=float) for d in probe_delays],
            "mean_queue": q_samples / max(n_samples, 1), "drops": drops}


def _join(queues, pkt, buf, drops) -> None:
    a = pkt[0][pkt[1]]
    if len(queues[a]) >= buf[a]:
        drops[a] += 1
        return
    queues[a].append(pkt)
