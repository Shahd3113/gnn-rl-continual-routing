"""Revision R2: export a regime, its background load and a set of probe paths as an ns-3 scenario.

The scenario is plain JSON read by ``scripts/ns3_run_scenario.py`` (which has no project imports). Units follow
the project: capacity in packets/tick, latency in ticks, buffer in packets, rates in packets/tick (the runner
maps 1 tick = 1 ms and 1000-byte packets).
"""
from __future__ import annotations

import numpy as np

from few.env.network import NetworkInstance
from few.env.reference_sim import static_paths


def arcs_to_nodes(inst: NetworkInstance, arc_path: list[int]) -> list[int]:
    nodes = [int(inst.src[arc_path[0]])]
    for a in arc_path:
        if int(inst.src[a]) != nodes[-1]:
            raise ValueError("arc path is not contiguous")
        nodes.append(int(inst.dst[a]))
    return nodes


def nodes_to_arcs(inst: NetworkInstance, nodes: list[int]) -> list[int]:
    out = [int(inst.arc_id[u, v]) for u, v in zip(nodes[:-1], nodes[1:])]
    if min(out, default=0) < 0:
        raise ValueError("node path uses a missing arc")
    return out


def scenario(inst: NetworkInstance, demand_scale: float, probes: list[dict], name: str, seed: int,
             warmup_s: float, measure_s: float, probe_pps: float) -> dict:
    """Background = every (s, d) with demand on its static shortest path at demand x scale packets/tick.
    ``probes``: dicts with ``id`` and ``nodes`` (node path)."""
    alive = np.ones(inst.num_arcs, dtype=bool)
    flows = []
    for (s, d), arc_path in sorted(static_paths(inst, alive).items()):
        r = float(inst.demand[s, d]) * float(demand_scale)
        if r > 0:
            flows.append({"kind": "bg", "path": arcs_to_nodes(inst, arc_path), "rate_pps": 1000.0 * r})
    for p in probes:
        flows.append({"kind": "probe", "probe": p["id"], "path": [int(x) for x in p["nodes"]],
                      "rate_pps": float(probe_pps)})
    arcs = [[int(inst.src[a]), int(inst.dst[a]), int(inst.capacity[a]), int(inst.latency[a]), int(inst.buffer[a])]
            for a in range(inst.num_arcs)]
    return {"name": name, "seed": int(seed), "n": int(inst.n), "arcs": arcs, "flows": flows,
            "warmup_s": float(warmup_s), "measure_s": float(measure_s)}
