"""Turn environment observations into padded torch batches for the policies.

One routing observation is a small k-hop subgraph (``gymnasium.spaces.GraphInstance``)
plus, in ``info``, the current node's local index and, per action slot, the local index
of the neighbour it leads to (``-1`` = absent or masked). A batch concatenates the
subgraphs (PyG style: node offsets, a ``batch`` vector) and pads the action slots to the
largest out-degree in the batch, so regimes with different degrees can share a batch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Step:
    """Compact, numpy-only copy of one observation (what the rollout buffer stores)."""

    x: np.ndarray            # [n, F] float32
    edge_attr: np.ndarray    # [e, 3] float32 (arc features)
    links: np.ndarray        # [e, 2] int (local src, dst)
    center: int
    action_nodes: np.ndarray  # [A] int, -1 where masked
    mask: np.ndarray          # [A] bool

    @staticmethod
    def from_env(obs, info) -> "Step":
        return Step(x=np.asarray(obs.nodes, np.float32), edge_attr=np.asarray(obs.edges, np.float32),
                    links=np.asarray(obs.edge_links, np.int64).reshape(-1, 2), center=int(info["center"]),
                    action_nodes=np.asarray(info["action_nodes"], np.int64), mask=np.asarray(info["action_mask"], bool))


@dataclass
class GraphBatch:
    x: torch.Tensor            # [N, F]
    edge_index: torch.Tensor   # [2, E] arcs (src, dst), global node ids
    edge_attr: torch.Tensor    # [E, 3]
    batch: torch.Tensor        # [N] graph id per node
    center: torch.Tensor       # [B] global id of the current node
    act_node: torch.Tensor     # [B, A] global id of each action's next hop (0 where invalid)
    act_edge: torch.Tensor     # [B, A, 3] features of the arc center -> next hop
    mask: torch.Tensor         # [B, A] bool
    num_graphs: int

    def to(self, device) -> "GraphBatch":
        return GraphBatch(**{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()})


def collate(steps: list[Step], device: torch.device | str = "cpu") -> GraphBatch:
    """Concatenate observations into one batch (action slots padded to the batch maximum)."""
    b = len(steps)
    a_max = max(s.mask.size for s in steps)
    sizes = np.array([s.x.shape[0] for s in steps])
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    x = np.concatenate([s.x for s in steps])
    links = np.concatenate([s.links + o for s, o in zip(steps, offs)]) if any(len(s.links) for s in steps) \
        else np.zeros((0, 2), np.int64)
    eattr = np.concatenate([s.edge_attr for s in steps]) if len(links) else np.zeros((0, 3), np.float32)
    batch = np.repeat(np.arange(b), sizes)
    center = np.array([s.center for s in steps]) + offs
    act_node = np.zeros((b, a_max), np.int64)
    act_edge = np.zeros((b, a_max, eattr.shape[1] if eattr.size else 3), np.float32)
    mask = np.zeros((b, a_max), bool)
    # look up the arc center -> next hop by a sorted key over all arcs
    n_tot = int(sizes.sum())
    keys = links[:, 0] * n_tot + links[:, 1]
    order = np.argsort(keys)
    skeys = keys[order]
    for i, s in enumerate(steps):
        k = s.mask.size
        valid = s.mask & (s.action_nodes >= 0)
        mask[i, :k] = valid
        nodes = np.where(valid, s.action_nodes, 0) + offs[i]
        act_node[i, :k] = nodes
        if valid.any():
            q = center[i] * n_tot + nodes[valid]
            pos = np.searchsorted(skeys, q)
            act_edge[i, :k][valid] = eattr[order[pos]]
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return GraphBatch(x=t(x, torch.float32), edge_index=t(links.T.copy(), torch.long),
                      edge_attr=t(eattr, torch.float32), batch=t(batch, torch.long),
                      center=t(center, torch.long), act_node=t(act_node, torch.long),
                      act_edge=t(act_edge, torch.float32), mask=t(mask, torch.bool), num_graphs=b)
