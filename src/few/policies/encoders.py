"""Actor-critic networks for hop-by-hop routing (proposal §6.1).

All models score each action (neighbour) separately and put a masked softmax over the
neighbours, so they work for any out-degree and any graph size.

* ``SageActorCritic``: GraphSAGE-style message passing over the k-hop subgraph. Messages
  carry the arc features: node u receives mean_j W[h_j ‖ e_uj] over its out-arcs u→j, so
  queue, capacity and latency of the links a node could use reach its embedding.
  # DEVIATION: plain GraphSAGE (PyG ``SAGEConv``) ignores edge features. Routing
  # depends on per-link queues, so this variant adds the arc features to the messages.
* ``GatActorCritic``: the same with GATv2 attention (``GATv2Conv``, edge_dim=3); robustness check.
* ``NeighbourMLPActorCritic``: no message passing. A shared MLP scores each neighbour from
  [current-node features ‖ neighbour features ‖ arc features]; the destination indicator
  is part of the node features. Same local information, so GNN minus MLP isolates
  message passing.

Action score for neighbour j: MLP([h_center ‖ h_j ‖ e_center→j]). Value:
MLP([h_center ‖ mean over the subgraph of h]) (neighbour-MLP: mean over neighbours).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, MessagePassing
from torch_geometric.utils import scatter

from few.policies.batching import GraphBatch

NEG = -1e9


def mlp(sizes: list[int], act=nn.Tanh, out_gain: float = 1.0) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.orthogonal_(lin.weight, gain=(2 ** 0.5) if i < len(sizes) - 2 else out_gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class EdgeSAGEConv(MessagePassing):
    """h_u' = relu(W_s h_u + mean_{u→j} W_m [h_j ‖ e_uj]) + h_u."""

    def __init__(self, dim: int, edge_dim: int):
        super().__init__(aggr="mean", flow="source_to_target")
        self.lin_self = nn.Linear(dim, dim)
        self.lin_msg = nn.Linear(dim + edge_dim, dim)

    def forward(self, h, edge_index, edge_attr):
        # arcs are (u, j); a message must flow j -> u, so swap the rows
        rev = edge_index.flip(0)
        agg = self.propagate(rev, h=h, e=edge_attr)
        return torch.relu(self.lin_self(h) + agg) + h

    def message(self, h_j, e):
        return self.lin_msg(torch.cat([h_j, e], dim=-1))


class _Heads(nn.Module):
    """Action scorer and value head on top of node embeddings."""

    def __init__(self, dim: int, edge_dim: int, hidden: int):
        super().__init__()
        self.actor = mlp([2 * dim + edge_dim, hidden, 1], out_gain=0.01)
        self.critic = mlp([2 * dim, hidden, 1], out_gain=1.0)

    def forward(self, h, g: GraphBatch, pooled):
        hc = h[g.center]                                            # [B, d]
        hn = h[g.act_node]                                          # [B, A, d]
        hc_rep = hc.unsqueeze(1).expand(-1, hn.shape[1], -1)
        logits = self.actor(torch.cat([hc_rep, hn, g.act_edge], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~g.mask, NEG)
        value = self.critic(torch.cat([hc, pooled], dim=-1)).squeeze(-1)
        return logits, value


class SageActorCritic(nn.Module):
    """GraphSAGE (edge-aware) actor-critic; ``layers`` message-passing rounds."""

    kind = "sage"

    def __init__(self, node_dim: int, edge_dim: int = 3, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.inp = nn.Linear(node_dim, hidden)
        self.convs = nn.ModuleList([EdgeSAGEConv(hidden, edge_dim) for _ in range(layers)])
        self.heads = _Heads(hidden, edge_dim, hidden)

    def embed(self, g: GraphBatch) -> torch.Tensor:
        h = torch.relu(self.inp(g.x))
        for conv in self.convs:
            h = conv(h, g.edge_index, g.edge_attr)
        return h

    def forward(self, g: GraphBatch):
        h = self.embed(g)
        pooled = scatter(h, g.batch, dim=0, dim_size=g.num_graphs, reduce="mean")
        return self.heads(h, g, pooled)


class GatActorCritic(SageActorCritic):
    """GATv2 attention instead of mean aggregation (robustness check)."""

    kind = "gat"

    def __init__(self, node_dim: int, edge_dim: int = 3, hidden: int = 64, layers: int = 2, heads: int = 2):
        super().__init__(node_dim, edge_dim, hidden, layers)
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim,
                                              add_self_loops=False) for _ in range(layers)])

    def embed(self, g: GraphBatch) -> torch.Tensor:
        h = torch.relu(self.inp(g.x))
        rev = g.edge_index.flip(0)
        for conv in self.convs:
            h = torch.relu(conv(h, rev, g.edge_attr)) + h
        return h


class NeighbourMLPActorCritic(nn.Module):
    """Per-neighbour MLP without message passing."""

    kind = "mlp"

    def __init__(self, node_dim: int, edge_dim: int = 3, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.enc = mlp([node_dim, hidden, hidden])                  # shared per-node encoder
        self.heads = _Heads(hidden, edge_dim, hidden)

    def forward(self, g: GraphBatch):
        # Only the current node and its neighbours are encoded: no information from any
        # other node of the subgraph reaches the decision.
        h = torch.zeros(g.x.shape[0], self.heads.critic[0].in_features // 2, device=g.x.device)
        idx = torch.cat([g.center, g.act_node[g.mask]])
        h[idx] = self.enc(g.x[idx])
        nb = h[g.act_node] * g.mask.unsqueeze(-1)
        pooled = nb.sum(1) / g.mask.sum(1, keepdim=True).clamp(min=1)
        return self.heads(h, g, pooled)


ENCODERS = {"sage": SageActorCritic, "gat": GatActorCritic, "mlp": NeighbourMLPActorCritic}


def build_model(kind: str, node_dim: int, hidden: int = 64, layers: int = 2) -> nn.Module:
    return ENCODERS[kind](node_dim=node_dim, hidden=hidden, layers=layers)
