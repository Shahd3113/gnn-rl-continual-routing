"""Evaluation with common random numbers and normalised performance (proposal §4.5, §5.2)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from few.env.routing_env import RoutingEnv

Policy = Callable[[RoutingEnv, object, dict], int]

# Evaluation seeds live in their own range so they never overlap training seeds,
# which are drawn from [0, EVAL_SEED_OFFSET).
EVAL_SEED_OFFSET = 10_000_000
# Blocks of evaluation seeds, one per purpose, so the sets never overlap.
TEST_BLOCK = 0          # final test evaluation of policies
CALIBRATION_BLOCK = 1   # shift-magnitude calibration (Phase 2)
VALIDATION_BLOCK = 2    # validation curves during training (model selection, adaptation speed)
FEATURE_BLOCK = 3       # FEW pre-update features (Phase 4); disjoint from the label (test) seeds


def eval_seeds(n: int, block: int = 0) -> list[int]:
    """Deterministic evaluation scenario seeds, disjoint from training seeds."""
    base = EVAL_SEED_OFFSET + block * 1_000_000
    return [base + i for i in range(n)]


def run_episodes(env: RoutingEnv, policy: Policy, seeds: list[int]) -> pd.DataFrame:
    """Run one evaluation episode per seed. Every policy given the same seeds sees the same
    (s, d) pairs, failures, warm-up queues and per-tick background arrivals."""
    rows = []
    for sd in seeds:
        obs, info = env.reset(seed=sd, options={"eval": True})
        ret, outcome, done = 0.0, "dead_on_arrival", info.get("dead_on_arrival", False)
        while not done:
            a = policy(env, obs, info)
            obs, r, term, trunc, info = env.step(a)
            ret += r
            done = term or trunc
            if done:
                outcome = info["outcome"]
        rows.append({"seed": sd, "src": env.src, "dst": env.dst, "outcome": outcome,
                     "delivered": outcome == "delivered", "hops": env.hops,
                     "latency_ticks": env.latency_ticks if outcome == "delivered" else np.nan,
                     "return": ret, "n_failed_links": int(len(env.failed_edges))})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Delivery rate, mean latency of delivered packets, mean hops, outcome counts."""
    out = {"episodes": int(len(df)), "delivery_rate": float(df["delivered"].mean()),
           "mean_latency_ticks": float(df["latency_ticks"].mean()) if df["delivered"].any() else float("nan"),
           "mean_hops": float(df["hops"].mean()), "mean_return": float(df["return"].mean())}
    for k, v in df["outcome"].value_counts().items():
        out[f"n_{k}"] = int(v)
    return out


def p_norm(policy_summary: dict, reference_summary: dict) -> dict:
    """Normalised performance against queue-aware Dijkstra on the same regime and seeds.

    Delivery uses the ratio directly; latency uses the inverse ratio (lower is better).
    """
    d_ref = reference_summary["delivery_rate"]
    l_pol, l_ref = policy_summary["mean_latency_ticks"], reference_summary["mean_latency_ticks"]
    return {"p_norm_delivery": policy_summary["delivery_rate"] / d_ref if d_ref > 0 else float("nan"),
            "p_norm_latency": l_ref / l_pol if l_pol and np.isfinite(l_pol) and l_pol > 0 else float("nan")}


def p_norm_paired(policy_df: pd.DataFrame, reference_df: pd.DataFrame) -> dict:
    """P_norm with the latency ratio taken over episodes that *both* policies delivered.

    Both frames must come from the same evaluation seeds (common random numbers). The plain
    latency ratio compares means over different packet populations: a policy that drops its
    long-distance packets looks faster. Pairing by seed removes that survivor bias.
    ``p_norm_combined`` = delivery ratio × paired latency ratio (used for the magnitude M).
    """
    a = policy_df.set_index("seed")
    b = reference_df.set_index("seed").loc[a.index]
    d_ref = b["delivered"].mean()
    both = a["delivered"].values & b["delivered"].values
    pd_ = float(a["delivered"].mean() / d_ref) if d_ref > 0 else float("nan")
    if both.any():
        pl = float(b["latency_ticks"].values[both].mean() / a["latency_ticks"].values[both].mean())
    else:
        pl = float("nan")
    comb = pd_ * pl if np.isfinite(pl) else 0.0
    return {"p_norm_delivery": pd_, "p_norm_latency_paired": pl, "p_norm_combined": comb,
            "paired_delivered": int(both.sum())}
