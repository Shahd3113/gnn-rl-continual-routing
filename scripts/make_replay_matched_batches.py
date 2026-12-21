"""Split the 36 compute-matched replay jobs into N batches for separate (parallel) Kaggle sessions.

Reads committed logs only (trains nothing). Per-job cost is estimated from the same unit's Phase 3 uniform-40k run:
    container_seconds = (rollout + PPO-update seconds) * 593,920 / 204,800 + other seconds (loading, evaluation),
then scaled by the Kaggle/container ratio measured on the natural-PR runs (same families and PR step count).
Jobs are assigned to batches longest-first to the batch with the smallest load, and ordered longest-first inside
each batch, so the 4 workers of a session pick them up greedily (list scheduling).

Batches change only where and in which order jobs run: every job seeds itself, so no result depends on them.

    python scripts/make_replay_matched_batches.py [--n 5]
-> configs/extension/replay_matched_batches.json
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
PR = ROOT / "results/continual/20261220T185718Z_seed0_pr"
NAT = ROOT / "results/continual/20261221T003055Z_seed0_pr_natural"   # Kaggle run (timing source only)
SEQS, FAMS, SEEDS = ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"], ["abilene", "geant", "germany50"], [0, 1, 2]
SCALE = 593920 / 204800
WORKERS = 4


def train_seconds(d: Path) -> tuple[float, float]:
    t = pd.read_csv(d / "train_log.csv")
    wall = json.loads((d / "summary.json").read_text())["row"]["wall_seconds"]
    train = float((2048 / t.rollout_sps).sum() + t.update_seconds.sum())
    return train, wall


def kaggle_ratio() -> dict:
    """Kaggle (natural PR) / container (controlled PR) mean wall per job, same family and same PR step count."""
    out = {}
    for fam in ("abilene", "geant"):
        k = [json.loads(p.read_text())["row"]["wall_seconds"] for p in NAT.glob(f"runs/*/{fam}/pr/seed*/summary.json")]
        c = [json.loads(p.read_text())["row"]["wall_seconds"] for p in PR.glob(f"runs/*/{fam}/pr/seed*/summary.json")]
        if k and c:
            out[fam] = (sum(k) / len(k)) / (sum(c) / len(c))
    return out


def makespan(costs: list[float], workers: int = WORKERS) -> float:
    """Greedy list scheduling in the given order (what ProcessPoolExecutor does)."""
    free = [0.0] * workers
    for c in costs:
        t = heapq.heappop(free)
        heapq.heappush(free, t + c)
    return max(free)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    ratios = kaggle_ratio()
    r_mid = sum(ratios.values()) / len(ratios) if ratios else 3.9
    jobs = []
    for q in SEQS:
        for f in FAMS:
            for s in SEEDS:
                train, wall = train_seconds(P3 / "runs" / q / f / "uniform" / f"seed{s}")
                jobs.append({"job": [q, f, s], "container_s": train * SCALE + (wall - train)})
    jobs.sort(key=lambda j: -j["container_s"])
    load = [(0.0, i) for i in range(args.n)]
    batches = {str(i + 1): [] for i in range(args.n)}
    for j in jobs:                                    # longest first to the least-loaded batch
        l, i = heapq.heappop(load)
        batches[str(i + 1)].append(j)
        heapq.heappush(load, (l + j["container_s"], i))
    est = {}
    for b, js in batches.items():
        c = [j["container_s"] for j in js]           # already longest-first
        est[b] = {"jobs": len(js), "container_h": round(makespan(c) / 3600, 2),
                  **{f"kaggle_h_ratio_{r}": round(makespan(c) * r / 3600, 2) for r in (3.5, round(r_mid, 2), 4.4)}}
    allc = [j["container_s"] for j in jobs]
    out = {"about": "Job batches of the compute-matched replay extension (protocol amendment A2). Each batch runs in its own "
                    "Kaggle session; together they are exactly the 36 jobs of variant replay_matched. Job = [sequence, "
                    "family, seed]; order = longest first.",
           "n_batches": args.n, "workers_per_session": WORKERS,
           "kaggle_container_ratio_measured": {k: round(v, 3) for k, v in ratios.items()},
           "estimate_one_session_all_36": {"container_h": round(makespan(allc) / 3600, 2),
                                           **{f"kaggle_h_ratio_{r}": round(makespan(allc) * r / 3600, 2)
                                              for r in (3.5, round(r_mid, 2), 4.4)}},
           "estimate_per_batch": est,
           "batches": {b: [j["job"] for j in js] for b, js in batches.items()}}
    p = ROOT / "configs/extension/replay_matched_batches.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("kaggle_container_ratio_measured", "estimate_one_session_all_36",
                                          "estimate_per_batch")}, indent=1))


if __name__ == "__main__":
    main()
