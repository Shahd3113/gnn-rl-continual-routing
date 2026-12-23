"""Split every revision variant into Kaggle batches of at most about 2 h, with a runtime estimate per batch.

Reads committed logs only (trains nothing). Per-job cost is estimated in container seconds and scaled by the
measured Kaggle/container ratio (3.84-3.96 on the natural-PR runs; 3.9 used, range 3.5-4.4 reported):
* ft / uniform / dfr arms: the same unit's Phase 3 wall time of that base method (uniform for uniform_unbounded);
* PR arms: the same unit's controlled-PR wall time;
* stage-0 pre-training (rev_arch_*, rev_reward_latency): 0.45 x the family's mean PR wall time (one 300k-step
  training of the two in a PR run, without PR's stage evaluations); GAT x 1.15 (micro-benchmark on this machine:
  GAT/SAGE PPO step time 1.11-1.12), MLP x 1.0 (measured 0.53-0.71, rounded up to 1 to stay conservative);
* cumulative sequences (rev_chain): the family's mean over Q-S1..Q-MIX of the same method, plus 600 s per
  (sequence, family) for building it (an ASSUMPTION: not measured, the build never ran here).
Grouping keeps shared work in one session: in-run pre-training batches hold whole (family, seed) groups (each
policy is pre-trained once); rev_chain batches hold whole (sequence, family) groups (each sequence built once).
Every job seeds itself, so batching changes no result.

    python scripts/make_revision_batches.py      -> configs/extension/revision/<variant>_batches.json + plan.json
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import pandas as pd

from few.utils.runlog import ROOT, load_config

OUT = ROOT / "configs/extension/revision"
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
PR = ROOT / "results/continual/20261220T185718Z_seed0_pr"
CFG = ROOT / "configs/experiments/continual.yaml"
VARIANTS = ["rev_arch_sage", "rev_reward_latency", "rev_arch_gat", "rev_arch_mlp", "rev_dfr_ablation",
            "rev_pr_factorial", "rev_chain"]
RATIO, LO, HI = 3.9, 3.5, 4.4
WORKERS = 4
TARGET_H = 2.0
ENC = {"sage": 1.0, "gat": 1.15, "mlp": 1.0}
BUILD_S = 600.0


def times() -> dict:
    t = {}
    for root, methods in ((P3, ("ft", "uniform", "dfr")), (PR, ("pr",))):
        for p in (root / "runs").rglob("summary.json"):
            r = json.loads(p.read_text())["row"]
            if r["method"] in methods:
                t[(r["sequence"], r["family"], int(r["seed"]), r["method"])] = float(r["wall_seconds"])
    return t


def makespan(costs: list[float], workers: int = WORKERS) -> float:
    free = [0.0] * workers
    for c in sorted(costs, reverse=True):
        heapq.heappush(free, heapq.heappop(free) + c)
    return max(free)


def job_cost(t: dict, cfg: dict, q: str, f: str, s: int, arm: str) -> float:
    base = (cfg.get("arms") or {}).get(arm, {}).get("method", arm)
    enc = ENC[cfg["encoder"]["kind"]]
    if q.startswith("Q-CUM"):
        vals = [v for (qq, ff, ss, m), v in t.items() if ff == f and ss == s and m == base]
        return sum(vals) / len(vals)
    return t[(q, f, s, base)] * (enc if base != "pr" else 1.0)


def plan_variant(v: str, t: dict) -> dict:
    cfg = load_config(CFG, v)
    pr_mean = {f: sum(x for (q, ff, s, m), x in t.items() if m == "pr" and ff == f) /
               sum(1 for (q, ff, s, m) in t if m == "pr" and ff == f) for f in ("abilene", "geant", "germany50")}
    jobs = [(sp["name"], f, int(s), m) for sp in cfg["sequences"] for f in sp["families"] for s in cfg["seeds"]
            for m in cfg["methods"]]
    in_run = bool(cfg.get("pretrain_in_run"))
    if in_run:
        key = lambda j: (j[1], j[2])                       # (family, seed): one pre-training per group
    elif v == "rev_chain":
        key = lambda j: (j[0], j[1])                       # (sequence, family): one build per group
    else:
        key = lambda j: j                                  # single job
    groups: dict = {}
    for j in jobs:
        groups.setdefault(key(j), []).append(j)
    gcost = {}
    for k, js in groups.items():
        c = [job_cost(t, cfg, *j) for j in js]
        extra = 0.0
        if in_run:
            extra = 0.45 * pr_mean[k[0]] * ENC[cfg["encoder"]["kind"]]
        if v == "rev_chain":
            extra = BUILD_S
        gcost[k] = (extra, c)
    total_c = sum(e + sum(c) for e, c in gcost.values())
    n = max(1, round(total_c * RATIO / 3600 / WORKERS / TARGET_H + 0.49))
    while True:                                            # longest group first to the least-loaded batch
        load = [(0.0, i) for i in range(n)]
        bat = {i: [] for i in range(n)}
        for k in sorted(gcost, key=lambda k: -(gcost[k][0] + sum(gcost[k][1]))):
            l, i = heapq.heappop(load)
            bat[i].append(k)
            heapq.heappush(load, (l + gcost[k][0] + sum(gcost[k][1]), i))
        est = {}
        for i, ks in bat.items():
            pre = makespan([gcost[k][0] for k in ks if gcost[k][0] > 0]) if in_run else 0.0
            build = makespan([gcost[k][0] for k in ks]) if v == "rev_chain" else 0.0
            ms = pre + build + makespan([c for k in ks for c in gcost[k][1]])
            est[str(i + 1)] = {"jobs": sum(len(groups[k]) for k in ks), "container_makespan_s": round(ms),
                               "kaggle_h": round(ms * RATIO / 3600, 2), "kaggle_h_lo": round(ms * LO / 3600, 2),
                               "kaggle_h_hi": round(ms * HI / 3600, 2)}
        if max(e["kaggle_h"] for e in est.values()) <= TARGET_H + 0.3 or n >= len(groups):
            break
        n += 1
    batches = {}
    for i, ks in bat.items():
        js = sorted((j for k in ks for j in groups[k]), key=lambda j: -job_cost(t, cfg, *j))
        batches[str(i + 1)] = [list(j) for j in js]
    return {"about": f"Kaggle job batches of revision variant {v} (scripts/make_revision_batches.py). "
                     "Entry = [sequence, family, seed, arm]; order = longest first. Every job seeds itself.",
            "variant": v, "n_batches": len(batches), "workers_per_session": WORKERS, "kaggle_ratio": RATIO,
            "jobs": len(jobs), "batches": batches, "estimate_per_batch": est,
            "estimate_total_session_h": round(sum(e["kaggle_h"] for e in est.values()), 1)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = times()
    plan = {}
    for v in VARIANTS:
        p = plan_variant(v, t)
        (OUT / f"{v}_batches.json").write_text(json.dumps(p, indent=1) + "\n")
        plan[v] = {"jobs": p["jobs"], "batches": p["n_batches"], "session_h": p["estimate_total_session_h"],
                   "max_batch_h": max(e["kaggle_h"] for e in p["estimate_per_batch"].values())}
        print(f"{v:20s} {p['jobs']:4d} jobs  {p['n_batches']:2d} batches  {p['estimate_total_session_h']:5.1f} "
              f"session-h  (largest batch {plan[v]['max_batch_h']:.2f} h)")
    tot = sum(x["session_h"] for x in plan.values())
    (OUT / "plan.json").write_text(json.dumps({"variants": plan, "total_session_h": round(tot, 1),
                                               "ratio": [LO, RATIO, HI]}, indent=1) + "\n")
    print(f"total {tot:.1f} session-h over {sum(x['batches'] for x in plan.values())} batches")


if __name__ == "__main__":
    main()
