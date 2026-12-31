"""Independent recomputation of the final comparison from raw A.csv files (own code path, own RNG).

Usage (repository root): python scripts/verify_final_independent.py <pr_run> <analysis_final_run>
Does not import the project package; uses its own bootstrap (seed 12345, 20,000 resamples)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # repository root
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
PR = ROOT / sys.argv[1]
AN = ROOT / sys.argv[2]


def final_acc(f):
    rows = [l.split(",") for l in f.read_text().splitlines()[1:]]
    K = max(int(r[1]) for r in rows)
    v = [float(r[2]) for r in rows if int(r[1]) == K]
    v0 = [float(r[2]) for r in rows if int(r[1]) == 0]
    return np.mean(v), np.mean(v0)


units = [(s, f, k) for s in ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"] for f in ["abilene", "geant", "germany50"] for k in range(3)]
acc = {m: [] for m in ["frozen", "ft", "uniform", "dfr", "pr"]}
for s, f, k in units:
    for m in ["ft", "uniform", "dfr"]:
        a, a0 = final_acc(P3 / "runs" / s / f / m / f"seed{k}" / "A.csv")
        acc[m].append(a)
        if m == "ft":
            acc["frozen"].append(a0)
    a, a0 = final_acc(PR / "runs" / s / f / "pr" / f"seed{k}" / "A.csv")
    assert abs(a0 - acc["frozen"][-1]) < 1e-12, "stage-0 column differs: pairing broken"
    acc["pr"].append(a)
acc = {m: np.array(v) for m, v in acc.items()}
print({m: round(float(v.mean()), 4) for m, v in acc.items()})
dec = json.loads((AN / "decision.json").read_text())
rng = np.random.default_rng(12345)
for m in ["uniform", "dfr"]:
    d = acc[m] - acc["pr"]
    bm = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(20000)])
    lo, hi = np.quantile(bm, [0.025, 0.975])
    c = dec["contrasts"][m]
    print(m, "mine", round(d.mean(), 5), round(lo, 4), round(hi, 4), "p_NI", round(float(np.mean(bm <= -0.02)), 4),
          "| script", round(c["mean_diff"], 5), [round(x, 4) for x in c["ci95"]], round(c["p_noninferiority"], 4),
          c["decision"])
print("overall (script):", dec["overall"])
