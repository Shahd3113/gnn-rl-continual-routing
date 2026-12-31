"""Final phase: no adaptation, fine-tuning, replay CL and periodic retraining, compared.

The comparison was fixed in ``docs/IMPLEMENTATION_LOG.md`` (2026-12-20, "criteria fixed before
any PR code runs") and this script was committed before any PR result was read.

Units: one run = (sequence, family, seed) on the 12 controlled sequences × seeds 0-2 (36 runs),
paired across methods: same regimes, same test seeds, same stage-0 policy (common random numbers).

Per run and method it computes:
* ``acc_final``     mean P_norm over all 6 regimes after the last stage (A[:, K]);
* ``acc_time``      average over time: mean over stages j = 0..K of the mean of A[0..j, j]
                    (performance on the regimes seen so far, after each stage);
* ``forgetting_mean``, ``zero_shot_mean``, ``learned_mean`` (Phase 3 definitions);
* ``env_steps``     environment steps used for training across the sequence;
* ``wall_seconds``  sequence wall time on one CPU core (training + all evaluations);
* ``stored``        scenarios held in memory at the end (0 for FT and frozen; unbounded for PR).
The frozen (no-adaptation) policy is the stage-0 column of the FT accuracy matrices.

Primary decision (pre-specified), for each replay method m ∈ {uniform, dfr}:
  d = acc_final(m) − acc_final(pr) over the 36 paired runs; paired percentile bootstrap 95% CI
  (2,000 resamples, seed 0); non-inferiority p_m = share of bootstrap means ≤ −0.02 (one-sided).
  Holm over the two p_m.
  * contrast supported: Holm-adjusted p_m < 0.025 (with one contrast this is exactly
    "95% CI lower bound > −0.02"; Holm makes it stricter) AND env_steps(m) < env_steps(pr);
  * contrast rejected: 95% CI upper bound < −0.02;
  * otherwise inconclusive.
  Overall: SUPPORTED if any contrast is supported; REJECTED if both are rejected; else INCONCLUSIVE.

Usage:
    python scripts/analyze_final.py --pr results/continual/<pr_run> [--phase3 results/continual/<run>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from few.utils.runlog import ROOT, finish_run, make_run_dir  # noqa: E402
from few.utils.stats import bootstrap_ci, holm  # noqa: E402

PHASE3 = "results/continual/20261214T144744Z_seed0"
CONTROLLED = ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"]
SEEDS = [0, 1, 2]
MARGIN = -0.02
N_BOOT = 2000
METHODS = ["frozen", "ft", "uniform", "dfr", "pr"]
LABEL = {"frozen": "No adaptation", "ft": "Fine-tuning (no memory)", "uniform": "Uniform replay",
         "dfr": "DFR replay", "pr": "Periodic retraining"}
# Reference palette slots 1-4 (fixed order); the frozen reference is neutral gray.
COLOR = {"frozen": "#8a8a8a", "ft": "#257de0", "uniform": "#f47230", "dfr": "#00b894", "pr": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def a_matrix(run_dir: Path) -> np.ndarray:
    a = pd.read_csv(run_dir / "A.csv")
    return a.pivot(index="regime", columns="stage", values="p_norm_combined").to_numpy()


def acc_time(A: np.ndarray) -> float:
    K = A.shape[1] - 1
    return float(np.mean([A[: j + 1, j].mean() for j in range(K + 1)]))


def collect(root: Path, method: str) -> list[dict]:
    rows = []
    for seq in CONTROLLED:
        for fam in ("abilene", "geant", "germany50"):
            for s in SEEDS:
                d = root / "runs" / seq / fam / method / f"seed{s}"
                if not (d / "summary.json").exists():
                    continue
                meta = json.loads((d / "summary.json").read_text())
                r, cfg = meta["row"], meta["config"]
                A = a_matrix(d)
                K = A.shape[1] - 1
                if method == "pr":
                    steps, stored = r["env_steps_total"], r["stored_scenarios"]
                else:   # every stage trains stage_steps (20 PPO updates of 16 x 128 steps)
                    steps = K * int(cfg["stage_steps"])
                    stored = 0 if method == "ft" else int(cfg["budget"])
                base = dict(sequence=seq, family=fam, seed=s)
                rows.append({**base, "method": method, "acc_final": float(A[:, K].mean()), "acc_time": acc_time(A),
                             "forgetting_mean": r["forgetting_mean"], "zero_shot_mean": r["zero_shot_mean"],
                             "learned_mean": r["learned_mean"], "env_steps": steps,
                             "wall_seconds": r["wall_seconds"], "stored": stored})
                if method == "ft":   # frozen = stage-0 column, never updated
                    F = np.tile(A[:, :1], (1, K + 1))
                    rows.append({**base, "method": "frozen", "acc_final": float(A[:, 0].mean()), "acc_time": acc_time(F),
                                 "forgetting_mean": 0.0, "zero_shot_mean": float(np.mean(A[1:, 0])),
                                 "learned_mean": float("nan"), "env_steps": 0, "wall_seconds": float("nan"),
                                 "stored": 0})
    return rows


def boot(d: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pr", required=True)
    ap.add_argument("--phase3", default=PHASE3)
    args = ap.parse_args()
    p3, prd = ROOT / args.phase3, ROOT / args.pr
    df = pd.DataFrame(collect(p3, "ft") + collect(p3, "uniform") + collect(p3, "dfr") + collect(prd, "pr"))
    keys = ["sequence", "family", "seed"]
    n_pr = int((df.method == "pr").sum())
    paired = df[df.method == "pr"][keys]
    df = df.merge(paired, on=keys)                  # only units with a PR run (36 when complete)
    run = make_run_dir("analysis_final", {"pr_run": args.pr, "phase3_run": args.phase3, "margin": MARGIN,
                                          "n_boot": N_BOOT}, 0)
    df.to_csv(run / "per_run.csv", index=False)

    # descriptive table: mean and bootstrap 95% CI per method
    cols = ["acc_final", "acc_time", "forgetting_mean", "zero_shot_mean", "learned_mean", "env_steps",
            "wall_seconds", "stored"]
    tab = []
    for m in METHODS:
        x = df[df.method == m]
        row = {"method": m, "n": len(x)}
        for c in cols:
            row[c] = float(x[c].mean())
            if c in ("acc_final", "acc_time", "forgetting_mean"):
                row[c + "_lo"], row[c + "_hi"] = bootstrap_ci(x[c], N_BOOT, seed=0)
        tab.append(row)
    tab = pd.DataFrame(tab)
    tab.to_csv(run / "methods.csv", index=False)

    # by shift type (descriptive)
    df.groupby(["sequence", "method"])[["acc_final", "acc_time", "forgetting_mean"]].mean().unstack() \
        .to_csv(run / "by_sequence.csv")

    # primary decision
    wide = df.pivot_table(index=keys, columns="method", values="acc_final")
    res = {}
    for m in ("uniform", "dfr"):
        d = (wide[m] - wide["pr"]).to_numpy()
        bm = boot(d)
        res[m] = {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
                  "p_noninferiority": float(np.mean(bm <= MARGIN)), "n": int(d.size),
                  "steps_method": float(df[df.method == m].env_steps.mean()),
                  "steps_pr": float(df[df.method == "pr"].env_steps.mean())}
    adj = holm([res[m]["p_noninferiority"] for m in ("uniform", "dfr")])
    for m, a in zip(("uniform", "dfr"), adj):
        r = res[m]
        r["p_holm"] = float(a)
        if a < 0.025 and r["steps_method"] < r["steps_pr"]:
            r["decision"] = "supported"
        elif r["ci95"][1] < MARGIN:
            r["decision"] = "rejected"
        else:
            r["decision"] = "inconclusive"
    dec = [res[m]["decision"] for m in ("uniform", "dfr")]
    overall = "SUPPORTED" if "supported" in dec else "REJECTED" if all(x == "rejected" for x in dec) else "INCONCLUSIVE"
    out = {"n_pr_runs": n_pr, "complete": n_pr == 36, "margin": MARGIN, "contrasts": res, "overall": overall,
           "frozen_vs_ft_acc_final": float((wide["ft"] - wide["frozen"]).mean())}
    (run / "decision.json").write_text(json.dumps(out, indent=1))

    # figure: final ACC vs training environment steps (one point per method, 95% CI)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    # plot-only (added after the results): methods with equal steps are dodged horizontally and their
    # labels offset vertically so they do not overlap; the plotted values are unchanged.
    dodge = {"ft": 0.90, "uniform": 1.0, "dfr": 1.11}
    label_at = {"ft": (-8, -3, "right"), "uniform": (0, 0, "center"), "dfr": (10, -9, "left")}
    for _, r in tab.iterrows():
        x = max(r.env_steps, 1e4) * dodge.get(r.method, 1.0)
        ax.errorbar(x, r.acc_final, yerr=[[r.acc_final - r.acc_final_lo], [r.acc_final_hi - r.acc_final]],
                    fmt="o", ms=8, color=COLOR[r.method], ecolor=COLOR[r.method], elinewidth=2, capsize=0,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
        dx, dy, ha = label_at.get(r.method, (8, -3, "left"))
        anchor_y = r.acc_final_hi if r.method == "uniform" else r.acc_final   # uniform: label above its bar
        ax.annotate(LABEL[r.method], (x, anchor_y), xytext=(dx, 5 if r.method == "uniform" else dy),
                    textcoords="offset points", fontsize=8, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("Training environment steps per sequence (log; no adaptation plotted at 10^4;\n"
                  "FT, uniform and DFR all use 204,800 and are offset for legibility)", color=INK2,
                  fontsize=8)
    ax.set_ylabel("Final mean P_norm, all 6 regimes", color=INK2, fontsize=8)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(f"Performance vs compute, 12 controlled sequences x 3 seeds (n = {len(paired)})", fontsize=9,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(run / "fig_final_acc_vs_steps.png")
    finish_run(run, {"overall": overall, "n_pr_runs": n_pr})
    print(tab.round(4).to_string())
    print(json.dumps(out, indent=1))
    print("results:", run)


if __name__ == "__main__":
    main()
