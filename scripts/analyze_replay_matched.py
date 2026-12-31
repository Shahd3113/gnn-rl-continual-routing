"""EXPLORATORY: compute-matched uniform replay vs periodic retraining (controlled sequences).

Protocol: docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md (committed with this script, before the run).
The pre-registered PR decision (analysis_final: INCONCLUSIVE) is not re-tested here.

Units: (sequence, family, seed) on the 12 controlled sequences x seeds 0-2, paired across methods.
Contrasts on final ACC:
  C-a  matched - pr       (main readout)
  C-b  matched - uniform  (Phase 3 uniform, 204,800 steps)
Each with a unit bootstrap CI (36 units) and a cluster bootstrap CI (12 sequence x family clusters
resampled whole); 2,000 resamples, seed 0. Also: pr - uniform (reference, same as analysis_final) and
per-cluster means.

Usage:
    python scripts/analyze_replay_matched.py --matched results/continual/<run>_replay_matched [<run2> ...] \
        [--pr results/continual/20261220T185718Z_seed0_pr] [--phase3 results/continual/20261214T144744Z_seed0]
Several --matched folders (one per batch session, amendment A2) are pooled; a unit found in two folders stops
the analysis. Nothing else depends on how the 36 runs were split.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_final import CONTROLLED, SEEDS, acc_time, a_matrix  # noqa: E402

from few.utils.runlog import ROOT, finish_run, make_run_dir  # noqa: E402

PHASE3 = "results/continual/20261214T144744Z_seed0"
PR = "results/continual/20261220T185718Z_seed0_pr"
FAMILIES = ("abilene", "geant", "germany50")
N_BOOT = 2000
EXPECTED_STAGE_STEPS = 118784
KEYS = ["sequence", "family", "seed"]
LABEL = {"frozen": "No adaptation", "ft": "Fine-tuning", "uniform": "Uniform replay (40k/stage)",
         "dfr": "DFR replay", "pr": "Periodic retraining", "matched": "Uniform replay, compute-matched"}
COLOR = {"frozen": "#8a8a8a", "ft": "#257de0", "uniform": "#f47230", "dfr": "#00b894", "pr": "#f2a600",
         "matched": "#7b4fd6"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def collect(root: Path, method: str, label: str) -> tuple[list[dict], dict]:
    rows, stage0 = [], {}
    for seq in CONTROLLED:
        for fam in FAMILIES:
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
                else:
                    steps = K * int(cfg["stage_steps"])
                    stored = 0 if method == "ft" else int(cfg["budget"])
                stage0[(seq, fam, s)] = A[:, 0]
                rows.append(dict(sequence=seq, family=fam, seed=s, method=label, acc_final=float(A[:, K].mean()),
                                 acc_time=acc_time(A), forgetting_mean=r["forgetting_mean"], env_steps=steps,
                                 stage_steps=int(cfg.get("stage_steps", 0)), wall_seconds=r["wall_seconds"],
                                 stored=stored))
    return rows, stage0


def collect_matched(dirs: list[Path]) -> tuple[list[dict], dict]:
    """Pool the matched runs of one or more run folders (one per batch session); a unit in two folders stops."""
    rows_m, s0_m = [], {}
    for d in dirs:
        r, s0 = collect(Path(d), "uniform", "matched")
        dup = set(s0) & set(s0_m)
        if dup:
            raise SystemExit(f"unit(s) found in more than one --matched folder: {sorted(dup)[:5]}")
        rows_m += r
        s0_m.update(s0)
    return rows_m, s0_m


def unit_ci(d: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    bm = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def cluster_ci(diff: pd.Series) -> tuple[float, float]:
    """Resample whole (sequence, family) clusters; the statistic is the mean over all units drawn."""
    groups = [g.to_numpy() for _, g in diff.groupby(level=["sequence", "family"])]
    rng = np.random.default_rng(0)
    bm = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(groups), size=len(groups))
        bm[b] = np.concatenate([groups[i] for i in pick]).mean()
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def contrast(wide: pd.DataFrame, a: str, b: str) -> dict:
    diff = (wide[a] - wide[b]).dropna()
    per_cluster = diff.groupby(level=["sequence", "family"]).mean()
    return {"mean": float(diff.mean()), "ci_unit": unit_ci(diff.to_numpy()), "ci_cluster": cluster_ci(diff),
            "n_units": int(diff.size), "n_clusters": int(per_cluster.size),
            "units_negative": int((diff < 0).sum()), "clusters_negative": int((per_cluster < 0).sum()),
            "per_cluster": {f"{k[0]}/{k[1]}": float(v) for k, v in per_cluster.items()}}


def wording(c: dict) -> str:
    if c["ci_cluster"][1] < 0:
        return ("PR's advantage persisted at matched compute; it is consistent with a restart/full-memory "
                "effect, not compute alone.")
    if c["mean"] >= 0 and c["ci_unit"][1] >= 0 and c["ci_cluster"][1] >= 0:
        return ("With matched training compute, replay reached PR's controlled final ACC; PR's advantage is "
                "consistent with a compute effect.")
    return "Matching compute did not resolve the difference (mixed/uncertain)."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matched", required=True, nargs="+")
    ap.add_argument("--pr", default=PR)
    ap.add_argument("--phase3", default=PHASE3)
    args = ap.parse_args()
    p3, prd = ROOT / args.phase3, ROOT / args.pr

    rows_m, s0_m = collect_matched([ROOT / m for m in args.matched])
    rows_u, s0_u = collect(p3, "uniform", "uniform")
    rows_f, _ = collect(p3, "ft", "ft")
    rows_d, _ = collect(p3, "dfr", "dfr")
    rows_p, _ = collect(prd, "pr", "pr")
    df = pd.DataFrame(rows_m + rows_u + rows_f + rows_d + rows_p)
    paired = df[df.method == "matched"][KEYS]
    df = df.merge(paired, on=KEYS)

    # integrity checks (protocol §4)
    checks = {"n_matched_runs": len(rows_m), "complete": len(rows_m) == 36,
              "stage_steps_ok": bool((df[df.method == "matched"].stage_steps == EXPECTED_STAGE_STEPS).all()),
              "stage0_max_abs_diff_vs_phase3_uniform": float(max(
                  (np.abs(s0_m[k] - s0_u[k]).max() for k in s0_m if k in s0_u), default=float("nan")))}

    run = make_run_dir("analysis_replay_matched", {"matched_run": args.matched, "pr_run": args.pr,
                                                   "phase3_run": args.phase3, "n_boot": N_BOOT}, 0)
    df.to_csv(run / "per_run.csv", index=False)
    tab = df.groupby("method")[["acc_final", "acc_time", "forgetting_mean", "env_steps", "wall_seconds",
                                "stored"]].mean()
    tab["n"] = df.groupby("method").size()
    tab = tab.reindex(["ft", "uniform", "dfr", "pr", "matched"])
    tab.to_csv(run / "methods.csv")
    df.groupby(["sequence", "method"])[["acc_final", "acc_time", "forgetting_mean"]].mean().unstack() \
        .to_csv(run / "by_sequence.csv")

    wide = df.pivot_table(index=KEYS, columns="method", values="acc_final")
    res = {"C-a matched-pr": contrast(wide, "matched", "pr"),
           "C-b matched-uniform": contrast(wide, "matched", "uniform"),
           "ref uniform-pr": contrast(wide, "uniform", "pr")}
    res["C-a matched-pr"]["wording"] = wording(res["C-a matched-pr"])
    rows = []
    for name, c in res.items():
        rows.append({"contrast": name, "mean": c["mean"], "unit_lo": c["ci_unit"][0], "unit_hi": c["ci_unit"][1],
                     "cluster_lo": c["ci_cluster"][0], "cluster_hi": c["ci_cluster"][1], "n_units": c["n_units"],
                     "units_negative": c["units_negative"], "clusters_negative": c["clusters_negative"]})
    pd.DataFrame(rows).to_csv(run / "contrasts.csv", index=False)
    pd.DataFrame({k: v["per_cluster"] for k, v in res.items()}).to_csv(run / "by_cluster.csv")
    out = {"status": "EXPLORATORY", "preregistered_pr_decision_unchanged": "INCONCLUSIVE", "checks": checks,
           "contrasts": res}
    (run / "summary.json").write_text(json.dumps(out, indent=1))

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    dodge = {"ft": 0.90, "uniform": 1.0, "dfr": 1.11, "pr": 1.04, "matched": 0.96}
    for m, r in tab.iterrows():
        x = df[df.method == m].acc_final.to_numpy()
        lo, hi = unit_ci(x)
        xs = r.env_steps * dodge[m]
        ax.errorbar(xs, r.acc_final, yerr=[[r.acc_final - lo], [hi - r.acc_final]], fmt="o", ms=8, color=COLOR[m],
                    ecolor=COLOR[m], elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(LABEL[m], (xs, r.acc_final), xytext=(8 if m != "matched" else -8, -3), ha="left" if m != "matched"
                    else "right", textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Training environment steps per sequence (log; methods with equal steps offset slightly)",
                  color=INK2, fontsize=8)
    ax.set_ylabel("Final mean P_norm, all 6 regimes", color=INK2, fontsize=8)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(f"Exploratory: compute-matched replay, 12 controlled sequences x 3 seeds (n = {len(paired)})",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(run / "fig_replay_matched.png")
    finish_run(run, {"checks": checks})
    print(f"results: {run}")
    print(tab.round(4).to_string())
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(json.dumps(checks, indent=1))
    print("C-a wording:", res["C-a matched-pr"]["wording"])


if __name__ == "__main__":
    main()
