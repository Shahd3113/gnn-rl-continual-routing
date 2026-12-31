"""Revision R4: cluster-level statistics for the existing continual results (POST-HOC robustness analysis).

Protocol: docs/research/REVISION_PROTOCOL.md, section R4. It changes no earlier decision: the pre-registered
PR decision (results/analysis_final/20261220T210115Z_seed0: INCONCLUSIVE) and the Phase 3 E4 tests stand as
reported. This script asks only whether the earlier unit-level statements survive when the 3 or 5 seeds of a
(sequence, family) cell are treated as repeated measures of one cluster rather than as independent units.

Cluster = (sequence, family). For a contrast a - b, each cluster contributes ONE number: the mean over its
seeds of the paired difference acc_final(a) - acc_final(b). On those n cluster means it reports
* the mean, and a cluster bootstrap 95% CI (resample clusters with replacement; 10,000 resamples, seed 0);
* an exact sign-flip permutation p-value (two-sided, all 2^n sign patterns; n = 12 or 15);
* the exact Wilcoxon signed-rank p-value and the exact sign-test p-value (two-sided);
* the number of clusters with a negative mean;
* the intra-cluster correlation (ICC(1), one-way ANOVA estimator) of the unit differences: how much of their
  variance lies between clusters, i.e. why unit-level resampling can be too narrow;
* Holm-adjusted permutation p-values within each contrast family.
For the two pre-registered PR contrasts it also gives a cluster-level version of the non-inferiority readout
(share of cluster-bootstrap means <= -0.02, Holm over the two), labelled as a sensitivity analysis.

Families:
* F1 controlled set (12 clusters x 3 seeds): frozen, ft, uniform, dfr, pr (analysis_final per_run.csv) and the
  exploratory compute-matched uniform replay (analysis_replay_matched per_run.csv, run on Kaggle; its contrasts
  carry the platform caveat of that extension).
* F2 Phase 3 E4 (15 clusters x 5 seeds = 75 runs per method): ft, uniform, dfr (Phase 3 summary.csv), with a
  Friedman test on the cluster means.

Usage (reads committed files only, seconds):
    python scripts/analyze_cluster_level.py
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from few.utils.runlog import ROOT, finish_run, make_run_dir
from few.utils.stats import holm

AF = "results/analysis_final/20261220T210115Z_seed0"
RM = "results/analysis_replay_matched/20261221T074702Z_seed0"
P3 = "results/continual/20261214T144744Z_seed0"
N_BOOT = 10_000
MARGIN = -0.02
CLUSTER = ["sequence", "family"]
UNIT = ["sequence", "family", "seed"]
F1 = [("ft", "frozen"), ("uniform", "ft"), ("dfr", "ft"), ("dfr", "uniform"), ("pr", "ft"),
      ("uniform", "pr"), ("dfr", "pr"), ("matched", "pr"), ("matched", "uniform")]
F2 = [("uniform", "ft"), ("dfr", "ft"), ("dfr", "uniform")]


def cluster_diffs(df: pd.DataFrame, a: str, b: str, value: str = "acc_final") -> pd.DataFrame:
    """Unit-level paired differences a - b (only units with both), with their cluster labels."""
    w = df.pivot_table(index=UNIT, columns="method", values=value)
    w = w[[a, b]].dropna()
    out = (w[a] - w[b]).rename("d").reset_index()
    return out


def icc1(d: pd.DataFrame) -> float:
    """ICC(1) of the unit differences by cluster (one-way random-effects ANOVA estimator; may be < 0)."""
    g = d.groupby(CLUSTER)["d"]
    k = g.size()
    if k.nunique() != 1 or len(k) < 2:
        k0 = (k.sum() - (k ** 2).sum() / k.sum()) / (len(k) - 1)
    else:
        k0 = float(k.iloc[0])
    grand = d["d"].mean()
    msb = (k * (g.mean() - grand) ** 2).sum() / (len(k) - 1)
    msw = ((d["d"] - g.transform("mean")) ** 2).sum() / (len(d) - len(k))
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


def sign_flip_p(x: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value of the mean (all 2^n patterns)."""
    n = x.size
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    null = (signs * x).mean(axis=1)
    return float(np.mean(np.abs(null) >= abs(x.mean()) - 1e-15))


def cluster_boot(x: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return x[rng.integers(0, x.size, size=(N_BOOT, x.size))].mean(axis=1)


def contrast(df: pd.DataFrame, a: str, b: str) -> dict:
    d = cluster_diffs(df, a, b)
    cm = d.groupby(CLUSTER)["d"].mean()
    x = cm.to_numpy()
    bm = cluster_boot(x)
    n_pos, n_neg = int((x > 0).sum()), int((x < 0).sum())
    wil = stats.wilcoxon(x, method="exact").pvalue if np.any(x != 0) else 1.0
    sign = stats.binomtest(n_pos, n_pos + n_neg).pvalue if n_pos + n_neg else 1.0
    # unit-level reference (what the earlier analyses resampled), same resample count
    u = d["d"].to_numpy()
    ub = cluster_boot(u)
    return {"contrast": f"{a} - {b}", "a": a, "b": b, "n_units": int(u.size), "n_clusters": int(x.size),
            "seeds_per_cluster": sorted(d.groupby(CLUSTER).size().unique().tolist()),
            "mean_diff": float(u.mean()), "mean_of_cluster_means": float(x.mean()),
            "unit_ci_lo": float(np.quantile(ub, 0.025)), "unit_ci_hi": float(np.quantile(ub, 0.975)),
            "cluster_ci_lo": float(np.quantile(bm, 0.025)), "cluster_ci_hi": float(np.quantile(bm, 0.975)),
            "p_signflip_exact": sign_flip_p(x), "p_wilcoxon_exact": float(wil), "p_sign_exact": float(sign),
            "clusters_positive": n_pos, "clusters_negative": n_neg, "icc1_unit_diffs": icc1(d),
            "_boot": bm}


def family_table(df: pd.DataFrame, pairs: list[tuple[str, str]], family: str) -> pd.DataFrame:
    rows = [contrast(df, a, b) for a, b in pairs]
    adj = holm([r["p_signflip_exact"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_signflip_holm"] = float(p)
        r["family"] = family
        ci0 = r["cluster_ci_lo"] > 0 or r["cluster_ci_hi"] < 0
        r["cluster_ci_excludes_0"] = bool(ci0)
    return pd.DataFrame(rows)


def load_f1() -> pd.DataFrame:
    a = pd.read_csv(ROOT / AF / "per_run.csv")
    m = pd.read_csv(ROOT / RM / "per_run.csv")
    m = m[m.method == "matched"]
    df = pd.concat([a[UNIT + ["method", "acc_final"]], m[UNIT + ["method", "acc_final"]]], ignore_index=True)
    return df


def load_f2() -> pd.DataFrame:
    s = pd.read_csv(ROOT / P3 / "summary.csv")
    return s[s.method.isin(["ft", "uniform", "dfr"])][UNIT + ["method", "acc_final"]].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="write here instead of a new results/analysis_cluster run")
    args = ap.parse_args()
    f1, f2 = load_f1(), load_f2()
    t1 = family_table(f1, F1, "F1_controlled_12clusters")
    t2 = family_table(f2, F2, "F2_phase3_E4_15clusters")
    # cluster-level sensitivity version of the pre-registered PR non-inferiority readout
    ni = {}
    for m in ("uniform", "dfr"):
        r = t1[t1.contrast == f"{m} - pr"].iloc[0]
        ni[m] = {"p_noninferiority_cluster": float(np.mean(r["_boot"] <= MARGIN))}
    for m, p in zip(ni, holm([ni[m]["p_noninferiority_cluster"] for m in ni])):
        ni[m]["p_holm"] = float(p)
        r = t1[t1.contrast == f"{m} - pr"].iloc[0]
        ni[m]["cluster_ci95"] = [float(r["cluster_ci_lo"]), float(r["cluster_ci_hi"])]
        ni[m]["reading"] = ("supported" if p < 0.025 else "rejected" if r["cluster_ci_hi"] < MARGIN
                            else "inconclusive")
    # Friedman on cluster means (E4)
    cm2 = f2.groupby(CLUSTER + ["method"])["acc_final"].mean().unstack()[["ft", "uniform", "dfr"]]
    fr = stats.friedmanchisquare(*cm2.to_numpy().T)
    cm1 = f1.groupby(CLUSTER + ["method"])["acc_final"].mean().unstack()

    out = Path(args.out) if args.out else make_run_dir(
        "analysis_cluster", {"analysis_final": AF, "replay_matched": RM, "phase3": P3, "n_boot": N_BOOT,
                             "margin": MARGIN, "status": "post-hoc robustness (revision R4)"}, 0)
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.concat([t1, t2], ignore_index=True).drop(columns=["_boot"])
    tab.to_csv(out / "contrasts.csv", index=False)
    cm1.to_csv(out / "cluster_means_controlled.csv")
    cm2.to_csv(out / "cluster_means_e4.csv")
    summary = {"status": "POST-HOC robustness analysis requested in review; no pre-registered decision changes",
               "pr_noninferiority_cluster_sensitivity": ni,
               "e4_friedman_cluster_means": {"statistic": float(fr.statistic), "p": float(fr.pvalue),
                                             "n_blocks": int(len(cm2))},
               "pre_registered_pr_decision_unchanged": json.loads((ROOT / AF / "decision.json").read_text())["overall"],
               "matched_caveat": "matched replay ran on Kaggle, PR/uniform in the container (platform component)"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    cols = ["family", "contrast", "n_clusters", "mean_diff", "unit_ci_lo", "unit_ci_hi", "cluster_ci_lo",
            "cluster_ci_hi", "p_signflip_exact", "p_signflip_holm", "p_wilcoxon_exact", "clusters_negative",
            "icc1_unit_diffs"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab[cols].round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    if not args.out:
        finish_run(out, {"contrasts": len(tab)})
    print("results:", out)


if __name__ == "__main__":
    main()
