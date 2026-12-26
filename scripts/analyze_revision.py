"""Revision analysis (R1, R3, R5, R6): pools the Kaggle batch outputs and applies the readouts fixed in
docs/research/REVISION_PROTOCOL.md. Trains nothing; reads run directories only.

Every revision run directory (results/continual/<id>_<variant>/) found under --runs is read; a variant may be
split over several batch directories. Each job gives one row per (variant, sequence, family, seed, arm):
  acc_final   mean P_norm over all regimes after the last stage (A[:, K]);
  stage0      P_norm of the stage-0 policy on R_0 before any continual update (A[0, 0]), the single-regime score;
  stage0_lat  the latency component of that score (p_norm_latency_paired), for R1;
  forgetting_mean, env_steps, wall_seconds.
Every contrast uses the cluster-level procedure of scripts/analyze_cluster_level.py (cluster = sequence x family:
cluster bootstrap 95% CI, exact sign-flip p, Holm within the item's family; for R1 across its three metrics, as the protocol states), and the unit-level
bootstrap CI for reference. Wording follows the rule of the protocol: "higher" / "lower" only if the cluster CI excludes 0 AND the
Holm-adjusted sign-flip p < 0.05; otherwise "no clear difference". Contrasts against container runs (Phase 3, PR)
carry the platform caveat and are labelled "cross-platform".

    python scripts/analyze_revision.py --runs <dir with the pooled run directories> [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from few.utils.runlog import ROOT, finish_run, make_run_dir
from few.utils.stats import holm

import analyze_cluster_level as acl

P3 = ROOT / "results/continual/20261214T144744Z_seed0"
PR = ROOT / "results/continual/20261220T185718Z_seed0_pr"
RM = ROOT / "results/analysis_replay_matched/20261221T074702Z_seed0/per_run.csv"
UNIT = ["sequence", "family", "seed"]
# (item, a, b, cross_platform) with names "<variant>:<arm>" or "p3:<method>", "pr:pr", "matched:uniform"
CONTRASTS = {
    "R1": [("rev_reward_latency:uniform", "rev_arch_sage:uniform", False)],
    "R3": [("rev_chain:uniform", "rev_chain:ft", False), ("rev_chain:dfr", "rev_chain:ft", False),
           ("rev_chain:dfr", "rev_chain:uniform", False), ("rev_chain:pr", "rev_chain:uniform", False),
           ("rev_chain:pr", "rev_chain:dfr", False)],
    "R5": [("rev_pr_factorial:pr_keep_reservoir", "rev_pr_factorial:pr_reservoir", False),   # re-init, bounded memory
           ("rev_pr_factorial:pr_keep_reservoir", "rev_pr_factorial:pr_keep", False),        # memory, no re-init
           ("rev_pr_factorial:pr_keep", "pr:pr", True),                                      # re-init, full memory
           ("rev_pr_factorial:pr_reservoir", "pr:pr", True),                                 # memory, with re-init
           ("rev_pr_factorial:uniform_unbounded", "p3:uniform", True),                       # memory, for replay
           ("rev_pr_factorial:pr_keep_reservoir", "matched:uniform", False)],                # schedule/mixture
    "R6a": [("rev_arch_gat:uniform", "rev_arch_sage:uniform", False),
            ("rev_arch_mlp:uniform", "rev_arch_sage:uniform", False)],
    "R6b": [("rev_dfr_ablation:dfr_drift", "rev_dfr_ablation:dfr_flat", False),
            ("rev_dfr_ablation:dfr_forget", "rev_dfr_ablation:dfr_flat", False),
            ("rev_dfr_ablation:dfr_drift", "rev_dfr_ablation:dfr_forget", False),
            ("rev_dfr_ablation:dfr_flat", "p3:uniform", True)],
}
METRIC = {"R1": ["acc_final", "stage0", "stage0_lat"], "R6a": ["acc_final", "stage0"]}
# Holm family: per (item, metric) by default; R1 is ONE family across its three readouts (REVISION_PROTOCOL.md, R1).
HOLM_ACROSS_METRICS = {"R1"}


def row_of(d: Path, variant: str) -> dict:
    meta = json.loads((d / "summary.json").read_text())
    r = meta["row"]
    a = pd.read_csv(d / "A.csv")
    A = a.pivot(index="regime", columns="stage", values="p_norm_combined").to_numpy()
    s0 = a[(a.regime == 0) & (a.stage == 0)].iloc[0]
    K = A.shape[1] - 1
    return {"variant": variant, "arm": r["method"], "method": f"{variant}:{r['method']}", "sequence": r["sequence"],
            "family": r["family"], "seed": int(r["seed"]), "acc_final": float(A[:, K].mean()),
            "stage0": float(s0["p_norm_combined"]), "stage0_lat": float(s0["p_norm_latency_paired"]),
            "forgetting_mean": r["forgetting_mean"], "env_steps": r.get("env_steps_total", np.nan),
            "wall_seconds": r["wall_seconds"]}


def collect_runs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, seqs = [], []
    for cfgp in sorted(root.rglob("config.yaml")):
        d = cfgp.parent
        if not (d / "runs").is_dir():
            continue
        cfg = yaml.safe_load(cfgp.read_text()) or {}
        v = str(cfg.get("variant", ""))
        if not v.startswith("rev_") or v == "rev_smoke":
            continue
        for s in sorted((d / "runs").rglob("summary.json")):
            rows.append(row_of(s.parent, v))
        for f in sorted((d / "sequences").rglob("sequence.json")) if (d / "sequences").is_dir() else []:
            seqs.append({"variant": v, "run": d.name, "sequence": f.parent.parent.name, "family": f.parent.name,
                         "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["variant", "arm"] + UNIT)
    return df, pd.DataFrame(seqs)


def references() -> pd.DataFrame:
    rows = []
    for root, tag, methods in ((P3, "p3", ("ft", "uniform", "dfr")), (PR, "pr", ("pr",))):
        for s in sorted((root / "runs").rglob("summary.json")):
            m = s.parent.parent.name
            if m in methods and s.parent.parent.parent.parent.name.startswith("Q-") and \
                    s.parent.parent.parent.parent.name in ("Q-S1", "Q-S2", "Q-S3", "Q-MIX") and \
                    int(s.parent.name[4:]) in (0, 1, 2):
                r = row_of(s.parent, tag)
                rows.append(r)
    m = pd.read_csv(RM)
    m = m[m.method == "matched"]
    for _, r in m.iterrows():
        rows.append({"variant": "matched", "arm": "uniform", "method": "matched:uniform", "sequence": r.sequence,
                     "family": r.family, "seed": int(r.seed), "acc_final": r.acc_final})
    return pd.DataFrame(rows)


def word(r: dict) -> str:
    if (r["cluster_ci_lo"] > 0 or r["cluster_ci_hi"] < 0) and r["p_signflip_holm"] < 0.05:
        return "higher" if r["mean_diff"] > 0 else "lower"
    return "no clear difference"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="directory holding the pooled revision run directories")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rev, seqs = collect_runs(Path(args.runs))
    ref = references()
    df = pd.concat([rev, ref], ignore_index=True)
    out = Path(args.out) if args.out else make_run_dir("analysis_revision", {"runs": args.runs}, 0)
    out.mkdir(parents=True, exist_ok=True)
    rev.to_csv(out / "per_run.csv", index=False)
    seqs.to_csv(out / "sequence_hashes.csv", index=False)
    checks = {"jobs": int(len(rev)), "per_variant_arm": rev.groupby(["variant", "arm"]).size().to_dict() if len(rev)
              else {}, "sequence_hash_conflicts": int(seqs.groupby(["variant", "sequence", "family"]).sha256.nunique()
                                                      .gt(1).sum()) if len(seqs) else 0}
    checks["per_variant_arm"] = {f"{k[0]}:{k[1]}": int(v) for k, v in checks["per_variant_arm"].items()}
    results = []
    for item, pairs in CONTRASTS.items():
        item_rows = []
        for metric in METRIC.get(item, ["acc_final"]):
            fam_rows = []
            for a, b, cross in pairs:
                sub = df[df.method.isin([a, b])].dropna(subset=[metric])
                if sub.method.nunique() < 2:
                    continue
                if (df.method == a).sum() == 0 or (df.method == b).sum() == 0:
                    continue
                # select the metric first: renaming it to "acc_final" next to the real acc_final column would
                # duplicate that column name (failed for the "stage0" / "stage0_lat" metrics of R1 and R6a)
                x = sub[UNIT + ["method", metric]].rename(columns={metric: "acc_final"})
                r = acl.contrast(x, a, b)
                r.pop("_boot")
                fam_rows.append({**r, "item": item, "metric": metric, "cross_platform": cross})
            if item not in HOLM_ACROSS_METRICS:
                for r, p in zip(fam_rows, holm([r["p_signflip_exact"] for r in fam_rows]) if fam_rows else []):
                    r["p_signflip_holm"] = float(p)
                    r["reading"] = word(r)
            item_rows += fam_rows
        if item in HOLM_ACROSS_METRICS:
            for r, p in zip(item_rows, holm([r["p_signflip_exact"] for r in item_rows]) if item_rows else []):
                r["p_signflip_holm"] = float(p)
                r["reading"] = word(r)
        results += item_rows
    tab = pd.DataFrame(results)
    tab.to_csv(out / "contrasts.csv", index=False)
    if len(rev):
        rev.groupby(["variant", "arm"])[["acc_final", "stage0", "forgetting_mean", "wall_seconds"]].agg(
            ["mean", "std", "count"]).to_csv(out / "by_arm.csv")
    # R3 manipulation check: does the distance from R_0 grow along the cumulative sequences?
    mc = {}
    mags = []
    for f in Path(args.runs).rglob("sequence_magnitudes.csv"):
        m = pd.read_csv(f)
        mags.append(m[m.sequence.str.startswith("Q-CUM")])
    m = pd.concat(mags) if mags else pd.DataFrame()
    if len(m):      # only Q-CUM rows count: the other variants' sequence_magnitudes.csv files give an empty frame
        m = m.drop_duplicates(subset=["sequence", "family", "stage"])
        rho = pd.Series({k: g.stage.corr(g.M_from_base, method="spearman")
                         for k, g in m.groupby(["sequence", "family"])}, dtype=float)
        mc = {"sequences": int(len(rho)), "positive_spearman": int((rho > 0).sum()),
              "mean_M_from_base_stage1": float(m[m.stage == 1].M_from_base.mean()),
              "mean_M_from_base_last": float(m[m.stage == m.stage.max()].M_from_base.mean()),
              "passed": bool(len(rho) and (rho > 0).sum() >= 8 and m[m.stage == m.stage.max()].M_from_base.mean()
                             > m[m.stage == 1].M_from_base.mean())}
        m.to_csv(out / "r3_magnitudes.csv", index=False)
    summary = {"checks": checks, "r3_manipulation_check": mc,
               "readings": [{k: r[k] for k in ("item", "metric", "contrast", "mean_diff", "cluster_ci_lo",
                                               "cluster_ci_hi", "p_signflip_holm", "reading", "cross_platform")}
                            for r in results],
               "status": "EXPLORATORY revision analyses (REVISION_PROTOCOL.md); pre-registered earlier decisions unchanged"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if len(tab):
        print(tab[["item", "metric", "contrast", "n_clusters", "mean_diff", "cluster_ci_lo", "cluster_ci_hi",
                   "p_signflip_holm", "reading", "cross_platform"]].round(4).to_string(index=False))
    print(json.dumps({"checks": checks, "r3_manipulation_check": mc}, indent=1))
    if not args.out:
        finish_run(out, {"jobs": int(len(rev))})
    print("results:", out)


if __name__ == "__main__":
    main()
