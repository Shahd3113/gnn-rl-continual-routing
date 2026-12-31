"""Phase 4: label reliability of the FEW labels (proposal §7.1, §12 pilot) and the stop rule.

Reads ``labels.csv`` of a ``run_fews_events.py`` run that used two disjoint seed groups and
writes ``results/fews_reliability/<run_id>/``: ``reliability.csv`` (ρ_rel per action × label
with bootstrap CI, Spearman–Brown value, ceiling, H4 threshold, stop rule), ``all_splits.csv``,
``icc.csv``, ``report.json`` and a scatter figure (group A vs group B means).

Usage:
    python scripts/analyze_fews_reliability.py --events results/fews_events/<pilot_run>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from few.early_warning.reliability import (STOP_RULE, all_splits_reliability, group_means, icc_mean_reliability,  # noqa: E402
                                           split_reliability)
from few.utils.runlog import finish_run, make_run_dir  # noqa: E402

LABELS = ("y_G", "y_F")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, type=Path, help="run directory of run_fews_events.py")
    ap.add_argument("--group-a", nargs="*", type=int, default=None, help="seeds of group A (default: first half)")
    args = ap.parse_args()
    ecfg = yaml.safe_load((args.events / "config.yaml").read_text())
    labels = pd.read_csv(args.events / "labels.csv")
    seeds = sorted(int(s) for s in ecfg["seeds"])
    ga = args.group_a or seeds[: len(seeds) // 2]
    gb = [s for s in seeds if s not in ga]
    cfg = {"events_run": str(args.events), "group_a": ga, "group_b": gb, "stop_rule": STOP_RULE,
           "variant": ecfg.get("variant")}
    run = make_run_dir("fews_reliability", {**cfg, **({"variant": ecfg["variant"]} if ecfg.get("variant") else {})}, 0)
    rows, splits, iccs = [], [], []
    for action, d in labels.groupby("action"):
        for lab in LABELS:
            rows.append({"action": action, "label": lab, **split_reliability(d, ga, gb, lab)})
            splits.append({"action": action, "label": lab, **all_splits_reliability(d, seeds, lab)})
            iccs.append({"action": action, "label": lab, **icc_mean_reliability(d, lab, k=len(ga))})
    rel = pd.DataFrame(rows)
    rel.to_csv(run / "reliability.csv", index=False)
    pd.DataFrame(splits).to_csv(run / "all_splits.csv", index=False)
    pd.DataFrame(iccs).to_csv(run / "icc.csv", index=False)
    stop = rel[rel["stop_rule_triggered"]][["action", "label", "rho_rel"]].to_dict("records")
    rep = {"config": cfg, "n_label_rows": int(len(labels)), "reliability": rel.to_dict("records"),
           "stop_rule": {"threshold": STOP_RULE, "triggered_for": stop,
                         "verdict": ("labels reliable enough for every action and label" if not stop else
                                     "stop rule triggered for some labels: increase seeds or action length (§7.1)")}}
    (run / "report.json").write_text(json.dumps(rep, indent=1, default=str))

    acts = sorted(labels["action"].unique())
    fig, axes = plt.subplots(len(LABELS), len(acts), figsize=(3.6 * len(acts), 3.4 * len(LABELS)), squeeze=False)
    for i, lab in enumerate(LABELS):
        for j, act in enumerate(acts):
            d = labels[labels.action == act]
            a, b = group_means(d, ga, lab), group_means(d, gb, lab)
            ax = axes[i, j]
            ax.scatter(a.values, b.loc[a.index].values, s=18, color="#257de0")
            lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
            ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8)
            r = rel[(rel.action == act) & (rel.label == lab)].iloc[0]
            ax.set_title(f"{lab}, {act}: ρ_rel = {r.rho_rel:.2f}", fontsize=10)
            ax.set_xlabel(f"mean over seeds {ga}")
            ax.set_ylabel(f"mean over seeds {gb}")
    fig.tight_layout()
    fig.savefig(run / "fig_label_reliability.png", dpi=150)
    finish_run(run)
    print(rel.round(3).to_string(index=False))
    print(rep["stop_rule"]["verdict"])
    print("results:", run)


if __name__ == "__main__":
    main()
