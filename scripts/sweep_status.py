"""Report which jobs of a continual sweep are finished and which are still pending.

A job is one (sequence, family, method, seed) of ``scripts/run_continual.py``. It is finished
when ``<run>/runs/<sequence>/<family>/<method>/seed<seed>/summary.json`` exists; that is the
same test ``run_continual.py --resume`` uses to skip a job, so a pending job here is exactly
a job a resume would run. The script only reads files; it never changes the run.

Usage:
    python scripts/sweep_status.py results/continual/<run_id>
    python scripts/sweep_status.py results/continual/<run_id> --csv status.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def sweep_status(run: Path) -> pd.DataFrame:
    """One row per expected job, with ``done`` and, for finished jobs, its headline metrics."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    rows = []
    for spec in cfg["sequences"]:
        for fam in spec["families"]:
            for method in cfg["methods"]:
                for seed in cfg["seeds"]:
                    p = run / "runs" / spec["name"] / fam / method / f"seed{seed}" / "summary.json"
                    row = {"sequence": spec["name"], "family": fam, "method": method, "seed": int(seed),
                           "done": p.exists()}
                    if p.exists():
                        r = json.loads(p.read_text())["row"]
                        row.update(acc_final=r.get("acc_final"), forgetting_mean=r.get("forgetting_mean"),
                                   wall_seconds=r.get("wall_seconds"))
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="continual run directory")
    ap.add_argument("--csv", type=Path, default=None, help="also write the per-job table here")
    args = ap.parse_args()
    df = sweep_status(args.run)
    by = df.groupby(["sequence", "family"])["done"].agg(done="sum", total="size")
    print(by.to_string())
    n_done = int(df["done"].sum())
    has_summary = (args.run / "summary.csv").exists()
    state = ("sweep complete" if n_done == len(df) and has_summary
             else "all jobs done; run --resume once to write summary.csv" if n_done == len(df)
             else "sweep not complete")
    print(f"\n{n_done}/{len(df)} jobs finished; summary.csv {'present' if has_summary else 'absent'} ({state})")
    pending = df[~df["done"]]
    if len(pending):
        print("pending jobs:")
        print(pending[["sequence", "family", "method", "seed"]].to_string(index=False))
        print(f"\nresume with:  python scripts/run_continual.py --resume {args.run}")
    if args.csv:
        df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
