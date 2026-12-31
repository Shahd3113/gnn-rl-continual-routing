"""EXPLORATORY extension: periodic retraining (PR) on the 3 natural sequences, against the Phase 3 methods.

Protocol (fixed before any run): docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md. This analysis is
descriptive. It makes no confirmatory decision, and it does not change or re-test the pre-registered
controlled-sequence comparison (scripts/analyze_final.py, results/analysis_final/20261220T210115Z_seed0).

Units: (sequence, family, seed) for Q-NAT-D/abilene, Q-NAT-D/geant, Q-NAT-T/as733s577 and seeds 0-2,
which gives 9 units. Each unit is paired across no adaptation (frozen), FT, uniform, DFR (Phase 3 run) and
PR (new run).

Pairing is enforced in two ways. Before the run, every reused input (stage-0 checkpoints, regimes,
references, baseline files) is checked by SHA256 (scripts/locate_natural_pr_inputs.py). After the run,
the stage-0 column of PR's accuracy matrix is compared with FT's. It is identical on the same software;
on other software the measured difference is reported, and above PAIR_TOL (0.02) the script stops.

Outputs in results/analysis_natural_pr/<run_id>/:
  per_run.csv                    one row per unit x method (same metrics as analyze_final.py)
  by_sequence.csv                mean, sd, min, max over seeds per sequence x family x method
  contrasts.csv                  paired differences m - PR per sequence (per seed, mean, sign count) and pooled
                                 over the 9 units (bootstrap 95% CI, 2,000 resamples, seed 0; descriptive)
  overhead.csv                   env steps, wall seconds, stored scenarios per method
  comparison_with_controlled.csv the controlled (confirmatory) table next to the natural (exploratory) table
  summary.json                   the pre-specified descriptive readouts (protocol §5)
  fig_natural_pr.png             final ACC per method, one panel per natural sequence

Usage:
    python scripts/analyze_natural_pr.py --pr results/continual/<pr_natural run>
    python scripts/analyze_natural_pr.py --pr results/continual/<pr_natural_smoke run> --allow-incomplete
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_final import COLOR, INK, INK2, GRID, LABEL, a_matrix, acc_time  # same definitions, reused unchanged
import matplotlib.pyplot as plt  # noqa: E402  (backend set to Agg by analyze_final)

from few.utils.runlog import ROOT, finish_run, make_run_dir  # noqa: E402

PHASE3 = "results/continual/20261214T144744Z_seed0"
CONTROLLED_ANALYSIS = "results/analysis_final/20261220T210115Z_seed0"
NATURAL = {"Q-NAT-D": ["abilene", "geant"], "Q-NAT-T": ["as733s577"]}
SEEDS = [0, 1, 2]
METHODS = ["frozen", "ft", "uniform", "dfr", "pr"]
MARGIN = 0.02          # the controlled comparison's margin, used here only as a descriptive yardstick
N_BOOT = 2000


def collect(root: Path, method: str, seeds: list[int]) -> tuple[list[dict], dict]:
    """Rows per unit for one method; also the stage-0 column of each unit (for the pairing check)."""
    rows, col0 = [], {}
    for seq, fams in NATURAL.items():
        for fam in fams:
            for s in seeds:
                d = root / "runs" / seq / fam / method / f"seed{s}"
                if not (d / "summary.json").exists():
                    continue
                meta = json.loads((d / "summary.json").read_text())
                r, cfg = meta["row"], meta["config"]
                A = a_matrix(d)
                K = A.shape[1] - 1
                col0[(seq, fam, s)] = A[:, 0]
                if method == "pr":
                    steps, stored = r["env_steps_total"], r["stored_scenarios"]
                else:   # every Phase 3 stage trains stage_steps (checked in the final phase)
                    steps = K * int(cfg["stage_steps"])
                    stored = 0 if method == "ft" else int(cfg["budget"])
                base = dict(sequence=seq, family=fam, seed=s)
                rows.append({**base, "method": method, "acc_final": float(A[:, K].mean()), "acc_time": acc_time(A),
                             "forgetting_mean": r["forgetting_mean"], "zero_shot_mean": r["zero_shot_mean"],
                             "learned_mean": r["learned_mean"], "env_steps": steps,
                             "wall_seconds": r["wall_seconds"], "stored": stored})
                if method == "ft":   # no adaptation = stage-0 column, never updated
                    F = np.tile(A[:, :1], (1, K + 1))
                    rows.append({**base, "method": "frozen", "acc_final": float(A[:, 0].mean()), "acc_time": acc_time(F),
                                 "forgetting_mean": 0.0, "zero_shot_mean": float(np.mean(A[1:, 0])),
                                 "learned_mean": float("nan"), "env_steps": 0, "wall_seconds": float("nan"),
                                 "stored": 0})
    return rows, col0


PAIR_TOL = 0.02   # largest allowed |PR - FT| in any stage-0 entry (fixed before any run; protocol §4 amendment)


def check_pairing(col0_ft: dict, col0_pr: dict) -> dict:
    """Stage-0 column of every PR unit vs its Phase 3 FT unit (same stage-0 policy, regimes, test seeds).

    Same software: the columns are identical. Different software (e.g. Kaggle's PyTorch build): the same
    checkpoint can be evaluated with tiny floating-point differences that occasionally flip a greedy action.
    The input identity itself is guaranteed by SHA256 before the run (scripts/locate_natural_pr_inputs.py);
    here the size of the numerical drift is measured and reported. A difference above PAIR_TOL in any entry
    means the units are not comparable, and the analysis stops."""
    bad, diffs = [], []
    for k, v in col0_pr.items():
        if k not in col0_ft:
            bad.append(f"{k}: no Phase 3 FT run")
            continue
        if v.shape != col0_ft[k].shape:
            bad.append(f"{k}: different number of regimes")
            continue
        d = float(np.max(np.abs(v - col0_ft[k])))
        diffs.append(d)
        if d > PAIR_TOL:
            bad.append(f"{k}: stage-0 column differs from FT by up to {d:.4f} (> {PAIR_TOL}): "
                       "not the same stage-0 policy / references")
    if bad:
        raise SystemExit("PAIRING CHECK FAILED:\n  " + "\n  ".join(bad))
    return {"n_units": len(col0_pr), "stage0_max_abs_diff": max(diffs) if diffs else 0.0,
            "units_identical": int(sum(d == 0.0 for d in diffs)), "tolerance": PAIR_TOL}


def boot_ci(d: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def analyse(pr_run: Path, phase3: Path, controlled: Path | None, allow_incomplete: bool,
            results_root: Path | None = None) -> Path:
    pr_rows, col0_pr = collect(pr_run, "pr", SEEDS)
    if not pr_rows:
        raise SystemExit(f"no PR runs on the natural sequences under {pr_run}/runs")
    seeds = sorted({r["seed"] for r in pr_rows})
    p3 = []
    col0_ft = {}
    for m in ("ft", "uniform", "dfr"):
        rows, c0 = collect(phase3, m, seeds)
        p3 += rows
        if m == "ft":
            col0_ft = c0
    pairing = check_pairing(col0_ft, col0_pr)
    n_units = pairing["n_units"]
    expected = sum(len(f) for f in NATURAL.values()) * len(SEEDS)
    complete = n_units == expected
    if not complete and not allow_incomplete:
        raise SystemExit(f"{n_units}/{expected} PR units found; pass --allow-incomplete for a partial/smoke run")
    keys = ["sequence", "family", "seed"]
    df = pd.DataFrame(p3 + pr_rows)
    df = df.merge(df[df.method == "pr"][keys], on=keys)          # only units with a PR run
    pr_cfg = json.loads(next((pr_run / "runs").rglob("pr/seed*/summary.json")).read_text())["config"]
    run = make_run_dir("analysis_natural_pr", {"pr_run": str(pr_run), "phase3_run": str(phase3),
                                               "controlled_analysis": str(controlled) if controlled else None,
                                               "exploratory": True, "n_boot": N_BOOT,
                                               "pr_steps": pr_cfg.get("pr_steps"),
                                               "variant": "smoke" if not complete else None},
                       0, results_root=results_root)
    df.to_csv(run / "per_run.csv", index=False)

    metrics = ["acc_final", "acc_time", "forgetting_mean", "zero_shot_mean", "learned_mean"]
    by = df.groupby(["sequence", "family", "method"])[metrics].agg(["mean", "std", "min", "max"])
    by.to_csv(run / "by_sequence.csv")

    wide = df.pivot_table(index=keys, columns="method", values="acc_final")
    con = []
    for (seq, fam), w in wide.groupby(level=["sequence", "family"]):
        for m in ("ft", "uniform", "dfr", "frozen"):
            d = (w[m] - w["pr"]).to_numpy()
            con.append({"sequence": seq, "family": fam, "contrast": f"{m} - pr", "n": d.size,
                        "per_seed": " ".join(f"{x:+.4f}" for x in d), "mean": float(d.mean()),
                        "n_negative": int((d < 0).sum()), "n_positive": int((d > 0).sum()),
                        "ci95_lo": np.nan, "ci95_hi": np.nan})
    for m in ("ft", "uniform", "dfr", "frozen"):
        d = (wide[m] - wide["pr"]).to_numpy()
        lo, hi = boot_ci(d)
        con.append({"sequence": "ALL natural", "family": "pooled", "contrast": f"{m} - pr", "n": d.size,
                    "per_seed": "", "mean": float(d.mean()), "n_negative": int((d < 0).sum()),
                    "n_positive": int((d > 0).sum()), "ci95_lo": lo, "ci95_hi": hi})
    con = pd.DataFrame(con)
    con.to_csv(run / "contrasts.csv", index=False)

    over = df.groupby("method")[["env_steps", "wall_seconds", "stored"]].mean().reindex(METHODS)
    over.to_csv(run / "overhead.csv")

    nat = df.groupby("method")[["acc_final", "acc_time", "forgetting_mean", "env_steps", "stored"]].mean() \
        .reindex(METHODS).reset_index()
    nat.insert(0, "sequences", "natural (exploratory, n=%d)" % n_units)
    tabs = [nat]
    if controlled and (controlled / "methods.csv").exists():
        c = pd.read_csv(controlled / "methods.csv")
        c = c[["method", "acc_final", "acc_time", "forgetting_mean", "env_steps", "stored"]]
        c.insert(0, "sequences", "controlled (confirmatory, n=%d)" % int(pd.read_csv(controlled / "methods.csv").n.iloc[0]))
        tabs.insert(0, c)
    pd.concat(tabs).to_csv(run / "comparison_with_controlled.csv", index=False)

    # pre-specified descriptive readouts (protocol §5)
    ctrl_dec = json.loads((controlled / "decision.json").read_text()) if controlled and \
        (controlled / "decision.json").exists() else None
    per_seq = con[con.family != "pooled"]
    readout = {}
    for m in ("uniform", "dfr"):
        rows = per_seq[per_seq.contrast == f"{m} - pr"]
        pooled = con[(con.family == "pooled") & (con.contrast == f"{m} - pr")].iloc[0]
        ctrl_sign = np.sign(ctrl_dec["contrasts"][m]["mean_diff"]) if ctrl_dec else None
        readout[m] = {
            "per_sequence_mean_diff": {f"{r.sequence}/{r.family}": r["mean"] for _, r in rows.iterrows()},
            "sequences_where_replay_below_pr": int((rows["mean"] < 0).sum()),
            "sequences_total": int(len(rows)),
            "sign_agrees_with_controlled": None if ctrl_sign is None else
            {f"{r.sequence}/{r.family}": bool(np.sign(r["mean"]) == ctrl_sign) for _, r in rows.iterrows()},
            "pooled_mean_diff": float(pooled["mean"]), "pooled_ci95": [pooled.ci95_lo, pooled.ci95_hi],
            "pooled_mean_within_margin": bool(abs(pooled["mean"]) < MARGIN),
        }
    summary = {
        "exploratory": True,
        "note": "Descriptive extension (protocol: docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md). No hypothesis "
                "test; it does not change the pre-registered controlled-sequence decision.",
        "complete": complete, "n_units": n_units, "seeds": seeds, "pairing_check": "passed", "pairing": pairing,
        "controlled_decision": ctrl_dec["overall"] if ctrl_dec else None,
        "replay_minus_pr": readout,
        "compute_ratio_pr_over_replay": float(over.loc["pr", "env_steps"] / over.loc["uniform", "env_steps"]),
        "memory_ratio_pr_over_replay": float(over.loc["pr", "stored"] / over.loc["uniform", "stored"]),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=1))

    # figure: one panel per natural sequence; dots = seeds, bar = mean
    panels = [(seq, fam) for seq, fams in NATURAL.items() for fam in fams]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 3.4), dpi=200, sharey=False)
    for ax, (seq, fam) in zip(np.atleast_1d(axes), panels):
        sub = df[(df.sequence == seq) & (df.family == fam)]
        for i, m in enumerate(METHODS):
            v = sub[sub.method == m].acc_final.to_numpy()
            if v.size == 0:
                continue
            ax.scatter(np.full(v.size, i), v, s=18, color=COLOR[m], edgecolor="white", linewidth=1, zorder=3)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color=COLOR[m], lw=2.5, zorder=2)
        ax.set_xticks(range(len(METHODS)), ["No adapt.", "FT", "Uniform", "DFR", "PR"], fontsize=7, color=INK2)
        ax.set_title(f"{seq} / {fam}", fontsize=8, color=INK, loc="left")
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Final mean P_norm, all 6 regimes", fontsize=8, color=INK2)
    fig.suptitle(f"Exploratory: natural sequences, dots = seeds, bar = mean (n = {n_units} paired units)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(run / "fig_natural_pr.png")
    plt.close(fig)
    finish_run(run, {"n_units": n_units, "complete": complete})
    print(con.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1))
    print("results:", run)
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", required=True, help="the pr_natural run directory")
    ap.add_argument("--phase3", default=PHASE3)
    ap.add_argument("--controlled", default=CONTROLLED_ANALYSIS, help="committed controlled-sequence analysis")
    ap.add_argument("--allow-incomplete", action="store_true", help="accept fewer than 9 units (smoke / partial)")
    args = ap.parse_args()
    ctrl = ROOT / args.controlled if args.controlled else None
    analyse(ROOT / args.pr, ROOT / args.phase3, ctrl, args.allow_incomplete)


if __name__ == "__main__":
    main()
