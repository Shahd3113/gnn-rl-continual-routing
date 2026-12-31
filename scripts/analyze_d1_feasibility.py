"""D1 step P2: early feasibility check on the Phase 4 design data (exploratory, proposal v4 addendum §7).

Question: on held-out topology families, does the D1-hurdle score (L2 logistic regression on the
``few_zero_update`` features + h) separate beneficial adaptations (g > delta) better than the
zero-shot score (1 - rank-normalised zero-shot P_norm)?

Pre-registered go/no-go: the hurdle AUC must exceed the zero-shot AUC by >= 0.03 in at least 2 of
the 3 held-out families; otherwise report back before any new compute.

Usage::

    python scripts/analyze_d1_feasibility.py --events results/fews_events/<run>

Writes ``results/d1_feasibility/<run_id>/``: ``auc.csv`` (per family, score, with bootstrap CI),
``oof_scores.csv``, ``risk_coverage.csv``, ``inner_C.csv``, ``go_no_go.json``, a figure and
``meta.json``. These data are design data, so every result here is exploratory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from few.early_warning import d1  # noqa: E402
from few.early_warning import predictor as P  # noqa: E402
from few.utils.runlog import finish_run, make_run_dir  # noqa: E402

C_GRID = [0.01, 0.1, 1.0, 10.0]
GO_MARGIN = 0.03
GO_MIN_FAMILIES = 2


def logistic(C: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000))


def lgbm_classifier(seed: int):
    import lightgbm as lgb
    # Same fixed hyper-parameters as the Phase 4 regressor (predictor.make_model): no tuning.
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=5,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=seed, n_jobs=1, verbose=-1, deterministic=True, force_col_wise=True)


def choose_C(train: pd.DataFrame, cols: list[str]) -> tuple[float, list[dict]]:
    """Leave-one-family-out log-loss over the training families only (addendum §4)."""
    rows = []
    fams = sorted(train["family"].unique())
    for C in C_GRID:
        losses = []
        for f in fams:
            tr, va = train[train["family"] != f], train[train["family"] == f]
            if tr["b"].nunique() < 2:
                continue
            m = logistic(C).fit(tr[cols], tr["b"])
            losses.append(log_loss(va["b"], m.predict_proba(va[cols])[:, 1], labels=[0, 1]))
        rows.append({"C": C, "inner_logloss": float(np.mean(losses)) if losses else np.nan})
    best = min(rows, key=lambda r: (np.inf if np.isnan(r["inner_logloss"]) else r["inner_logloss"]))
    return best["C"], rows


def auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_auc_diff(y, s1, s2, n_boot: int, rng) -> tuple[float, float, float]:
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    d = roc_auc_score(y, s1) - roc_auc_score(y, s2)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    return float(d), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()
    events_dir = args.events if args.events.is_absolute() else ROOT / args.events
    cfg = {"events_run": str(args.events), "seed": args.seed, "n_boot": args.n_boot, "delta": d1.DELTA,
           "action": "adapt", "feature_set": "few_zero_update (+h)", "C_grid": C_GRID,
           "go_margin": GO_MARGIN, "go_min_families": GO_MIN_FAMILIES, "status": "exploratory (design data)",
           "preregistration": "docs/proposal_v4_addendum_D1.md §7 P2"}
    out = make_run_dir("d1_feasibility", cfg, args.seed)
    rng = np.random.default_rng(args.seed)

    events = pd.read_csv(events_dir / "events.csv")
    features = pd.read_csv(events_dir / "features.csv")
    labels = pd.read_csv(events_dir / "labels.csv")
    df = P.build_dataset(events, features, labels, "adapt")
    df["b"] = d1.beneficial(df["y_G"])
    cols = P.feature_sets(df)["few_zero_update"]
    cols = [c for c in cols if df[c].notna().any()]

    oof, inner = [], []
    for fam in sorted(df["family"].unique()):
        tr, te = df[df["family"] != fam], df[df["family"] == fam].copy()
        C, rows = choose_C(tr, cols)
        inner += [{"held_out": fam, **r, "chosen": r["C"] == C} for r in rows]
        te["s_hurdle"] = logistic(C).fit(tr[cols], tr["b"]).predict_proba(te[cols])[:, 1]
        te["s_hurdle_lgbm"] = lgbm_classifier(args.seed).fit(tr[cols], tr["b"]).predict_proba(te[cols])[:, 1]
        te["s_zero_shot"] = 1.0 - d1.rank_normalise(te["b_zs_p_norm"].to_numpy())
        te["C"] = C
        oof.append(te[["family", "event_id", "h", "shift_type", "y_G", "b", "b_zs_p_norm", "C",
                       "s_hurdle", "s_hurdle_lgbm", "s_zero_shot"]])
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(out / "oof_scores.csv", index=False)
    pd.DataFrame(inner).to_csv(out / "inner_C.csv", index=False)

    auc_rows, diff_rows, rc = [], [], []
    scopes = [(f, oof[oof["family"] == f]) for f in sorted(oof["family"].unique())] + [("pooled", oof)]
    for scope, d in scopes:
        y = d["b"].to_numpy()
        for s in ["s_hurdle", "s_hurdle_lgbm", "s_zero_shot"]:
            a, lo, hi = auc_ci(y, d[s].to_numpy(), args.n_boot, rng)
            auc_rows.append({"scope": scope, "score": s, "n": len(d), "n_beneficial": int(y.sum()),
                             "auc": a, "lo": lo, "hi": hi})
            if scope != "pooled":
                cur = d1.risk_coverage_curve(y, d[s].to_numpy())
                cur.insert(0, "score", s)
                cur.insert(0, "family", scope)
                rc.append(cur)
        for s in ["s_hurdle", "s_hurdle_lgbm"]:
            dd, lo, hi = paired_auc_diff(y, d[s].to_numpy(), d["s_zero_shot"].to_numpy(), args.n_boot, rng)
            diff_rows.append({"scope": scope, "score": s, "minus": "s_zero_shot", "diff": dd, "lo": lo, "hi": hi})
    auc = pd.DataFrame(auc_rows)
    diffs = pd.DataFrame(diff_rows)
    auc.to_csv(out / "auc.csv", index=False)
    diffs.to_csv(out / "auc_diff.csv", index=False)
    rcdf = pd.concat(rc, ignore_index=True)
    rcdf.to_csv(out / "risk_coverage.csv", index=False)

    # Pre-registered go/no-go uses the primary (logistic) hurdle score.
    prim = diffs[(diffs["score"] == "s_hurdle") & (diffs["scope"] != "pooled")]
    n_pass = int((prim["diff"] >= GO_MARGIN).sum())
    go = {"rule": f"hurdle AUC - zero-shot AUC >= {GO_MARGIN} in >= {GO_MIN_FAMILIES} of 3 held-out families",
          "per_family_diff": dict(zip(prim["scope"], prim["diff"].round(4))),
          "families_passing": n_pass, "go": bool(n_pass >= GO_MIN_FAMILIES),
          "status": "exploratory (design data)"}
    (out / "go_no_go.json").write_text(json.dumps(go, indent=2))

    fams = sorted(rcdf["family"].unique())
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.6), sharey=True)
    names = {"s_hurdle": "hurdle (logistic)", "s_hurdle_lgbm": "hurdle (LGBM)", "s_zero_shot": "zero-shot"}
    for ax, f in zip(np.atleast_1d(axes), fams):
        for s, ls in [("s_hurdle", "-"), ("s_hurdle_lgbm", ":"), ("s_zero_shot", "--")]:
            c = rcdf[(rcdf["family"] == f) & (rcdf["score"] == s)]
            ax.plot(c["miss_rate"], c["coverage"], ls, label=names[s])
        ax.axvline(d1.EPS, color="grey", lw=0.8)
        ax.set_title(f"held out: {f}")
        ax.set_xlabel("miss rate of beneficial adaptations")
    np.atleast_1d(axes)[0].set_ylabel("coverage (share kept)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("D1 P2 (exploratory, design data): event-level risk-coverage")
    fig.tight_layout()
    fig.savefig(out / "fig_risk_coverage.png", dpi=150)

    print(auc.round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print(json.dumps(go, indent=2))
    finish_run(out, {"seconds": round(time.time() - t0, 1)})
    print("results:", out)


if __name__ == "__main__":
    main()
