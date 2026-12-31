"""E5 analysis: does FEW predict y_G / y_F before adapting, and does it beat its baselines? (§9 E5, Gate B)

Usage::

    python scripts/analyze_fews_e5.py --events results/fews_events/<run> \
        [--reliability results/fews_reliability/<run>] [--smoke]

Writes ``results/fews_e5/<run_id>/``: ``scores.csv`` (protocol × feature set × model × label),
``h5_comparisons.csv`` (paired bootstrap), ``tier_comparison.csv``, ``decisions.csv`` (oracle-action
accuracy over the (λ_F, λ_c) grid), ``shap.csv`` / ``shap_groups.csv``, ``oof/*.csv``, ``gate_b.json``,
figures, and ``meta.json``. Every number comes from the event run given; nothing is filled in.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from few.early_warning import predictor as P  # noqa: E402
from few.utils.runlog import finish_run, make_run_dir  # noqa: E402

PRIMARY_ACTION = "adapt"
PROTOCOLS = ["loto", "lotype", "temporal", "history"]
H5_PAIRS = [("zero_shot+grad+rep", "zero_shot"), ("descriptors+grad+rep", "descriptors"),
            ("few_zero_update", "zero_shot"), ("few_zero_update", "descriptors"),
            ("few_zero_update", "M_only"), ("few_probe", "few_zero_update")]
LAM_F = [0.0, 0.5, 1.0, 2.0]
LAM_C = [0.0, 0.01, 0.05, 0.1]


def load(events_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (pd.read_csv(events_dir / "events.csv"), pd.read_csv(events_dir / "features.csv"),
            pd.read_csv(events_dir / "labels.csv"))


def reliability_of(rel_dir: Path | None) -> dict:
    """{(action, label): row} from a reliability run, if given."""
    if rel_dir is None:
        return {}
    df = pd.read_csv(rel_dir / "reliability.csv")
    return {(r["action"], r["label"]): r.to_dict() for _, r in df.iterrows()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--reliability", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true", help="few bootstraps, ridge only")
    args = ap.parse_args()
    n_boot = 100 if args.smoke else args.n_boot
    models = ["ridge"] if args.smoke else ["ridge", "lgbm"]
    t0 = time.time()

    events_dir = args.events if args.events.is_absolute() else ROOT / args.events
    cfg = {"events_run": str(args.events), "reliability_run": str(args.reliability), "seed": args.seed,
           "n_boot": n_boot, "models": models, "protocols": PROTOCOLS, "primary_action": PRIMARY_ACTION,
           "lam_F": LAM_F, "lam_c": LAM_C, **({"variant": "smoke"} if args.smoke else {})}
    out = make_run_dir("fews_e5", cfg, args.seed)
    (out / "oof").mkdir()
    events, features, labels = load(events_dir)
    rel = reliability_of(args.reliability)

    all_scores, h5, tiers, decisions = [], [], [], []
    oof_store: dict = {}
    datasets = {}
    for action in sorted(labels["action"].unique()):
        df = P.build_dataset(events, features, labels, action)
        datasets[action] = df
        sets = P.feature_sets(df)
        sets["mean"] = ["h"]
        protos = PROTOCOLS if action == PRIMARY_ACTION else ["loto"]
        print(f"{action}: {len(df)} rows, {df['family'].nunique()} families, protocols {protos}")
        for label in P.LABELS:
            sc, oofs = P.run_e5(df, label, protos, models, sets, args.seed, n_boot)
            sc.insert(0, "action", action)
            all_scores.append(sc)
            for (proto, sname, model), oof in oofs.items():
                oof_store[(action, label, proto, sname, model)] = oof
                oof.assign(**{k: df.loc[oof["row"], k].values for k in P.KEY}).to_csv(
                    out / "oof" / f"{action}_{label}_{proto}_{sname.replace('+', '-')}_{model}.csv", index=False)
            for proto in protos:
                for model in models:
                    for a, b in H5_PAIRS:
                        ka, kb = (action, label, proto, a, model), (action, label, proto, b, model)
                        if ka in oof_store and kb in oof_store:
                            r = P.paired_bootstrap(oof_store[ka], oof_store[kb], n_boot, args.seed)
                            row = {"action": action, "label": label, "protocol": proto, "model": model,
                                   "a": a, "b": b, **r}
                            (tiers if (a, b) == ("few_probe", "few_zero_update") else h5).append(row)
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(out / "scores.csv", index=False)
    h5 = pd.DataFrame(h5)
    if len(h5):
        # Holm over the H5 family (per action × protocol × model × label set)
        h5["p_holm"] = np.nan
        for _, g in h5.groupby(["action", "protocol", "model"]):
            ps = g["p_one_sided"].to_numpy()
            order = np.argsort(ps)
            adj = np.minimum(1, np.maximum.accumulate((len(ps) - np.arange(len(ps))) * ps[order]))
            h5.loc[g.index[order], "p_holm"] = adj
    h5.to_csv(out / "h5_comparisons.csv", index=False)
    pd.DataFrame(tiers).to_csv(out / "tier_comparison.csv", index=False)

    # ---------------- decisions: needs both actions on the same (event, h)
    if {"adapt", "retrain"} <= set(datasets):
        c_ref = float(datasets["retrain"]["c"].max())
        for model in models:
            for sname in ["few_zero_update", "zero_shot", "descriptors", "mean"]:
                parts = []
                for action in ["adapt", "retrain"]:
                    df = datasets[action]
                    m = df.copy()
                    for label, col in (("y_G", "pred_G"), ("y_F", "pred_F")):
                        key = (action, label, "loto", sname, "mean" if sname == "mean" else model)
                        if key not in oof_store:
                            break
                        o = oof_store[key].set_index("row")["pred"]
                        m[col] = o.reindex(range(len(m))).values
                    else:
                        parts.append(m.assign(action=action).dropna(subset=["pred_G", "pred_F"]))
                if len(parts) < 2:
                    continue
                tab = pd.concat(parts)
                common = tab.groupby(P.KEY)["action"].nunique()
                tab = tab.set_index(P.KEY).loc[common[common == 2].index].reset_index()
                for lf, lc in P.iter_grid(LAM_F, LAM_C):
                    r = P.action_choice(tab, lf, lc, c_ref)
                    decisions.append({"model": model, "feature_set": sname, "lam_F": lf, "lam_c": lc, **r})
    dec = pd.DataFrame(decisions)
    dec.to_csv(out / "decisions.csv", index=False)

    # ---------------- SHAP (descriptive) on the primary action, zero-update tier
    shap_rows = []
    if PRIMARY_ACTION in datasets and not args.smoke:
        df = datasets[PRIMARY_ACTION]
        cols = [c for c in P.feature_sets(df)["few_zero_update"] if df[c].notna().any()]
        for label in P.LABELS:
            shap_rows.append(P.shap_importance(df, cols, label, args.seed).assign(label=label))
    shap_df = pd.concat(shap_rows, ignore_index=True) if shap_rows else pd.DataFrame()
    shap_df.to_csv(out / "shap.csv", index=False)
    if len(shap_df):
        shap_df.groupby(["label", "group"])["mean_abs_shap"].sum().reset_index().to_csv(
            out / "shap_groups.csv", index=False)

    # ---------------- Gate B (§14.2): H4 on the primary action, LOTO, best FEW model vs threshold
    gate = {"primary_action": PRIMARY_ACTION, "protocol": "loto", "labels": {}}
    s = scores[(scores["action"] == PRIMARY_ACTION) & (scores["protocol"] == "loto")]
    for label in P.LABELS:
        few = s[(s["label"] == label) & (s["feature_set"] == "few_zero_update")]
        if few.empty:
            continue
        best = few.loc[few["spearman"].idxmax()]
        base = s[(s["label"] == label) & s["feature_set"].isin(["zero_shot", "descriptors", "M_only", "mean"])]
        rr = rel.get((PRIMARY_ACTION, label), {})
        thr = rr.get("h4_threshold", np.nan)
        gate["labels"][label] = {
            "few_model": best["model"], "few_spearman": best["spearman"],
            "few_ci": [best["spearman_lo"], best["spearman_hi"]],
            "best_baseline": None if base.empty else base.loc[base["spearman"].idxmax(), "feature_set"],
            "best_baseline_spearman": None if base.empty else float(base["spearman"].max()),
            "rho_rel": rr.get("rho_rel"), "ceiling": rr.get("ceiling_one_group"), "h4_threshold": thr,
            "h4_met": bool(np.isfinite(thr) and best["spearman"] >= thr) if rr else None}
    (out / "gate_b.json").write_text(json.dumps(gate, indent=1, default=float))

    # ---------------- figures
    for label in P.LABELS:
        sub = scores[(scores["action"] == PRIMARY_ACTION) & (scores["label"] == label)]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 3.6))
        piv = sub.pivot_table(index="feature_set", columns="protocol", values="spearman", aggfunc="max")
        piv.plot.barh(ax=ax, width=0.8)
        thr = gate["labels"].get(label, {}).get("h4_threshold")
        if thr is not None and np.isfinite(thr):
            ax.axvline(thr, color="k", ls="--", lw=1, label="H4 threshold")
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlabel(f"Spearman ({label}, {PRIMARY_ACTION}; best model per set)")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / f"fig_e5_{label}.png", dpi=130)
        plt.close(fig)

    finish_run(out, {"seconds": round(time.time() - t0, 1)})
    print(json.dumps(gate, indent=1, default=float))
    print(f"results: {out}")


if __name__ == "__main__":
    main()
