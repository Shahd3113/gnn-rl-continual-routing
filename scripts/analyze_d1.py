"""D1 analysis (proposal v4 addendum §2–§6 with amendment A1): freeze on calibration topologies, then
a single evaluation on the test topologies.

``freeze`` (step P4): reads the calibration-topology event run, runs the label checks of §3.3
(stop rules), computes the scores (primary: frozen zero-shot score; secondary: hurdle fitted on the
Phase 4 design data), the topology-level and event-level conformal risk control thresholds at
eps = 0.20 and 0.10, the supporting leave-one-topology-out comparison for D1-H4', and writes
``frozen.json`` (+ the fitted models). Commit that directory before any test-topology run.

``test`` (step P5): reads the test-topology event run and a frozen directory, and evaluates D1-H1,
D1-H4' (primary, Holm) and D1-H2, D1-H3 (secondary, Holm) exactly once.

Usage::

    python scripts/analyze_d1.py freeze --cal results/d1_events/<run> --design results/fews_events/<run>
    python scripts/analyze_d1.py test --test results/d1_events/<run> --frozen results/d1_freeze/<run>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_d1_feasibility import choose_C, lgbm_classifier, logistic  # noqa: E402
from few.early_warning import d1  # noqa: E402
from few.early_warning import predictor as P  # noqa: E402
from few.utils.runlog import finish_run, make_run_dir  # noqa: E402

EPS_PRIMARY, EPS_SECONDARY = 0.20, 0.10
LAM_C = [0.0, 0.01, 0.05, 0.1]          # v3 grid (λ_F = 0 for D1-H3)
REL_STOP, MIN_TOPOS_WITH_2 = 0.4, 5     # addendum §3.3
SCORES = ["s_zero_shot", "s_hurdle", "s_hurdle_lgbm"]
RESULTS_ROOT: Path | None = None        # tests write elsewhere


def run_dir(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p


def load_adapt(events_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seed-mean adapt dataset (with b) and the per-seed adapt labels."""
    ev, fe, la = (pd.read_csv(events_dir / f) for f in ("events.csv", "features.csv", "labels.csv"))
    df = P.build_dataset(ev, fe, la, "adapt")
    df["b"] = d1.beneficial(df["y_G"])
    return df, la[la["action"] == "adapt"]


def reference() -> np.ndarray:
    return pd.read_csv(ROOT / "configs" / "d1" / "zero_shot_score_reference.csv")["one_minus_p_zs"].to_numpy()


def hurdle_cols(design: pd.DataFrame, target: pd.DataFrame | None = None) -> list[str]:
    cols = [c for c in P.feature_sets(design)["few_zero_update"] if design[c].notna().any()]
    return [c for c in cols if target is None or c in target.columns]


def fit_models(design: pd.DataFrame, cols: list[str], seed: int = 0) -> dict:
    """Addendum §4: hurdle (logistic, C by leave-one-family-out log-loss), LGBM hurdle, and the Part B
    zero-shot ridge predictor of y_G (for D1-H3). All on design data only."""
    C, inner = choose_C(design, cols)
    zs_cols = P.feature_sets(design)["zero_shot"]
    return {"cols": cols, "C": C, "inner_C": inner,
            "hurdle": logistic(C).fit(design[cols], design["b"]),
            "hurdle_lgbm": lgbm_classifier(seed).fit(design[cols], design["b"]),
            "zs_cols": zs_cols, "partB_ridge": P.make_model("ridge").fit(design[zs_cols], design["y_G"])}


def add_scores(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    df = df.copy()
    df["s_zero_shot"] = d1.zero_shot_score(df["b_zs_p_norm"].to_numpy(), reference())
    X = df.reindex(columns=models["cols"])
    df["s_hurdle"] = models["hurdle"].predict_proba(X)[:, 1]
    df["s_hurdle_lgbm"] = models["hurdle_lgbm"].predict_proba(X)[:, 1]
    df["pred_G_partB"] = models["partB_ridge"].predict(df.reindex(columns=models["zs_cols"]))
    return df


def label_checks(df: pd.DataFrame, la: pd.DataFrame) -> dict:
    """§3.3: split-seed reliability of g (first seed vs mean of the others) and beneficial counts."""
    seeds = sorted(la["seed"].unique())
    a = la[la["seed"] == seeds[0]].set_index(P.KEY)["y_G"]
    b = la[la["seed"].isin(seeds[1:])].groupby(P.KEY)["y_G"].mean()
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    rho = float(spearmanr(j["a"], j["b"])[0]) if len(j) > 2 else float("nan")
    per = df.groupby("family")["b"].sum()
    n2 = int((per >= 2).sum())
    stop_rel = not rho >= REL_STOP
    stop_sparse = n2 < MIN_TOPOS_WITH_2
    return {"seeds": [int(s) for s in seeds], "rho_rel_g": rho, "n_pairs": int(len(j)),
            "beneficial_per_topology": {k: int(v) for k, v in per.items()},
            "topologies_with_2plus": n2, "stop_reliability": stop_rel, "stop_sparse": stop_sparse,
            "stop": bool(stop_rel or stop_sparse)}


def thresholds(df: pd.DataFrame) -> dict:
    out = {}
    for eps in (EPS_PRIMARY, EPS_SECONDARY):
        for s in SCORES:
            out[f"topology|{s}|{eps}"] = d1.crc_threshold(df, s, eps)
            out[f"event|{s}|{eps}"] = d1.crc_threshold_events(df, s, eps)
    return out


def loto_h4(df: pd.DataFrame, eps: float = EPS_PRIMARY) -> pd.DataFrame:
    """Supporting D1-H4' analysis: each calibration topology held out, both rules calibrated on the rest."""
    rows = []
    for t in sorted(df["family"].unique()):
        cal, held = df[df["family"] != t], df[df["family"] == t]
        for level, fn in (("topology", d1.crc_threshold), ("event", d1.crc_threshold_events)):
            tau = fn(cal, "s_zero_shot", eps)
            r = d1.per_topology_table(held, "s_zero_shot", tau, eps).iloc[0].to_dict()
            rows.append({"held_out": t, "level": level, "tau": tau, **r})
    return pd.DataFrame(rows)


def wilcoxon_greater(x: np.ndarray) -> float:
    """One-sided Wilcoxon signed-rank p for median(x) > 0; 1.0 if every difference is zero."""
    x = np.asarray(x, dtype=float)
    if np.allclose(x, 0):
        return 1.0
    return float(wilcoxon(x, alternative="greater", zero_method="wilcox").pvalue)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- freeze
def cmd_freeze(args) -> None:
    t0 = time.time()
    cal_dir, design_dir = run_dir(args.cal), run_dir(args.design)
    out = make_run_dir("d1_freeze", {"cal_run": str(args.cal), "design_run": str(args.design), "delta": d1.DELTA,
                                     "eps": [EPS_PRIMARY, EPS_SECONDARY], "preregistration":
                                     "docs/proposal_v4_addendum_D1.md (+A1, A2)"}, 0,
                       results_root=RESULTS_ROOT)
    cal, la = load_adapt(cal_dir)
    checks = label_checks(cal, la)
    (out / "label_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    if checks["stop"]:
        finish_run(out, {"stopped": True})
        print("STOP RULE (addendum §3.3): no thresholds frozen; report back.")
        return
    design, _ = load_adapt(design_dir)
    models = fit_models(design, hurdle_cols(design, cal))
    cal = add_scores(cal, models)
    th = thresholds(cal)
    loto = loto_h4(cal)
    cal.to_csv(out / "calibration_scores.csv", index=False)
    loto.to_csv(out / "loto_h4_supporting.csv", index=False)
    with open(out / "models.pkl", "wb") as f:
        pickle.dump(models, f)
    frozen = {"thresholds": th, "C": models["C"], "hurdle_cols": models["cols"], "zs_cols": models["zs_cols"],
              "models_sha256": sha256(out / "models.pkl"),
              "reference_sha256": sha256(ROOT / "configs" / "d1" / "zero_shot_score_reference.csv"),
              "n_calibration_topologies": int(cal["family"].nunique()), "n_calibration_events": int(len(cal)),
              "c_ref": 100352, "c_adapt": 20480}
    (out / "frozen.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps(th, indent=1))
    finish_run(out, {"seconds": round(time.time() - t0, 1)})
    print("frozen:", out, "-> commit this directory before any test-topology run")


# ---------------------------------------------------------------------- test
def regret_table(df: pd.DataFrame, tau: float, c_adapt: float, c_ref: float) -> pd.DataFrame:
    """Per topology and λ_c: mean regret (true utility, λ_F = 0) of the D1 rule and the Part B rule."""
    rows = []
    for lc in LAM_C:
        u = df["y_G"].to_numpy() - lc * c_adapt / c_ref           # utility of adapting; keep = 0
        oracle = np.maximum(u, 0.0)
        d1_adapt = df["s_zero_shot"].to_numpy() > tau
        pb_adapt = (df["pred_G_partB"].to_numpy() - lc * c_adapt / c_ref) > 0
        tab = pd.DataFrame({"family": df["family"], "r_d1": oracle - np.where(d1_adapt, u, 0.0),
                            "r_partB": oracle - np.where(pb_adapt, u, 0.0)})
        g = tab.groupby("family").mean().reset_index()
        g["lam_c"] = lc
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def cmd_test(args) -> None:
    t0 = time.time()
    fz_dir = run_dir(args.frozen)
    frozen = json.loads((fz_dir / "frozen.json").read_text())
    if sha256(fz_dir / "models.pkl") != frozen["models_sha256"]:
        raise RuntimeError("models.pkl does not match frozen.json")
    if sha256(ROOT / "configs" / "d1" / "zero_shot_score_reference.csv") != frozen["reference_sha256"]:
        raise RuntimeError("zero-shot reference changed since the freeze")
    with open(fz_dir / "models.pkl", "rb") as f:
        models = pickle.load(f)
    out = make_run_dir("d1_test", {"test_run": str(args.test), "frozen": str(args.frozen)}, 0,
                       results_root=RESULTS_ROOT)
    test, la = load_adapt(run_dir(args.test))
    checks = label_checks(test, la)
    test = add_scores(test, models)
    th = frozen["thresholds"]
    res: dict = {"label_checks": checks}
    tabs = {}
    for eps in (EPS_PRIMARY, EPS_SECONDARY):
        for level in ("topology", "event"):
            for s in SCORES:
                tau = th[f"{level}|{s}|{eps}"]
                t = d1.per_topology_table(test, s, tau, eps)
                t.insert(0, "rule", f"{level}|{s}|{eps}")
                tabs[(level, s, eps)] = t
    pd.concat(tabs.values(), ignore_index=True).to_csv(out / "per_topology.csv", index=False)
    test.to_csv(out / "test_scores.csv", index=False)

    for eps, tag in ((EPS_PRIMARY, "primary"), (EPS_SECONDARY, "secondary_eps0.10")):
        zt, ze = tabs[("topology", "s_zero_shot", eps)], tabs[("event", "s_zero_shot", eps)]
        h1 = d1.h1_validity(zt["miss_rate"].to_numpy(), eps)
        ex = ze.set_index("family")["excess_risk"] - zt.set_index("family")["excess_risk"]
        h4 = {"mean_excess_event": float(ze["excess_risk"].mean()), "mean_excess_topology": float(zt["excess_risk"].mean()),
              "n_violations_event": int((ze["miss_rate"] > eps).sum()),
              "n_violations_topology": int((zt["miss_rate"] > eps).sum()), "p": wilcoxon_greater(ex.to_numpy())}
        ht = tabs[("topology", "s_hurdle", eps)]
        cov = ht.set_index("family")["coverage"] - zt.set_index("family")["coverage"]
        h2 = {"mean_coverage_hurdle": float(ht["coverage"].mean()), "mean_coverage_zero_shot": float(zt["coverage"].mean()),
              "mean_diff": float(cov.mean()), "p": wilcoxon_greater(cov.to_numpy())}
        res[tag] = {"eps": eps, "H1": h1, "H4prime": h4, "H2": h2}
    rg = regret_table(test, th[f"topology|s_zero_shot|{EPS_PRIMARY}"], frozen["c_adapt"], frozen["c_ref"])
    rg.to_csv(out / "regret.csv", index=False)
    h3 = {}
    for lc, g in rg.groupby("lam_c"):
        h3[str(lc)] = {"mean_regret_d1": float(g["r_d1"].mean()), "mean_regret_partB": float(g["r_partB"].mean()),
                       "p": wilcoxon_greater((g["r_partB"] - g["r_d1"]).to_numpy())}
    res["primary"]["H3"] = h3
    pr = res["primary"]
    prim = d1.holm({"H1_fail": pr["H1"]["p_fail"], "H4prime": pr["H4prime"]["p"]})
    sec = d1.holm({"H2": pr["H2"]["p"], **{f"H3_lam{k}": v["p"] for k, v in h3.items()}})
    res["holm_primary"], res["holm_secondary"] = prim, sec
    res["decisions"] = {
        "H1_holds": not (prim["H1_fail"] < 0.05 or pr["H1"]["failed"]),
        "H4prime_holds": prim["H4prime"] < 0.05,
        "H2_holds": sec["H2"] < 0.05 and pr["H2"]["mean_diff"] >= 0.10,
        "H3_holds_by_lam_c": {k: sec[f"H3_lam{k}"] < 0.05 for k in h3}}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    finish_run(out, {"seconds": round(time.time() - t0, 1)})
    print("results:", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--cal", required=True, type=Path)
    f.add_argument("--design", type=Path, default=Path("results/fews_events/20261217T230931Z_seed0"))
    t = sub.add_parser("test")
    t.add_argument("--test", required=True, type=Path)
    t.add_argument("--frozen", required=True, type=Path)
    args = ap.parse_args()
    (cmd_freeze if args.cmd == "freeze" else cmd_test)(args)


if __name__ == "__main__":
    main()
