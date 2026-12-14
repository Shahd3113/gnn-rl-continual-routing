"""Collect every number the Phase 3 Word report and slides show into one JSON file.

The report generators (``build_docx.js``, ``build_pptx.js``) read only this file and the
figures it copies, so each number in the documents comes from a result file that a script wrote.

Usage::

    python docs/report/build/collect.py --analysis results/analysis_phase3/<run_id>
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]

SEQS = ["Q-S1", "Q-S2", "Q-S3", "Q-MIX", "Q-NAT-D", "Q-NAT-T"]
METHODS = ["ft", "uniform", "dfr"]
E1_METHODS = ["sage_ppo", "mlp_ppo", "sage_ppo_fdist", "mlp_ppo_fdist", "sage_imitation", "sage_imitation_fdist"]


def f(x, nd: int = 3):
    """Round a float for display; NaN/None become None."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, nd)


def two_level(path: Path) -> pd.DataFrame:
    """Read a CSV written from a groupby(...).agg(['mean', 'std'])."""
    head = pd.read_csv(path, nrows=2, header=None)
    n_idx = int(head.iloc[1].isna().sum())
    return pd.read_csv(path, header=[0, 1], index_col=list(range(n_idx)))


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", required=True)
    a = Path(ap.parse_args().analysis).resolve()
    rep = json.loads((a / "report.json").read_text())
    meta = json.loads((a / "meta.json").read_text())
    d: dict = {"analysis_run": rel(a), "git_commit": meta.get("git_commit"), "inputs": rep["inputs"]}

    # ---- setup facts from the continual config actually used
    cont_runs = [Path(p) for p in rep["inputs"]["continual_runs"]]
    ccfg = yaml.safe_load((cont_runs[0] / "config.yaml").read_text())
    cc = ccfg["continual"]
    d["setup"] = {
        "seeds": ccfg["seeds"], "methods": ccfg["methods"], "n_shifts": ccfg["n_shifts"],
        "stage_steps": cc["stage_steps"], "replay_share": cc["replay_fraction"], "memory_budget": cc["budget"],
        "scenarios_per_stage": cc["scenarios_per_stage"], "test_episodes": cc["test_episodes"],
        "dfr_lambda_d": cc["lam_d"], "dfr_lambda_f": cc["lam_f"], "dfr_tau": cc["tau"], "dfr_floor": cc["floor"],
        "num_envs": ccfg["ppo"]["num_envs"], "num_steps": ccfg["ppo"]["num_steps"],
        "sequences": {s['name']: s['families'] for s in ccfg['sequences']},
        "continual_config": {k: v for k, v in cc.items()},
    }
    summ = pd.concat([pd.read_csv(r / "summary.csv") for r in cont_runs])
    d["setup"]["n_runs"] = int(len(summ))
    d["setup"]["wall_hours"] = f(summ["wall_seconds"].sum() / 3600, 1)

    # ---- E0 (Phase 1 run)
    e0 = sorted(p for p in (ROOT / "results/e0_validation").iterdir() if p.name.endswith("seed0"))[-1]
    s0 = json.loads((e0 / "summary.json").read_text())
    sl = pd.read_csv(e0 / "single_link.csv")
    d["E0"] = {"run": rel(e0), "single_link_all_pass": s0["single_link_all_pass"],
               "single_link_max_rel_err": f(sl["rel_err_vs_md1"].max(), 4), "loads": sl["load"].tolist(),
               "min_delay_pearson": f(s0["network_min_delay_pearson"], 5),
               "max_mean_abs_rel_err": f(s0["network_max_mean_abs_rel_err"], 4),
               "determinism": s0["determinism_replay_identical"],
               "crn": s0["determinism_crn_same_scenarios_across_policies"],
               "external": s0["external_reference_simulator"]}

    # ---- pilot
    pil = sorted((ROOT / "results/continual").glob("*_pilot"))
    if pil:
        ps = pd.read_csv(pil[-1] / "summary.csv")
        d["pilot"] = {"run": rel(pil[-1]), "rows": [
            {"sequence": r.sequence, "family": r.family, "acc": f(r.acc_final), "forgetting": f(r.forgetting_mean),
             "zero_shot": f(r.zero_shot_mean), "learned": f(r.learned_mean)} for r in ps.itertuples()]}

    # ---- E1
    cell = pd.read_csv(a / "e1_absorption_by_cell.csv")
    ret = pd.read_csv(a / "e1_retained_by_cell.csv")
    ident = pd.read_csv(a / "e1_identity_p_norm.csv").set_index("method")
    e1 = {"cells": [], "identity": {}, "h1": []}
    for m in E1_METHODS:
        for s in ["S1", "S2", "S3"]:
            row = {"method": m, "shift": s}
            for b in ["small", "medium", "large"]:
                c = cell[(cell.method == m) & (cell["shift"] == s) & (cell.bin == b)]
                r = ret[(ret.method == m) & (ret["shift"] == s) & (ret.bin == b)]
                row[b] = f(c["mean"].iloc[0]) if len(c) else None
                row[b + "_ret"] = f(r["mean"].iloc[0]) if len(r) else None
            if any(row[b] is not None for b in ["small", "medium", "large"]):
                e1["cells"].append(row)
        if m in ident.index:
            e1["identity"][m] = {t: f(v) for t, v in ident.loc[m].items()}
    h1 = pd.read_csv(a / "e1_h1_gnn_minus_mlp.csv")
    for r in h1.itertuples():
        e1["h1"].append({"measure": r.measure, "shift": r.shift, "fdist": r.fdist, "n": int(r.n_units),
                         "gap": f(r.gap_mean), "lo": f(r.ci_low), "hi": f(r.ci_high), "p": r.wilcoxon_p,
                         "holm": r.holm_p, "excl0": bool(r.ci_low > 0 or r.ci_high < 0)})
    e1["verdict"] = rep["E1"].get("H1_rule_verdict")
    e1["shrinks"] = rep["E1"].get("H1_gap_shrinks_with_fdist")
    e1["run"] = rep["inputs"]["absorption_run"]
    e1["n_regimes"] = int(cell["count"].sum())
    d["E1"] = e1

    # ---- E2
    ft = two_level(a / "e2_ft_by_sequence.csv")
    e2 = {"ft": [], "by_bin": [], "M": {}, "h2": rep["E2"]}
    for s in SEQS:
        if s in ft.index:
            r = ft.loc[s]
            e2["ft"].append({"sequence": s, **{k: f(r[(k, "mean")]) for k in
                                                ["forgetting_mean", "forgetting_base", "acc_final", "zero_shot_mean",
                                                 "learned_mean", "absorption_mean", "adapt_steps_mean"]},
                             "forgetting_sd": f(r[("forgetting_mean", "std")])})
    fam = two_level(a / "e2_ft_by_sequence_family.csv")
    e2["ft_family"] = [{"sequence": i[0], "family": i[1], "forgetting": f(r[("forgetting_mean", "mean")]),
                        "forgetting_sd": f(r[("forgetting_mean", "std")]), "acc": f(r[("acc_final", "mean")]),
                        "zero_shot": f(r[("zero_shot_mean", "mean")])} for i, r in fam.iterrows()]
    bb = pd.read_csv(a / "e2_forgetting_by_bin.csv")
    e2["by_bin"] = [{"sequence": r.sequence, "bin": r.bin, "mean": f(r.mean), "sd": f(r.std), "n": int(r.count)}
                    for r in bb.itertuples()]
    mm = two_level(a / "e2_sequence_M.csv")
    e2["M"] = {s: {"from_base": f(mm.loc[s][("M_from_base", "mean")]), "from_prev": f(mm.loc[s][("M_from_prev", "mean")])}
               for s in SEQS if s in mm.index}
    post = a / "e2_h2_posthoc.csv"
    e2["posthoc"] = ([{"a": r.a, "b": r.b, "diff": f(r.mean_diff), "lo": f(r.ci_low), "hi": f(r.ci_high),
                       "p": r.wilcoxon_p, "holm": r.holm_p} for r in pd.read_csv(post).itertuples()]
                     if post.exists() else [])
    d["E2"] = e2

    # ---- E4
    bys = two_level(a / "e4_methods_by_sequence.csv")
    cols = ["acc_final", "forgetting_mean", "forgetting_base", "bwt", "learned_mean", "adapt_steps_mean"]
    d["E4"] = {"by_seq": [{"sequence": i[0], "method": i[1], **{k: f(r[(k, "mean")]) for k in cols},
                           "acc_sd": f(r[("acc_final", "std")]), "forgetting_sd": f(r[("forgetting_mean", "std")])}
                          for i, r in bys.iterrows()]}
    ov = two_level(a / "e4_methods_overall.csv")
    d["E4"]["overall"] = [{"method": m, **{k: f(ov.loc[m][(k, "mean")]) for k in cols + ["wall_seconds"]}}
                          for m in METHODS if m in ov.index]
    pc = pd.read_csv(a / "e4_paired_comparisons.csv")
    d["E4"]["paired"] = [{"metric": r.metric, "a": r.a, "b": r.b, "n": int(r.n_units), "diff": f(r.mean_diff, 4),
                          "lo": f(r.ci_low, 4), "hi": f(r.ci_high, 4), "p": r.wilcoxon_p, "holm": r.holm_p,
                          "excl0": bool(r.ci_low > 0 or r.ci_high < 0)} for r in pc.itertuples()]
    d["gate_A"] = rep["gate_A"]

    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for p in a.glob("fig_*.png"):
        shutil.copy(p, figs / p.name)
    (Path(__file__).parent / "report_data.json").write_text(json.dumps(d, indent=1, default=str))
    print("wrote", Path(__file__).parent / "report_data.json")


if __name__ == "__main__":
    main()
