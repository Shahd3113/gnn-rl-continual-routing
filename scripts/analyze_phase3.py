"""Phase 3 analysis: E1 absorption (H1), E2 forgetting per shift type (H2), E4 method comparison.

Reads one ``results/absorption/<run>`` and one ``results/continual/<run>`` (latest
non-smoke runs by default) and writes tables, statistics and figures to
``results/analysis_phase3/<run_id>/``. Statistics follow proposal §11: mean ± sd, 95%
bootstrap CIs over independent units (topology × seed), Wilcoxon signed-rank tests,
a Friedman test across S1/S2/S3 with Holm-corrected post-hoc comparisons.

Usage:
    python scripts/analyze_phase3.py [--absorption DIR] [--continual DIR] [--smoke]
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from few.utils.runlog import ROOT, finish_run, make_run_dir  # noqa: E402
from few.utils.stats import bootstrap_ci, friedman, holm, paired_bootstrap_ci, wilcoxon_p  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (fixed order, never cycled).
C3 = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TYPE_COLOR = dict(zip(["S1", "S2", "S3"], C3))
METHOD_COLOR = dict(zip(["ft", "uniform", "dfr"], C3))
METHOD_LABEL = {"ft": "Fine-tuning", "uniform": "Uniform replay", "dfr": "DFR"}
BINS = ["small", "medium", "large"]


def latest(exp: str, smoke: bool) -> Path:
    runs = sorted(d for d in (ROOT / "results" / exp).iterdir()
                  if d.is_dir() and d.name.endswith("_smoke") == smoke and not d.name.endswith("_pilot")
                  and "pr" not in d.name.split("_")   # PR runs (_pr, _pr_natural): analyze_final / analyze_natural_pr
                  and "matched" not in d.name.split("_")   # _replay_matched: analyze_replay_matched
                  and (d / "meta.json").exists())
    return runs[-1]


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ci_str(x) -> str:
    lo, hi = bootstrap_ci(x)
    return f"{np.nanmean(x):.3f} [{lo:.3f}, {hi:.3f}]"


# ---------------------------------------------------------------------- E1
def analyse_e1(ab: pd.DataFrame, out: Path) -> dict:
    sh = ab[ab.regime != "identity"]
    cell = sh.groupby(["method", "shift", "bin"])["p_norm_combined"].agg(["mean", "std", "count"]).reset_index()
    sh.groupby(["method", "shift", "bin"])["retained"].agg(["mean", "std", "count"]).reset_index().to_csv(
        out / "e1_retained_by_cell.csv", index=False)
    cell.to_csv(out / "e1_absorption_by_cell.csv", index=False)
    by_topo = sh.groupby(["topology", "method", "shift"])["p_norm_combined"].mean().unstack("shift")
    by_topo.to_csv(out / "e1_absorption_by_topology.csv")
    ident = ab[ab.regime == "identity"].groupby(["topology", "method"])["p_norm_combined"].mean().unstack("topology")
    ident.to_csv(out / "e1_identity_p_norm.csv")

    # H1: GNN vs neighbour-MLP under S1, with and without F-dist. Unit = (topology, seed):
    # mean over that topology's S1 regimes, so units are independent training runs.
    # Two absorption measures: the zero-shot P_norm itself (the pre-registered H1 measure),
    # and the retained fraction = zero-shot P_norm / the same policy's P_norm on its own
    # unshifted regime, which separates "absorbs the shift" from "is a better policy anyway".
    rows = []
    for measure in ["p_norm_combined", "retained"]:
        unit = sh.groupby(["topology", "seed", "method", "shift"])[measure].mean().unstack("method")
        for stype in ["S1", "S2", "S3"]:
            u = unit.xs(stype, level="shift")
            for fd, (g, m) in {"off": ("sage_ppo", "mlp_ppo"), "on": ("sage_ppo_fdist", "mlp_ppo_fdist")}.items():
                if g not in u or m not in u:
                    continue
                d = u[g] - u[m]
                lo, hi = paired_bootstrap_ci(u[g], u[m])
                rows.append({"measure": measure, "shift": stype, "fdist": fd, "gnn": g, "mlp": m,
                             "n_units": int(d.notna().sum()), "gap_mean": float(d.mean()), "gap_sd": float(d.std()),
                             "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(u[g], u[m])})
    h1 = pd.DataFrame(rows)
    if len(h1):
        h1["holm_p"] = holm(h1["wilcoxon_p"])
    h1.to_csv(out / "e1_h1_gnn_minus_mlp.csv", index=False)
    s1 = (h1[(h1["shift"] == "S1") & (h1["measure"] == "p_norm_combined")].set_index("fdist")
          if len(h1) else pd.DataFrame())
    s1r = (h1[(h1["shift"] == "S1") & (h1["measure"] == "retained")].set_index("fdist")
           if len(h1) else pd.DataFrame())
    if not {"off", "on"} <= set(s1.index):
        return {"H1": "not computable: both encoders with and without F-dist are needed"}
    verdict = ("rejected (CI includes 0 with and without F-dist)"
               if all(s1.loc[f, "ci_low"] <= 0 <= s1.loc[f, "ci_high"] for f in ("off", "on")) else
               "not rejected by the pre-registered rule (CI excludes 0 in at least one condition)")
    gap_shrinks = bool(s1.loc["on", "gap_mean"] < s1.loc["off", "gap_mean"])

    # Figure: absorption vs magnitude bin per shift type, PPO methods.
    meths = [("sage_ppo", "GraphSAGE-PPO", "-"), ("mlp_ppo", "Neighbour-MLP-PPO", "--"),
             ("sage_ppo_fdist", "GraphSAGE-PPO + F-dist", "-"), ("mlp_ppo_fdist", "Neighbour-MLP-PPO + F-dist", "--")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, stype in zip(axes, ["S1", "S2", "S3"]):
        for i, (m, lab, ls) in enumerate(meths):
            c = cell[(cell.method == m) & (cell["shift"] == stype)].set_index("bin").reindex(BINS)
            col = C3[0] if m.startswith("sage") else C3[1]
            mk = "o" if "fdist" in m else "s"
            ax.plot(range(3), c["mean"], ls, color=col, lw=2, marker=mk, ms=6, mfc=col if "fdist" in m else "white",
                    label=lab)
        ax.set_xticks(range(3), BINS)
        ax.set_title(stype, fontsize=10, color=INK)
        ax.set_xlabel("magnitude bin (stale-routing M)", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("zero-shot P_norm (combined)", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig_e1_absorption.png", dpi=200)
    plt.close(fig)
    return {"H1_rule_verdict": verdict, "H1_gap_shrinks_with_fdist": gap_shrinks,
            "H1_S1": s1[["gap_mean", "ci_low", "ci_high", "wilcoxon_p", "holm_p"]].to_dict("index"),
            "H1_S1_retained": s1r[["gap_mean", "ci_low", "ci_high", "wilcoxon_p", "holm_p"]].to_dict("index")}


# ---------------------------------------------------------------------- E2 / E4
def load_continual(run: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summ = pd.read_csv(run / "summary.csv")
    a_rows, f_rows = [], []
    for p in sorted((run / "runs").glob("*/*/*/seed*/A.csv")):
        seqn, fam, meth, sd = p.parts[-5], p.parts[-4], p.parts[-3], int(p.parts[-2][4:])
        A = pd.read_csv(p).assign(sequence=seqn, family=fam, method=meth, seed=sd)
        a_rows.append(A)
        stages = json.loads((p.parent / "summary.json").read_text())["stages"]
        M = A.pivot(index="regime", columns="stage", values="p_norm_combined").to_numpy()
        K = M.shape[1] - 1
        for i in range(K):
            st = stages[i]
            f_rows.append({"sequence": seqn, "family": fam, "method": meth, "seed": sd, "regime": i,
                           "forgetting": float(np.max(M[i, i:K]) - M[i, K]), "bin": st.get("bin", "base"),
                           "M_calibration": st.get("M_calibration", np.nan)})
    return summ, pd.concat(a_rows), pd.DataFrame(f_rows)


def analyse_e2(summ: pd.DataFrame, A: pd.DataFrame, F: pd.DataFrame, mags: pd.DataFrame, out: Path) -> dict:
    ft = summ[summ.method == "ft"]
    tab = ft.groupby("sequence")[["forgetting_mean", "forgetting_base", "acc_final", "zero_shot_mean",
                                  "learned_mean", "absorption_mean", "adapt_steps_mean"]].agg(["mean", "std"])
    tab.to_csv(out / "e2_ft_by_sequence.csv")
    ft.groupby(["sequence", "family"])[["forgetting_mean", "acc_final", "zero_shot_mean"]].agg(["mean", "std"]).to_csv(
        out / "e2_ft_by_sequence_family.csv")
    # Forgetting per type within magnitude bins (per-regime forgetting, FT, controlled sequences).
    fb = F[(F.method == "ft") & F.sequence.isin(["Q-S1", "Q-S2", "Q-S3"]) & (F.regime > 0)]
    fb.groupby(["sequence", "bin"])["forgetting"].agg(["mean", "std", "count"]).to_csv(out / "e2_forgetting_by_bin.csv")
    mags.groupby("sequence")[["M_from_base", "M_from_prev"]].agg(["mean", "std"]).to_csv(out / "e2_sequence_M.csv")

    # H2: Friedman across S1/S2/S3 (FT), blocks = (family, seed).
    piv = ft[ft.sequence.isin(["Q-S1", "Q-S2", "Q-S3"])].pivot_table(index=["family", "seed"], columns="sequence",
                                                                     values="forgetting_mean")
    piv = piv.reindex(columns=["Q-S1", "Q-S2", "Q-S3"]).dropna()
    res = {"n_blocks": int(len(piv))}
    if len(piv) >= 3 and not np.allclose(piv.to_numpy(), piv.to_numpy()[:, :1]):
        fr = friedman(piv.to_numpy())
        res.update({"friedman_stat": fr["statistic"], "friedman_p": fr["p"], "mean_ranks": dict(zip(piv.columns, fr["mean_ranks"]))})
        pairs = list(combinations(piv.columns, 2))
        ps = [wilcoxon_p(piv[a], piv[b]) for a, b in pairs]
        post = pd.DataFrame([{"a": a, "b": b, "mean_diff": float((piv[a] - piv[b]).mean()),
                              "ci_low": paired_bootstrap_ci(piv[a], piv[b])[0],
                              "ci_high": paired_bootstrap_ci(piv[a], piv[b])[1], "wilcoxon_p": p}
                             for (a, b), p in zip(pairs, ps)])
        post["holm_p"] = holm(post["wilcoxon_p"])
        post.to_csv(out / "e2_h2_posthoc.csv", index=False)
    else:
        res["note"] = "Friedman test not computable (too few blocks or no variation)"
    res["forgetting_by_type"] = {c: ci_str(piv[c]) for c in piv.columns}
    pd.Series(res, dtype=object).to_json(out / "e2_h2_friedman.json", indent=1)

    # Figure: mean A heatmaps (FT), one per sequence, pooled over families and seeds.
    seqs = [s for s in ["Q-S1", "Q-S2", "Q-S3", "Q-MIX", "Q-NAT-D", "Q-NAT-T"] if s in set(A.sequence)]
    ncol = min(3, max(1, len(seqs)))
    nrow = int(np.ceil(len(seqs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol + 0.9, 2.9 * nrow), squeeze=False)
    for ax in axes.flat[len(seqs):]:
        ax.set_visible(False)
    for k, (ax, s) in enumerate(zip(axes.flat, seqs)):
        m = A[(A.method == "ft") & (A.sequence == s)].groupby(["regime", "stage"])["p_norm_combined"].mean().unstack()
        im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0.4, vmax=1.0)
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.78 else INK)
        ax.set_title(s, fontsize=9, color=INK)
        ax.set_xticks(range(m.shape[1]))
        ax.set_yticks(range(m.shape[0]))
        if k // ncol == nrow - 1 or k + ncol >= len(seqs):
            ax.set_xlabel("after stage j", fontsize=7, color=INK2)
        if k % ncol == 0:
            ax.set_ylabel("regime i", fontsize=7, color=INK2)
        ax.tick_params(labelsize=6, colors=INK2)
    fig.subplots_adjust(wspace=0.25, hspace=0.35)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="P_norm (FT)")
    fig.savefig(out / "fig_e2_A_heatmaps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure: forgetting per type (FT), per family, with seed points.
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fams = sorted(piv.index.get_level_values(0).unique())
    for k, s in enumerate(["Q-S1", "Q-S2", "Q-S3"] if len(piv) else []):
        for f_i, fam in enumerate(fams):
            v = piv.loc[fam, s]
            x = f_i + (k - 1) * 0.25
            ax.bar(x, v.mean(), width=0.22, color=TYPE_COLOR[s[2:]], label=s if f_i == 0 else None)
            ax.scatter(np.full(len(v), x), v, s=9, color=INK, zorder=3)
    ax.set_xticks(range(len(fams)), fams)
    ax.set_ylabel("mean forgetting (FT)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_e2_forgetting_by_type.png", dpi=200)
    plt.close(fig)
    return res


def analyse_e4(summ: pd.DataFrame, A: pd.DataFrame, out: Path) -> dict:
    cols = ["acc_final", "forgetting_mean", "forgetting_base", "bwt", "learned_mean", "adapt_steps_mean", "wall_seconds"]
    summ.groupby(["sequence", "method"])[cols].agg(["mean", "std"]).to_csv(out / "e4_methods_by_sequence.csv")
    overall = summ.groupby("method")[cols].agg(["mean", "std"])
    overall.to_csv(out / "e4_methods_overall.csv")
    # Paired comparisons; unit = (sequence, family, seed), every method ran on the same unit.
    piv = {m: summ.pivot_table(index=["sequence", "family", "seed"], columns="method", values=m)
           for m in ["acc_final", "forgetting_mean"]}
    rows = []
    for metric, p in piv.items():
        for a, b in [("uniform", "ft"), ("dfr", "ft"), ("dfr", "uniform")]:
            if a in p and b in p:
                lo, hi = paired_bootstrap_ci(p[a], p[b])
                rows.append({"metric": metric, "a": a, "b": b, "n_units": int((p[a] - p[b]).notna().sum()),
                             "mean_diff": float((p[a] - p[b]).mean()), "ci_low": lo, "ci_high": hi,
                             "wilcoxon_p": wilcoxon_p(p[a], p[b])})
    comp = pd.DataFrame(rows)
    if len(comp):
        comp["holm_p"] = holm(comp["wilcoxon_p"])
    comp.to_csv(out / "e4_paired_comparisons.csv", index=False)

    seqs = [s for s in ["Q-S1", "Q-S2", "Q-S3", "Q-MIX", "Q-NAT-D", "Q-NAT-T"] if s in set(summ.sequence)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, metric, lab in [(axes[0], "forgetting_mean", "mean forgetting"), (axes[1], "acc_final", "final average P_norm")]:
        for k, m in enumerate(["ft", "uniform", "dfr"]):
            vals, lo, hi = [], [], []
            for s in seqs:
                v = summ[(summ.sequence == s) & (summ.method == m)][metric].dropna()
                if len(v):
                    c = bootstrap_ci(v)
                    vals.append(float(v.mean())); lo.append(float(v.mean()) - c[0]); hi.append(c[1] - float(v.mean()))
                else:
                    vals.append(np.nan); lo.append(0.0); hi.append(0.0)
            ax.bar(np.arange(len(seqs)) + (k - 1) * 0.27, vals, width=0.25, color=METHOD_COLOR[m], label=METHOD_LABEL[m],
                   yerr=[lo, hi], error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": INK})
        ax.set_xticks(range(len(seqs)), seqs, fontsize=8)
        ax.set_ylabel(lab, fontsize=8, color=INK2)
        style(ax)
    axes[1].set_ylim(max(0.0, summ["acc_final"].min() - 0.05), 1.0)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_e4_methods.png", dpi=200)
    plt.close(fig)
    return {"paired": comp.to_dict("records")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--absorption", default=None)
    ap.add_argument("--continual", nargs="*", default=None, help="one or more continual runs (merged)")
    ap.add_argument("--smoke", action="store_true", help="analyse the latest smoke runs")
    args = ap.parse_args()
    ab_run = Path(args.absorption) if args.absorption else latest("absorption", args.smoke)
    co_runs = [Path(c) for c in args.continual] if args.continual else [latest("continual", args.smoke)]
    cfg = {"absorption_run": str(ab_run), "continual_runs": [str(c) for c in co_runs],
           "variant": "smoke" if args.smoke else None}
    out = make_run_dir("analysis_phase3", cfg, 0)
    report = {"inputs": cfg}
    report["E1"] = analyse_e1(pd.read_csv(ab_run / "absorption.csv"), out)
    parts = [load_continual(c) for c in co_runs]
    summ, A, F = (pd.concat([p[i] for p in parts], ignore_index=True) for i in range(3))
    A.to_csv(out / "A_all.csv", index=False)
    F.to_csv(out / "forgetting_per_regime.csv", index=False)
    mags = pd.concat([pd.read_csv(c / "sequence_magnitudes.csv") for c in co_runs], ignore_index=True)
    report["E2"] = analyse_e2(summ, A, F, mags, out)
    report["E4"] = analyse_e4(summ, A, out)
    # Gate A (proposal §14.1): clear difference between types? forgetting measurable?
    ftc = summ[(summ.method == "ft")]
    lo, hi = bootstrap_ci(ftc["forgetting_mean"])
    report["gate_A"] = {"friedman_p": report["E2"].get("friedman_p"),
                        "ft_forgetting_mean": float(ftc["forgetting_mean"].mean()), "ft_forgetting_ci": [lo, hi],
                        "forgetting_measurable": bool(lo > 0)}
    fp = report["gate_A"]["friedman_p"]
    type_diff = fp is not None and float(fp) < 0.05
    report["gate_A"]["type_difference"] = bool(type_diff)
    # Reading of the criteria only; the go/pivot decision itself belongs to the researcher (proposal §14.1-14.2).
    if type_diff and lo > 0:
        report["gate_A"]["criteria_indicate"] = "go: types differ and forgetting is measurable"
    elif lo > 0:
        report["gate_A"]["criteria_indicate"] = ("pivot per §14.2: no clear type difference; reframe around natural drift "
                                                 "(Q-NAT) and plasticity")
    else:
        report["gate_A"]["criteria_indicate"] = ("forgetting not measurable: report its absence as a finding (§14.2); "
                                                 "triage reduces to gain vs cost")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    finish_run(out, {"gate_A": report["gate_A"]})
    print(json.dumps(report, indent=1, default=str)[:4000])
    print("results:", out)


if __name__ == "__main__":
    main()
