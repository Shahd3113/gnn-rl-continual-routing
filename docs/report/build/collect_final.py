"""Collect every number of the FINAL report and slides into ``final_data.json``.

Sources (all result files written by scripts; nothing typed by hand):
* Phase 3 numbers: ``report_data.json`` (written earlier by ``collect.py`` from
  ``results/analysis_phase3/20261214T205318Z_seed0``), kept unchanged;
* the final baseline comparison: ``results/analysis_final/<run>`` (``analyze_final.py``);
* Phase 4 Gate B: ``results/fews_e5/20261218T164810Z_seed0/gate_b.json``;
* D1: ``results/d1_freeze/20261220T060204Z_seed0/frozen.json`` and
  ``results/d1_test/20261220T155614Z_seed0/{results.json, per_topology.csv, regret.csv}``;
* data facts: ``configs/d1/topologies.json``;
* exploratory extension (optional): ``results/analysis_natural_pr/<run>`` (``analyze_natural_pr.py``), with the
  pooled readout worded by the rule fixed in ``docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md`` §5.
It also draws the D1 per-topology figure and copies the final figure into ``docs/report/figures``.

Usage::

    python docs/report/build/collect_final.py --final results/analysis_final/<run_id> \
        [--natural results/analysis_natural_pr/<run_id>]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
BUILD = Path(__file__).resolve().parent
FIGS = BUILD.parent / "figures"
FEWS_E5 = ROOT / "results/fews_e5/20261218T164810Z_seed0"
D1_FREEZE = ROOT / "results/d1_freeze/20261220T060204Z_seed0"
D1_TEST = ROOT / "results/d1_test/20261220T155614Z_seed0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_TOPO, C_EVENT = "#257de0", "#f47230"     # reference palette slots 1 and 2


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return None if math.isnan(x) else x
    return x


def d1_figure(per: pd.DataFrame, eps: float, out: Path) -> None:
    t = per[per.rule == f"topology|s_zero_shot|{eps}"].set_index("family")
    e = per[per.rule == f"event|s_zero_shot|{eps}"].set_index("family")
    order = t.miss_rate.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    y = range(len(order))
    ax.axvline(eps, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(eps, -0.95, f" target ε = {eps}", color=INK2, fontsize=8, va="center")
    for yi, f in zip(y, order):
        ax.plot([t.miss_rate[f], e.miss_rate[f]], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(e.miss_rate[order], list(y), s=60, color=C_EVENT, edgecolor="white", linewidth=2, zorder=3,
               label="Event-level threshold")
    ax.scatter(t.miss_rate[order], list(y), s=60, color=C_TOPO, edgecolor="white", linewidth=2, zorder=4,
               label="Topology-level threshold (primary)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(order, fontsize=8, color=INK)
    ax.set_xlabel("Missed-benefit rate on the test topology (share of beneficial events skipped)", fontsize=8,
                  color=INK2)
    ax.set_xlim(-0.02, max(0.65, float(max(t.miss_rate.max(), e.miss_rate.max())) + 0.05))
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_ylim(-1.3, len(order) - 0.5)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="lower right", fontsize=7.5, frameon=False)
    ax.set_title("D1 held-out test: zero-shot keep rule on 8 unseen Topology Zoo networks", fontsize=9, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def graph_example(out: Path) -> None:
    """Abilene base regime and stage 2 of Q-S1 (shared-risk link-group failure), real geography."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from few.continual.sequences import StageSequence
    seq = StageSequence.load(ROOT / "results/continual/20261214T144744Z_seed0/sequences/Q-S1/abilene")
    r0, r2 = seq.regimes[0], seq.regimes[2]
    pos = {n: list(xy) for n, xy in zip(r0.topo.nodes, r0.topo.lonlat)}
    pos["ATLAM5"][0] += 1.6                        # two PoPs in Atlanta: separate them for legibility
    pos["ATLAM5"][1] -= 1.2
    e0, e2 = set(r0.edge_names()), set(r2.edge_names())
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), dpi=200)
    for ax, title, edges in ((axes[0], "R_0: Abilene base regime", e0),
                             (axes[1], f"Stage 2 of Q-S1: {len(e0 - e2)} links fail together (S1)", e0)):
        for a, b in sorted(edges):
            gone = ax is axes[1] and (a, b) not in e2
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], zorder=1,
                    color=C_EVENT if gone else "#9aa5b1", lw=2.2 if gone else 1.4, ls=(0, (3, 2)) if gone else "-")
        xs, ys = zip(*pos.values())
        ax.scatter(xs, ys, s=42, color=C_TOPO, edgecolor="white", linewidth=1.5, zorder=3)
        for n, (x, y) in pos.items():
            ax.annotate(n[:4], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6, color=INK2)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_aspect(1.25)
        ax.axis("off")
    fig.text(0.01, 0.01, "Node positions: real longitude/latitude (SNDlib). Dashed orange: failed links.", fontsize=6.5,
             color=INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


MARGIN = 0.02


def pooled_wording(ci95: list) -> str:
    """The sentence fixed in advance by EXTENSION_NATURAL_PR_PROTOCOL.md §5 for the pooled readout."""
    lo, hi = ci95
    if lo >= -MARGIN and hi <= MARGIN:
        return "On the natural sequences, replay and PR were within the 0.02 margin (descriptive, 9 units)."
    if hi < -MARGIN:
        return "PR was clearly better on the natural sequences (descriptive)."
    if lo > MARGIN:
        return "Replay was clearly better on the natural sequences (descriptive)."
    return "Not resolved with 9 units."


def natural_block(nat: Path) -> dict:
    summ = json.loads((nat / "summary.json").read_text())
    per = pd.read_csv(nat / "per_run.csv")
    per["seq"] = per.sequence + "/" + per.family
    acc = per.groupby(["seq", "method"]).acc_final.mean().unstack().to_dict(orient="index")
    pooled = per.groupby("method")[["acc_final", "acc_time", "forgetting_mean"]].mean().to_dict(orient="index")
    con = pd.read_csv(nat / "contrasts.csv")
    geant = con[(con.family == "geant") & (con.contrast == "frozen - pr")].iloc[0]
    rp = summ["replay_minus_pr"]
    run = json.loads((nat / "meta.json").read_text()).get("run_id", nat.name)
    pr_run = [p for p in (ROOT / "results/continual").glob("*_pr_natural")]
    return {"analysis": str(nat.relative_to(ROOT)), "run_id": run,
            "pr_run": str(sorted(pr_run)[-1].relative_to(ROOT)) if pr_run else None,
            "complete": summ["complete"], "n_units": summ["n_units"], "pairing": summ["pairing"],
            "acc_final": acc, "pooled": pooled,
            "replay_minus_pr": rp,
            "wording": {m: pooled_wording(rp[m]["pooled_ci95"]) for m in ("uniform", "dfr")},
            "geant_frozen_minus_pr": {"mean": float(geant["mean"]), "per_seed": geant.per_seed,
                                      "n_positive": int(geant.n_positive)},
            "compute_ratio": summ["compute_ratio_pr_over_replay"], "memory_ratio": summ["memory_ratio_pr_over_replay"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--final", required=True)
    ap.add_argument("--natural", default=None, help="results/analysis_natural_pr/<run> (exploratory extension)")
    args = ap.parse_args()
    fin = (ROOT / args.final).resolve()
    d: dict = {"phase3": json.loads((BUILD / "report_data.json").read_text())}

    # final comparison
    methods = pd.read_csv(fin / "methods.csv")
    dec = json.loads((fin / "decision.json").read_text())
    by_seq = pd.read_csv(fin / "by_sequence.csv", header=[0, 1], index_col=0)
    per_run = pd.read_csv(fin / "per_run.csv")
    meta = json.loads((fin / "meta.json").read_text())
    import yaml
    fcfg = yaml.safe_load((fin / "config.yaml").read_text())
    d["final"] = {"run": str(fin.relative_to(ROOT)), "git_commit": meta.get("git_commit"), "pr_run": fcfg["pr_run"],
                  "methods": methods.to_dict(orient="records"), "decision": dec,
                  "by_sequence": {m: {s: by_seq[("acc_final", m)][s] for s in by_seq.index}
                                  for m in sorted({c[1] for c in by_seq.columns})},
                  "forgetting_by_sequence": {m: {s: by_seq[("forgetting_mean", m)][s] for s in by_seq.index}
                                             for m in sorted({c[1] for c in by_seq.columns})},
                  "n_units": int(per_run[per_run.method == "pr"].shape[0])}
    FIGS.mkdir(exist_ok=True)
    shutil.copy(fin / "fig_final_acc_vs_steps.png", FIGS / "fig_final_acc_vs_steps.png")

    # Phase 4 Gate B
    d["phase4"] = json.loads((FEWS_E5 / "gate_b.json").read_text())

    # D1
    frozen = json.loads((D1_FREEZE / "frozen.json").read_text())
    res = json.loads((D1_TEST / "results.json").read_text())
    per = pd.read_csv(D1_TEST / "per_topology.csv")
    regret = pd.read_csv(D1_TEST / "regret.csv")
    d["d1"] = {"thresholds": frozen["thresholds"], "n_calibration_topologies": frozen["n_calibration_topologies"],
               "n_calibration_events": frozen["n_calibration_events"], "results": res,
               "per_topology": per[per.rule.isin(["topology|s_zero_shot|0.2", "event|s_zero_shot|0.2"])]
               .to_dict(orient="records"),
               "regret_mean": regret.groupby("lam_c")[["r_d1", "r_partB"]].mean().reset_index()
               .to_dict(orient="records")}
    d1_figure(per, 0.2, FIGS / "fig_d1_per_topology.png")
    graph_example(FIGS / "fig_graph_example.png")

    topo = json.loads((ROOT / "configs/d1/topologies.json").read_text())
    d["data"] = {"d1_calibration": [(x["name"], x["nodes"]) for x in topo["calibration"]],
                 "d1_test": [(x["name"], x["nodes"]) for x in topo["test"]]}
    if args.natural:
        nat = (ROOT / args.natural).resolve()
        d["natural"] = natural_block(nat)
        shutil.copy(nat / "fig_natural_pr.png", FIGS / "fig_natural_pr.png")
    (BUILD / "final_data.json").write_text(json.dumps(clean(d), indent=1, default=str))
    print("wrote", BUILD / "final_data.json")


if __name__ == "__main__":
    main()
