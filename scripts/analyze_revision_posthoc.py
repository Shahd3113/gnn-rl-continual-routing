"""POST-HOC checks of the revision results (written after the Kaggle results were seen; not pre-registered).

They change no reading produced by scripts/analyze_revision.py. They answer four questions that came up when the
outputs were verified:

1. R1 Holm family. REVISION_PROTOCOL.md (R1) fixes Holm "across the three metrics of one contrast"; the script
   applied Holm per metric (one test each, so Holm = raw p). This recomputes the protocol's adjustment.
2. Stage-0 unit of analysis (R1 metrics a/b, R6a stage-0). The stage-0 score A[0,0] depends on (family, seed) only:
   the four sequences of a family share R_0 and the stage-0 policy, so the 12 (sequence, family) clusters hold four
   copies of each family's value. This reports the same contrasts on the 9 distinct policies (paired by seed;
   bootstrap over the 9, 10,000 resamples, seed 0; exact sign-flip) and on the 3 family means (exact sign-flip; its
   smallest possible two-sided p is 0.25).
3. R3 drift profile: Spearman(stage, M from R_0) per cumulative sequence (the frozen check counts positives only).
4. R2 queueing share: how much of the path delay is queueing (fast-model mean delay minus static propagation delay),
   and the rank agreement of that queueing part alone.
5. R1 final-ACC components. P_norm = delivery ratio x paired latency ratio per regime. On R_0 every stage-0 policy
   delivered everything, so readouts (a) and (b) coincide; after drift delivery can fall. This splits final ACC
   (mean over the six regimes after stage 5) into the mean delivery ratio and the mean paired latency ratio, read
   from each run's A.csv, and applies the same cluster-level contrast (Holm across the two components).
6. R2-H loss on lossy paths. Most probe paths lose nothing in either simulator, so the pre-registered median
   |loss difference| (over all paths) is 0 by construction of the sample. This repeats the loss comparison on the
   paths with loss >= 0.01 in at least one simulator, and reports per-load queueing shares. Read with
   ``float_precision="round_trip"`` so that ties in the CSV match the Kaggle computation exactly.

    python scripts/analyze_revision_posthoc.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from few.utils.runlog import ROOT, finish_run, make_run_dir
from few.utils.stats import holm

import analyze_cluster_level as acl

ANA = ROOT / "results/analysis_revision/20261226T064714Z_seed0"
RUNS = ROOT / "results/continual"
NS3 = ROOT / "results/rev_ns3/20261223T225117Z_seed0_full"
NS3H = ROOT / "results/rev_ns3_heavy/20261226T103618Z_seed0_full"
CONTROL = "rev_arch_sage"


def policy_level(per_run: pd.DataFrame, a: str, b: str = CONTROL) -> dict:
    x = per_run[per_run.variant.isin([a, b])].drop_duplicates(["variant", "family", "seed"])
    w = x.pivot_table(index=["family", "seed"], columns="variant", values="stage0")
    d = (w[a] - w[b]).dropna()
    u = d.to_numpy()
    fam = d.groupby("family").mean()
    boot = u[np.random.default_rng(0).integers(0, u.size, size=(10_000, u.size))].mean(axis=1)
    return {"contrast": f"{a}:uniform - {b}:uniform", "metric": "stage0", "n_policies": int(u.size),
            "mean_diff": float(u.mean()), "policies_positive": int((u > 0).sum()),
            "policy_ci_lo": float(np.quantile(boot, 0.025)), "policy_ci_hi": float(np.quantile(boot, 0.975)),
            "p_signflip_policies": acl.sign_flip_p(u), "family_means": {k: float(v) for k, v in fam.items()},
            "p_signflip_families": acl.sign_flip_p(fam.to_numpy())}


def main() -> None:
    per_run = pd.read_csv(ANA / "per_run.csv")
    con = pd.read_csv(ANA / "contrasts.csv")
    out = make_run_dir("analysis_revision_posthoc", {"analysis": str(ANA.relative_to(ROOT)),
                                                     "ns3": str(NS3.relative_to(ROOT))}, 0)
    res: dict = {"status": "POST-HOC (not pre-registered); readings of analyze_revision.py unchanged"}

    # 1. R1 Holm across its three metrics, as REVISION_PROTOCOL.md specifies
    r1 = con[con.item == "R1"].set_index("metric")
    adj = holm(r1.p_signflip_exact.tolist())
    res["r1_holm_across_metrics"] = {m: {"p_exact": float(p), "p_holm_protocol": float(q),
                                         "cluster_ci": [float(r1.loc[m, "cluster_ci_lo"]),
                                                        float(r1.loc[m, "cluster_ci_hi"])]}
                                     for m, p, q in zip(r1.index, r1.p_signflip_exact, adj)}

    # 2. stage-0 at the level of the 9 distinct policies and the 3 families
    same = {v: bool((per_run[per_run.variant == v].groupby(["family", "seed"]).stage0.nunique() == 1).all())
            for v in ["rev_arch_sage", "rev_reward_latency", "rev_arch_gat", "rev_arch_mlp"]}
    lat_eq = bool((per_run.stage0 - per_run.stage0_lat).abs().max() < 1e-12)
    r1p = policy_level(per_run, "rev_reward_latency")
    r1_p = [res["r1_holm_across_metrics"]["acc_final"]["p_exact"], r1p["p_signflip_policies"],
            r1p["p_signflip_policies"]]
    r1p["p_holm_with_r1_acc_final"] = float(holm(r1_p)[1])
    r6 = [policy_level(per_run, "rev_arch_gat"), policy_level(per_run, "rev_arch_mlp")]
    for r, q in zip(r6, holm([r["p_signflip_policies"] for r in r6])):
        r["p_holm_r6a_stage0"] = float(q)
    res["stage0_unit"] = {"stage0_constant_across_sequences": same, "stage0_equals_stage0_lat": lat_eq,
                          "r1": r1p, "r6a": r6}

    # 3. R3 drift profile per sequence
    m = pd.read_csv(ANA / "r3_magnitudes.csv")
    rho = {f"{s}/{f}": float(g.stage.corr(g.M_from_base, method="spearman")) for (s, f), g in
           m.groupby(["sequence", "family"])}
    last = m[m.stage == m.stage.max()]
    res["r3_profile"] = {"spearman": rho, "median_spearman": float(np.median(list(rho.values()))),
                         "positive": int(sum(v > 0 for v in rho.values())),
                         "last_stage_below_stage1": int(sum(
                             last.set_index(["sequence", "family"]).M_from_base
                             < m[m.stage == 1].set_index(["sequence", "family"]).M_from_base))}

    # 4. R2: queueing part of the path delay
    p = pd.read_csv(NS3 / "paths.csv").dropna(subset=["ns3_mean_delay"])
    q_fast, q_ns3 = p.fast_mean_delay - p.static_delay, p.ns3_mean_delay - p.static_delay
    res["r2_queueing"] = {"paths": int(len(p)), "mean_static_delay": float(p.static_delay.mean()),
                          "queueing_share_fast": float(q_fast.sum() / p.fast_mean_delay.sum()),
                          "spearman_queueing_part": float(stats.spearmanr(q_fast, q_ns3).statistic),
                          "mean_queueing_by_load": {str(k): {"fast": float(g1.mean()), "ns3": float(g2.mean())}
                                                    for (k, g1), (_, g2) in zip(q_fast.groupby(p.load_mult),
                                                                                q_ns3.groupby(p.load_mult))},
                          "ns3_probe_losses": int(p.ns3_lost.sum()), "ns3_background_loss_max": float(p.ns3_bg_loss.max())}

    # 5. R1: final ACC split into delivery and latency components
    rows = []
    for v in ("rev_reward_latency", "rev_arch_sage"):
        for run in sorted(RUNS.glob(f"*_seed0_{v}")):
            for a_csv in sorted((run / "runs").rglob("A.csv")):
                a = pd.read_csv(a_csv)
                last = a[a.stage == a.stage.max()]
                d = a_csv.parent
                rows.append({"method": v, "sequence": d.parent.parent.parent.name, "family": d.parent.parent.name,
                             "seed": int(d.name[4:]), "final_combined": float(last.p_norm_combined.mean()),
                             "final_delivery": float(last.p_norm_delivery.mean()),
                             "final_latency": float(last.p_norm_latency_paired.mean())})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "r1_final_components.csv", index=False)
    chk = per_run[per_run.variant.isin(["rev_reward_latency", "rev_arch_sage"])].merge(
        comp.rename(columns={"method": "variant"}), on=["variant", "sequence", "family", "seed"])
    c_rows = []
    for metric in ("final_delivery", "final_latency"):
        x = comp.rename(columns={metric: "acc_final"})[["sequence", "family", "seed", "method", "acc_final"]]
        r = acl.contrast(x, "rev_reward_latency", "rev_arch_sage")
        r.pop("_boot")
        c_rows.append({"metric": metric, **{k: r[k] for k in ("mean_diff", "cluster_ci_lo", "cluster_ci_hi",
                                                              "p_signflip_exact", "clusters_positive",
                                                              "clusters_negative", "n_units")}})
    for r, q in zip(c_rows, holm([r["p_signflip_exact"] for r in c_rows])):
        r["p_holm_components"] = float(q)
    res["r1_final_components"] = {
        "runs": int(len(comp)), "matches_per_run_acc_final": bool(len(chk) == 72 and
                                                                   (chk.acc_final - chk.final_combined).abs().max() < 1e-12),
        "means": comp.groupby("method")[["final_combined", "final_delivery", "final_latency"]].mean().to_dict("index"),
        "contrasts": c_rows}

    # 6. R2-H: loss on the lossy paths, queueing share at heavy load
    hv = pd.read_csv(NS3H / "paths.csv", float_precision="round_trip")
    lossy = hv[(hv.fast_loss >= 0.01) | (hv.ns3_loss >= 0.01)]
    qf, qn = hv.fast_mean_delay - hv.static_delay, hv.ns3_mean_delay - hv.static_delay
    res["r2h_posthoc"] = {
        "paths": int(len(hv)), "zero_loss_both": int(((hv.fast_loss == 0) & (hv.ns3_loss == 0)).sum()),
        "lossy_paths": int(len(lossy)),
        "lossy_both": int(((hv.fast_loss >= 0.01) & (hv.ns3_loss >= 0.01)).sum()),
        "lossy_spearman": float(stats.spearmanr(lossy.fast_loss, lossy.ns3_loss).statistic),
        "lossy_median_abs_diff": float((lossy.fast_loss - lossy.ns3_loss).abs().median()),
        "lossy_mean_loss": {"fast": float(lossy.fast_loss.mean()), "ns3": float(lossy.ns3_loss.mean())},
        "lossy_fast_higher": int((lossy.fast_loss > lossy.ns3_loss).sum()),
        "queueing_share": {"fast": float(qf.sum() / hv.fast_mean_delay.sum()),
                           "ns3": float(qn.sum() / hv.ns3_mean_delay.sum())},
        "spearman_queueing_by_load": {str(k): float(stats.spearmanr(g.fast_mean_delay - g.static_delay,
                                                                    g.ns3_mean_delay - g.static_delay).statistic)
                                      for k, g in hv.groupby("load_mult")},
        "mean_queueing_by_load": {str(k): {"fast": float(g1.mean()), "ns3": float(g2.mean())}
                                  for (k, g1), (_, g2) in zip(qf.groupby(hv.load_mult), qn.groupby(hv.load_mult))},
        "probe_paths_by_set": hv.path_set.value_counts().to_dict()}

    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    finish_run(out, {})
    print("results:", out)


if __name__ == "__main__":
    main()
