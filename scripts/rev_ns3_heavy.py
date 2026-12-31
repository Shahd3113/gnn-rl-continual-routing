"""Revision R2-H (protocol amendment A1): the fast queue model against ns-3 at HEAVY load, where queueing and loss
are large. Exploratory; pre-registered in docs/research/REVISION_PROTOCOL.md, amendment A1, before any run.

Same networks, base regimes R_0, (s, d) pairs, probe paths (static shortest path + greedy paths of the three Phase 2
stage-0 policies) and ns-3 mapping as R2 (scripts/rev_ns3_validate.py, scripts/ns3_run_scenario.py). Only the
background-load multipliers differ: 1.3, 1.6 and 2.0 times the training load (busiest link at utilisation about
1.1, 1.36 and 1.7), so some links are overloaded and drop packets in both simulators.

The fast-model probe applies the project environment's drop rule (a packet reaching a link whose queue, at the end
of the previous tick, holds the full buffer is dropped; routing_env.py), so it measures delay of delivered probes
AND probe loss. The R2 function ``fast_path_delays`` has no drop rule and is not changed.

Pre-registered readouts (pooled over family x load x path):
  H-a  Spearman rho between fast and ns-3 mean QUEUEING delay (mean delay - static propagation delay), over paths
       with >= 30 delivered probes in both simulators;
  H-b  median |fast / ns-3 - 1| of mean total delay, same paths (Spearman of total delay reported as well);
  H-c  Spearman rho between fast and ns-3 per-path probe loss rate, all paths; median |loss_fast - loss_ns3|;
  H-d  sign agreement of delay(policy path) - delay(shortest path), |delta_ns3| < 0.5 ms = tie, left out (as R2-c).
Verdicts, by rule, reported separately:
  delay: CONSISTENT if H-a >= 0.8, H-b <= 0.25 and H-d >= 0.8; PARTIAL if H-a >= 0.5; otherwise INCONSISTENT.
  loss:  NOT ASSESSABLE if fewer than 20 paths have loss >= 0.01 in at least one simulator; otherwise
         CONSISTENT if H-c rho >= 0.8 and median |difference| <= 0.05; PARTIAL if rho >= 0.5; otherwise INCONSISTENT.

Usage (needs ``pip install ns3==3.44.post0``):
    python scripts/rev_ns3_heavy.py [--variant smoke] [--ns3-python PY] [--ns3-runner SCRIPT] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from few.env.queues import ArrivalStream, QueueState, hop_ticks
from few.external.ns3_export import nodes_to_arcs, scenario
from few.utils.runlog import ROOT, finish_run, make_run_dir

sys.path.insert(0, str(ROOT / "scripts"))
import rev_ns3_validate as r2  # noqa: E402  (build(): same pairs, probe paths and regimes as R2)

CFG = {**r2.CFG, "loads": [1.3, 1.6, 2.0], "min_delivered": 30, "loss_floor": 0.01, "loss_paths_min": 20}
SMOKE = {**r2.SMOKE, "loads": [1.6], "min_delivered": 5}


def fast_path_stats(inst, lam, paths, n_probes, warmup, seed) -> tuple[list[dict], float]:
    """Per path: delays of delivered probes and the number of dropped probes, with the environment's drop rule.
    Also the per-arc background overflow fraction after warm-up (drops / (served + drops); descriptive, counted per
    arc, so not the same quantity as ns-3's end-to-end background loss)."""
    qs = QueueState(inst.capacity, inst.buffer)
    stream = ArrivalStream(lam, seed)
    qs.advance(stream.next(warmup))
    qs.drops[:] = 0
    qs.served[:] = 0
    out = [{"delays": [], "lost": 0} for _ in paths]
    for _ in range(n_probes):
        for i, p in enumerate(paths):
            delay, dropped = 0, False
            for a in p:
                first = stream.next(1)
                if int(qs.q[a]) >= int(inst.buffer[a]):      # buffer full at the end of the previous tick: drop
                    qs.advance(first)
                    dropped = True
                    break
                t = hop_ticks(int(qs.q[a]), int(first[0, a]), int(inst.capacity[a]), int(inst.latency[a]))
                arr = np.concatenate([first, stream.next(t - 1)]) if t > 1 else first
                for row in arr:
                    qs.advance(row[None, :])
                delay += t
            if dropped:
                out[i]["lost"] += 1
            else:
                out[i]["delays"].append(delay)
    tot = float(qs.served.sum() + qs.drops.sum())
    return out, float(qs.drops.sum()) / tot if tot else 0.0


def verdict_delay(rho_q: float, err: float, agree: float) -> str:
    if rho_q >= 0.8 and err <= 0.25 and agree >= 0.8:
        return "CONSISTENT"
    return "PARTIAL" if rho_q >= 0.5 else "INCONSISTENT"


def verdict_loss(n_lossy: int, rho_l: float, med_abs: float, cfg: dict) -> str:
    if n_lossy < cfg["loss_paths_min"]:
        return "NOT ASSESSABLE"
    if rho_l >= 0.8 and med_abs <= 0.05:
        return "CONSISTENT"
    return "PARTIAL" if rho_l >= 0.5 else "INCONSISTENT"


def spearman(x, y) -> float:
    return float(stats.spearmanr(x, y).statistic) if len(x) > 2 else float("nan")


def readouts(df: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame]:
    ok = df[(df.ns3_rx >= cfg["min_delivered"]) & (df.fast_delivered >= cfg["min_delivered"])].copy()
    ok["q_fast"] = ok.fast_mean_delay - ok.static_delay
    ok["q_ns3"] = ok.ns3_mean_delay - ok.static_delay
    rho_q = spearman(ok.q_fast, ok.q_ns3)
    rho_t = spearman(ok.fast_mean_delay, ok.ns3_mean_delay)
    err = float((ok.fast_mean_delay / ok.ns3_mean_delay - 1).abs().median()) if len(ok) else float("nan")
    sp = ok[ok.path_set == "sp"].set_index(["family", "load_mult", "src", "dst"])
    deltas = []
    for _, r in ok[ok.path_set != "sp"].iterrows():
        key = (r.family, r.load_mult, r.src, r.dst)
        if key not in sp.index or sp.loc[key, "nodes"] == r.nodes:
            continue
        deltas.append({"family": r.family, "load_mult": r.load_mult, "policy": r.path_set, "src": r.src, "dst": r.dst,
                       "delta_ns3": r.ns3_mean_delay - sp.loc[key, "ns3_mean_delay"],
                       "delta_fast": r.fast_mean_delay - sp.loc[key, "fast_mean_delay"]})
    dl = pd.DataFrame(deltas, columns=["family", "load_mult", "policy", "src", "dst", "delta_ns3", "delta_fast"])
    nt = dl[dl.delta_ns3.abs() >= 0.5]
    agree = float((np.sign(nt.delta_ns3) == np.sign(nt.delta_fast)).mean()) if len(nt) else float("nan")
    lo = df[(df.ns3_tx > 0) & (df.fast_sent > 0)]
    rho_l = spearman(lo.fast_loss, lo.ns3_loss)
    med_abs = float((lo.fast_loss - lo.ns3_loss).abs().median()) if len(lo) else float("nan")
    n_lossy = int(((lo.fast_loss >= cfg["loss_floor"]) | (lo.ns3_loss >= cfg["loss_floor"])).sum())
    summ = {"Ha_spearman_queueing": rho_q, "Hb_median_abs_rel_err": err, "Hb_spearman_total": rho_t,
            "Hc_spearman_loss": rho_l, "Hc_median_abs_loss_diff": med_abs, "Hd_sign_agreement": agree,
            "Hd_pairs_nontied": int(len(nt)), "Hd_pairs_policy_differs": int(len(dl)),
            "paths": int(len(df)), "paths_delay_readouts": int(len(ok)), "paths_loss_readouts": int(len(lo)),
            "paths_lossy": n_lossy,
            "verdict_delay": verdict_delay(rho_q if np.isfinite(rho_q) else -1.0, err if np.isfinite(err) else 1e9,
                                           agree if np.isfinite(agree) else 0.0),
            "verdict_loss": verdict_loss(n_lossy, rho_l if np.isfinite(rho_l) else -1.0,
                                         med_abs if np.isfinite(med_abs) else 1e9, cfg)}
    return summ, dl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=None, choices=[None, "smoke"])
    ap.add_argument("--ns3-python", default=sys.executable, help="Python with the ns3 package installed")
    ap.add_argument("--ns3-runner", default=str(ROOT / "scripts/ns3_run_scenario.py"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = {**CFG, **(SMOKE if args.variant == "smoke" else {}), "variant": args.variant or "full"}
    out = Path(args.out) if args.out else make_run_dir("rev_ns3_heavy", cfg, cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for fam in cfg["families"]:
        for mult in cfg["loads"]:
            inst, lam, info, probes = r2.build(fam, mult, cfg)
            name = f"{fam}_x{mult:g}"
            scn = scenario(inst, info["scale"], probes, name, cfg["seed"], cfg["ns3_warmup_s"], cfg["ns3_measure_s"],
                           cfg["probe_pps"])
            sp_path, res_path = out / f"scenario_{name}.json", out / f"ns3_{name}.json"
            sp_path.write_text(json.dumps(scn))
            if not res_path.exists():
                subprocess.run([args.ns3_python, args.ns3_runner, str(sp_path), str(res_path)], check=True)
            flows = json.loads(res_path.read_text())["flows"]
            ns3 = {f["probe"]: f for f in flows if f["kind"] == "probe"}
            bg = [f for f in flows if f["kind"] == "bg"]
            bg_loss = 1.0 - sum(f["rx"] for f in bg) / max(1, sum(f["tx"] for f in bg))
            arcs = [nodes_to_arcs(inst, p["nodes"]) for p in probes]
            fast, fast_overflow = fast_path_stats(inst, lam, arcs, cfg["fast_probes"], cfg["fast_warmup"],
                                                  cfg["seed"] + 1)
            for p, a, fs in zip(probes, arcs, fast):
                kind, s, d = p["id"].split("|")
                n3 = ns3.get(p["id"], {})
                tx, rx = int(n3.get("tx", 0)), int(n3.get("rx", 0))
                nd = len(fs["delays"])
                rows.append({"family": fam, "load_mult": mult, "max_util": info["max_util"],
                             "overloaded_arcs": info["overloaded_arcs"], "path_set": kind, "src": int(s),
                             "dst": int(d), "hops": len(a), "nodes": "-".join(map(str, p["nodes"])),
                             "static_delay": int(sum(int(inst.latency[x]) for x in a)),
                             "fast_sent": nd + fs["lost"], "fast_delivered": nd,
                             "fast_mean_delay": float(np.mean(fs["delays"])) if nd else np.nan,
                             "fast_loss": fs["lost"] / max(1, nd + fs["lost"]),
                             "ns3_tx": tx, "ns3_rx": rx,
                             "ns3_mean_delay": n3.get("mean_delay_ms") if rx else np.nan,
                             "ns3_loss": 1.0 - rx / tx if tx else np.nan, "ns3_bg_loss": bg_loss,
                             "fast_arc_overflow": fast_overflow})
            print(f"  {name}: {len(probes)} probe paths, max util {info['max_util']:.2f}, "
                  f"{info['overloaded_arcs']} overloaded arcs | elapsed {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "paths.csv", index=False)
    summ, dl = readouts(df, cfg)
    dl.to_csv(out / "policy_vs_sp.csv", index=False)
    by = df.groupby(["family", "load_mult"]).agg(
        paths=("nodes", "size"), max_util=("max_util", "first"), overloaded_arcs=("overloaded_arcs", "first"),
        mean_static=("static_delay", "mean"), mean_fast=("fast_mean_delay", "mean"), mean_ns3=("ns3_mean_delay", "mean"),
        loss_fast=("fast_loss", "mean"), loss_ns3=("ns3_loss", "mean"), ns3_bg_loss=("ns3_bg_loss", "first"),
        fast_arc_overflow=("fast_arc_overflow", "first"))
    by.to_csv(out / "by_family_load.csv")
    summ["seconds"] = round(time.time() - t0, 1)
    if args.variant == "smoke":
        summ["verdict_delay"] = summ["verdict_loss"] = "SMOKE (code-path check, not a result)"
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(by.round(3).to_string())
    print(json.dumps(summ, indent=1))
    if not args.out:
        finish_run(out, summ)
    print("results:", out)


if __name__ == "__main__":
    main()
