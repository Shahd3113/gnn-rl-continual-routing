"""Revision R2: validate the project's fast queue model (the simulator every P_norm comes from) against ns-3.

For each SNDlib family (abilene, geant, germany50) the regime is the Phase 3 base regime R_0 (the regime the
stage-0 policies were trained on), at background load multipliers 0.6, 1.0 (the training load: busiest link at
utilisation 0.85) and 1.1. For n_od deterministic (s, d) pairs with a shortest path of >= 2 hops, the probe paths
are
  * "sp":       the static shortest path (the routing of static Dijkstra and of the background traffic);
  * "pol<k>":   the path of the Phase 2 stage-0 policy of seed k (greedy rollout in the project environment at
                that load; pairs the policy does not deliver are left out of its set).
Each probe path's mean delay is measured in the fast model (``fast_path_delays``, the E0 procedure) and in ns-3
(``scripts/ns3_run_scenario.py``, same topology, capacities, latencies, buffers and background demand).

Pre-registered readouts (REVISION_PROTOCOL.md, R2), pooled over all (family, load, path):
  R2-a  Spearman rho between fast-model and ns-3 mean path delay;
  R2-b  median |fast / ns-3 - 1| of mean path delay;
  R2-c  for each (family, load, od, policy) whose policy path differs from the shortest path: sign agreement of
        delta = delay(policy path) - delay(sp) between the two simulators (pairs with |delta_ns3| < 0.5 ms are
        counted as ties and left out).
  Verdict, by rule: CONSISTENT if rho >= 0.9, median error <= 0.25 and sign agreement >= 0.8; PARTIAL if
  rho >= 0.7; otherwise INCONSISTENT. It validates the latency model behind P_norm; it does not re-run RL in ns-3.

Usage:
    pip install ns3==3.44.post0             # official ns-3 Python bindings (Linux, Python 3.8-3.13)
    python scripts/rev_ns3_validate.py [--variant smoke] [--ns3-python /path/to/python] [--out DIR]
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

from few.continual.runner import env_config_for, load_model
from few.continual.sequences import StageSequence
from few.env.network import arrival_rates
from few.env.reference_sim import static_paths
from few.env.routing_env import RoutingEnv
from few.external.ns3_export import arcs_to_nodes, nodes_to_arcs, scenario
from few.policies.ppo import ModelPolicy
from few.utils.runlog import ROOT, finish_run, make_run_dir

sys.path.insert(0, str(ROOT / "scripts"))
from validate_sim import fast_path_delays  # noqa: E402

P3 = ROOT / "results/continual/20261214T144744Z_seed0"
P2 = ROOT / "results/single_regime/20261213T232208Z_seed0"
CFG = {"families": ["abilene", "geant", "germany50"], "loads": [0.6, 1.0, 1.1], "n_od": 30, "seeds": [0, 1, 2],
       "fast_probes": 300, "fast_warmup": 1000, "ns3_warmup_s": 2.0, "ns3_measure_s": 20.0, "probe_pps": 20.0,
       "seed": 0}
SMOKE = {"families": ["abilene"], "loads": [1.0], "n_od": 3, "seeds": [0], "fast_probes": 20, "fast_warmup": 200,
         "ns3_warmup_s": 0.2, "ns3_measure_s": 1.0}


def policy_path(model, env: RoutingEnv, s: int, d: int, seed: int) -> list[int] | None:
    pol = ModelPolicy(model, greedy=True)
    obs, info = env.reset(seed=seed, options={"sd": (s, d), "eval": True})
    nodes, done = [env.cur], info.get("dead_on_arrival", False)
    outcome = None
    while not done:
        obs, r, term, trunc, info = env.step(pol(env, obs, info))
        nodes.append(env.cur)
        done = term or trunc
        outcome = info.get("outcome") if done else None
    return nodes if outcome == "delivered" else None


def build(fam: str, mult: float, cfg: dict) -> tuple:
    seq = StageSequence.load(P3 / "sequences" / "Q-S1" / fam)
    inst = seq.regimes[0].to_instance()
    inst.demand_scale = float(inst.demand_scale) * mult
    alive = np.ones(inst.num_arcs, dtype=bool)
    lam, info = arrival_rates(inst, alive, 0.85)
    sp = static_paths(inst, alive)
    rng = np.random.default_rng([cfg["seed"], len(fam)])
    cand = sorted(k for k, v in sp.items() if len(v) >= 2)
    ods = [cand[i] for i in sorted(rng.choice(len(cand), size=min(cfg["n_od"], len(cand)), replace=False))]
    env_cfg = env_config_for(seq, 2, True)
    probes = []
    for i, (s, d) in enumerate(ods):
        probes.append({"id": f"sp|{s}|{d}", "nodes": arcs_to_nodes(inst, sp[(s, d)])})
    for k in cfg["seeds"]:
        model, _ = load_model(P2 / fam / "sage_ppo_fdist" / f"seed{k}" / "model.pt")
        model.eval()
        env = RoutingEnv(inst, env_cfg)
        for i, (s, d) in enumerate(ods):
            p = policy_path(model, env, s, d, seed=10_000 * k + i)
            if p is not None:
                probes.append({"id": f"pol{k}|{s}|{d}", "nodes": p})
    return inst, lam, info, probes


def verdict(rho: float, err: float, agree: float) -> str:
    if rho >= 0.9 and err <= 0.25 and agree >= 0.8:
        return "CONSISTENT"
    return "PARTIAL" if rho >= 0.7 else "INCONSISTENT"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=None, choices=[None, "smoke"])
    ap.add_argument("--ns3-python", default=sys.executable, help="Python with the ns3 package installed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = {**CFG, **(SMOKE if args.variant == "smoke" else {}), "variant": args.variant or "full"}
    out = Path(args.out) if args.out else make_run_dir("rev_ns3", cfg, cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for fam in cfg["families"]:
        for mult in cfg["loads"]:
            inst, lam, info, probes = build(fam, mult, cfg)
            name = f"{fam}_x{mult:g}"
            scn = scenario(inst, info["scale"], probes, name, cfg["seed"], cfg["ns3_warmup_s"], cfg["ns3_measure_s"],
                           cfg["probe_pps"])
            sp_path = out / f"scenario_{name}.json"
            sp_path.write_text(json.dumps(scn))
            res_path = out / f"ns3_{name}.json"
            if not res_path.exists():
                subprocess.run([args.ns3_python, str(ROOT / "scripts/ns3_run_scenario.py"), str(sp_path),
                                str(res_path)], check=True)
            ns3 = {f["probe"]: f for f in json.loads(res_path.read_text())["flows"] if f["kind"] == "probe"}
            bg = [f for f in json.loads(res_path.read_text())["flows"] if f["kind"] == "bg"]
            arcs = [nodes_to_arcs(inst, p["nodes"]) for p in probes]
            fast, _ = fast_path_delays(inst, lam, arcs, cfg["fast_probes"], cfg["fast_warmup"], cfg["seed"] + 1)
            bg_loss = sum(f["lost"] for f in bg) / max(1, sum(f["tx"] for f in bg))
            for p, a, fd in zip(probes, arcs, fast):
                kind, s, d = p["id"].split("|")
                n3 = ns3.get(p["id"])
                rows.append({"family": fam, "load_mult": mult, "max_util": info["max_util"], "path_set": kind,
                             "src": int(s), "dst": int(d), "hops": len(a), "nodes": "-".join(map(str, p["nodes"])),
                             "static_delay": int(sum(int(inst.latency[x]) for x in a)),
                             "fast_mean_delay": float(fd.mean()), "fast_n": int(fd.size),
                             "ns3_mean_delay": n3["mean_delay_ms"] if n3 else np.nan,
                             "ns3_rx": n3["rx"] if n3 else 0, "ns3_lost": n3["lost"] if n3 else 0,
                             "ns3_bg_loss": bg_loss})
            print(f"  {name}: {len(probes)} probe paths, max util {info['max_util']:.2f}, "
                  f"ns-3 background loss {bg_loss:.4f} | elapsed {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "paths.csv", index=False)
    ok = df.dropna(subset=["ns3_mean_delay"])
    rho = float(stats.spearmanr(ok.fast_mean_delay, ok.ns3_mean_delay).statistic) if len(ok) > 2 else np.nan
    err = float((ok.fast_mean_delay / ok.ns3_mean_delay - 1).abs().median())
    # R2-c: policy path vs shortest path, sign agreement
    sp = ok[ok.path_set == "sp"].set_index(["family", "load_mult", "src", "dst"])
    deltas = []
    for _, r in ok[ok.path_set != "sp"].iterrows():
        key = (r.family, r.load_mult, r.src, r.dst)
        if key not in sp.index or sp.loc[key, "nodes"] == r.nodes:
            continue
        dn, df_ = r.ns3_mean_delay - sp.loc[key, "ns3_mean_delay"], r.fast_mean_delay - sp.loc[key, "fast_mean_delay"]
        deltas.append({"family": r.family, "load_mult": r.load_mult, "policy": r.path_set, "src": r.src,
                       "dst": r.dst, "delta_ns3": dn, "delta_fast": df_})
    dl = pd.DataFrame(deltas, columns=["family", "load_mult", "policy", "src", "dst", "delta_ns3", "delta_fast"])
    dl.to_csv(out / "policy_vs_sp.csv", index=False)
    nt = dl[dl.delta_ns3.abs() >= 0.5]
    agree = float((np.sign(nt.delta_ns3) == np.sign(nt.delta_fast)).mean()) if len(nt) else np.nan
    by = ok.groupby(["family", "load_mult"]).apply(
        lambda g: pd.Series({"paths": len(g), "spearman": stats.spearmanr(g.fast_mean_delay, g.ns3_mean_delay).statistic
                             if len(g) > 2 else np.nan,
                             "median_abs_rel_err": (g.fast_mean_delay / g.ns3_mean_delay - 1).abs().median(),
                             "mean_fast": g.fast_mean_delay.mean(), "mean_ns3": g.ns3_mean_delay.mean(),
                             "ns3_bg_loss": g.ns3_bg_loss.iloc[0]}), include_groups=False)
    by.to_csv(out / "by_family_load.csv")
    summ = {"R2a_spearman": rho, "R2b_median_abs_rel_err": err, "R2c_sign_agreement": agree,
            "R2c_pairs_nontied": int(len(nt)), "R2c_pairs_policy_differs": int(len(dl)), "paths": int(len(ok)),
            "paths_missing_ns3": int(len(df) - len(ok)),
            "verdict": verdict(rho, err, agree if np.isfinite(agree) else 0.0) if args.variant != "smoke"
            else "SMOKE (code-path check, not a result)", "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(by.round(3).to_string())
    print(json.dumps(summ, indent=1))
    if not args.out:
        finish_run(out, summ)
    print("results:", out)


if __name__ == "__main__":
    main()
