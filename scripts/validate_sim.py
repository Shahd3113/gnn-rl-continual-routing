"""E0 simulator validation (proposal §5.2).

1. Single link: the discrete-time queue against the M/D/1 closed form.
2. Network: the fast per-arc queue model against an explicit packet-level reference
   simulator on real topologies (probe-path delays and mean queue lengths).
3. Capacity sensitivity: how much of the end-to-end latency is queueing, and how far
   static Dijkstra is from queue-aware Dijkstra, as link capacity changes.
4. Determinism and common random numbers.

Not done here (see docs): comparison with an external reference simulator (ns-3 /
OMNeT++ RouteNet datasets).

Usage:
    python scripts/validate_sim.py --config configs/experiments/e0_validation.yaml --variant smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from few.baselines.dijkstra import QueueAwareDijkstra, StaticDijkstra
from few.env.network import AttributeConfig, arrival_rates
from few.env.queues import ArrivalStream, QueueState, hop_ticks
from few.env.reference_sim import run_reference, static_paths
from few.env.regimes import load_regime
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.harness import eval_seeds, p_norm, run_episodes, summarize
from few.utils.runlog import finish_run, load_config, make_run_dir, set_seeds


# ----------------------------------------------------------------------------- 1. single link
def single_link(cfg: dict, seed: int) -> pd.DataFrame:
    rows = []
    for i, rho in enumerate(cfg["loads"]):
        qs = QueueState(capacity=np.array([1]), buffer=np.array([10 ** 9]))
        stream = ArrivalStream(np.array([rho]), seed + i, chunk=4096)
        qs.advance(stream.next(2000))                         # warm-up
        T, nb = cfg["ticks"], cfg["batches"]
        per = T // nb
        bm, bw = [], []
        for _ in range(nb):
            arr = stream.next(per)[:, 0]
            q = np.empty(per)
            w = np.empty(per)
            x = qs.q[0]
            for t in range(per):                              # scalar loop: faster than QueueState for 1 arc
                w[t] = (x + arr[t]) // 1                      # tagged packet joining in this tick waits (q + a)//c
                x = max(0, x + arr[t] - 1)
                q[t] = x
            qs.q[0] = x
            bm.append(q.mean())
            bw.append(w.mean())
        bm, bw = np.array(bm), np.array(bw)
        lq_md1 = rho ** 2 / (2 * (1 - rho))
        half = 1.96 * bm.std(ddof=1) / np.sqrt(nb)
        rows.append({"load": rho, "sim_Lq": bm.mean(), "sim_Lq_ci95": half,
                     "md1_Lq": lq_md1, "mm1_Lq": rho ** 2 / (1 - rho),
                     "rel_err_vs_md1": (bm.mean() - lq_md1) / lq_md1,
                     "sim_Wq_little": bm.mean() / rho, "md1_Wq": rho / (2 * (1 - rho)),
                     "sim_tagged_wait": bw.mean(), "tagged_wait_expected": lq_md1 + rho})
    df = pd.DataFrame(rows)
    tol = {float(k): v for k, v in cfg["tolerance_rel"].items()}
    df["tolerance"] = [min(v for k, v in tol.items() if r <= k) for r in df["load"]]
    df["pass"] = df["rel_err_vs_md1"].abs() <= df["tolerance"]
    return df


# ----------------------------------------------------------------------------- 2. network
def fast_path_delays(inst, lam, paths, n_probes, warmup, seed) -> tuple[list[np.ndarray], np.ndarray]:
    """Probe delays and time-averaged queues from the fast model."""
    qs = QueueState(inst.capacity, inst.buffer)
    stream = ArrivalStream(lam, seed)
    qs.advance(stream.next(warmup))
    out = [[] for _ in paths]
    qsum, nq = np.zeros(inst.num_arcs), 0
    for _ in range(n_probes):
        for i, p in enumerate(paths):
            delay = 0
            for a in p:
                first = stream.next(1)
                t = hop_ticks(int(qs.q[a]), int(first[0, a]), int(inst.capacity[a]), int(inst.latency[a]))
                arr = np.concatenate([first, stream.next(t - 1)]) if t > 1 else first
                for row in arr:
                    qs.advance(row[None, :])
                    qsum += qs.q; nq += 1
                delay += t
            out[i].append(delay)
    return [np.asarray(x, float) for x in out], qsum / max(nq, 1)


def network(cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    path_rows, sum_rows = [], []
    attr = AttributeConfig(capacity_max=cfg["capacity_max"],
                           capacity_uniform_choices=tuple(sorted({max(1, cfg["capacity_max"] // 4),
                                                                  max(1, cfg["capacity_max"] // 2),
                                                                  cfg["capacity_max"]})))
    for topo in cfg["topologies"]:
        inst = load_regime(topo, attr, split="train", seed=seed)
        alive = np.ones(inst.num_arcs, dtype=bool)
        all_paths = static_paths(inst, alive)
        rng = np.random.default_rng(seed)
        cand = sorted(k for k, v in all_paths.items() if len(v) >= 2)
        pick = [cand[i] for i in rng.choice(len(cand), size=min(cfg["n_paths"], len(cand)), replace=False)]
        paths = [all_paths[k] for k in pick]
        static_delay = [sum(int(inst.latency[a]) for a in p) for p in paths]   # no queueing
        for load in cfg["loads"]:
            lam, info = arrival_rates(inst, alive, load)
            t0 = time.time()
            ref = run_reference(inst, info["scale"], paths, cfg["ticks"], cfg["warmup"], seed,
                                probe_every=cfg["probe_every"])
            t_ref = time.time() - t0
            n_probes = max(len(d) for d in ref["probe_delays"])
            t0 = time.time()
            fast, fast_q = fast_path_delays(inst, lam, paths, n_probes, cfg["warmup"], seed + 1)
            t_fast = time.time() - t0
            for (s, d), p, sd, rd, fd in zip(pick, paths, static_delay, ref["probe_delays"], fast):
                path_rows.append({"topology": topo, "load": load, "src": s, "dst": d, "hops": len(p),
                                  "static_delay": sd, "ref_mean_delay": rd.mean(), "fast_mean_delay": fd.mean(),
                                  "ref_n": len(rd), "fast_n": len(fd),
                                  "ref_queueing": rd.mean() - sd, "fast_queueing": fd.mean() - sd})
            pr = pd.DataFrame([r for r in path_rows if r["topology"] == topo and r["load"] == load])
            loaded = ref["mean_queue"] > 0.05
            sum_rows.append({
                "topology": topo, "load": load, "paths": len(pr),
                "delay_pearson": float(np.corrcoef(pr.ref_mean_delay, pr.fast_mean_delay)[0, 1]) if len(pr) > 2 else np.nan,
                "delay_mean_abs_rel_err": float((pr.fast_mean_delay / pr.ref_mean_delay - 1).abs().mean()),
                "queueing_ref_mean": float(pr.ref_queueing.mean()), "queueing_fast_mean": float(pr.fast_queueing.mean()),
                "queueing_share_ref": float((pr.ref_queueing / pr.ref_mean_delay).mean()),
                "arc_queue_pearson": float(np.corrcoef(ref["mean_queue"], fast_q)[0, 1]) if ref["mean_queue"].std() > 0 else np.nan,
                "arc_queue_mean_ref": float(ref["mean_queue"].mean()), "arc_queue_mean_fast": float(fast_q.mean()),
                "arcs_with_queue": int(loaded.sum()), "ref_drops": int(ref["drops"].sum()),
                "seconds_ref": round(t_ref, 1), "seconds_fast": round(t_fast, 1)})
            print(f"  network {topo} load={load}: {sum_rows[-1]}")
    return pd.DataFrame(path_rows), pd.DataFrame(sum_rows)


# ----------------------------------------------------------------------------- 3. capacity sensitivity
def capacity_sensitivity(cfg: dict, seed: int) -> pd.DataFrame:
    rows = []
    seeds = eval_seeds(cfg["episodes"])
    for topo in cfg["topologies"]:
        for cmax in cfg["capacity_max"]:
            attr = AttributeConfig(capacity_max=cmax, capacity_uniform_choices=tuple(sorted({max(1, cmax // 4), max(1, cmax // 2), cmax})))
            inst = load_regime(topo, attr, split="train", seed=seed)
            env = RoutingEnv(inst, EnvConfig(target_max_util=cfg["load"]))
            qa = summarize(run_episodes(env, QueueAwareDijkstra(), seeds))
            st = summarize(run_episodes(env, StaticDijkstra(), seeds))
            idle = RoutingEnv(inst, EnvConfig(target_max_util=0.0))
            st0 = summarize(run_episodes(idle, StaticDijkstra(), seeds))
            pn = p_norm(st, qa)
            rows.append({"topology": topo, "capacity_max": cmax, "load": cfg["load"],
                         "mean_util": env.rate_info["mean_util"],
                         "qa_delivery": qa["delivery_rate"], "qa_latency": qa["mean_latency_ticks"],
                         "static_delivery": st["delivery_rate"], "static_latency": st["mean_latency_ticks"],
                         "idle_static_latency": st0["mean_latency_ticks"],
                         "queueing_share_static": 1 - st0["mean_latency_ticks"] / st["mean_latency_ticks"],
                         "static_p_norm_delivery": pn["p_norm_delivery"], "static_p_norm_latency": pn["p_norm_latency"]})
            print(f"  capacity {topo} cmax={cmax}: {rows[-1]}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4. determinism
def determinism(cfg: dict, seed: int) -> dict:
    inst = load_regime(cfg["topology"], AttributeConfig(capacity_max=2), seed=seed)
    seeds = eval_seeds(cfg["episodes"])

    def digest(df):
        return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()

    e1 = RoutingEnv(inst, EnvConfig(p_fail=cfg["p_fail"], target_max_util=0.8))
    e2 = RoutingEnv(inst, EnvConfig(p_fail=cfg["p_fail"], target_max_util=0.8))
    a, b = run_episodes(e1, QueueAwareDijkstra(), seeds), run_episodes(e2, QueueAwareDijkstra(), seeds)
    c = run_episodes(e1, StaticDijkstra(), seeds)
    same_scen = (a[["src", "dst", "n_failed_links"]].values == c[["src", "dst", "n_failed_links"]].values).all()
    return {"replay_identical": digest(a) == digest(b), "digest": digest(a),
            "crn_same_scenarios_across_policies": bool(same_scen), "episodes": len(seeds)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/e0_validation.yaml")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config), args.variant)
    seed = int(cfg["seed"])
    set_seeds(seed)
    run = make_run_dir("e0_validation", cfg, seed)
    print("run dir:", run)
    t0 = time.time()
    sl = single_link(cfg["single_link"], seed); sl.to_csv(run / "single_link.csv", index=False)
    print(sl.to_string())
    paths, net = network(cfg["network"], seed)
    paths.to_csv(run / "network_paths.csv", index=False); net.to_csv(run / "network_summary.csv", index=False)
    cap = capacity_sensitivity(cfg["capacity_sensitivity"], seed); cap.to_csv(run / "capacity_sensitivity.csv", index=False)
    det = determinism(cfg["determinism"], seed)
    summary = {"single_link_all_pass": bool(sl["pass"].all()),
               "network_min_delay_pearson": float(net["delay_pearson"].min()),
               "network_max_mean_abs_rel_err": float(net["delay_mean_abs_rel_err"].max()),
               **{f"determinism_{k}": v for k, v in det.items()},
               "external_reference_simulator": "not run (ns-3 / RouteNet datasets not yet obtained)",
               "seconds": round(time.time() - t0, 1)}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    finish_run(run, {"summary": summary})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
