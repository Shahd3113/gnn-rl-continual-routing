"""Phase 3, E1 (RQ1/H1): zero-shot absorption of single-regime policies under S1/S2/S3.

Each Phase 2 single-regime policy (trained on the base regime R_old of its topology) is
tested **without any update** on shifted regimes of the calibration library: up to
``regimes_per_cell`` distinct regimes per (shift type × magnitude bin) and topology, plus
the identity (R_old itself). Scores are P_norm against queue-aware Dijkstra re-planned on
each regime, on the test seed block, with common random numbers across all policies.

Outputs in ``results/absorption/<run_id>/``: ``regimes.csv`` (selected regimes and their M),
``absorption.csv`` (one row per policy × regime), ``summary_by_cell.csv``.

Usage:
    python scripts/eval_absorption.py --variant smoke
    python scripts/eval_absorption.py
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from few.baselines.dijkstra import QueueAwareDijkstra, StaticDijkstra
from few.continual.runner import load_model
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.batched import run_episodes_batched
from few.eval.harness import TEST_BLOCK, eval_seeds, p_norm_paired, run_episodes, summarize
from few.shifts.library import crc_key, regime_from_row, setting_base
from few.shifts.regime import Regime, family_norms
from few.utils.runlog import ROOT, finish_run, load_config, make_run_dir, set_seeds


def select_regimes(mags: pd.DataFrame, topo: str, setting: str, n: int, seed: int) -> pd.DataFrame:
    """Up to ``n`` distinct regimes per (shift type, bin), chosen at random (seeded)."""
    c = mags[(mags["kind"] == "controlled") & (mags["family"] == topo) & (mags["setting"] == setting)].copy()
    c["ident"] = list(zip(c["generator"], c["magnitude_param"].astype(float), c["M"].round(9)))
    c = c.drop_duplicates("ident")
    out = []
    for (stype, b), g in c.groupby(["shift", "bin"]):
        rng = np.random.default_rng(crc_key(seed, topo, stype, b))
        out.append(g.iloc[rng.permutation(len(g))[:n]])
    return pd.concat(out).drop(columns="ident")


def prepare_task(args) -> list[dict]:
    """Rebuild the selected regimes of one topology, save them and their Dijkstra references."""
    cfg, topo, rows, out = args
    torch.set_num_threads(1)
    cal_run = ROOT / cfg["calibration_run"]
    cal_cfg = yaml.safe_load((cal_run / "config.yaml").read_text())
    base = setting_base(cfg["setting"], topo, int(cfg["regime_seed"]))
    ecfg = EnvConfig(k_hops=int(cfg["k_hops"]), norms=family_norms(base))
    seeds = eval_seeds(int(cfg["test_episodes"]), TEST_BLOCK)
    d = Path(out) / topo
    meta = []
    regs = [("identity", base, {"shift": "none", "generator": "identity", "magnitude_param": 0.0, "bin": "identity",
                                "M": 0.0, "rep": 0})]
    for r in rows:
        regs.append((r["new"], regime_from_row(r, cal_cfg, base), r))
    for name, reg, r in regs:
        reg.save(d / name)
        env = RoutingEnv(reg.to_instance(), ecfg)
        ref = run_episodes(env, QueueAwareDijkstra(), seeds)
        ref.to_csv(d / f"{name}_ref.csv", index=False)
        st = run_episodes(env, StaticDijkstra(), seeds)
        pp = p_norm_paired(st, ref)
        meta.append({"topology": topo, "regime": name, "shift": r["shift"], "generator": r["generator"],
                     "magnitude_param": float(r["magnitude_param"]), "rep": int(r["rep"]), "bin": r["bin"],
                     "M": float(r["M"]), "ref_delivery": float(ref["delivered"].mean()),
                     "static_dijkstra_p_norm_combined": pp["p_norm_combined"]})
    print(f"  prepared {topo}: {len(regs)} regimes", flush=True)
    return meta


def find_model(cfg: dict, topo: str, method: str, seed: int) -> Path:
    for run in cfg["model_runs"]:
        p = ROOT / run / topo / method / f"seed{seed}"
        if (p / "model.pt").exists():
            return p
    raise FileNotFoundError(f"no single-regime model for {topo}/{method}/seed{seed} in {cfg['model_runs']}")


def eval_task(args) -> list[dict]:
    cfg, topo, method, seed, regimes, out = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    set_seeds(int(seed))
    p = find_model(cfg, topo, method["name"], int(seed))
    model, meta = load_model(p / "model.pt")
    summ = json.loads((p / "summary.json").read_text())
    base = setting_base(cfg["setting"], topo, int(cfg["regime_seed"]))
    if summ["regime"] != base.name:
        raise RuntimeError(f"{p} was trained on {summ['regime']}, expected {base.name}")
    ecfg = EnvConfig(k_hops=int(cfg["k_hops"]), use_distance_feature=bool(method["fdist"]), norms=family_norms(base))
    rows = []
    d = Path(out) / topo
    for name in regimes:
        reg = Regime.load(d / name)
        ref = pd.read_csv(d / f"{name}_ref.csv")
        inst = reg.to_instance()
        df = run_episodes_batched(lambda: RoutingEnv(inst, ecfg), model, list(ref["seed"]), width=32)
        pp = p_norm_paired(df, ref)
        s = summarize(df)
        rows.append({"topology": topo, "method": method["name"], "encoder": method["encoder"],
                     "fdist": bool(method["fdist"]), "trainer": method["trainer"], "seed": int(seed), "regime": name,
                     "p_norm_combined": pp["p_norm_combined"], "p_norm_delivery": pp["p_norm_delivery"],
                     "p_norm_latency_paired": pp["p_norm_latency_paired"], "delivery": s["delivery_rate"],
                     "dead_ends": int((df["outcome"] == "dead_end").sum()), "model": str(p)})
    print(f"  evaluated {topo:10s} {method['name']:22s} seed{seed}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/absorption.yaml")
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(Path(args.config), args.variant)
    set_seeds(int(cfg["seeds"][0]))
    run = make_run_dir("absorption", cfg, int(cfg["seeds"][0]))
    t0 = time.time()
    mags = pd.read_csv(ROOT / cfg["calibration_run"] / "magnitudes.csv")
    lib = run / "regimes"
    tasks = []
    for topo in cfg["topologies"]:
        sel = select_regimes(mags, topo, cfg["setting"]["name"], int(cfg["regimes_per_cell"]), int(cfg["selection_seed"]))
        tasks.append((cfg, topo, [r.to_dict() for _, r in sel.iterrows()], str(lib)))
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        meta = [m for res in ex.map(prepare_task, tasks) for m in res]
    regs = pd.DataFrame(meta)
    regs.to_csv(run / "regimes.csv", index=False)
    jobs = [(cfg, topo, m, int(s), list(regs[regs.topology == topo]["regime"]), str(lib))
            for topo in cfg["topologies"] for m in cfg["methods"] for s in cfg["seeds"]]
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        rows = [r for res in ex.map(eval_task, jobs) for r in res]
    df = pd.DataFrame(rows).merge(regs, on=["topology", "regime"], how="left")
    ident = df[df.regime == "identity"][["topology", "method", "seed", "p_norm_combined"]].rename(
        columns={"p_norm_combined": "p_norm_identity"})
    df = df.merge(ident, on=["topology", "method", "seed"], how="left")
    df["retained"] = df["p_norm_combined"] / df["p_norm_identity"]
    df.to_csv(run / "absorption.csv", index=False)
    cell = df[df.regime != "identity"].groupby(["topology", "method", "shift", "bin"])[
        ["p_norm_combined", "retained", "M", "static_dijkstra_p_norm_combined"]].mean()
    cell.to_csv(run / "summary_by_cell.csv")
    pooled = df[df.regime != "identity"].groupby(["method", "shift", "bin"])["p_norm_combined"].mean().unstack("bin")
    print(pooled.round(3).to_string())
    finish_run(run, {"rows": int(len(df)), "regimes": int(len(regs)), "seconds": round(time.time() - t0, 1)})
    print("results:", run)


if __name__ == "__main__":
    main()
