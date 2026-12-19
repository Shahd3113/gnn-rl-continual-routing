"""D1 (proposal v4 addendum §3.2, amendment A1): event dataset on the selected Topology Zoo networks.

Per topology (steps are files; finished work is skipped with ``--resume <run_dir>``):
1. **Topology**: base regime (gravity demand, regime seed); magnitude M of every candidate shifted
   regime with the Phase 2 calibration protocol, binned with the fixed Phase 2 edges; the base
   (h = 1) policy, GraphSAGE-PPO + F-dist trained with the Phase 2 budget; the h = 3 policy, the base
   policy continued by DFR on a 2-shift Q-MIX sequence (Phase 3 settings); Dijkstra references.
2. **Events**: S1/S2/S3 × {small, large} × 2 draws, their regimes and Dijkstra references.
3. **Features** per (event, h): the Phase 4 zero-update tier (``run_fews_events.feature_task``).
4. **Labels** per (event, h, action, seed): ``run_fews_events.label_task`` (adapt at h = 1, 3;
   retrain at h = 1 on the first draw of each type × bin).

The run directory has the same layout as a Phase 4 event run, so steps 3–4 reuse the Phase 4 code
unchanged. Variants ``smoke`` / ``timing`` run on the spare networks (drawn after the 18), never on
calibration or test networks.

Usage::

    python scripts/run_d1_events.py --variant smoke
    python scripts/run_d1_events.py --variant timing
    python scripts/run_d1_events.py --splits calibration          # P4
    python scripts/run_d1_events.py --resume results/d1_events/<run_id>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_fews_events as P4  # noqa: E402
from calibrate_shifts import _measure, _row  # noqa: E402
from few.baselines.dijkstra import QueueAwareDijkstra  # noqa: E402
from few.continual.runner import (ContinualConfig, env_config_for, reference_frames, run_sequence,  # noqa: E402
                                  save_model)
from few.continual.sequences import mix_sequence  # noqa: E402
from few.early_warning.events import EventSpec, regime_refs, save_refs, select_events  # noqa: E402
from few.env.routing_env import EnvConfig, RoutingEnv  # noqa: E402
from few.eval.harness import CALIBRATION_BLOCK, VALIDATION_BLOCK, eval_seeds, p_norm_paired, run_episodes  # noqa: E402
from few.policies.encoders import build_model  # noqa: E402
from few.policies.ppo import ModelPolicy, PPOConfig, VecRouting, train_ppo  # noqa: E402
from few.shifts.library import controlled_regime, regime_from_row, setting_base, split_spec  # noqa: E402
from few.shifts.regime import family_norms  # noqa: E402
from few.shifts.stale_routing import FrozenTable, stale_routing_magnitude  # noqa: E402
from few.utils.runlog import finish_run, load_config, make_run_dir, set_seeds  # noqa: E402


# ---------------------------------------------------------------------- configuration helpers
def topologies(cfg: dict) -> list[dict]:
    """[{family, split}] to run. Smoke / timing use the spare networks only."""
    sel = json.loads((ROOT / cfg["topologies_file"]).read_text())
    if cfg.get("smoke_topologies"):
        used = {d["name"] for d in sel["calibration"] + sel["test"]}
        spares = [n for n in sel["draw_order"] if n not in used][: int(cfg["smoke_topologies"])]
        return [{"family": n.lower(), "split": "spare"} for n in spares]
    return [{"family": d["name"].lower(), "split": s} for s in cfg["splits"] for d in sel[s]]


def cal_cfg_of(cfg: dict) -> dict:
    """Calibration config in the form the shift library expects (generator sets of Phase 2)."""
    src = yaml.safe_load((ROOT / cfg["calibration"]["generator_sets_from"]).read_text())
    return {"seed": int(cfg["regime_seed"]), "generator_sets": src["generator_sets"],
            "generator_set": cfg["calibration"]["generator_set"]}


def bin_edges(cfg: dict) -> list[float]:
    return list(json.loads((ROOT / cfg["bins_from"]).read_text())[cfg["setting"]["name"]]["edges"])


def assign_bin(M: float, edges: list[float]) -> str:
    """Phase 2 rule: small if M <= e0, medium if e0 < M <= e1, large if M > e1."""
    return "small" if M <= edges[0] else ("medium" if M <= edges[1] else "large")


def continual_cfg(cfg: dict) -> tuple[ContinualConfig, dict]:
    src = yaml.safe_load((ROOT / cfg["history"]["continual_from"]).read_text())
    cont = {**src["continual"], **cfg["history"].get("continual_overrides", {})}
    ppo = {**src["ppo"], **cfg["history"].get("ppo_overrides", {})}
    return ContinualConfig(**{**cont, "method": "dfr", "ppo": ppo}), cont


USED_RUN_SEEDS = set(range(6))    # Phases 2-4: training / action run seeds 0-5 (Phase 4 pilot: 0-5)


def check_seed_layout(cfg: dict) -> None:
    """Amendment A2: every seed index must fit the simulator's reserved training-seed ranges and be
    disjoint from the run seeds of Phases 2-4 (so no training stream is reused and no training
    environment seed reaches the evaluation range >= 10,000,000)."""
    from few.early_warning.actions import ACTION_SEED_BASE, MEMORY_RUN_OFFSET
    from few.eval.harness import EVAL_SEED_OFFSET
    labels = [int(s) for s in cfg["seeds"]]
    hs = int(cfg["history_seed"])
    bad = [s for s in labels if not 0 <= s < 10 or s in USED_RUN_SEEDS]
    if bad or not 0 <= hs < 20 or hs in USED_RUN_SEEDS or hs in labels \
            or hs in [MEMORY_RUN_OFFSET + s for s in labels]:
        raise ValueError(f"seed layout violates amendment A2: labels {labels}, history {hs}")
    top_env = (ACTION_SEED_BASE + 10 * max(labels)) * 1000 + int(cfg["dfr"]["num_envs"])
    if top_env >= EVAL_SEED_OFFSET or (hs * 100 + 10) * 1000 >= EVAL_SEED_OFFSET:
        raise ValueError("training environment seeds would reach the evaluation range")


# ---------------------------------------------------------------------- step 1: topology
def calibrate(cfg: dict, family: str, out: Path) -> pd.DataFrame:
    """M of every candidate regime of one topology (Phase 2 protocol; regimes are not stored)."""
    p = out / "magnitudes.csv"
    if p.exists():
        return pd.read_csv(p)
    st, c = cfg["setting"], cfg["calibration"]
    cal = cal_cfg_of(cfg)
    seed = int(cfg["regime_seed"])
    base = setting_base(st, family, seed)
    ecfg = EnvConfig(norms=family_norms(base))
    seeds = eval_seeds(int(c["episodes"]), block=int(c["eval_block"]))
    table = FrozenTable.build(base, seed=seed)
    rows = [_row(st, family, base, base, "control", {"rep": 0}, _measure(base, base, seeds, ecfg, table), time.time())]
    for stype, specs in cal["generator_sets"][c["generator_set"]].items():
        for gname, spec in specs.items():
            knob, _ = split_spec(spec)
            for pi, val in enumerate(spec[knob]):
                for rep in range(int(c["reps"])):
                    t0 = time.time()
                    new = controlled_regime(base, stype, gname, spec, pi, rep, seed, st["name"], family)
                    rows.append(_row(st, family, base, new, "controlled", {"rep": rep, "magnitude_param": val},
                                     _measure(base, new, seeds, ecfg, table), t0))
    df = pd.DataFrame(rows)
    edges = bin_edges(cfg)
    df["bin"] = [assign_bin(m, edges) if k == "controlled" else None for m, k in zip(df["M"], df["kind"])]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


def train_base_policy(cfg: dict, family: str, out: Path) -> Path:
    """h = 1 policy: Phase 2 single-regime training (GraphSAGE-PPO + F-dist) on the base regime."""
    path = out / "model.pt"
    if path.exists():
        return path
    seed = int(cfg["history_seed"])
    set_seeds(seed)
    bp = cfg["base_policy"]
    base = setting_base(cfg["setting"], family, int(cfg["regime_seed"]))
    env_cfg = P4.env_cfg_of(cfg, family)
    inst = base.to_instance()
    node_dim = 6 if cfg["fdist"] else 5
    model = build_model("sage", node_dim, hidden=int(bp["hidden"]), layers=int(cfg["k_hops"]))
    val_env = RoutingEnv(inst, env_cfg)
    val_seeds = eval_seeds(int(bp["val_episodes"]), block=VALIDATION_BLOCK)
    val_ref = run_episodes(val_env, QueueAwareDijkstra(), val_seeds)

    def evaluate(m) -> dict:
        return p_norm_paired(run_episodes(val_env, ModelPolicy(m, "cpu"), val_seeds), val_ref)

    pcfg = PPOConfig(**bp["ppo"])
    vec = VecRouting(lambda i: RoutingEnv(inst, env_cfg), pcfg.num_envs, seed=seed)
    t0 = time.time()
    logs = train_ppo(model, vec, pcfg, "cpu", evaluate=evaluate)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(logs).to_csv(out / "train_log.csv", index=False)
    save_model(model, {"encoder": "sage", "node_dim": node_dim, "hidden": int(bp["hidden"]),
                       "layers": int(cfg["k_hops"]), "regime": base.name, "seed": seed}, path)
    (out / "summary.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "seed": seed,
                                                  "final_val": {k: v for k, v in logs[-1].items()
                                                                if isinstance(v, (int, float))}}, indent=1))
    return path


def build_history(cfg: dict, family: str, mags: pd.DataFrame, single: Path, out: Path) -> dict:
    """h = 3 policy: DFR on a 2-shift Q-MIX sequence (Phase 3 settings), saved after stage 2."""
    from few.continual.runner import load_model
    hs = cfg["history"]
    st = cfg["setting"]
    seq = mix_sequence("Q-MIX", family, st, cal_cfg_of(cfg), mags, int(hs["n_shifts"]), hs["bin"],
                       int(hs["order_seed"]))
    seq_dir = out / "sequence"
    seq.save(seq_dir)
    env_cfg = env_config_for(seq, int(cfg["k_hops"]), bool(cfg["fdist"]))
    ep = int(hs["magnitude_episodes"])
    seeds = eval_seeds(ep, block=CALIBRATION_BLOCK)
    ecfg = EnvConfig(norms=family_norms(seq.regimes[0]))
    rows = []
    for k in range(len(seq.regimes) - 1):
        table = FrozenTable.build(seq.regimes[k], seed=int(cfg["regime_seed"]))
        for j in range(k + 1, len(seq.regimes)):
            m = stale_routing_magnitude(seq.regimes[k], seq.regimes[j], seeds, ecfg, table=table, variants=("repair",))
            rows.append({"old": k, "new": j, "M": m["M"]})
    m_pairs = pd.DataFrame(rows)
    m_pairs.to_csv(seq_dir / "m_pairs.csv", index=False)
    ccfg, cont = continual_cfg(cfg)
    refs = reference_frames(seq, env_cfg, int(cont["test_episodes"]), int(cont["val_episodes"]))
    model, meta = load_model(single)
    models = {"1": str(single.relative_to(ROOT))}
    hist = [int(x) for x in cfg["histories"]]

    def save(j: int, m) -> None:
        if j + 1 in hist:
            path = out / f"h{j + 1}" / "model.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_model(m, meta, path)
            models[str(j + 1)] = str(path.relative_to(ROOT))

    res = run_sequence(seq, model, ccfg, int(cfg["history_seed"]), env_cfg, refs,
                       m_pairs.set_index(["old", "new"]), on_stage_end=save,
                       log=lambda s: print(f"  [history {family}]{s}", flush=True))
    res["A_long"].to_csv(out / "A.csv", index=False)
    return {"models": models, "regimes": [str((seq_dir / f"stage{k}").relative_to(ROOT)) for k in range(max(hist))],
            "sequence": seq.stages}


def topology_task(args) -> str:
    cfg, run, family = args
    P4._threads(cfg)
    run = Path(run)
    hdir = run / "histories" / family
    if (hdir / "history.json").exists():
        return family
    t0 = time.time()
    mags = calibrate(cfg, family, run / "calibration" / family)
    t_cal = time.time() - t0
    single = train_base_policy(cfg, family, hdir / "h1")
    t_pol = time.time() - t0 - t_cal
    info = build_history(cfg, family, mags, single, hdir)
    t_hist = time.time() - t0 - t_cal - t_pol
    env_cfg = P4.env_cfg_of(cfg, family)
    ev = cfg["episodes"]
    for k, rp in enumerate(info["regimes"]):
        rd = hdir / "refs" / f"stage{k}"
        if not (rd / "ref_feat.csv").exists():
            from few.shifts.regime import Regime
            save_refs(regime_refs(Regime.load(ROOT / rp), env_cfg, int(ev["test"]), int(ev["val"]), int(ev["feat"])), rd)
    secs = {"calibration": round(t_cal, 1), "base_policy": round(t_pol, 1), "history": round(t_hist, 1),
            "refs": round(time.time() - t0 - t_cal - t_pol - t_hist, 1)}
    (hdir / "history.json").write_text(json.dumps({"family": family, "models": info["models"],
                                                   "regimes": info["regimes"], "sequence": info["sequence"],
                                                   "seconds": secs}, indent=1, default=str))
    print(f"  topology {family}: {secs}", flush=True)
    return family


# ---------------------------------------------------------------------- step 2: events
def select_topology_events(cfg: dict, run: Path, family: str) -> list[dict]:
    """S1/S2/S3 × {small, large} × ``per_type_bin`` draws (Phase 4 selection rule within each bin).

    Amendment A2 (shortfall rule): where a (type, bin) cell holds fewer distinct regimes than
    ``per_type_bin``, it is filled with the same type's distinct regimes nearest to that bin from
    outside it (lowest M for ``small``, highest M for ``large``), never reusing a regime; the actual
    bin is kept in ``bin`` and the requested one in ``bin_requested``. A type with too few distinct
    regimes in total gives fewer events (reported in ``events.csv``).
    """
    from few.early_warning.events import _distinct
    mags = pd.read_csv(run / "calibration" / family / "magnitudes.csv")
    ev = cfg["events"]
    n = int(ev["per_type_bin"])
    ctrl = mags[(mags["kind"] == "controlled") & (mags["setting"] == cfg["setting"]["name"])].copy()
    for col in ("window_new", "params"):          # no natural rows on Zoo networks (columns select_events reads)
        if col not in ctrl:
            ctrl[col] = np.nan
    picked = select_events(ctrl[ctrl["bin"].isin(ev["bins"])], family, cfg["setting"]["name"], n, 0, None,
                           int(cfg["selection_seed"]))
    out = [{**e.to_dict(), "bin_requested": e.bin} for e in picked]
    used = {e["regime"] for e in out}
    for t in ("S1", "S2", "S3"):
        pool = _distinct(ctrl[ctrl["shift"] == t])
        for b in ev["bins"]:
            have = sum(1 for e in out if e["shift"] == t and e["bin_requested"] == b)
            if have >= n:
                continue
            cand = pool[(pool["bin"] != b) & ~pool["new"].isin(used)].sort_values(["M", "new"], ascending=(b == "small"))
            for _, r in cand.head(n - have).iterrows():
                d = EventSpec("", family, "controlled", t, r["bin"], r["new"], float(r["M"]), -1, r.to_dict()).to_dict()
                out.append({**d, "bin_requested": b})
                used.add(r["new"])
    order = {(t, b): i for i, (t, b) in enumerate((t, b) for t in ("S1", "S2", "S3") for b in ev["bins"])}
    out.sort(key=lambda e: order[(e["shift"], e["bin_requested"])])
    nd = int(cfg["retrain"]["draws_per_type_bin"])
    seen: dict = {}
    for k, e in enumerate(out):
        e["event_id"] = f"{family}_e{k:02d}"
        key = (e["shift"], e["bin_requested"])
        seen[key] = seen.get(key, 0) + 1
        e["retrain"] = seen[key] <= nd
    if cfg.get("timing_events"):
        out = out[: int(cfg["timing_events"])]
    return out


def event_task(args) -> str:
    cfg, run, spec = args
    P4._threads(cfg)
    ed = P4.event_dir(Path(run), spec["family"], spec["event_id"])
    if (ed / "ref_feat.csv").exists():
        return spec["event_id"]
    e = EventSpec(**{k: v for k, v in spec.items() if k not in ("retrain", "bin_requested")})
    base = setting_base(cfg["setting"], e.family, int(cfg["regime_seed"]))
    reg = regime_from_row(e.row, cal_cfg_of(cfg), base)
    reg.save(ed / "regime")
    ev = cfg["episodes"]
    save_refs(regime_refs(reg, P4.env_cfg_of(cfg, e.family), int(ev["test"]), int(ev["val"]), int(ev["feat"])), ed)
    return spec["event_id"]


# ---------------------------------------------------------------------- jobs
def label_jobs(cfg: dict, run: Path, events: list[dict]) -> list[tuple]:
    jobs = []
    for e in events:
        for h in cfg["histories"]:
            for action in cfg["actions"]:
                if action == "retrain" and (int(h) not in [int(x) for x in cfg["retrain"]["histories"]]
                                            or not e["retrain"]):
                    continue
                for s in cfg["seeds"]:
                    jobs.append((cfg, str(run), e["family"], e["event_id"], int(h), action, int(s)))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/d1_events.yaml")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--splits", nargs="*", default=None, help="override the config's splits")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--stop-after", choices=["topologies", "events", "features", "labels"], default="labels")
    args = ap.parse_args()
    if args.resume:
        run = Path(args.resume)
        cfg = yaml.safe_load((run / "config.yaml").read_text())
    else:
        cfg = load_config(Path(args.config), args.variant)
        if args.splits:
            cfg["splits"] = args.splits
        run = make_run_dir("d1_events", cfg, int(cfg["history_seed"]))
    check_seed_layout(cfg)
    set_seeds(0)
    t0 = time.time()
    W = int(cfg["workers"])
    topos = topologies(cfg)
    fams = [t["family"] for t in topos]
    pd.DataFrame(topos).to_csv(run / "topologies.csv", index=False)
    print(f"{len(fams)} topologies: {fams}", flush=True)
    print(f"[{P4._el(t0)}] step 1/4: calibration, base policy, history per topology", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        P4._progress(ex.map(topology_task, [(cfg, str(run), f) for f in fams]), len(fams), "topologies", t0, 1)
    if args.stop_after == "topologies":
        return
    events = [e for f in fams for e in select_topology_events(cfg, run, f)]
    ev_df = pd.DataFrame([{k: v for k, v in e.items() if k != "row"} for e in events])
    ev_df.to_csv(run / "events.csv", index=False)
    short = ev_df.groupby("family").size()
    print(f"[{P4._el(t0)}] step 2/4: build {len(events)} events (per topology: {short.to_dict()})", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        P4._progress(ex.map(event_task, [(cfg, str(run), e) for e in events]), len(events), "events", t0)
    if args.stop_after == "events":
        return
    fjobs = [(cfg, str(run), e["family"], e["event_id"], int(h)) for e in events for h in cfg["histories"]]
    print(f"[{P4._el(t0)}] step 3/4: features for {len(fjobs)} (event, history) pairs", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        P4._progress(ex.map(P4.feature_task, fjobs), len(fjobs), "features", t0)
    if args.stop_after == "features":
        return
    jobs = label_jobs(cfg, run, events)
    print(f"[{P4._el(t0)}] step 4/4: {len(jobs)} label jobs, {W} workers", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        rows = [r for r in ex.map(P4.label_task, jobs) if r is not None]
    pd.DataFrame(rows).to_csv(run / "labels.csv", index=False)
    feats = []
    for e in events:
        for h in cfg["histories"]:
            fj = json.loads((run / "features" / e["family"] / f"{e['event_id']}_h{h}.json").read_text())
            feats.append({"family": e["family"], "event_id": e["event_id"], "h": int(h), **fj["features"],
                          **{f"drift_r{k}": v for k, v in fj["drift"].items()}})
    pd.DataFrame(feats).to_csv(run / "features.csv", index=False)
    finish_run(run, {"label_jobs": len(rows), "seconds": round(time.time() - t0, 1)})
    print("results:", run)


if __name__ == "__main__":
    main()
