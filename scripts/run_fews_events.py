"""Phase 4: FEW event dataset — histories, shift events, pre-update features and action labels.

Steps (every output is a file; finished work is skipped with ``--resume <run_dir>``):
1. **Histories** per family: h = 1 is the Phase 2 single-regime policy; h = 3 / 5 are rebuilt
   by re-running the Phase 3 Q-MIX DFR job of the same seed and saving the policy after
   stages 2 / 4. The rebuilt accuracy-matrix entries are compared with the Phase 3 ``A.csv``
   (``histories/<family>/check.json``). Dijkstra references of every history regime.
2. **Events** per family: R_new from the calibration library (+ natural TM windows), its
   Dijkstra references on the test (labels), validation (DFR probes) and feature blocks.
3. **Features** per (event, h): drift M(R_k → R_new), descriptors, behaviour, representation,
   gradient, value and cheap-probe features; and the label baseline ("before" scores on the
   test block), stored apart from the features.
4. **Labels** per (event, h, action, seed): the action on a copy of the policy, then y_G, y_F, c.

Usage:
    python scripts/run_fews_events.py --variant smoke
    python scripts/run_fews_events.py --variant pilot           # label-reliability pilot (§12)
    python scripts/run_fews_events.py                           # event dataset
    python scripts/run_fews_events.py --resume results/fews_events/<run_id>
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from few.continual.runner import ContinualConfig, load_model, run_sequence, save_model
from few.continual.sequences import StageSequence
from few.early_warning.actions import ActionConfig, RegimeSet, labels_from_scores, run_action
from few.early_warning.events import (EventSpec, base_of, build_event_regime, event_env_config, load_refs,
                                      regime_refs, save_refs, select_events)
from few.early_warning.features import drift_and_descriptors, event_features
from few.shifts.regime import Regime
from few.utils.runlog import ROOT, finish_run, load_config, make_run_dir, set_seeds


# ---------------------------------------------------------------------- helpers
def _threads(cfg: dict) -> None:
    torch.set_num_threads(int(cfg["torch_threads"]))


def env_cfg_of(cfg: dict, family: str):
    return event_env_config(base_of(cfg, family), int(cfg["k_hops"]), bool(cfg["fdist"]))


def phase3(cfg: dict) -> tuple[Path, dict]:
    run = ROOT / cfg["continual_run"]
    return run, yaml.safe_load((run / "config.yaml").read_text())


def history_info(run: Path, family: str) -> dict:
    return json.loads((run / "histories" / family / "history.json").read_text())


def history_regimes(run: Path, family: str, h: int) -> list[Regime]:
    info = history_info(run, family)
    return [Regime.load(ROOT / p) for p in info["regimes"][:h]]


def history_refs(run: Path, family: str, h: int) -> list[dict]:
    return [load_refs(run / "histories" / family / "refs" / f"stage{k}") for k in range(h)]


def event_dir(run: Path, family: str, eid: str) -> Path:
    return run / "events" / family / eid


def regime_set(cfg: dict, run: Path, family: str, eid: str, h: int) -> RegimeSet:
    hist = history_regimes(run, family, h)
    ed = event_dir(run, family, eid)
    new = Regime.load(ed / "regime")
    return RegimeSet(hist, new, history_refs(run, family, h) + [load_refs(ed)], env_cfg_of(cfg, family))


def load_policy(run: Path, family: str, h: int):
    return load_model(ROOT / history_info(run, family)["models"][str(h)])


# ---------------------------------------------------------------------- step 1: histories
def history_task(args) -> str:
    cfg, run, family = args
    _threads(cfg)
    run = Path(run)
    out = run / "histories" / family
    if (out / "history.json").exists():
        return family
    p3, p3cfg = phase3(cfg)
    hs = cfg["history"]
    seed = int(hs["seed"])
    single = None
    for r in p3cfg["pretrained_runs"]:
        p = ROOT / r / family / p3cfg["encoder"]["single_regime_method"] / f"seed{seed}" / "model.pt"
        if p.exists():
            single = p
    if single is None:
        raise RuntimeError(f"no Phase 2 single-regime policy for {family} seed {seed}")
    seq_dir = p3 / "sequences" / hs["sequence"] / family
    seq = StageSequence.load(seq_dir)
    max_h = max(int(x) for x in cfg["histories"])
    models = {"1": str(single.relative_to(ROOT))}
    check = {}
    out.mkdir(parents=True, exist_ok=True)
    if max_h > 1:
        K = max_h - 1
        sub = StageSequence(seq.name, seq.family, seq.regimes[:K + 1], seq.stages[:K + 1])
        refs = {j: {"test": pd.read_csv(seq_dir / f"ref_test_stage{j}.csv"), "val": pd.read_csv(seq_dir / f"ref_val_stage{j}.csv")}
                for j in range(K + 1)}
        m_pairs = pd.read_csv(seq_dir / "m_pairs.csv").set_index(["old", "new"])
        model, meta = load_model(single)
        ccfg = ContinualConfig(**{**p3cfg["continual"], "method": hs["method"], "ppo": p3cfg["ppo"]})
        env_cfg = env_cfg_of(cfg, family)

        def save(j: int, m) -> None:
            if j + 1 in [int(x) for x in cfg["histories"]]:
                path = out / f"h{j + 1}" / "model.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_model(m, meta, path)
                models[str(j + 1)] = str(path.relative_to(ROOT))

        res = run_sequence(sub, model, ccfg, seed, env_cfg, refs, m_pairs, on_stage_end=save,
                           log=lambda s: print(f"  [history {family}]{s}", flush=True))
        res["A_long"].to_csv(out / "A_rebuilt.csv", index=False)
        a3 = pd.read_csv(p3 / "runs" / hs["sequence"] / family / hs["method"] / f"seed{seed}" / "A.csv")
        a3 = a3[(a3.regime <= K) & (a3.stage <= K)].set_index(["regime", "stage"])["p_norm_combined"]
        mine = res["A_long"].set_index(["regime", "stage"])["p_norm_combined"]
        diff = (mine - a3.loc[mine.index]).abs()
        check = {"compared_entries": int(len(diff)), "max_abs_diff_vs_phase3": float(diff.max())}
    regs = []
    for k, r in enumerate(seq.regimes[:max_h]):
        regs.append(str((seq_dir / f"stage{k}").relative_to(ROOT)))
        rd = out / "refs" / f"stage{k}"
        if not (rd / "ref_feat.csv").exists():
            ev = cfg["episodes"]
            save_refs(regime_refs(r, env_cfg_of(cfg, family), int(ev["test"]), int(ev["val"]), int(ev["feat"])), rd)
    (out / "history.json").write_text(json.dumps({"family": family, "source": hs, "models": models, "regimes": regs,
                                                  "check": check}, indent=1))
    print(f"  history {family}: models {models}; check {check}", flush=True)
    return family


# ---------------------------------------------------------------------- step 2: events
def event_task(args) -> str:
    cfg, run, spec = args
    _threads(cfg)
    ed = event_dir(Path(run), spec["family"], spec["event_id"])
    if (ed / "ref_feat.csv").exists():
        return spec["event_id"]
    cal = ROOT / cfg["calibration_run"]
    cal_cfg = yaml.safe_load((cal / "config.yaml").read_text())
    e = EventSpec(**spec)
    reg = build_event_regime(e, cal_cfg, base_of(cfg, e.family))
    reg.save(ed / "regime")
    ev = cfg["episodes"]
    save_refs(regime_refs(reg, env_cfg_of(cfg, e.family), int(ev["test"]), int(ev["val"]), int(ev["feat"])), ed)
    return spec["event_id"]


# ---------------------------------------------------------------------- step 3: features
def feature_task(args) -> str:
    cfg, run, family, eid, h = args
    _threads(cfg)
    run = Path(run)
    out = run / "features" / family / f"{eid}_h{h}.json"
    if out.exists():
        return str(out)
    t0 = time.time()
    rs = regime_set(cfg, run, family, eid, h)
    drift, desc = drift_and_descriptors(rs.history, rs.new, rs.env_cfg, int(cfg["episodes"]["magnitude"]),
                                        int(cfg["regime_seed"]))
    model, _ = load_policy(run, family, h)
    before = rs.score_all(model, "test")
    t_desc = time.time() - t0
    feats = event_features(model, rs, [rs.ev.refs[k]["feat"] for k in range(h + 1)], cfg["features"],
                           seed=int(cfg["feature_seed"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"family": family, "event_id": eid, "h": h, "drift": {str(k): v for k, v in drift.items()},
                               "features": {**desc, **feats}, "label_before_test": {str(k): v for k, v in before.items()},
                               "seconds": {"descriptors_and_before": round(t_desc, 1),
                                           "features": round(time.time() - t0 - t_desc, 1)}}, indent=1))
    return str(out)


# ---------------------------------------------------------------------- step 4: labels
def label_task(args) -> dict | None:
    cfg, run, family, eid, h, action, seed = args
    _threads(cfg)
    run = Path(run)
    out = run / "labels" / family / eid / f"h{h}" / action / f"seed{seed}"
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())["row"]
    fj = json.loads((run / "features" / family / f"{eid}_h{h}.json").read_text())
    before = {int(k): v for k, v in fj["label_before_test"].items()}
    drift = {int(k): v for k, v in fj["drift"].items()}
    rs = regime_set(cfg, run, family, eid, h)
    model, _ = load_policy(run, family, h)
    model = copy.deepcopy(model)
    acfg = ActionConfig(**{**cfg["dfr"], **cfg["actions"][action]})
    t0 = time.time()
    res = run_action(model, rs, drift, acfg, int(seed), key=(family, eid, h, action))
    after = rs.score_all(model, "test")
    row = {"family": family, "event_id": eid, "h": int(h), "action": action, "seed": int(seed),
           **labels_from_scores(before, after, h), "c": res["steps"], "train_seconds": res["train_seconds"],
           "seconds": round(time.time() - t0, 1),
           **{f"replay_episodes_r{k}": v for k, v in sorted(res["replay_counts"].items())}}
    out.mkdir(parents=True, exist_ok=True)
    res["train_log"].to_csv(out / "train_log.csv", index=False)
    res["dfr_log"].to_csv(out / "dfr_log.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"row": row, "action_config": acfg.to_dict()}, indent=1))
    print(f"  label {eid} h{h} {action:7s} s{seed}: y_G {row['y_G']:+.3f} y_F {row['y_F']:+.3f} ({row['seconds']:.0f}s)",
          flush=True)
    return row


# ---------------------------------------------------------------------- jobs
def all_events(cfg: dict) -> list[dict]:
    cal = ROOT / cfg["calibration_run"]
    mags = pd.read_csv(cal / "magnitudes.csv")
    ev = cfg["events"]
    out = []
    for fam in cfg["families"]:
        for e in select_events(mags, fam, cfg["setting"]["name"], int(ev["per_type_bin"]), int(ev["natural"]),
                               ev.get("target_events"), int(ev["selection_seed"])):
            out.append(e.to_dict())
    return out


def label_jobs(cfg: dict, run: Path, events: list[dict]) -> list[tuple]:
    jobs = []
    for e in events:
        for h in cfg["histories"]:
            for action in cfg["actions"]:
                if action == "retrain" and int(h) not in [int(x) for x in cfg["retrain_histories"]]:
                    continue
                for s in cfg["seeds"]:
                    jobs.append((cfg, str(run), e["family"], e["event_id"], int(h), action, int(s)))
    return jobs


def _el(t0: float) -> str:
    """Elapsed wall-clock time as h:mm:ss (for progress lines only)."""
    s = int(time.time() - t0)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _progress(it, n: int, what: str, t0: float, every: int = 10) -> list:
    """Consume a map iterator, printing a progress line every ``every`` items (output only)."""
    out = []
    for i, r in enumerate(it, 1):
        out.append(r)
        if i % every == 0 or i == n:
            print(f"[{_el(t0)}]   {what} {i}/{n}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/fews_events.yaml")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--resume", default=None, help="existing run directory to continue")
    ap.add_argument("--stop-after", choices=["histories", "events", "features", "labels"], default="labels")
    args = ap.parse_args()
    if args.resume:
        run = Path(args.resume)
        cfg = yaml.safe_load((run / "config.yaml").read_text())
    else:
        cfg = load_config(Path(args.config), args.variant)
        run = make_run_dir("fews_events", cfg, int(cfg["history"]["seed"]))
    set_seeds(0)
    t0 = time.time()
    W = int(cfg["workers"])
    events = all_events(cfg)
    pd.DataFrame([{k: v for k, v in e.items() if k != "row"} for e in events]).to_csv(run / "events.csv", index=False)
    print(f"{len(events)} events, histories {cfg['histories']}, actions {list(cfg['actions'])}, seeds {cfg['seeds']}",
          flush=True)
    print(f"[{_el(t0)}] step 1/4: histories for {cfg['families']}", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        list(ex.map(history_task, [(cfg, str(run), f) for f in cfg["families"]]))
    if args.stop_after == "histories":
        return
    print(f"[{_el(t0)}] step 2/4: build {len(events)} events", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        _progress(ex.map(event_task, [(cfg, str(run), e) for e in events]), len(events), "events", t0)
    if args.stop_after == "events":
        return
    fjobs = [(cfg, str(run), e["family"], e["event_id"], int(h)) for e in events for h in cfg["histories"]]
    print(f"[{_el(t0)}] step 3/4: features for {len(fjobs)} (event, history) pairs", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        _progress(ex.map(feature_task, fjobs), len(fjobs), "features", t0)
    if args.stop_after == "features":
        return
    jobs = label_jobs(cfg, run, events)
    print(f"[{_el(t0)}] step 4/4: {len(jobs)} label jobs, {W} workers", flush=True)
    with ProcessPoolExecutor(max_workers=W) as ex:
        rows = [r for r in ex.map(label_task, jobs) if r is not None]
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
