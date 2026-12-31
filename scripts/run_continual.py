"""Phase 3: E2 (forgetting per shift type) and E4 (continual methods) on stage sequences.

Steps:
1. Build every (sequence, family) stage sequence, save it under ``<run>/sequences/``, measure
   its stale-routing magnitudes (from R_0 and between consecutive stages, plus every pair for
   DFR's drift term), and compute queue-aware-Dijkstra reference episodes on the test and
   validation seeds of every regime.
2. Stage-0 policies: the single-regime policies of Phase 2 where they exist (same base
   regime, encoder, F-dist and seed); otherwise (AS-733) pre-train one per seed here.
3. One job per (sequence, family, method, seed): run the sequence, write ``A.csv`` (the
   accuracy matrix, long format), ``train_log.csv``, ``curves.csv`` (adaptation curves),
   ``dfr_log.csv``, ``replay_counts.csv``, ``summary.json`` and the final ``model.pt``.
   Finished jobs are skipped with ``--resume <run_dir>``, so a long sweep can be split
   across sessions (e.g. Kaggle's 12-hour limit).

Usage:
    python scripts/run_continual.py --variant smoke
    python scripts/run_continual.py                                  # full sweep
    python scripts/run_continual.py --sequences Q-S1 Q-S2            # a subset
    python scripts/run_continual.py --resume results/continual/<run_id>
    # final phase: periodic retraining (PR), paired with the Phase 3 runs
    python scripts/run_continual.py --variant pr --reuse-sequences results/continual/20261214T144744Z_seed0
    # extension (exploratory): PR on the 3 natural sequences, same stage-0 policies as Phase 3
    python scripts/run_continual.py --variant pr_natural --dry-run \
        --reuse-sequences results/continual/20261214T144744Z_seed0 \
        --reuse-pretrained results/continual/20261214T144744Z_seed0      # checks the plan, trains nothing
    python scripts/run_continual.py --variant pr_natural \
        --reuse-sequences results/continual/20261214T144744Z_seed0 \
        --reuse-pretrained results/continual/20261214T144744Z_seed0
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import yaml

from few.continual.runner import (ContinualConfig, env_config_for, load_model, reference_frames, run_sequence,
                                  save_model)
from few.continual.sequences import (StageSequence, as733_sequence, chain_sequence, controlled_sequence,
                                     measure_sequence, mix_sequence, natural_demand_sequence)
from few.env.routing_env import RoutingEnv
from few.eval.harness import CALIBRATION_BLOCK, eval_seeds
from few.policies.encoders import build_model
from few.policies.ppo import PPOConfig, VecRouting, train_ppo
from few.shifts.stale_routing import FrozenTable, stale_routing_magnitude
from few.utils.runlog import ROOT, finish_run, load_config, make_run_dir, set_seeds


# ---------------------------------------------------------------------- step 1: sequences
def build_task(args) -> tuple[str, str, str]:
    cfg, spec, family, out = args
    torch.set_num_threads(1)
    st = cfg["setting"]
    n, osd = int(cfg["n_shifts"]), int(cfg["order_seed"])
    kind = spec["kind"]
    if kind == "controlled":
        cal_run = ROOT / cfg["calibration_run"]
        cal_cfg = yaml.safe_load((cal_run / "config.yaml").read_text())
        mags = pd.read_csv(cal_run / "magnitudes.csv")
        if spec["shift"] == "MIX":
            seq = mix_sequence(spec["name"], family, st, cal_cfg, mags, n, spec["bin"], osd)
        else:
            seq = controlled_sequence(spec["name"], spec["shift"], family, st, cal_cfg, mags, n, spec["bin"], osd)
    elif kind == "chain":                   # revision R3: cumulative drift
        cal_run = ROOT / cfg["calibration_run"]
        cal_cfg = yaml.safe_load((cal_run / "config.yaml").read_text())
        mags = pd.read_csv(cal_run / "magnitudes.csv")
        base = None
        if cfg.get("chain_base_run"):       # R_0 saved by Phase 3 (same regime; no raw data needed on Kaggle)
            base = StageSequence.load(ROOT / cfg["chain_base_run"] / "sequences" / "Q-S1" / family).regimes[0]
        seq = chain_sequence(spec["name"], spec["shift"], family, st, cal_cfg, mags, n, spec["bin"], osd, base)
    elif kind == "natural_tm":
        seq = natural_demand_sequence(spec["name"], family, st, int(cfg["regime_seed"]), n,
                                      spec["width_hours"], spec["spacing_hours"], spec.get("start_frac", 0.0))
    elif kind == "as733":
        seq = as733_sequence(spec["name"], int(family.replace("as733s", "")), st, int(cfg["regime_seed"]), n,
                             spec["spacing_days"], spec.get("first_day", 0))
    else:
        raise ValueError(kind)
    d = Path(out) / spec["name"] / seq.family
    seq.save(d)
    ep = int(cfg["magnitude_episodes"])
    measure_sequence(seq, ep, table_seed=int(cfg["regime_seed"])).to_csv(d / "magnitudes.csv", index=False)
    # all pairs k < j (DFR drift term)
    from few.shifts.regime import family_norms
    from few.env.routing_env import EnvConfig
    ecfg = EnvConfig(norms=family_norms(seq.regimes[0]))
    seeds = eval_seeds(ep, block=CALIBRATION_BLOCK)
    rows = []
    for k in range(len(seq.regimes) - 1):
        table = FrozenTable.build(seq.regimes[k], seed=int(cfg["regime_seed"]))
        for j in range(k + 1, len(seq.regimes)):
            m = stale_routing_magnitude(seq.regimes[k], seq.regimes[j], seeds, ecfg, table=table, variants=("repair",))
            rows.append({"old": k, "new": j, "M": m["M"]})
    pd.DataFrame(rows).to_csv(d / "m_pairs.csv", index=False)
    ev = cfg["continual"]
    env_cfg = env_config_for(seq, int(cfg["env"]["k_hops"]), bool(cfg["encoder"]["fdist"]), reward_mode(cfg))
    refs = reference_frames(seq, env_cfg, int(ev["test_episodes"]), int(ev["val_episodes"]))
    for j, r in refs.items():
        r["test"].to_csv(d / f"ref_test_stage{j}.csv", index=False)
        r["val"].to_csv(d / f"ref_val_stage{j}.csv", index=False)
    print(f"  built {spec['name']:8s} {seq.family:10s}: " + " ".join(s["regime"] for s in seq.stages), flush=True)
    return spec["name"], seq.family, str(d)


def load_refs(d: Path, K: int) -> dict:
    return {j: {"test": pd.read_csv(d / f"ref_test_stage{j}.csv"), "val": pd.read_csv(d / f"ref_val_stage{j}.csv")}
            for j in range(K + 1)}


# ---------------------------------------------------------------------- step 2: stage-0 policies
def find_pretrained(cfg: dict, family: str, seed: int, base_name: str) -> Path | None:
    """A Phase 2 single-regime model with the same base regime, encoder and F-dist."""
    for run in cfg.get("pretrained_runs", []):
        p = ROOT / run / family / cfg["encoder"]["single_regime_method"] / f"seed{seed}"
        if (p / "model.pt").exists():
            s = json.loads((p / "summary.json").read_text())
            if s["regime"] != base_name or int(s["env_config"]["k_hops"]) != int(cfg["env"]["k_hops"]):
                raise RuntimeError(f"pre-trained model {p} was trained on another regime or k")
            return p / "model.pt"
    return None


def find_reused_pretrained(reuse_run: Path | None, family: str, seed: int, base_name: str) -> Path | None:
    """A stage-0 policy that an earlier continual run pre-trained itself (AS-733), so a new method is paired
    with that run. The checkpoint's own metadata must name the same base regime."""
    if reuse_run is None:
        return None
    p = (Path(reuse_run) / "pretrained" / family / f"seed{seed}" / "model.pt").resolve()
    if not p.exists():
        return None
    regime = torch.load(p, map_location="cpu").get("regime")
    if regime != base_name:
        raise RuntimeError(f"reused stage-0 model {p} was trained on regime {regime!r}, not {base_name!r}")
    return p


def resolve_stage0(cfg: dict, seq_dirs: dict, own_dir: Path | None, reuse_run: Path | None):
    """Stage-0 model per (family, seed): Phase 2 policy, else a reused earlier pre-training, else this run's
    own pre-training (to be trained). Returns (models, sources, pretrain_jobs)."""
    models, sources, pre_jobs = {}, {}, []
    for (name, fam), d in seq_dirs.items():
        seq0 = json.loads((Path(d) / "sequence.json").read_text())["stages"][0]["regime"]
        for seed in cfg["seeds"]:
            key = (fam, int(seed))
            if key in models:
                continue
            p = find_pretrained(cfg, fam, int(seed), seq0)
            src = "phase2_single_regime"
            if p is None:
                p, src = find_reused_pretrained(reuse_run, fam, int(seed), seq0), "reused_pretrained"
            if p is None:
                own = (own_dir or Path("<new run>")) / "pretrained" / fam / f"seed{seed}" / "model.pt"
                p = own
                src = "this_run_existing" if own.exists() else "TRAIN_FROM_SCRATCH"
                if not own.exists():
                    pre_jobs.append((cfg, str(d), int(seed), str(own.parent)))
            models[key], sources[key] = p, src
    return models, sources, pre_jobs


def pretrain_task(args) -> str:
    cfg, seq_dir, seed, out = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    set_seeds(int(seed))
    seq = StageSequence.load(Path(seq_dir))
    env_cfg = env_config_for(seq, int(cfg["env"]["k_hops"]), bool(cfg["encoder"]["fdist"]), reward_mode(cfg))
    inst = seq.regimes[0].to_instance()
    enc = cfg["encoder"]
    node_dim = 6 if enc["fdist"] else 5
    model = build_model(enc["kind"], node_dim, hidden=int(enc["hidden"]), layers=int(cfg["env"]["k_hops"]))
    pcfg = PPOConfig(**{**cfg["pretrain_ppo"], "eval_every_updates": 0})
    vec = VecRouting(lambda i: RoutingEnv(inst, env_cfg), pcfg.num_envs, seed=int(seed))
    t0 = time.time()
    logs = train_ppo(model, vec, pcfg, "cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(logs).to_csv(out / "train_log.csv", index=False)
    save_model(model, {"encoder": enc["kind"], "node_dim": node_dim, "hidden": int(enc["hidden"]),
                       "layers": int(cfg["env"]["k_hops"]), "regime": seq.regimes[0].name}, out / "model.pt")
    print(f"  pre-trained {seq.family} seed{seed} in {time.time() - t0:.0f}s "
          f"(final train delivery {logs[-1]['train_delivery']:.3f})", flush=True)
    return str(out / "model.pt")


# ---------------------------------------------------------------------- step 3: jobs
def reward_mode(cfg: dict) -> str:
    """Reward variant of a run (revision R1); "default" for every earlier variant."""
    return str(cfg["env"].get("reward_mode", "default"))


def arm_spec(cfg: dict, name: str) -> tuple[str, dict]:
    """A job's method name is either a base method (ft, uniform, dfr, pr) or an arm defined under ``arms:``
    (revision R5/R6): ``{name: {method: <base>, continual: {<ContinualConfig overrides>}}}``. The arm name is
    what the outputs are filed and reported under; ``summary.json`` records the resolved configuration."""
    arms = cfg.get("arms") or {}
    if name in arms:
        a = arms[name]
        return str(a["method"]), dict(a.get("continual") or {})
    return name, {}


def job(args) -> dict:
    cfg, seq_dir, method, seed, model_path, out = args
    out = Path(out)
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())["row"]
    torch.set_num_threads(int(cfg["torch_threads"]))
    seq = StageSequence.load(Path(seq_dir))
    K = len(seq.regimes) - 1
    env_cfg = env_config_for(seq, int(cfg["env"]["k_hops"]), bool(cfg["encoder"]["fdist"]), reward_mode(cfg))
    refs = load_refs(Path(seq_dir), K)
    m_pairs = pd.read_csv(Path(seq_dir) / "m_pairs.csv").set_index(["old", "new"])
    model, meta = load_model(Path(model_path))
    base, overrides = arm_spec(cfg, method)
    ccfg = ContinualConfig(**{**cfg["continual"], **overrides, "method": base, "ppo": cfg["ppo"]})
    t0 = time.time()
    def factory():
        return build_model(meta["encoder"], meta["node_dim"], hidden=meta["hidden"], layers=meta["layers"])

    res = run_sequence(seq, model, ccfg, int(seed), env_cfg, refs, m_pairs, model_factory=factory,
                       log=lambda s: print(f"  [{seq.name} {seq.family} {method} s{seed}]{s}", flush=True))
    out.mkdir(parents=True, exist_ok=True)
    for k in ("A_long", "train_log", "curves", "dfr_log", "replay_counts"):
        res[k].to_csv(out / f"{'A' if k == 'A_long' else k}.csv", index=False)
    save_model(model, meta, out / "model.pt")
    row = {"sequence": seq.name, "family": seq.family, "method": method, "base_method": base, "seed": int(seed),
           **res["metrics"],
           "wall_seconds": round(time.time() - t0, 1), "pretrained": str(model_path)}
    (out / "summary.json").write_text(json.dumps({"row": row, "config": ccfg.to_dict(), "env_config": env_cfg.__dict__,
                                                  "stages": seq.stages}, indent=1, default=str))
    print(f"  done {seq.name:8s} {seq.family:10s} {method:8s} seed{seed}: ACC {row['acc_final']:.3f} "
          f"F {row['forgetting_mean']:.3f} ({row['wall_seconds']:.0f}s)", flush=True)
    return row


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_batch(batch_file: str | None, batch: str | None) -> list[tuple[str, str, int]] | None:
    """Jobs (sequence, family, seed) of one named batch, in the file's order, or None (= all jobs).

    Batches only choose WHICH jobs a session runs and in which order. Every job seeds itself
    (runner.run_sequence: set_seeds(run_seed), then run_seed * 100 + j per stage), so its result does not depend
    on the batch, the order or the worker that runs it."""
    if not batch_file and not batch:
        return None
    if not (batch_file and batch):
        raise SystemExit("--batch-file and --batch go together")
    b = json.loads(Path(batch_file).read_text())["batches"]
    if str(batch) not in b:
        raise SystemExit(f"batch {batch!r} not in {batch_file} (has {sorted(b)})")
    # an entry is [sequence, family, seed] (every method of the variant) or [sequence, family, seed, method]
    return [(str(e[0]), str(e[1]), int(e[2])) + ((str(e[3]),) if len(e) > 3 else ()) for e in b[str(batch)]]


def dry_run(args) -> None:
    """Plan check without side effects: which sequences are reused, which stage-0 policy each job starts from,
    and whether anything would be trained from scratch. Reads files only; trains and writes nothing."""
    cfg = load_config(Path(args.config), args.variant)
    if args.pretrained_runs:
        cfg["pretrained_runs"] = [str(Path(r).resolve()) for r in args.pretrained_runs]
    manifest = json.loads(Path(args.expect_manifest).read_text())["stage0_sha256"] if args.expect_manifest else None
    specs = [s for s in cfg["sequences"] if not args.sequences or s["name"] in args.sequences]
    if not args.reuse_sequences:
        raise SystemExit("--dry-run needs --reuse-sequences (new sequences would have to be built first)")
    src = Path(args.reuse_sequences)
    seq_dirs, problems = {}, []
    for s in specs:
        for fam in s["families"]:
            d = src / "sequences" / s["name"] / fam
            need = ["sequence.json", "m_pairs.csv", "ref_test_stage0.csv", "stage0.json"]
            miss = [f for f in need if not (d / f).exists()]
            if miss:
                problems.append(f"{d}: missing {miss}")
            else:
                seq_dirs[(s["name"], fam)] = d
    models, sources, pre_jobs = resolve_stage0(cfg, seq_dirs, None, Path(args.reuse_pretrained)
                                               if args.reuse_pretrained else None)
    # the reference run's own record of which stage-0 policy each (sequence, family, seed) used
    ref = src / "summary.csv"
    ref_df = pd.read_csv(ref) if ref.exists() else None
    only = load_batch(args.batch_file, args.batch)
    if only is not None:
        unknown = [j for j in only if (j[0], j[1]) not in seq_dirs or j[2] not in [int(x) for x in cfg["seeds"]]
                   or (len(j) > 3 and j[3] not in cfg["methods"])]
        if unknown:
            problems.append(f"batch {args.batch}: jobs not in the variant: {unknown}")
        print(f"batch {args.batch} of {args.batch_file}: {len(only)} jobs")
    print(f"variant {args.variant}: methods {cfg['methods']}, seeds {cfg['seeds']}, "
          f"stage_steps {cfg['continual']['stage_steps']}, pr_steps {cfg['continual'].get('pr_steps')}")
    print(f"{'sequence':8s} {'family':10s} seed  stage-0 source         same as reference run   model")
    n_jobs = 0
    for (name, fam), d in seq_dirs.items():
        K = len(json.loads((d / "sequence.json").read_text())["stages"]) - 1
        for seed in cfg["seeds"]:
            mine = None if only is None else [e for e in only if e[:3] == (name, fam, int(seed))]
            if mine is not None and not mine:
                continue
            p, srcname = models[(fam, int(seed))], sources[(fam, int(seed))]
            same = "?"
            if manifest is not None:
                want = manifest.get(f"{fam}/seed{seed}")
                got = sha256_file(p) if Path(p).exists() else None
                same = "sha256 ok" if (want and got == want) else "SHA256 MISMATCH"
                if same != "sha256 ok":
                    problems.append(f"{name}/{fam}/seed{seed}: stage-0 {p} sha256 {got} != expected {want}")
            elif ref_df is not None and not cfg.get("pretrain_in_run"):
                r = ref_df[(ref_df.sequence == name) & (ref_df.family == fam) & (ref_df.seed == int(seed))]
                if len(r):
                    rp = Path(str(r.iloc[0]["pretrained"]))
                    tail = lambda q: Path(*Path(q).parts[-5:])      # <run id>/.../seed<k>/model.pt
                    same = "yes" if tail(rp) == tail(p) else "NO"
                    if same == "NO":
                        problems.append(f"{name}/{fam}/seed{seed}: stage-0 {p} differs from reference {rp}")
            print(f"{name:8s} {fam:10s} {seed:>4}  {srcname:22s} {same:22s}  {p}  (K={K})")
            n_jobs += len(cfg["methods"]) if mine is None or any(len(e) < 4 for e in mine) else len(mine)
    if only is not None:
        need_fs = {(e[1], e[2]) for e in only}
        pre_jobs = [pj for pj in pre_jobs if (Path(pj[3]).parent.name, int(pj[2])) in need_fs]
    if pre_jobs and cfg.get("pretrain_in_run"):
        print(f"{len(pre_jobs)} stage-0 policies will be pre-trained in this run (variant sets pretrain_in_run: "
              f"new encoder or reward, so no existing policy applies)")
        pre_jobs = []
    if pre_jobs:
        problems.append(f"{len(pre_jobs)} stage-0 policies would be TRAINED FROM SCRATCH (pass --reuse-pretrained)")
    print(f"{n_jobs} jobs would run ({len(cfg['methods'])} method(s) x {len(seq_dirs)} sequence(s) x "
          f"{len(cfg['seeds'])} seeds); nothing was trained or written.")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("OK: every job starts from the same stage-0 policy as the reference run."
          if not cfg.get("pretrain_in_run") else "OK: plan checked (stage-0 policies are pre-trained in the run).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/continual.yaml")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--resume", default=None, help="existing run directory to continue")
    ap.add_argument("--sequences", nargs="*", default=None, help="only these sequence names")
    ap.add_argument("--reuse-sequences", default=None,
                    help="earlier run directory whose sequences/ (regimes, references, M) are copied unchanged, "
                         "so new methods are paired with its runs")
    ap.add_argument("--reuse-pretrained", default=None,
                    help="earlier run directory whose pretrained/<family>/seed<k>/model.pt (stage-0 policies it "
                         "trained itself, e.g. AS-733) are reused, so new methods are paired with its runs")
    ap.add_argument("--pretrained-runs", nargs="*", default=None,
                    help="override pretrained_runs (Phase 2 single-regime run directories), e.g. on Kaggle inputs")
    ap.add_argument("--expect-manifest", default=None,
                    help="with --dry-run: JSON of expected SHA256 per stage-0 checkpoint "
                         "(configs/extension/natural_pr_inputs.json); every job's checkpoint must match")
    ap.add_argument("--batch-file", default=None,
                    help="JSON with named job batches (e.g. configs/extension/replay_matched_batches.json)")
    ap.add_argument("--batch", default=None, help="run only this batch's jobs, in the file's order")
    ap.add_argument("--dry-run", action="store_true",
                    help="print and check the job plan (sequences, stage-0 policies, jobs); create and train nothing")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    if args.resume:
        run = Path(args.resume)
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        if args.pretrained_runs:      # inputs may sit at another path in a new session (e.g. Kaggle)
            cfg["pretrained_runs"] = [str(Path(r).resolve()) for r in args.pretrained_runs]
    else:
        cfg = load_config(Path(args.config), args.variant)
        if args.pretrained_runs:
            cfg["pretrained_runs"] = [str(Path(r).resolve()) for r in args.pretrained_runs]
        for k, v in (("reuse_sequences", args.reuse_sequences), ("reuse_pretrained", args.reuse_pretrained)):
            if v:
                cfg[k] = v          # recorded in config.yaml, so --resume reuses the same inputs
        if args.batch:
            cfg["job_batch"] = {"file": args.batch_file, "name": str(args.batch)}   # --resume keeps the same batch
        run = make_run_dir("continual", cfg, int(cfg["seeds"][0]))
    set_seeds(int(cfg["seeds"][0]))
    t_start = time.time()
    specs = [s for s in cfg["sequences"] if not args.sequences or s["name"] in args.sequences]
    seq_root = run / "sequences"
    workers = int(cfg["workers"])
    if args.reuse_sequences:
        src = Path(args.reuse_sequences) / "sequences"
        for s in specs:
            for fam in s["families"]:
                dst = seq_root / s["name"] / fam
                if not dst.exists():
                    shutil.copytree(src / s["name"] / fam, dst, copy_function=shutil.copyfile)

    # 1. sequences (in batch mode only those the batch's jobs use: deterministic, so every session that builds
    #    one builds the same files; the revision analysis checks their SHA256 across sessions)
    jb = cfg.get("job_batch")
    only = load_batch(jb["file"], jb["name"]) if jb else None
    if only is not None:
        need = {(e[0], e[1]) for e in only}
        specs = [{**s, "families": [f for f in s["families"] if (s["name"], f) in need]} for s in specs]
        specs = [s for s in specs if s["families"]]
    todo = [(cfg, s, fam, str(seq_root)) for s in specs for fam in s["families"]
            if not (seq_root / s["name"] / fam / "m_pairs.csv").exists()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(build_task, todo))
    seq_dirs = {(s["name"], fam): seq_root / s["name"] / fam for s in specs for fam in s["families"]}
    mags = pd.concat([pd.read_csv(d / "magnitudes.csv") for d in seq_dirs.values()])
    mags.to_csv(run / "sequence_magnitudes.csv", index=False)

    # 2. stage-0 policies
    reuse_pre = args.reuse_pretrained or cfg.get("reuse_pretrained")
    models, _, pre_jobs = resolve_stage0(cfg, seq_dirs, run, Path(reuse_pre) if reuse_pre else None)
    if only is not None:                      # pre-train only the stage-0 policies this batch's jobs start from
        need_fs = {(e[1], e[2]) for e in only}
        pre_jobs = [pj for pj in pre_jobs if (Path(pj[3]).parent.name, int(pj[2])) in need_fs]
    if pre_jobs and cfg.get("require_pretrained"):
        raise SystemExit("this variant must reuse existing stage-0 policies, but these would be trained from scratch: "
                         + ", ".join(f"{Path(j[3]).parent.name}/seed{j[2]}" for j in pre_jobs)
                         + ". Pass --reuse-pretrained <Phase 3 run> (see --dry-run).")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(pretrain_task, pre_jobs))

    # 3. sequence runs
    jobs = [(cfg, str(d), m, int(s), str(models[(fam, int(s))]), str(run / "runs" / name / fam / m / f"seed{s}"))
            for (name, fam), d in seq_dirs.items() for m in cfg["methods"] for s in cfg["seeds"]]
    if only is not None:
        by_key = {(Path(j[1]).parent.name, Path(j[1]).name, j[3], j[2]): j for j in jobs}
        sel, missing = [], []
        for e in only:                            # this batch only, in file order (longest first)
            hit = [by_key[(e[0], e[1], e[2], m)] for m in cfg["methods"]
                   if (len(e) < 4 or e[3] == m) and (e[0], e[1], e[2], m) in by_key]
            sel += hit
            if not hit:
                missing.append(e)
        if missing:
            raise SystemExit(f"batch {jb['name']}: jobs not in the variant: {missing}")
        print(f"batch {jb['name']} of {jb['file']}: {len(sel)} of {len(by_key)} jobs", flush=True)
        jobs = sel
    print(f"{len(jobs)} sequence runs, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(job, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(run / "summary.csv", index=False)
    cols = ["acc_final", "forgetting_mean", "forgetting_base", "bwt", "zero_shot_mean", "learned_mean",
            "absorption_mean", "adapt_steps_mean"]
    agg = df.groupby(["sequence", "family", "method"])[cols].agg(["mean", "std"])
    agg.to_csv(run / "summary_by_method.csv")
    print(agg.round(3).to_string())
    finish_run(run, {"jobs": len(df), "seconds": round(time.time() - t_start, 1),
                     "pretrained": {f"{k[0]}_seed{k[1]}": str(v) for k, v in models.items()}})
    print("results:", run)


if __name__ == "__main__":
    main()
