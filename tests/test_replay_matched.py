"""Compute-matched replay extension: configuration, bundled inputs, job inputs, analysis rules.

No test trains or simulates anything. Inputs are read from the project (bundled in the Kaggle package).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_replay_matched as arm  # noqa: E402
import run_continual as rc  # noqa: E402
from few.continual.sequences import StageSequence  # noqa: E402
from few.utils.runlog import load_config  # noqa: E402

CFG = ROOT / "configs/experiments/continual.yaml"
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
PR = ROOT / "results/continual/20261220T185718Z_seed0_pr"
AF = ROOT / "results/analysis_final/20261220T210115Z_seed0"
SEQS = ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"]
FAMS = ["abilene", "geant", "germany50"]


def test_variant_matches_protocol():
    base = load_config(CFG, None)
    cfg = load_config(CFG, "replay_matched")
    assert cfg["methods"] == ["uniform"] and cfg["seeds"] == [0, 1, 2]
    assert [s["name"] for s in cfg["sequences"]] == SEQS
    assert all(s["families"] == FAMS and s["kind"] == "controlled" and s["bin"] == "large" for s in cfg["sequences"])
    c, b = cfg["continual"], base["continual"]
    assert c["stage_steps"] == 118784 and c["eval_every_updates"] == 10
    # everything else in the continual block is the Phase 3 setting
    assert {k: v for k, v in c.items() if k not in ("stage_steps", "eval_every_updates")} == \
           {k: v for k, v in b.items() if k not in ("stage_steps", "eval_every_updates")}
    assert cfg["ppo"] == base["ppo"] and cfg["encoder"] == base["encoder"] and cfg["env"] == base["env"]
    upd = cfg["ppo"]["num_envs"] * cfg["ppo"]["num_steps"]
    assert c["stage_steps"] % upd == 0 and c["stage_steps"] // upd == 58
    total = 5 * c["stage_steps"]
    pr_total = 2 * (b["pr_steps"] // upd) * upd
    assert total == 593920 and pr_total == 598016 and abs(total / pr_total - 1) < 0.01


def test_bundled_inputs_verify():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/verify_replay_matched_inputs.py")], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_job_inputs_load_without_training():
    """Each of the 36 jobs can load its sequence, references, M pairs and Phase 2 stage-0 policy."""
    cfg = load_config(CFG, "replay_matched")
    seq_dirs = {(s, f): P3 / "sequences" / s / f for s in SEQS for f in FAMS}
    models, sources, pre_jobs = rc.resolve_stage0(cfg, seq_dirs, None, None)
    assert not pre_jobs, "a stage-0 policy would be trained from scratch"
    assert set(sources.values()) == {"phase2_single_regime"}
    assert len(models) == 9
    for (s, f), d in seq_dirs.items():
        seq = StageSequence.load(d)
        K = len(seq.regimes) - 1
        assert K == 5
        refs = rc.load_refs(d, K)
        assert refs
        assert len(pd.read_csv(d / "m_pairs.csv")) > 0
    for p in models.values():
        model, meta = rc.load_model(Path(p))
        assert sum(x.numel() for x in model.parameters()) > 0


def test_cluster_ci_and_wording_rules():
    idx = pd.MultiIndex.from_tuples([(s, f, k) for s in SEQS for f in FAMS for k in range(3)],
                                    names=["sequence", "family", "seed"])
    zero = pd.Series(0.0, index=idx)
    assert arm.cluster_ci(zero) == (0.0, 0.0)
    wide = pd.DataFrame({"a": np.linspace(0, 1, len(idx)), "b": np.linspace(0, 1, len(idx))}, index=idx)
    c = arm.contrast(wide, "a", "b")
    assert c["mean"] == 0 and c["n_units"] == 36 and c["n_clusters"] == 12
    assert "consistent with a compute effect" in arm.wording(c)
    neg = {"mean": -0.02, "ci_unit": (-0.03, -0.01), "ci_cluster": (-0.03, -0.005)}
    assert "persisted at matched compute" in arm.wording(neg)
    mixed = {"mean": -0.01, "ci_unit": (-0.02, -0.001), "ci_cluster": (-0.02, 0.001)}
    assert "did not resolve" in arm.wording(mixed)
    pos_unclear = {"mean": 0.002, "ci_unit": (-0.01, 0.01), "ci_cluster": (-0.01, 0.012)}
    assert "consistent with a compute effect" in arm.wording(pos_unclear)


def test_reference_contrast_reproduces_preregistered_analysis():
    """uniform - PR computed by this script equals analysis_final's pre-registered numbers."""
    rows_u, _ = arm.collect(P3, "uniform", "uniform")
    rows_p, _ = arm.collect(PR, "pr", "pr")
    assert len(rows_u) == 36 and len(rows_p) == 36
    wide = pd.DataFrame(rows_u + rows_p).pivot_table(index=arm.KEYS, columns="method", values="acc_final")
    c = arm.contrast(wide, "uniform", "pr")
    ref = json.loads((AF / "decision.json").read_text())["contrasts"]["uniform"]
    assert c["mean"] == pytest.approx(ref["mean_diff"], abs=1e-12)
    assert c["ci_unit"][0] == pytest.approx(ref["ci95"][0], abs=1e-12)
    assert c["ci_unit"][1] == pytest.approx(ref["ci95"][1], abs=1e-12)


# ---------------------------------------------------------------- batched execution (protocol amendment A2)
BATCHES = ROOT / "configs/extension/replay_matched_batches.json"


def test_batches_cover_the_36_jobs_exactly_once():
    b = json.loads(BATCHES.read_text())
    jobs = [tuple(j) for v in b["batches"].values() for j in v]
    cfg = load_config(CFG, "replay_matched")
    want = {(s["name"], f, int(k)) for s in cfg["sequences"] for f in s["families"] for k in cfg["seeds"]}
    assert len(jobs) == 36 and set(jobs) == want
    assert all(len(v) <= 8 for v in b["batches"].values())
    # estimated training time per batch at the slowest measured-ratio bound stays under 2 h
    assert max(e["kaggle_h_ratio_4.4"] for e in b["estimate_per_batch"].values()) < 1.85


def test_load_batch_and_arguments():
    b = json.loads(BATCHES.read_text())["batches"]
    assert rc.load_batch(None, None) is None
    got = rc.load_batch(str(BATCHES), "1")
    assert got == [(q, f, int(k)) for q, f, k in b["1"]]
    with pytest.raises(SystemExit):
        rc.load_batch(str(BATCHES), None)
    with pytest.raises(SystemExit):
        rc.load_batch(str(BATCHES), "99")


def test_dry_run_of_one_batch_plans_only_its_jobs():
    b = json.loads(BATCHES.read_text())["batches"]
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_continual.py"), "--variant", "replay_matched",
                        "--reuse-sequences", str(P3), "--dry-run", "--batch-file", str(BATCHES), "--batch", "3"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert f"{len(b['3'])} jobs would run" in r.stdout


def test_pooling_batches_equals_one_folder(tmp_path):
    """Analysis of the runs split over two folders equals the analysis of the same runs in one folder."""
    b = json.loads(BATCHES.read_text())["batches"]
    first = {tuple(j) for k in ("1", "2") for j in b[k]}
    for name in ("one", "a", "b"):
        for q in SEQS:
            for f in FAMS:
                for k in range(3):
                    if name == "a" and (q, f, k) not in first or name == "b" and (q, f, k) in first:
                        continue
                    src = P3 / "runs" / q / f / "uniform" / f"seed{k}"
                    dst = tmp_path / name / "runs" / q / f / "uniform" / f"seed{k}"
                    dst.mkdir(parents=True)
                    for fn in ("summary.json", "A.csv"):
                        (dst / fn).write_bytes((src / fn).read_bytes())
    one, _ = arm.collect_matched([tmp_path / "one"])
    two, _ = arm.collect_matched([tmp_path / "a", tmp_path / "b"])
    key = lambda r: (r["sequence"], r["family"], r["seed"])
    assert sorted(one, key=key) == sorted(two, key=key) and len(two) == 36
    with pytest.raises(SystemExit):
        arm.collect_matched([tmp_path / "one", tmp_path / "a"])
