"""Natural-sequence PR extension: stage-0 reuse, dry-run plan check, exploratory analysis.

No test trains a model. The analysis tests build a synthetic "PR" run from the committed Phase 3 FT
accuracy matrices; they are skipped if those results are not present.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
CTRL = ROOT / "results/analysis_final/20261220T210115Z_seed0"
needs_p3 = pytest.mark.skipif(not (P3 / "runs").exists(), reason="Phase 3 results not present")

import run_continual as rc  # noqa: E402
import analyze_natural_pr as anp  # noqa: E402


def _seq_dir(tmp: Path, regime: str) -> Path:
    d = tmp / "seq"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sequence.json").write_text(json.dumps({"stages": [{"regime": regime}]}))
    return d


def _ckpt(path: Path, regime: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {}, "regime": regime, "encoder": "sage"}, path)


CFG = {"seeds": [0], "pretrained_runs": [], "encoder": {"single_regime_method": "sage_ppo_fdist"}, "env": {"k_hops": 2}}


def test_reuse_pretrained_is_used_and_checked(tmp_path):
    d = _seq_dir(tmp_path, "as733_base")
    reuse = tmp_path / "phase3"
    _ckpt(reuse / "pretrained/as733s577/seed0/model.pt", "as733_base")
    models, src, jobs = rc.resolve_stage0(CFG, {("Q-NAT-T", "as733s577"): d}, tmp_path / "new", reuse)
    assert src[("as733s577", 0)] == "reused_pretrained" and not jobs
    assert models[("as733s577", 0)] == (reuse / "pretrained/as733s577/seed0/model.pt").resolve()


def test_without_reuse_it_would_train_from_scratch(tmp_path):
    d = _seq_dir(tmp_path, "as733_base")
    _, src, jobs = rc.resolve_stage0(CFG, {("Q-NAT-T", "as733s577"): d}, tmp_path / "new", None)
    assert src[("as733s577", 0)] == "TRAIN_FROM_SCRATCH" and len(jobs) == 1


def test_reused_checkpoint_of_another_regime_is_refused(tmp_path):
    d = _seq_dir(tmp_path, "as733_base")
    reuse = tmp_path / "phase3"
    _ckpt(reuse / "pretrained/as733s577/seed0/model.pt", "something_else")
    with pytest.raises(RuntimeError, match="trained on regime"):
        rc.resolve_stage0(CFG, {("Q-NAT-T", "as733s577"): d}, tmp_path / "new", reuse)


@needs_p3
@pytest.mark.parametrize("reuse,code", [(True, 0), (False, 1)])
def test_dry_run_plan(reuse, code):
    before = set((ROOT / "results/continual").iterdir())
    cmd = [sys.executable, "scripts/run_continual.py", "--variant", "pr_natural", "--dry-run",
           "--reuse-sequences", str(P3)] + (["--reuse-pretrained", str(P3)] if reuse else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ,
                                                                         "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == code, r.stdout + r.stderr
    assert "9 jobs would run" in r.stdout
    assert set((ROOT / "results/continual").iterdir()) == before        # nothing written
    if reuse:
        assert "TRAIN_FROM_SCRATCH" not in r.stdout and "OK: every job" in r.stdout


def _fake_pr_run(tmp: Path, delta: float = 0.01, break_pairing: bool = False) -> Path:
    """A PR run whose accuracy matrices are FT's with +delta after stage 0 (stage-0 column unchanged)."""
    run = tmp / "pr_run"
    for seq, fams in anp.NATURAL.items():
        for fam in fams:
            for s in anp.SEEDS:
                src = P3 / "runs" / seq / fam / "ft" / f"seed{s}"
                dst = run / "runs" / seq / fam / "pr" / f"seed{s}"
                dst.mkdir(parents=True)
                a = pd.read_csv(src / "A.csv")
                a.loc[a.stage > 0, "p_norm_combined"] += delta
                if break_pairing and (seq, fam, s) == ("Q-NAT-T", "as733s577", 0):
                    a.loc[a.stage == 0, "p_norm_combined"] += 0.001
                a.to_csv(dst / "A.csv", index=False)
                meta = json.loads((src / "summary.json").read_text())
                meta["row"].update(env_steps_total=598016, stored_scenarios=12000, method="pr")
                meta["config"].update(method="pr", pr_steps=300000)
                (dst / "summary.json").write_text(json.dumps(meta))
    return run


@needs_p3
def test_analysis_on_synthetic_pr_run(tmp_path):
    out = anp.analyse(_fake_pr_run(tmp_path), P3, CTRL if CTRL.exists() else None, False,
                      results_root=tmp_path / "results")
    for f in ("per_run.csv", "by_sequence.csv", "contrasts.csv", "overhead.csv", "comparison_with_controlled.csv",
              "summary.json", "fig_natural_pr.png", "config.yaml", "meta.json"):
        assert (out / f).exists(), f
    s = json.loads((out / "summary.json").read_text())
    assert s["exploratory"] and s["complete"] and s["n_units"] == 9 and s["pairing_check"] == "passed"
    con = pd.read_csv(out / "contrasts.csv")
    ft = con[(con.family == "pooled") & (con.contrast == "ft - pr")].iloc[0]
    assert np.isclose(ft["mean"], -0.01, atol=1e-12) and ft.n_negative == 9      # by construction
    per = pd.read_csv(out / "per_run.csv")
    assert set(per.method) == {"frozen", "ft", "uniform", "dfr", "pr"} and len(per) == 45
    assert np.isclose(s["compute_ratio_pr_over_replay"], 598016 / 204800)


@needs_p3
def test_analysis_stops_when_stage0_differs(tmp_path):
    with pytest.raises(SystemExit, match="PAIRING CHECK FAILED"):
        anp.analyse(_fake_pr_run(tmp_path, break_pairing=True), P3, None, False, results_root=tmp_path / "results")


@needs_p3
def test_analysis_requires_all_units_unless_allowed(tmp_path):
    run = _fake_pr_run(tmp_path)
    shutil.rmtree(run / "runs/Q-NAT-D/geant")
    with pytest.raises(SystemExit, match="allow-incomplete"):
        anp.analyse(run, P3, None, False, results_root=tmp_path / "results")
    out = anp.analyse(run, P3, None, True, results_root=tmp_path / "results")
    assert json.loads((out / "summary.json").read_text())["n_units"] == 6
