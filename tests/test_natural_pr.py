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
import os  # noqa: E402
P3 = Path(os.environ.get("FEW_PHASE3_DIR", ROOT / "results/continual/20261214T144744Z_seed0"))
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
    cont = ROOT / "results/continual"
    before = set(cont.iterdir()) if cont.exists() else set()
    cmd = [sys.executable, "scripts/run_continual.py", "--variant", "pr_natural", "--dry-run",
           "--reuse-sequences", str(P3)] + (["--reuse-pretrained", str(P3)] if reuse else [])
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ,
                                                                         "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == code, r.stdout + r.stderr
    assert "9 jobs would run" in r.stdout
    assert (set(cont.iterdir()) if cont.exists() else set()) == before        # nothing written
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
                    a.loc[a.stage == 0, "p_norm_combined"] += 0.05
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
    assert s["pairing"]["stage0_max_abs_diff"] == 0.0 and s["pairing"]["units_identical"] == 9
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


@needs_p3
def test_small_cross_platform_drift_is_reported_not_fatal(tmp_path):
    run = _fake_pr_run(tmp_path)
    f = run / "runs/Q-NAT-D/abilene/pr/seed0/A.csv"
    a = pd.read_csv(f)
    a.loc[(a.stage == 0) & (a.regime == 1), "p_norm_combined"] += 0.005
    a.to_csv(f, index=False)
    out = anp.analyse(run, P3, None, False, results_root=tmp_path / "results")
    p = json.loads((out / "summary.json").read_text())["pairing"]
    assert np.isclose(p["stage0_max_abs_diff"], 0.005) and p["units_identical"] == 8


# ---------------------------------------------------------------- input locator (Kaggle layouts)
MAN = json.loads((ROOT / "configs/extension/natural_pr_inputs.json").read_text())


def _locate(search: Path, tmp: Path, *extra) -> tuple[int, dict]:
    out = tmp / "located.json"
    r = subprocess.run([sys.executable, "scripts/locate_natural_pr_inputs.py", "--search", str(search),
                        "--stage-dir", str(tmp / "stage"), "--out", str(out), *extra],
                       cwd=ROOT, capture_output=True, text=True)
    return r.returncode, (json.loads(out.read_text()) if out.exists() else {})


def _copy_needed(dst: Path) -> None:
    for rel in MAN["phase3"]:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(P3 / rel, dst / rel)


@needs_p3
def test_locator_finds_folder_input(tmp_path):
    _copy_needed(tmp_path / "input/my-phase3-output/few-continual-graph-rl/results/continual/20261214T144744Z_seed0")
    code, rep = _locate(tmp_path / "input", tmp_path)
    assert code == 0 and rep["phase3_source"] == "folder" and not rep["phase3_sha256_mismatch"]
    assert rep["phase2_dir"]          # inputs or bundled copy


@needs_p3
def test_locator_finds_zip_input(tmp_path):
    import zipfile
    (tmp_path / "input/ds").mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "input/ds/phase3_outputs.zip", "w") as z:
        for rel in MAN["phase3"]:
            z.write(P3 / rel, "few-continual-graph-rl/results/continual/20261214T144744Z_seed0/" + rel)
    code, rep = _locate(tmp_path / "input", tmp_path)
    assert code == 0 and rep["phase3_source"].startswith("zip:")


@needs_p3
def test_locator_stops_on_missing_checkpoint(tmp_path):
    d = tmp_path / "input/x/20261214T144744Z_seed0"
    _copy_needed(d)
    (d / "pretrained/as733s577/seed1/model.pt").unlink()
    code, rep = _locate(tmp_path / "input", tmp_path)
    assert code == 2 and "pretrained/as733s577/seed1/model.pt" in rep["phase3_missing"]


@needs_p3
def test_locator_stops_on_changed_file(tmp_path):
    d = tmp_path / "input/x/20261214T144744Z_seed0"
    _copy_needed(d)
    f = d / "runs/Q-NAT-D/geant/ft/seed0/A.csv"
    f.write_text(f.read_text() + "\n")
    code, rep = _locate(tmp_path / "input", tmp_path)
    assert code == 3 and "runs/Q-NAT-D/geant/ft/seed0/A.csv" in rep["phase3_sha256_mismatch"]
