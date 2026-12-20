"""Write notebooks/natural_pr_kaggle.ipynb and notebooks/natural_pr_kaggle.py (same cells) for running the
natural-sequence PR extension on Kaggle. Run from the repository root: python scripts/make_kaggle_natural_pr_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md("""
# Exploratory extension: periodic retraining (PR) on the 3 natural sequences (Kaggle)

This notebook runs **only** the 9 new PR runs (Q-NAT-D/abilene, Q-NAT-D/geant, Q-NAT-T/as733s577 × seeds 0-2) and
their analysis. It reuses your existing Phase 3 outputs read-only. Phase 3, the 36 controlled PR runs and every
stage-0 policy are **not** re-run or re-trained.

**Inputs (right panel → Add Input):**
1. the project ZIP `FEW_natural_pr_kaggle.zip` (uploaded as a Kaggle dataset);
2. your existing Phase 3 outputs, the dataset or notebook output that contains `20261214T144744Z_seed0`
   with `sequences/`, `pretrained/` and `runs/`. A folder or a .zip inside the input both work.

**Settings:** Accelerator **None (CPU)**; **Internet on** (only for `pip install torch_geometric`).
For the long run use **Save Version → Save & Run All (Commit)**.

The protocol, fixed before any run, is `docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md` in the project.
""")

code("""
# ---- settings -----------------------------------------------------------------------------------------------
RUN_SMOKE = False          # True: tiny-budget code-path check first (seed 0, 2 sequences). NOT a result.
RUN_FULL = True            # the 9 PR runs + analysis
PHASE3_DIR = None          # None = search /kaggle/input. Or the folder holding sequences/, pretrained/, runs/
PHASE2_DIR = None          # None = search /kaggle/input, else use the byte-identical copy bundled in the project
RESUME_RUN = None          # an interrupted run from an earlier session's output, e.g.
                           # '/kaggle/input/<earlier-output>/few-continual-graph-rl/results/continual/<id>_pr_natural'
ALLOW_HASH_MISMATCH = False  # keep False: True would run on inputs that are not provably the Phase 3 inputs
TRIM_OUTPUT = True         # last cell: delete the project's code copy from /kaggle/working, keep only the results
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
""")

code("""
# ---- 1. find the project (ZIP or folder) in the inputs and extract it into /kaggle/working ---------------------
import os, sys, glob, json, shutil, zipfile, subprocess, time, hashlib
from pathlib import Path

T0 = time.time()
MARKER = 'configs/extension/natural_pr_inputs.json'
REPO = Path(WORK) / 'few-continual-graph-rl'

def is_project(d: Path) -> bool:
    return (d / MARKER).is_file() and (d / 'scripts/run_continual.py').is_file() and (d / 'pyproject.toml').is_file()

def find_project() -> tuple[str, object]:
    for d, dirs, files in os.walk(INPUT, followlinks=True):
        if is_project(Path(d)):
            return 'folder', Path(d)
    for z in sorted(glob.glob(f'{INPUT}/**/*.zip', recursive=True)):
        try:
            names = zipfile.ZipFile(z).namelist()
        except zipfile.BadZipFile:
            continue
        hit = [n for n in names if n.endswith(MARKER)]
        if hit:
            return 'zip', (z, hit[0][: -len(MARKER)])
    raise FileNotFoundError('Project not found in /kaggle/input: attach the dataset made from FEW_natural_pr_kaggle.zip')

if is_project(REPO):
    print('project already in', REPO)
else:
    kind, where = find_project()
    if kind == 'folder':
        shutil.copytree(where, REPO, copy_function=shutil.copyfile)
    else:
        z, prefix = where
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.startswith(prefix) and not n.endswith('/'):
                    t = REPO / n[len(prefix):]
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_bytes(f.read(n))
    print(f'project copied from {kind}: {where} -> {REPO}')
os.chdir(REPO)
print('release commit:', (REPO / 'RELEASE_COMMIT').read_text().strip() if (REPO / 'RELEASE_COMMIT').exists() else '?')
""")

code("""
# ---- 2. install (torch is preinstalled on Kaggle; torch_geometric needs Internet) -----------------------------
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONPATH'] = str(REPO / 'src')
LOGS = Path(WORK) / 'natural_pr_logs'; LOGS.mkdir(exist_ok=True)

def run(cmd: list[str], log: str | None = None, ok_codes=(0,)) -> str:
    \"\"\"Run from the project root, stream the output (and copy it to a log file), stop on failure; return the output.\"\"\"
    print('$', ' '.join(map(str, cmd)), flush=True)
    lf = open(LOGS / log, 'a') if log else None
    out = []
    p = subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=os.environ.copy())
    for line in p.stdout:
        print(line, end='', flush=True)
        out.append(line)
        if lf: lf.write(line); lf.flush()
    p.wait()
    if lf: lf.close()
    if p.returncode not in ok_codes:
        raise RuntimeError(f'command failed with exit code {p.returncode}: see the output above')
    return ''.join(out)

run([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.', 'pytest', 'matplotlib', 'torch_geometric'], 'install.log')
import torch, torch_geometric, numpy, pandas
VERSIONS = {'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_geometric': torch_geometric.__version__,
            'numpy': numpy.__version__, 'pandas': pandas.__version__, 'cpu_count': os.cpu_count(),
            'cuda_available': torch.cuda.is_available()}
print(json.dumps(VERSIONS, indent=1))
(LOGS / 'versions.json').write_text(json.dumps(VERSIONS, indent=1))
""")

code("""
# ---- 3. locate and verify your existing Phase 3 outputs (read-only; stops if anything is missing/different) ---
cmd = [sys.executable, 'scripts/locate_natural_pr_inputs.py', '--search', INPUT,
       '--stage-dir', '/tmp/few_natural_pr_inputs', '--out', str(LOGS / 'inputs_located.json')]
if PHASE3_DIR: cmd += ['--phase3', PHASE3_DIR]
if PHASE2_DIR: cmd += ['--phase2', PHASE2_DIR]
if ALLOW_HASH_MISMATCH: cmd += ['--allow-hash-mismatch']
run(cmd, 'inputs.log')
LOC = json.loads((LOGS / 'inputs_located.json').read_text())
P3, P2 = LOC['phase3_dir'], LOC['phase2_dir']
print('\\nPhase 3 run :', P3, '(', LOC['phase3_source'], ')')
print('Phase 2 run :', P2, '(', LOC['phase2_source'], ')')
REUSE = ['--reuse-sequences', P3, '--reuse-pretrained', P3, '--pretrained-runs', P2]
""")

code("""
# ---- 4. fast checks: extension tests (no training) + dry run of the 9 jobs ------------------------------------
os.environ['FEW_PHASE3_DIR'] = P3
run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:warnings', '-p', 'no:cacheprovider', 'tests/test_natural_pr.py'],
    'tests.log')
# Every job must start from the Phase 3 stage-0 checkpoint (SHA256 per checkpoint); nothing is trained here.
run([sys.executable, 'scripts/run_continual.py', '--variant', 'pr_natural', '--dry-run', *REUSE,
     '--expect-manifest', MARKER], 'dry_run.log')
""")

code("""
# ---- 5. optional: tiny-budget smoke run (code path on Kaggle; NOT a result) ----------------------------------
def newest(suffix: str):
    c = sorted((REPO / 'results/continual').glob(f'*_{suffix}'))
    return c[-1] if c else None

if RUN_SMOKE:
    run([sys.executable, 'scripts/run_continual.py', '--variant', 'pr_natural_smoke', *REUSE], 'smoke.log')
    SMOKE_RUN = newest('pr_natural_smoke')
    run([sys.executable, 'scripts/analyze_natural_pr.py', '--pr', str(SMOKE_RUN), '--phase3', P3,
         '--allow-incomplete'], 'smoke.log')
    print('smoke run (not a result):', SMOKE_RUN, f'| elapsed {(time.time() - T0) / 60:.1f} min')
""")

code("""
# ---- 6. the 9 PR runs (or resume an interrupted run) ---------------------------------------------------------
if RUN_FULL:
    if RESUME_RUN:
        src = Path(RESUME_RUN)
        dst = REPO / 'results/continual' / src.name
        n = 0
        for f in src.rglob('*'):
            t = dst / f.relative_to(src)
            if f.is_file() and not t.exists():
                t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, t); n += 1
        print(f'copied {n} files of the interrupted run into {dst}; finished jobs will be skipped')
        run([sys.executable, 'scripts/run_continual.py', '--resume', str(dst), *REUSE], 'run.log')
        RUN = dst
    else:
        run([sys.executable, 'scripts/run_continual.py', '--variant', 'pr_natural', *REUSE], 'run.log')
        RUN = newest('pr_natural')
    print('PR run:', RUN, f'| elapsed {(time.time() - T0) / 3600:.2f} h')
""")

code("""
# ---- 7. analysis: tables + figure (descriptive; stops if pairing with Phase 3 fails) ------------------------
if RUN_FULL:
    out = run([sys.executable, 'scripts/analyze_natural_pr.py', '--pr', str(RUN), '--phase3', P3], 'analysis.log')
    ANA = Path([l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip())
    print('analysis:', ANA)
""")

code("""
# ---- 8. show the results -------------------------------------------------------------------------------------
if RUN_FULL:
    import pandas as pd
    from IPython.display import Image, display
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
    s = json.loads((ANA / 'summary.json').read_text())
    print('pairing:', s['pairing'])
    display(pd.read_csv(ANA / 'comparison_with_controlled.csv').round(4))
    display(pd.read_csv(ANA / 'contrasts.csv').round(4))
    print(json.dumps(s['replay_minus_pr'], indent=1))
    display(Image(filename=str(ANA / 'fig_natural_pr.png')))
""")

code("""
# ---- 9. package everything for download: /kaggle/working/natural_pr_results.zip ----------------------------
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

out = Path(WORK) / 'natural_pr_results.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    folders = [p for p in [globals().get('RUN'), globals().get('ANA'), globals().get('SMOKE_RUN')] if p]
    for d in folders:
        for f in sorted(Path(d).rglob('*')):
            if f.is_file():
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    for f in sorted(LOGS.iterdir()):
        z.write(f, Path('natural_pr_logs') / f.name)
print(out, f'{out.stat().st_size / 1e6:.1f} MB', 'sha256', sha256(out))
print(f'total elapsed {(time.time() - T0) / 3600:.2f} h')
""")

code("""
# ---- 10. keep the saved output small: remove the project's code copy, keep every result ------------------------
# (Kaggle saves all of /kaggle/working as the notebook output; the code is already in your input dataset.)
if TRIM_OUTPUT and RUN_FULL:
    keep = {Path(p) for p in [globals().get('RUN'), globals().get('ANA'), globals().get('SMOKE_RUN')] if p}
    os.chdir(WORK)
    for f in sorted(REPO.rglob('*'), reverse=True):
        if any(f == k or k in f.parents or f in k.parents for k in keep):
            continue
        if f.is_file() or f.is_symlink():
            f.unlink()
        elif f.is_dir() and not any(f.iterdir()):
            f.rmdir()
    n = sum(1 for p in Path(WORK).rglob('*') if p.is_file())
    print(f'/kaggle/working now holds {n} files:', sorted(str(p.relative_to(WORK)) for p in Path(WORK).iterdir()))
""")


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    py = ["# Kaggle notebook cells for the natural-sequence PR extension (same as natural_pr_kaggle.ipynb).\n"
          "# Paste each '# %%' block into its own cell, or import the .ipynb.\n"]
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
            py.append("# %%\n" + src + "\n")
        else:
            py.append("# %% [markdown]\n" + "".join("# " + l + "\n" for l in src.splitlines()))
        nb["cells"].append(cell)
    (ROOT / "notebooks/natural_pr_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    (ROOT / "notebooks/natural_pr_kaggle.py").write_text("\n".join(py))
    print("wrote notebooks/natural_pr_kaggle.ipynb and .py,", len(CELLS), "cells")


if __name__ == "__main__":
    main()
