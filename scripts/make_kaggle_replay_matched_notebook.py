"""Write notebooks/replay_matched_kaggle.ipynb and notebooks/replay_matched_kaggle.py (same cells) for running
the compute-matched replay extension on Kaggle. Run from the repository root:
    python scripts/make_kaggle_replay_matched_notebook.py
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
# Exploratory extension: compute-matched uniform replay (Kaggle)

This notebook runs the 36 new runs of `uniform` replay with PR-matched training compute (12 controlled sequences ×
seeds 0-2, 593,920 steps each vs PR's 598,016) and their analysis.
Protocol, fixed before any run: `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md` (exploratory; the
pre-registered PR decision stays INCONCLUSIVE).

**Input (right panel → Add Input):** only the dataset made from `FEW_replay_matched_kaggle.zip`. Every needed input
(Phase 3 sequences, Phase 2 stage-0 policies, Phase 3 and PR per-run results) is bundled and SHA256-checked.

**Settings:** Accelerator **None (CPU)** · **Internet on** (only for `pip install torch_geometric`) ·
run with **Save Version → Save & Run All (Commit)**. Expected about 5–6 h (estimate, see the guide; limit 12 h).

The code runs from `/tmp` (Kaggle keeps only `/kaggle/working`, and caps the number of saved output files), and the
run folder is saved as **one** file, `/kaggle/working/replay_matched_checkpoint.zip`, every 30 min and at the end.

**Resume:** if a session stops before the end, attach that version's output (or the downloaded checkpoint ZIP
uploaded as a dataset) as a second input and run again: the checkpoint is found automatically (`RESUME = 'auto'`)
and finished jobs are skipped.
""")

code("""
# ---- settings -----------------------------------------------------------------------------------------------
RUN_FULL = True            # the 36 runs + analysis
RESUME = 'auto'            # 'auto': continue from a replay_matched checkpoint/results ZIP or run folder found in
                           # /kaggle/input; None: always start a new run; or a path to a run folder or ZIP
CHECKPOINT_MINUTES = 30    # save the run folder as /kaggle/working/replay_matched_checkpoint.zip this often
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
""")

code("""
# ---- 1. find the project (ZIP or folder) in the inputs and copy it into /kaggle/working ----------------------
import os, sys, glob, json, shutil, zipfile, subprocess, time, hashlib
from pathlib import Path

T0 = time.time()
MARKER = 'configs/extension/replay_matched_inputs.json'
REPO = Path('/tmp/few-continual-graph-rl')   # not saved by Kaggle: keeps the output small

def is_project(d: Path) -> bool:
    return (d / MARKER).is_file() and (d / 'scripts/run_continual.py').is_file() and (d / 'pyproject.toml').is_file()

def find_project():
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
    raise FileNotFoundError('Project not found in /kaggle/input: attach the dataset made from FEW_replay_matched_kaggle.zip')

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
LOGS = Path(WORK) / 'replay_matched_logs'; LOGS.mkdir(exist_ok=True)

def run(cmd, log=None, ok_codes=(0,)) -> str:
    \"\"\"Run from the project root, stream the output (and append it to a log file), stop on failure.\"\"\"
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
if (os.cpu_count() or 1) < 4:
    print('WARNING: fewer than 4 CPUs; the run uses 4 worker processes and will take longer')
""")

code("""
# ---- 3. checks before any training: bundled inputs (SHA256), unit tests, job plan (all read-only) ------------
P3 = 'results/continual/20261214T144744Z_seed0'
run([sys.executable, 'scripts/verify_replay_matched_inputs.py'], 'checks.log')
run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:warnings', '-p', 'no:cacheprovider', 'tests/test_replay_matched.py'],
    'checks.log')
# every job must start from the same Phase 2 stage-0 policy as Phase 3; trains and writes nothing
run([sys.executable, 'scripts/run_continual.py', '--variant', 'replay_matched', '--reuse-sequences', P3, '--dry-run'],
    'checks.log')
print(f'checks passed | elapsed {(time.time() - T0) / 60:.1f} min')
""")

code("""
# ---- 4. the 36 runs (new, or resume), with a checkpoint ZIP every CHECKPOINT_MINUTES ----------------------
import yaml

CKPT = Path(WORK) / 'replay_matched_checkpoint.zip'
TAG = '_replay_matched/'

def n_done(d: Path) -> int:
    return sum(1 for _ in (d / 'runs').rglob('summary.json')) if (d / 'runs').exists() else 0

def checkpoint(run_dir: Path) -> None:
    \"\"\"Write the whole run folder into one ZIP (atomic replace).\"\"\"
    tmp = CKPT.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run_dir.rglob('*')):
            if f.is_file():
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    tmp.replace(CKPT)
    print(f'  checkpoint: {n_done(run_dir)} of 36 jobs finished -> {CKPT.name} '
          f'({CKPT.stat().st_size / 1e6:.1f} MB) | elapsed {(time.time() - T0) / 3600:.2f} h', flush=True)

def zip_candidates():
    \"\"\"(finished jobs, zip path, member prefix of the run folder) for every input ZIP holding a replay_matched run.\"\"\"
    out = []
    for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):
        try:
            names = zipfile.ZipFile(z).namelist()
        except zipfile.BadZipFile:
            continue
        for n in names:
            if n.endswith(TAG + 'config.yaml') and 'aborted' not in n:
                pre = n[: -len('config.yaml')]
                done = sum(1 for m in names if m.startswith(pre + 'runs/') and m.endswith('/summary.json'))
                out.append((done, z, pre))
    return out

def folder_candidates():
    return [(n_done(Path(d)), Path(d)) for d, _, files in os.walk(INPUT, followlinks=True)
            if Path(d).name.endswith('_replay_matched') and 'config.yaml' in files and 'aborted' not in d]

def restore():
    \"\"\"Copy the most advanced interrupted run from the inputs into REPO; return its path or None.\"\"\"
    if RESUME is None:
        return None
    zc, fc = zip_candidates(), folder_candidates()
    if RESUME != 'auto':
        r = Path(RESUME)
        zc = [c for c in zc if Path(c[1]) == r]
        fc = [c for c in fc if c[1] == r]
    best = max([(c[0], 'zip', c) for c in zc] + [(c[0], 'folder', c) for c in fc], key=lambda t: t[0], default=None)
    if best is None:
        if RESUME != 'auto':
            raise FileNotFoundError(f'RESUME={RESUME!r}: no replay_matched run found there')
        return None
    _, kind, c = best
    if kind == 'zip':
        _, z, pre = c
        name = pre.rstrip('/').split('/')[-1]
        dst = REPO / 'results/continual' / name
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.startswith(pre) and not n.endswith('/'):
                    t = dst / n[len(pre):]
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_bytes(f.read(n))
        src = f'{z} :: {pre}'
    else:
        src_dir = c[1]
        dst = REPO / 'results/continual' / src_dir.name
        shutil.copytree(src_dir, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
        src = str(src_dir)
    cfg_old = yaml.safe_load((dst / 'config.yaml').read_text())
    assert cfg_old['continual']['stage_steps'] == 118784 and cfg_old['methods'] == ['uniform'], \\
        f'{src} is not a replay_matched run'
    print(f'RESUMING from {src}: {n_done(dst)} of 36 jobs already finished (they are skipped)')
    return dst

def run_with_checkpoints(cmd, find_run) -> Path:
    print('$', ' '.join(map(str, cmd)), flush=True)
    logf = LOGS / 'run.log'
    with open(logf, 'a') as lf:
        p = subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, text=True,
                             env=os.environ.copy())
    pos, last, run_dir = logf.stat().st_size, time.time(), None
    while True:
        done = p.poll() is not None
        time.sleep(0 if done else 60)
        with open(logf) as f:
            f.seek(pos); new = f.read(); pos = f.tell()
        lines = [l for l in new.splitlines() if 'Warning' not in l and 'warnings.warn' not in l]
        if lines:
            print('\\n'.join(lines[-8:]), flush=True)
        run_dir = run_dir or find_run()
        if run_dir and (done or time.time() - last > CHECKPOINT_MINUTES * 60):
            checkpoint(run_dir); last = time.time()
        if done:
            break
    if p.returncode != 0:
        raise RuntimeError(f'run_continual.py failed (exit {p.returncode}); see {logf}. Rerun the notebook to resume.')
    return run_dir

if RUN_FULL:
    RUN = restore()
    if RUN is not None:
        RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--resume', str(RUN),
                                    '--reuse-sequences', P3], lambda: RUN)
    else:
        before = set((REPO / 'results/continual').glob('*_replay_matched'))
        newest = lambda: (sorted(set((REPO / 'results/continual').glob('*_replay_matched')) - before) or [None])[-1]
        RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--variant', 'replay_matched',
                                    '--reuse-sequences', P3], newest)
    print('run:', RUN, f'| {n_done(RUN)} of 36 jobs finished | elapsed {(time.time() - T0) / 3600:.2f} h')
    assert n_done(RUN) == 36, 'not all 36 jobs finished: rerun this notebook with this output attached (resume)'
""")

code("""
# ---- 5. analysis (exploratory; fixed readouts and wording from the protocol) ---------------------------------
if RUN_FULL:
    out = run([sys.executable, 'scripts/analyze_replay_matched.py', '--matched', str(RUN.relative_to(REPO))],
              'analysis.log')
    ANA = REPO / [l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip()
    print('analysis:', ANA)
""")

code("""
# ---- 6. validation checks + results ---------------------------------------------------------------------------
if RUN_FULL:
    import pandas as pd
    from IPython.display import Image, display
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
    s = json.loads((ANA / 'summary.json').read_text())
    ref = json.loads((REPO / 'results/analysis_final/20261220T210115Z_seed0/decision.json').read_text())
    ck = s['checks']
    VALID = {
        '36 runs finished': ck['complete'],
        'stage_steps = 118,784 in every run': ck['stage_steps_ok'],
        'stage-0 column identical to Phase 3 (pairing)': ck['stage0_max_abs_diff_vs_phase3_uniform'] < 1e-9,
        'reference uniform-PR reproduces analysis_final': abs(s['contrasts']['ref uniform-pr']['mean']
                                                              - ref['contrasts']['uniform']['mean_diff']) < 1e-12,
    }
    for k, v in VALID.items():
        print(('PASS ' if v else 'FAIL ') + k)
    print('stage-0 max abs diff:', ck['stage0_max_abs_diff_vs_phase3_uniform'])
    (LOGS / 'validation.json').write_text(json.dumps({**VALID, 'stage0_max_abs_diff': ck['stage0_max_abs_diff_vs_phase3_uniform']}, indent=1))
    display(pd.read_csv(ANA / 'methods.csv').round(4))
    display(pd.read_csv(ANA / 'contrasts.csv').round(4))
    print('C-a wording (fixed rule):', s['contrasts']['C-a matched-pr']['wording'])
    print('Pre-registered PR decision (unchanged):', s['preregistered_pr_decision_unchanged'])
    display(Image(filename=str(ANA / 'fig_replay_matched.png')))
""")

code("""
# ---- 7. package everything: /kaggle/working/replay_matched_results.zip (+ a few small files to view) ---------
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

if RUN_FULL:
    out = Path(WORK) / 'replay_matched_results.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for d in [RUN, ANA]:
            for f in sorted(Path(d).rglob('*')):
                if f.is_file():
                    z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
        for f in sorted(LOGS.iterdir()):
            z.write(f, Path('replay_matched_logs') / f.name)
    view = Path(WORK) / 'replay_matched_view'; view.mkdir(exist_ok=True)
    for f in ['summary.json', 'methods.csv', 'contrasts.csv', 'by_cluster.csv', 'fig_replay_matched.png']:
        shutil.copyfile(ANA / f, view / f)
    digest = sha256(out)
    (Path(WORK) / 'replay_matched_results.sha256').write_text(f'{digest}  {out.name}\\n')
    print(out, f'{out.stat().st_size / 1e6:.1f} MB', 'sha256', digest)
    print(f'total elapsed {(time.time() - T0) / 3600:.2f} h')
    print('/kaggle/working:', sorted(str(p.relative_to(WORK)) for p in Path(WORK).iterdir()))
""")


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    py = ["# Kaggle notebook cells for the compute-matched replay extension (same as replay_matched_kaggle.ipynb).\n"]
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
            py.append("# %%\n" + src + "\n")
        else:
            py.append("# %% [markdown]\n" + "".join("# " + l + "\n" for l in src.splitlines()))
        nb["cells"].append(cell)
    (ROOT / "notebooks/replay_matched_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    (ROOT / "notebooks/replay_matched_kaggle.py").write_text("\n".join(py))
    print("wrote notebooks/replay_matched_kaggle.ipynb and .py,", len(CELLS), "cells")


if __name__ == "__main__":
    main()
