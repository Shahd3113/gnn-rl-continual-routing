"""Write the Kaggle notebooks of the compute-matched replay extension (protocol amendment A2: batched execution):

    notebooks/replay_matched_batch<k>.ipynb  (k = 1..N)  one batch of jobs per Kaggle session (sessions may run in parallel)
    notebooks/replay_matched_analyze.ipynb               pools the N batch outputs and runs the fixed analysis (no training)

Run from the repository root:  python scripts/make_kaggle_replay_matched_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCHES = json.loads((ROOT / "configs/extension/replay_matched_batches.json").read_text())

COMMON_FIND = r'''
# ---- 1. find the project (ZIP or folder) in the inputs and copy it to /tmp (Kaggle saves only /kaggle/working) --
import os, sys, glob, json, shutil, zipfile, subprocess, time, hashlib, platform
from pathlib import Path

T0 = time.time()
MARKER = 'configs/extension/replay_matched_inputs.json'
REPO = Path('/tmp/few-continual-graph-rl')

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
'''

COMMON_INSTALL = r'''
# ---- 2. install (torch is preinstalled on Kaggle; torch_geometric needs Internet) -----------------------------
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONPATH'] = str(REPO / 'src')
LOGS = Path(WORK) / LOG_DIR; LOGS.mkdir(exist_ok=True)

def run(cmd, log=None, ok_codes=(0,)) -> str:
    """Run from the project root, stream the output (and append it to a log file), stop on failure."""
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
cpu_model = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor())
VERSIONS = {'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_geometric': torch_geometric.__version__,
            'numpy': numpy.__version__, 'pandas': pandas.__version__, 'cpu_count': os.cpu_count(), 'cpu_model': cpu_model,
            'cuda_available': torch.cuda.is_available()}
print(json.dumps(VERSIONS, indent=1))
(LOGS / 'versions.json').write_text(json.dumps(VERSIONS, indent=1))
if (os.cpu_count() or 1) < 4:
    print('WARNING: fewer than 4 CPUs (GPU sessions have fewer CPUs): this batch will take longer than estimated')
P3 = 'results/continual/20261214T144744Z_seed0'
BATCH_FILE = 'configs/extension/replay_matched_batches.json'
'''

COMMON_HELPERS = r'''
# ---- helpers: find interrupted / finished replay_matched runs in /kaggle/input ----------------------------------
import yaml
TAG = '_replay_matched/'

def n_done(d: Path) -> int:
    return sum(1 for _ in (d / 'runs').rglob('summary.json')) if (d / 'runs').exists() else 0

def batch_of(cfg_text: str):
    jb = (yaml.safe_load(cfg_text) or {}).get('job_batch')
    return str(jb['name']) if jb else 'all'

def input_runs():
    """Every replay_matched run in the inputs: dicts with kind ('zip'/'folder'), where, name, batch, done."""
    out = []
    for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):
        try:
            zf = zipfile.ZipFile(z); names = zf.namelist()
        except zipfile.BadZipFile:
            continue
        for n in names:
            if n.endswith(TAG + 'config.yaml') and 'aborted' not in n:
                pre = n[: -len('config.yaml')]
                done = sum(1 for m in names if m.startswith(pre + 'runs/') and m.endswith('/summary.json'))
                out.append(dict(kind='zip', where=(z, pre), name=pre.rstrip('/').split('/')[-1],
                                batch=batch_of(zf.read(n).decode()), done=done))
    for d, _, files in os.walk(INPUT, followlinks=True):
        if Path(d).name.endswith('_replay_matched') and 'config.yaml' in files and 'aborted' not in d:
            out.append(dict(kind='folder', where=Path(d), name=Path(d).name,
                            batch=batch_of((Path(d) / 'config.yaml').read_text()), done=n_done(Path(d))))
    return out

def restore_run(c) -> Path:
    """Copy one input run into REPO/results/continual/<name> (files already there are kept)."""
    dst = REPO / 'results/continual' / c['name']
    if c['kind'] == 'zip':
        z, pre = c['where']
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                t = dst / n[len(pre):]
                if n.startswith(pre) and not n.endswith('/') and not t.exists():
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_bytes(f.read(n))
    else:
        shutil.copytree(c['where'], dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
    cfg_old = yaml.safe_load((dst / 'config.yaml').read_text())
    assert cfg_old['continual']['stage_steps'] == 118784 and cfg_old['methods'] == ['uniform'], \
        f"{c['where']} is not a replay_matched run"
    return dst

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
'''


def batch_cells(k: str) -> list[tuple[str, str]]:
    n_jobs = len(BATCHES["batches"][k])
    est = BATCHES["estimate_per_batch"][k]
    lo, hi = est["kaggle_h_ratio_3.5"], est["kaggle_h_ratio_4.4"]
    cells = [("markdown", f"""
# Compute-matched replay: batch {k} of {BATCHES['n_batches']} ({n_jobs} of the 36 jobs) — Kaggle

Exploratory extension, protocol `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md` (amendments A1, A2).
This notebook trains **only batch {k}**: {n_jobs} runs of `uniform` replay at PR-matched compute (593,920 steps each).
The {BATCHES['n_batches']} batch notebooks are independent and may run **at the same time** in separate Kaggle sessions;
`replay_matched_analyze.ipynb` then pools their outputs. Each job seeds itself, so the split changes no result.

**Input:** the dataset made from `FEW_replay_matched_kaggle.zip` (everything else is bundled and SHA256-checked).
**Settings:** Accelerator **None (CPU)** · Internet **on** · **Save Version → Save & Run All (Commit)**.
**Expected:** about {lo:.1f}–{hi:.1f} h of training + about 10 min of setup (estimate from measured Kaggle speed; see the guide).

**Output (one file to keep):** `replay_matched_batch{k}_results.zip`. While running, the batch is saved every
30 min as `replay_matched_batch{k}_checkpoint.zip`. **Resume:** attach this notebook's earlier output (or that
checkpoint uploaded as a dataset) and run again; finished jobs are skipped.
"""), ("code", f"""
# ---- settings -----------------------------------------------------------------------------------------------
BATCH = '{k}'              # do not change: this notebook's batch (configs/extension/replay_matched_batches.json)
RESUME = 'auto'            # 'auto': continue this batch from a checkpoint/results found in /kaggle/input; None: fresh
CHECKPOINT_MINUTES = 30
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = 'replay_matched_batch{k}_logs'
"""), ("code", COMMON_FIND), ("code", COMMON_INSTALL), ("code", r'''
# ---- 3. checks before any training (read-only): bundled inputs, unit tests, this batch's job plan -------------
run([sys.executable, 'scripts/verify_replay_matched_inputs.py'], 'checks.log')
run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:warnings', '-p', 'no:cacheprovider', 'tests/test_replay_matched.py'],
    'checks.log')
run([sys.executable, 'scripts/run_continual.py', '--variant', 'replay_matched', '--reuse-sequences', P3, '--dry-run',
     '--batch-file', BATCH_FILE, '--batch', BATCH], 'checks.log')
print(f'checks passed | elapsed {(time.time() - T0) / 60:.1f} min')
'''), ("code", COMMON_HELPERS), ("code", r'''
# ---- 4. train this batch (new, or resume), with a checkpoint ZIP every CHECKPOINT_MINUTES ----------------------
CKPT = Path(WORK) / f'replay_matched_batch{BATCH}_checkpoint.zip'
N_JOBS = len(json.loads((REPO / BATCH_FILE).read_text())['batches'][BATCH])

def checkpoint(run_dir: Path, dest: Path = CKPT) -> None:
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run_dir.rglob('*')):
            if f.is_file():
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
        for f in sorted(LOGS.iterdir()):
            z.write(f, Path(LOG_DIR) / f.name)
    tmp.replace(dest)
    print(f'  saved {dest.name}: {n_done(run_dir)} of {N_JOBS} jobs finished '
          f'({dest.stat().st_size / 1e6:.1f} MB) | elapsed {(time.time() - T0) / 3600:.2f} h', flush=True)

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
            print('\n'.join(lines[-8:]), flush=True)
        run_dir = run_dir or find_run()
        if run_dir and (done or time.time() - last > CHECKPOINT_MINUTES * 60):
            checkpoint(run_dir); last = time.time()
        if done:
            break
    if p.returncode != 0:
        raise RuntimeError(f'run_continual.py failed (exit {p.returncode}); see {logf}. Rerun the notebook to resume.')
    return run_dir

RUN = None
if RESUME is not None:
    mine = [c for c in input_runs() if c['batch'] == BATCH]
    if RESUME != 'auto':
        mine = [c for c in mine if str(RESUME) in str(c['where'])]
    if mine:
        best = max(mine, key=lambda c: c['done'])
        RUN = restore_run(best)
        print(f"RESUMING batch {BATCH} from {best['where']}: {n_done(RUN)} of {N_JOBS} jobs already finished (skipped)")
if RUN is not None:
    RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--resume', str(RUN),
                                '--reuse-sequences', P3], lambda: RUN)
else:
    before = set((REPO / 'results/continual').glob('*_replay_matched'))
    newest = lambda: (sorted(set((REPO / 'results/continual').glob('*_replay_matched')) - before) or [None])[-1]
    RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--variant', 'replay_matched',
                                '--reuse-sequences', P3, '--batch-file', BATCH_FILE, '--batch', BATCH], newest)
print('run:', RUN, f'| {n_done(RUN)} of {N_JOBS} jobs finished | elapsed {(time.time() - T0) / 3600:.2f} h')
assert n_done(RUN) == N_JOBS, 'not all jobs of this batch finished: rerun this notebook with this output attached'
'''), ("code", r'''
# ---- 5. the file to keep: /kaggle/working/replay_matched_batch<k>_results.zip ------------------------------
OUT = Path(WORK) / f'replay_matched_batch{BATCH}_results.zip'
checkpoint(RUN, OUT)
digest = sha256(OUT)
(Path(WORK) / f'{OUT.name}.sha256').write_text(f'{digest}  {OUT.name}\n')
if CKPT.exists():
    CKPT.unlink()          # the results ZIP holds the same run, complete
print(OUT, 'sha256', digest)
print(f'batch {BATCH} done: total elapsed {(time.time() - T0) / 3600:.2f} h')
print('/kaggle/working:', sorted(str(p.relative_to(WORK)) for p in Path(WORK).iterdir()))
''')]
    return cells


def analyze_cells() -> list[tuple[str, str]]:
    nb = BATCHES["n_batches"]
    return [("markdown", f"""
# Compute-matched replay: pool the {nb} batches and run the fixed analysis (no training) — Kaggle

Protocol `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md` (exploratory; the pre-registered PR decision stays
INCONCLUSIVE). Run this after all {nb} batch notebooks have finished.

**Inputs:** the dataset made from `FEW_replay_matched_kaggle.zip`, plus the output of each of the {nb} batch notebooks
(Add Input → Notebook Output), or the downloaded `replay_matched_batch<k>_results.zip` files uploaded as datasets.
**Settings:** Accelerator None · Internet on · a few minutes.
"""), ("code", """
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = 'replay_matched_analysis_logs'
"""), ("code", COMMON_FIND), ("code", COMMON_INSTALL), ("code", COMMON_HELPERS), ("code", r'''
# ---- 3. gather the batch runs: each batch exactly once, complete; together exactly the 36 jobs ---------------
run([sys.executable, 'scripts/verify_replay_matched_inputs.py'], 'checks.log')
B = json.loads((REPO / BATCH_FILE).read_text())['batches']
cands = input_runs()
print('found in inputs:', [(c['batch'], c['done'], c['name']) for c in cands])
RUNS, problems = [], []
full = [c for c in cands if c['batch'] == 'all' and c['done'] == 36]
if full:                       # a single-session run of all 36 jobs also works
    RUNS = [restore_run(max(full, key=lambda c: c['done']))]
else:
    for b, jobs in B.items():
        mine = [c for c in cands if c['batch'] == b]
        if not mine:
            problems.append(f'batch {b}: not found in the inputs'); continue
        best = max(mine, key=lambda c: c['done'])
        if best['done'] < len(jobs):
            problems.append(f"batch {b}: only {best['done']} of {len(jobs)} jobs finished (resume that batch)")
        RUNS.append(restore_run(best))
    names = {r.name for r in RUNS}
    if len(names) != len(RUNS):
        problems.append('two batches point to the same run folder')
if problems:
    raise SystemExit('cannot analyse yet:\n  ' + '\n  '.join(problems))
print('runs to pool:', [str(r.relative_to(REPO)) for r in RUNS])
'''), ("code", r'''
# ---- 4. analysis (fixed readouts and wording from the protocol) --------------------------------------------------
out = run([sys.executable, 'scripts/analyze_replay_matched.py', '--matched', *[str(r.relative_to(REPO)) for r in RUNS]],
          'analysis.log')
ANA = REPO / [l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip()
print('analysis:', ANA)
'''), ("code", r'''
# ---- 5. validation checks + results --------------------------------------------------------------------------
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
s = json.loads((ANA / 'summary.json').read_text())
ref = json.loads((REPO / 'results/analysis_final/20261220T210115Z_seed0/decision.json').read_text())
ck = s['checks']
VALID = {
    '36 runs finished (pooled over batches)': ck['complete'],
    'stage_steps = 118,784 in every run': ck['stage_steps_ok'],
    'stage-0 column identical to Phase 3 (pairing)': ck['stage0_max_abs_diff_vs_phase3_uniform'] < 1e-9,
    'reference uniform-PR reproduces analysis_final': abs(s['contrasts']['ref uniform-pr']['mean']
                                                          - ref['contrasts']['uniform']['mean_diff']) < 1e-12,
}
for k, v in VALID.items():
    print(('PASS ' if v else 'FAIL ') + k)
print('stage-0 max abs diff:', ck['stage0_max_abs_diff_vs_phase3_uniform'])
(LOGS / 'validation.json').write_text(json.dumps({**VALID, 'stage0_max_abs_diff': ck['stage0_max_abs_diff_vs_phase3_uniform'],
                                                 'runs': [r.name for r in RUNS]}, indent=1))
display(pd.read_csv(ANA / 'methods.csv').round(4))
display(pd.read_csv(ANA / 'contrasts.csv').round(4))
print('C-a wording (fixed rule):', s['contrasts']['C-a matched-pr']['wording'])
print('Pre-registered PR decision (unchanged):', s['preregistered_pr_decision_unchanged'])
display(Image(filename=str(ANA / 'fig_replay_matched.png')))
'''), ("code", r'''
# ---- 6. the file to keep: /kaggle/working/replay_matched_results.zip ------------------------------------------
OUT = Path(WORK) / 'replay_matched_results.zip'
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in [*RUNS, ANA]:
        for f in sorted(Path(d).rglob('*')):
            if f.is_file():
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    for f in sorted(LOGS.iterdir()):
        z.write(f, Path(LOG_DIR) / f.name)
view = Path(WORK) / 'replay_matched_view'; view.mkdir(exist_ok=True)
for f in ['summary.json', 'methods.csv', 'contrasts.csv', 'by_cluster.csv', 'fig_replay_matched.png']:
    shutil.copyfile(ANA / f, view / f)
digest = sha256(OUT)
(Path(WORK) / 'replay_matched_results.sha256').write_text(f'{digest}  {OUT.name}\n')
print(OUT, f'{OUT.stat().st_size / 1e6:.1f} MB', 'sha256', digest)
''')]


def write(cells, stem: str) -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(cells):
        src = src.strip("\n")
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    (ROOT / "notebooks" / f"{stem}.ipynb").write_text(json.dumps(nb, indent=1))


def main() -> None:
    for old in list((ROOT / "notebooks").glob("replay_matched_*.ipynb")) + list((ROOT / "notebooks").glob("replay_matched_*.py")):
        old.unlink()
    for k in BATCHES["batches"]:
        write(batch_cells(k), f"replay_matched_batch{k}")
    write(analyze_cells(), "replay_matched_analyze")
    print("wrote", sorted(p.name for p in (ROOT / "notebooks").glob("replay_matched_*.ipynb")))


if __name__ == "__main__":
    main()
