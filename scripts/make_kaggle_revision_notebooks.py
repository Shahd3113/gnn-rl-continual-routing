"""Write the Kaggle notebooks of the revision package (docs/research/REVISION_PROTOCOL.md):

    notebooks/revision/<variant>_b<k>.ipynb   one batch of one variant per Kaggle session (no editing needed)
    notebooks/revision/rev_ns3.ipynb          R2: ns-3 cross-simulator validation
    notebooks/revision/rev_ns3_heavy.ipynb    R2-H (amendment A1): ns-3 check at heavy load (queueing, loss)
    notebooks/revision/rev_analyze.ipynb      pools every finished batch and runs scripts/analyze_revision.py

    python scripts/make_kaggle_revision_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "revision"
PLAN = json.loads((ROOT / "configs/extension/revision/plan.json").read_text())
ZIPNAME = "FEW_revision_kaggle.zip"

FIND = r'''
# ---- 1. find the project (ZIP or folder) in the inputs and copy it to /tmp ----------------------------------
import os, sys, glob, json, shutil, zipfile, subprocess, time, hashlib, platform
from pathlib import Path
T0 = time.time()
MARKER = 'configs/extension/revision_inputs.json'
REPO = Path('/tmp/few-continual-graph-rl')

def is_project(d: Path) -> bool:
    return (d / MARKER).is_file() and (d / 'scripts/run_continual.py').is_file()

def find_project():
    for d, _, _ in os.walk(INPUT, followlinks=True):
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
    raise FileNotFoundError('Project not found in /kaggle/input: attach the dataset made from ''' + ZIPNAME + r'''')

if not is_project(REPO):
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
    print('project copied from', kind, where)
os.chdir(REPO)
print('release commit:', (REPO / 'RELEASE_COMMIT').read_text().strip() if (REPO / 'RELEASE_COMMIT').exists() else '?')
'''

INSTALL = r'''
# ---- 2. install (torch is preinstalled on Kaggle; torch_geometric needs Internet) -----------------------------
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONPATH'] = str(REPO / 'src')
LOGS = Path(WORK) / LOG_DIR; LOGS.mkdir(exist_ok=True)

def run(cmd, log=None) -> str:
    print('$', ' '.join(map(str, cmd)), flush=True)
    lf = open(LOGS / log, 'a') if log else None
    out = []
    p = subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=os.environ.copy())
    for line in p.stdout:
        if 'Warning' in line or 'warnings.warn' in line or 'materialize symbols' in line:
            continue
        print(line, end='', flush=True); out.append(line)
        if lf: lf.write(line); lf.flush()
    p.wait()
    if lf: lf.close()
    if p.returncode != 0:
        raise RuntimeError(f'command failed with exit code {p.returncode}: see the output above')
    return ''.join(out)

run([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.', 'pytest', 'matplotlib', 'torch_geometric'], 'install.log')
import torch, torch_geometric, numpy, pandas
cpu_model = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor())
VERSIONS = {'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_geometric': torch_geometric.__version__,
            'numpy': numpy.__version__, 'cpu_count': os.cpu_count(), 'cpu_model': cpu_model}
print(json.dumps(VERSIONS, indent=1)); (LOGS / 'versions.json').write_text(json.dumps(VERSIONS, indent=1))
if (os.cpu_count() or 1) < 4:
    print('WARNING: fewer than 4 CPUs: this batch will take longer than estimated')
P3 = 'results/continual/20261214T144744Z_seed0'

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
'''

TRAIN = r'''
# ---- 4. train this batch (new, or resume), with a checkpoint ZIP every CHECKPOINT_MINUTES ----------------------
import yaml
TAG = '_' + VARIANT
CKPT = Path(WORK) / f'{VARIANT}_b{BATCH}_checkpoint.zip'
N_JOBS = len(json.loads((REPO / BATCH_FILE).read_text())['batches'][BATCH]) * 1
n_done = lambda d: sum(1 for _ in (d / 'runs').rglob('summary.json')) if (d / 'runs').exists() else 0

def run_info(cfg_text):
    c = yaml.safe_load(cfg_text) or {}
    jb = c.get('job_batch') or {}
    return str(c.get('variant')), str(jb.get('name', 'all'))

def input_runs():
    out = []
    for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):
        try:
            zf = zipfile.ZipFile(z); names = zf.namelist()
        except zipfile.BadZipFile:
            continue
        for n in names:
            if n.endswith(TAG + '/config.yaml'):
                pre = n[: -len('config.yaml')]
                v, b = run_info(zf.read(n).decode())
                done = sum(1 for m in names if m.startswith(pre + 'runs/') and m.endswith('/summary.json'))
                out.append(dict(kind='zip', where=(z, pre), name=pre.rstrip('/').split('/')[-1], variant=v, batch=b, done=done))
    for d, _, files in os.walk(INPUT, followlinks=True):
        if d.endswith(TAG) and 'config.yaml' in files:
            v, b = run_info((Path(d) / 'config.yaml').read_text())
            out.append(dict(kind='folder', where=Path(d), name=Path(d).name, variant=v, batch=b, done=n_done(Path(d))))
    return [c for c in out if c['variant'] == VARIANT]

def restore_run(c) -> Path:
    dst = REPO / 'results/continual' / c['name']
    if c['kind'] == 'zip':
        z, pre = c['where']
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                t = dst / n[len(pre):]
                if n.startswith(pre) and not n.endswith('/') and not t.exists():
                    t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(f.read(n))
    else:
        shutil.copytree(c['where'], dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
    return dst

def checkpoint(run_dir: Path, dest: Path = CKPT) -> None:
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run_dir.rglob('*')):
            if f.is_file():
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
        for f in sorted(LOGS.iterdir()):
            z.write(f, Path(LOG_DIR) / f.name)
    tmp.replace(dest)
    print(f'  saved {dest.name}: {n_done(run_dir)} jobs finished | elapsed {(time.time() - T0) / 3600:.2f} h', flush=True)

def run_with_checkpoints(cmd, find_run) -> Path:
    print('$', ' '.join(map(str, cmd)), flush=True)
    logf = LOGS / 'run.log'
    with open(logf, 'a') as lf:
        p = subprocess.Popen(list(map(str, cmd)), cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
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

REUSE = [] if VARIANT == 'rev_chain' else ['--reuse-sequences', P3]
RUN = None
if RESUME is not None:
    mine = [c for c in input_runs() if c['batch'] == BATCH]
    if mine:
        best = max(mine, key=lambda c: c['done'])
        RUN = restore_run(best)
        print(f"RESUMING {VARIANT} batch {BATCH} from {best['where']}: {n_done(RUN)} jobs already finished (skipped)")
if RUN is not None:
    RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--resume', str(RUN), *REUSE], lambda: RUN)
else:
    before = set((REPO / 'results/continual').glob('*' + TAG))
    newest = lambda: (sorted(set((REPO / 'results/continual').glob('*' + TAG)) - before) or [None])[-1]
    RUN = run_with_checkpoints([sys.executable, 'scripts/run_continual.py', '--variant', VARIANT, *REUSE,
                                '--batch-file', BATCH_FILE, '--batch', BATCH], newest)
print('run:', RUN, f'| {n_done(RUN)} of {N_JOBS} jobs finished | elapsed {(time.time() - T0) / 3600:.2f} h')
assert n_done(RUN) == N_JOBS, 'not all jobs of this batch finished: rerun this notebook with its output attached'
'''

KEEP = r'''
# ---- 5. the file to keep ------------------------------------------------------------------------------------
OUT = Path(WORK) / f'{VARIANT}_b{BATCH}_results.zip'
checkpoint(RUN, OUT)
digest = sha256(OUT)
(Path(WORK) / f'{OUT.name}.sha256').write_text(f'{digest}  {OUT.name}\n')
if CKPT.exists():
    CKPT.unlink()
print(OUT, 'sha256', digest, f'| total {(time.time() - T0) / 3600:.2f} h')
'''


def batch_cells(v: str, k: str, b: dict) -> list:
    est = b["estimate_per_batch"][k]
    checks = (f"run([sys.executable, 'scripts/run_continual.py', '--variant', VARIANT, '--reuse-sequences', P3, "
              f"'--dry-run', '--batch-file', BATCH_FILE, '--batch', BATCH], 'checks.log')"
              if v != "rev_chain" else "print('rev_chain builds its own (new) sequences: no dry run')")
    return [("markdown", f"""
# Revision `{v}`: batch {k} of {b['n_batches']} ({est['jobs']} jobs) — Kaggle

Protocol `docs/research/REVISION_PROTOCOL.md` (exploratory; no earlier decision changes). Guide: `KAGGLE_REVISION.md`.
**Input:** the dataset made from `{ZIPNAME}`. **Settings:** Accelerator **None (CPU)** · Internet **on** ·
**Save Version → Save & Run All (Commit)**. **Expected:** about {est['kaggle_h_lo']:.1f}–{est['kaggle_h_hi']:.1f} h
(estimate {est['kaggle_h']:.1f} h) + about 10 min of setup.
**Output to keep:** `{v}_b{k}_results.zip`. A checkpoint ZIP is saved every 30 min; to resume, attach this
notebook's earlier output and run again (finished jobs are skipped).
"""), ("code", f"""
VARIANT = '{v}'   # do not change
BATCH = '{k}'     # do not change
BATCH_FILE = 'configs/extension/revision/{v}_batches.json'
RESUME = 'auto'
CHECKPOINT_MINUTES = 30
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = '{v}_b{k}_logs'
"""), ("code", FIND), ("code", INSTALL), ("code", f"""
# ---- 3. checks before any training (read-only) ----------------------------------------------------------------
run([sys.executable, 'scripts/verify_revision_inputs.py'], 'checks.log')
run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:warnings', '-p', 'no:cacheprovider', 'tests/test_revision.py'], 'checks.log')
{checks}
print(f'checks passed | elapsed {{(time.time() - T0) / 60:.1f}} min')
"""), ("code", TRAIN), ("code", KEEP)]


def ns3_cells() -> list:
    return [("markdown", f"""
# Revision R2: fast queue model vs ns-3 (external simulator) — Kaggle

Protocol `docs/research/REVISION_PROTOCOL.md`, R2. Installs the official ns-3 Python bindings from PyPI
(`ns3==3.44.post0`) and runs `scripts/rev_ns3_validate.py`: 3 families x 3 load levels, shortest-path and
stage-0-policy probe paths, each measured in the fast model and in ns-3. No training.
**Input:** the dataset made from `{ZIPNAME}`. **Settings:** CPU · Internet **on**. **Expected:** about 0.5–1.5 h
(not measured at full size: the ns-3 build and run were only checked on a 1-scenario smoke test).
**Output to keep:** `rev_ns3_results.zip`.
"""), ("code", """
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = 'rev_ns3_logs'
"""), ("code", FIND), ("code", INSTALL), ("code", r'''
# ---- 3. ns-3 bindings, smoke check, full run ------------------------------------------------------------------
run([sys.executable, '-m', 'pip', 'install', '-q', 'ns3==3.44.post0'], 'install.log')
run([sys.executable, 'scripts/verify_revision_inputs.py'], 'checks.log')
run([sys.executable, 'scripts/rev_ns3_validate.py', '--variant', 'smoke', '--out', '/tmp/ns3_smoke'], 'smoke.log')
out = run([sys.executable, 'scripts/rev_ns3_validate.py'], 'ns3.log')
ANA = REPO / [l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip()
import pandas as pd
print(json.loads((ANA / 'summary.json').read_text()))
print(pd.read_csv(ANA / 'by_family_load.csv').round(3).to_string())
'''), ("code", r'''
# ---- 4. the file to keep --------------------------------------------------------------------------------------
OUT = Path(WORK) / 'rev_ns3_results.zip'
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ANA.rglob('*')):
        if f.is_file():
            z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    for f in sorted(LOGS.iterdir()):
        z.write(f, Path(LOG_DIR) / f.name)
digest = sha256(OUT)
(Path(WORK) / 'rev_ns3_results.sha256').write_text(f'{digest}  {OUT.name}\n')
print(OUT, 'sha256', digest)
''')]


def ns3_heavy_cells() -> list:
    return [("markdown", f"""
# Revision R2-H (amendment A1): fast queue model vs ns-3 at heavy load — Kaggle

Protocol `docs/research/REVISION_PROTOCOL.md`, amendment A1 (pre-registered before any run). Same networks, pairs,
probe paths and ns-3 mapping as R2, at background loads 1.3, 1.6 and 2.0 times the training load, where links are
overloaded: it compares queueing delay and probe loss. No training. **Input:** the dataset made from `{ZIPNAME}`.
**Settings:** Accelerator **None (CPU)** · Internet **on** · **Save Version → Save & Run All (Commit)**.
**Expected:** not measured. R2 took 12 min at lower load; this run simulates up to about twice the background
packets, so expect roughly 15–45 min. **Output to keep:** `rev_ns3_heavy_results.zip` and its `.sha256`.
"""), ("code", """
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = 'rev_ns3_heavy_logs'
"""), ("code", FIND), ("code", INSTALL), ("code", r'''
# ---- 3. ns-3 bindings, checks, smoke, full run ---------------------------------------------------------------
run([sys.executable, '-m', 'pip', 'install', '-q', 'ns3==3.44.post0'], 'install.log')
run([sys.executable, 'scripts/verify_revision_inputs.py'], 'checks.log')
run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:warnings', '-p', 'no:cacheprovider', 'tests/test_revision.py',
     '-k', 'ns3'], 'checks.log')
run([sys.executable, 'scripts/rev_ns3_heavy.py', '--variant', 'smoke', '--out', '/tmp/ns3_heavy_smoke'], 'smoke.log')
out = run([sys.executable, 'scripts/rev_ns3_heavy.py'], 'ns3_heavy.log')
ANA = REPO / [l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip()
import pandas as pd
print(json.loads((ANA / 'summary.json').read_text()))
print(pd.read_csv(ANA / 'by_family_load.csv').round(3).to_string())
'''), ("code", r'''
# ---- 4. the file to keep --------------------------------------------------------------------------------------
OUT = Path(WORK) / 'rev_ns3_heavy_results.zip'
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ANA.rglob('*')):
        if f.is_file():
            z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    for f in sorted(LOGS.iterdir()):
        z.write(f, Path(LOG_DIR) / f.name)
digest = sha256(OUT)
(Path(WORK) / 'rev_ns3_heavy_results.sha256').write_text(f'{digest}  {OUT.name}\n')
print(OUT, 'sha256', digest)
''')]


def analyze_cells() -> list:
    return [("markdown", f"""
# Revision: pool every finished batch and run the fixed analysis (no training) — Kaggle

Run after the batch notebooks you chose to run have finished. **Inputs:** the dataset made from `{ZIPNAME}` plus
the **Notebook Output** of each batch notebook (or the downloaded `<variant>_b<k>_results.zip` files uploaded as a
dataset). A variant is analysed only if ALL of its batches are present; the others are listed as missing.
**Settings:** CPU · Internet on · a few minutes. **Output to keep:** `rev_analysis_results.zip`.
"""), ("code", """
INPUT = '/kaggle/input'
WORK = '/kaggle/working'
LOG_DIR = 'rev_analysis_logs'
"""), ("code", FIND), ("code", INSTALL), ("code", r'''
# ---- 3. gather the runs: complete variants only ----------------------------------------------------------------
import yaml
POOL = REPO / 'results/continual'
found = {}
def add(cfg_text, name, files):
    c = yaml.safe_load(cfg_text) or {}
    v, b = str(c.get('variant')), str((c.get('job_batch') or {}).get('name', 'all'))
    if v.startswith('rev_') and v != 'rev_smoke':
        n = sum(1 for f in files if f.endswith('/summary.json') and '/runs/' in f)
        if n > found.get((v, b), (0,))[0]:
            found[(v, b)] = (n, name, files)
for z in glob.glob(f'{INPUT}/**/*.zip', recursive=True):
    try:
        zf = zipfile.ZipFile(z); names = zf.namelist()
    except zipfile.BadZipFile:
        continue
    for n in names:
        if n.endswith('/config.yaml') and '/results/continual/' in '/' + n and n.count('/') >= 3:
            pre = n[: -len('config.yaml')]
            add(zf.read(n).decode(), ('zip', z, pre), [m for m in names if m.startswith(pre)])
for d, _, files in os.walk(INPUT, followlinks=True):
    if 'config.yaml' in files and (Path(d) / 'runs').is_dir():
        fl = [str(p) for p in Path(d).rglob('*')]
        add((Path(d) / 'config.yaml').read_text(), ('folder', Path(d)), fl)
complete, missing = [], []
for v, info in json.loads((REPO / 'configs/extension/revision/plan.json').read_text())['variants'].items():
    B = json.loads((REPO / f'configs/extension/revision/{v}_batches.json').read_text())['batches']
    ok = all((v, b) in found and found[(v, b)][0] == len(B[b]) for b in B)
    (complete if ok else missing).append(v)
    if not ok:
        print(v, 'incomplete or not run:', {b: found.get((v, b), (0,))[0] for b in B}, 'of', {b: len(B[b]) for b in B})
for (v, b), (n, where, files) in found.items():
    if v not in complete:
        continue
    if where[0] == 'zip':
        _, z, pre = where
        name = pre.rstrip('/').split('/')[-1]
        with zipfile.ZipFile(z) as f:
            for m in f.namelist():
                if m.startswith(pre) and not m.endswith('/'):
                    t = POOL / name / m[len(pre):]; t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(f.read(m))
    else:
        shutil.copytree(where[1], POOL / where[1].name, dirs_exist_ok=True, copy_function=shutil.copyfile)
print('complete variants:', complete, '| missing:', missing)
'''), ("code", r'''
# ---- 4. analysis ------------------------------------------------------------------------------------------------
out = run([sys.executable, 'scripts/analyze_revision.py', '--runs', str(POOL)], 'analysis.log')
ANA = REPO / [l for l in out.splitlines() if l.startswith('results: ')][-1][len('results: '):].strip()
(LOGS / 'pooled.json').write_text(json.dumps({'complete': complete, 'missing': missing}, indent=1))
OUT = Path(WORK) / 'rev_analysis_results.zip'
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in [ANA, *[p for p in POOL.iterdir() if p.name.split('_', 2)[-1].startswith('rev_')]]:
        for f in sorted(Path(d).rglob('*')):
            if f.is_file() and f.suffix != '.pt':
                z.write(f, Path('few-continual-graph-rl') / f.relative_to(REPO))
    for f in sorted(LOGS.iterdir()):
        z.write(f, Path(LOG_DIR) / f.name)
digest = sha256(OUT)
(Path(WORK) / 'rev_analysis_results.sha256').write_text(f'{digest}  {OUT.name}\n')
print(OUT, f'{OUT.stat().st_size / 1e6:.1f} MB', 'sha256', digest)
''')]


def write(cells, stem: str) -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(cells):
        cell = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True), "id": f"c{i:02d}"}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    (NB / f"{stem}.ipynb").write_text(json.dumps(nb, indent=1))


def main() -> None:
    NB.mkdir(parents=True, exist_ok=True)
    for old in NB.glob("*.ipynb"):
        old.unlink()
    n = 0
    for v in PLAN["variants"]:
        b = json.loads((ROOT / f"configs/extension/revision/{v}_batches.json").read_text())
        for k in b["batches"]:
            write(batch_cells(v, k, b), f"{v}_b{k}"); n += 1
    write(ns3_cells(), "rev_ns3")
    write(ns3_heavy_cells(), "rev_ns3_heavy")
    write(analyze_cells(), "rev_analyze")
    print(f"wrote {n} batch notebooks + rev_ns3 + rev_ns3_heavy + rev_analyze in {NB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
