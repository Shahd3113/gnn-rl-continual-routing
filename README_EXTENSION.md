# Extension: periodic retraining on the natural sequences (exploratory)

- **What it is:** 9 new runs, from 3 natural sequences × seeds 0–2, of **periodic retraining from scratch (PR)**. Each run is paired with the existing Phase 3 fine-tuning / replay runs and with the no-adaptation baseline.
- **What it is not:** nothing else is re-run, re-trained or regenerated.
- **Why it is worth running, and what it cannot show:** see `docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md`. That protocol was fixed before any run.
- **What it changes:** nothing in the pre-registered results (Phase 3, final controlled PR decision, D1, Phase 4).

**Running on Kaggle (main project not on Kaggle, Phase 3 outputs attached as input):** use the single
project ZIP `FEW_natural_pr_kaggle.zip` and `notebooks/natural_pr_kaggle.ipynb`; see `KAGGLE_NATURAL_PR.md`.
The sections below describe a local run with the full main project.

## 0. What you need

**The main project** (`FEW_project7_main.zip` or the git repository) with this overlay unzipped on top of it. The overlay replaces or adds only the files listed in §7.

All required inputs below are already in the main project, and the code finds them by repository-relative path. **No dataset download is needed**: the sequences are saved in full in the Phase 3 run folder.

| Existing artifact (in the main project) | Used for | How the code finds it |
|---|---|---|
| `results/continual/20261214T144744Z_seed0/sequences/{Q-NAT-D/abilene, Q-NAT-D/geant, Q-NAT-T/as733s577}/` | Regimes (`stage*.json/npz`), Dijkstra references (`ref_*_stage*.csv`), M pairs | `--reuse-sequences` (copied into the new run) |
| `results/single_regime/20261213T232208Z_seed0/{abilene,geant}/sage_ppo_fdist/seed{0,1,2}/model.pt` + `summary.json` | Stage-0 policies, SNDlib | `pretrained_runs` in `configs/experiments/continual.yaml` |
| `results/continual/20261214T144744Z_seed0/pretrained/as733s577/seed{0,1,2}/model.pt` | Stage-0 policies, AS-733 | `--reuse-pretrained` (new) |
| `results/continual/20261214T144744Z_seed0/runs/Q-NAT-*/*/{ft,uniform,dfr}/seed{0,1,2}/` + `summary.csv` | Baselines (not re-run) and the pairing reference | `scripts/analyze_natural_pr.py`, `--dry-run` |
| `results/analysis_final/20261220T210115Z_seed0/{methods.csv,decision.json}` | Controlled-sequence table, shown side by side | `scripts/analyze_natural_pr.py --controlled` |

**Hardware:** CPU only; 4 cores recommended (`workers: 4`). No GPU is used.

## 1. Environment setup (once)

```bash
pip install -e ".[fews]" -r requirements.txt
# exact tested versions instead: pip install -r requirements-lock.txt && pip install -e . --no-deps
```

## 2. Run this first: fast validation (about 1 min, trains nothing)

```bash
bash scripts/run_extension_natural_pr.sh check
```

It runs:
- `tests/test_natural_pr.py` (8 tests, about 15 s);
- a **dry run** of the 9-job plan.

Expected last lines:
```
9 jobs would run (1 method(s) x 3 sequence(s) x 3 seeds); nothing was trained or written.
OK: every job starts from the same stage-0 policy as the reference run.
```

Every row of the dry run must show `same as reference run: yes`. The AS-733 rows must show `reused_pretrained`, never `TRAIN_FROM_SCRATCH`. If any row is wrong, the script exits with code 1 and lists the problem.

Optional full suite: `python -m pytest -q` (97 tests, about 2 min).

## 3. Experiments

| Step | Command | Est. runtime | Needed? | Output |
|---|---|---|---|---|
| Code-path smoke (tiny budgets, seed 0, Q-NAT-D/abilene + Q-NAT-T) | `bash scripts/run_extension_natural_pr.sh smoke` | 5–20 min, 2 cores (not measured) | Optional, recommended once | `results/continual/<UTC>_seed0_pr_natural_smoke/` and a smoke analysis. **Not a result** |
| **The 9 PR runs** + analysis | `bash scripts/run_extension_natural_pr.sh run` | About 1–2 h on 4 cores (estimate, below) | **Essential** | `results/continual/<UTC>_seed0_pr_natural/` then `results/analysis_natural_pr/<UTC>_seed0/` |
| Resume after an interruption | `bash scripts/run_extension_natural_pr.sh resume results/continual/<run>` | Remaining jobs only | If needed | Same run folder |

**How the runtime estimate was derived**, from measured times of the same code on this project's 4-core container:
- Controlled PR runs took 630 s (Abilene) and 920 s (GÉANT) per sequence. Q-NAT-D should be similar: about 10 and 15 min.
- The AS-733 graph has 300 nodes. Phase 3 fine-tuning there took 1,120 s per sequence, and PR costs about 3× fine-tuning. So expect roughly 50–70 min per AS-733 run.
- The 3 AS-733 runs run in parallel and dominate the wall time.

To run only part of it, use `--sequences`, for example only the real topology evolution:

```bash
PYTHONPATH=src python scripts/run_continual.py --variant pr_natural --sequences Q-NAT-T --reuse-sequences results/continual/20261214T144744Z_seed0 --reuse-pretrained results/continual/20261214T144744Z_seed0
```

The analysis then needs `--allow-incomplete`.

## 4. Analysis, tables and figure

`run` already runs the analysis. To run it again, or on a resumed run:

```bash
bash scripts/run_extension_natural_pr.sh analyze results/continual/<UTC>_seed0_pr_natural
```

This takes about 10 s and writes to `results/analysis_natural_pr/<UTC>_seed0/`:

| File | Content |
|---|---|
| `contrasts.csv` | Per sequence: uniform/DFR/FT/frozen − PR per seed, mean, and number of seeds below 0. Pooled over the 9 units: mean with bootstrap 95% CI (descriptive) |
| `summary.json` | Protocol §5 readouts: sign agreement with the controlled result, pooled mean vs the 0.02 margin, compute and memory ratios, `pairing_check: passed` |
| `comparison_with_controlled.csv` | Table: controlled (confirmatory, n = 36) vs natural (exploratory, n = 9), per method: final ACC, ACC over time, forgetting, env steps, stored scenarios |
| `by_sequence.csv` | Mean, sd, min and max per sequence × family × method for all metrics |
| `per_run.csv` | One row per unit × method (45 rows) |
| `overhead.csv` | Env steps, wall seconds, stored scenarios per method |
| `fig_natural_pr.png` | Final ACC per method, one panel per natural sequence (dots = seeds) |

The analysis **stops** if any PR run does not start from exactly the same stage-0 evaluation as the Phase 3 FT run (`PAIRING CHECK FAILED`). It also stops if fewer than 9 units are present, unless `--allow-incomplete` is given.

**How to report it:** use the fixed wording in protocol §5. Call it exploratory. Do not merge it with the confirmatory controlled decision, which stays INCONCLUSIVE.

## 5. What is reused and what is new

| Existing artifact | What it contains | Reusable? | How it is reused |
|---|---|---|---|
| Phase 3 run `results/continual/20261214T144744Z_seed0` | 225 FT/uniform/DFR runs, sequences, references, AS-733 stage-0 policies | Yes | Baselines read from disk; sequences and AS-733 policies reused; **nothing re-run** |
| Phase 2 `results/single_regime/...` | Stage-0 GraphSAGE-PPO policies | Yes | Initial policy of the Abilene/GÉANT PR runs (same as Phase 3) |
| Controlled PR run `results/continual/20261220T185718Z_seed0_pr` | 36 PR runs | Yes, as context | Not re-run; its analysis table is shown next to the new one |
| `results/analysis_final/20261220T210115Z_seed0` | Confirmatory controlled decision | Yes, read-only | Shown side by side; never recomputed or changed |
| D1, Phase 4 results | Keep-or-adapt, FEW predictor | Not needed | Untouched |
| `data/processed` | Processed datasets | Not needed for these runs | — |

**New code:**
- `--reuse-pretrained`, `--dry-run` and the `require_pretrained` guard in `scripts/run_continual.py`. Default behaviour is unchanged; all earlier tests pass.
- `pr_natural` / `pr_natural_smoke` in `configs/experiments/continual.yaml`.
- `scripts/analyze_natural_pr.py`, `scripts/run_extension_natural_pr.sh`, `tests/test_natural_pr.py`.

## 6. Correctness points that were checked, without training

- **Without `--reuse-pretrained`, the old code would silently pre-train 3 new AS-733 policies.** The runs would then not be paired with Phase 3. The dry run detects this and `require_pretrained` refuses it.
- **With `--reuse-pretrained`, all 9 jobs start from the exact checkpoint Phase 3 recorded for that sequence and seed.** The dry run compares against Phase 3's `summary.csv`. A reused checkpoint whose stored regime differs from the sequence's stage 0 is rejected.
- **The PR settings are the same as in the controlled PR run** (`pr_period 2`, `pr_steps 300000`, same PPO settings), and **no test information enters training**: PR trains on regimes 0..j only, and evaluation uses the disjoint test-seed block.

## 7. Files in this overlay

```
README_EXTENSION.md
configs/experiments/continual.yaml          (adds pr_natural guard + pr_natural_smoke; other variants unchanged)
scripts/run_continual.py                    (adds --reuse-pretrained, --dry-run, require_pretrained)
scripts/analyze_natural_pr.py               (new)
scripts/run_extension_natural_pr.sh         (new)
scripts/analyze_phase3.py                   (default input skips PR runs; no numeric change)
tests/test_natural_pr.py                    (new)
docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md  (new; protocol fixed before running)
docs/IMPLEMENTATION_LOG.md                  (dated entry for the extension)
requirements.txt, requirements-lock.txt, pyproject.toml   (unchanged copies, for convenience)
```
