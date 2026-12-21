# Running the compute-matched replay extension on Kaggle

- **Package:** `FEW_replay_matched_kaggle.zip`. Its SHA-256 is in `SHA256SUMS_replay_matched`.
- **Notebook:** `notebooks/replay_matched_kaggle.ipynb`. It is inside the ZIP and is also delivered separately.
- **Protocol:** `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md`, including amendment A1 on the execution platform. It is EXPLORATORY; the pre-registered periodic-retraining decision stays **INCONCLUSIVE**.

## Status

| Done (preparation, in the assistant's container) | Still to do (by you, on Kaggle) |
|---|---|
| Protocol, config variant `replay_matched`, analysis script, all committed before any run | The 36 training runs |
| All inputs bundled and listed with SHA-256 in `configs/extension/replay_matched_inputs.json` (643 files, 4.2 MB) | The analysis of those runs |
| Static checks and lightweight tests (no training, no simulation): see §7 | Reading and reporting the results |

**The experiment has NOT been run.** An attempt in the container was stopped after about 4 minutes with 0 of 36 jobs finished. It is kept, marked ABORTED, in `results/aborted_local/` (not in this package).

## 1. What it runs

| Item | Setting |
|---|---|
| Method | `uniform` replay, all Phase 3 settings unchanged, except 118,784 training steps per stage (58 PPO updates) |
| Training steps per run | 593,920, vs periodic retraining's 598,016 (−0.7%) |
| Sequences | 12 controlled: Q-S1, Q-S2, Q-S3, Q-MIX × abilene, geant, germany50 |
| Seeds | 0, 1, 2 → **36 runs** |
| Pairing | Each run reuses the Phase 3 sequences and the Phase 2 stage-0 policy, so it is paired with the Phase 3 and periodic-retraining runs |
| Analysis | Matched − PR (main readout) and matched − uniform-40k, each with unit and cluster bootstrap 95% CIs. The wording is fixed in the protocol. |

## 2. Requirements

| Resource | Requirement |
|---|---|
| Accelerator | **None (CPU only).** A GPU is not used and not needed. Kaggle's CPU notebook has 4 CPUs; the run uses 4 worker processes. |
| Internet | **On**, only for `pip install torch_geometric` (torch is preinstalled on Kaggle) |
| Runtime | **About 5–6 h (estimate, not measured on Kaggle).** The same 36 runs at this compute took about 2.0 h in the container (the PR run of equal step count took 2.04 h). Earlier Kaggle CPU runs in this project were about 2.6× slower than the container (D1 P4: 4.0 h → 10.5 h; P5: 3.1 h → 8.1 h). Kaggle's session limit is 12 h. |
| Storage | Input 1 small dataset, a few MB. Work space under `/tmp`: a few hundred MB at most. Output in `/kaggle/working`: about 10–20 MB (checkpoint ZIP, results ZIP, logs, a few small view files). |

## 3. Steps

1. **Upload the package.** On kaggle.com: Datasets → New Dataset → upload `FEW_replay_matched_kaggle.zip`, under any name. Kaggle may unpack it; the notebook handles both a ZIP and a folder.
2. **Create the notebook.** Code → New Notebook → File → Import Notebook → `replay_matched_kaggle.ipynb`.
3. **Attach the dataset.** Right panel → Add Input → your dataset from step 1. No other input is needed.
4. **Settings.** Accelerator **None**; Internet **On**.
5. **Run.** Save Version → **Save & Run All (Commit)**. The run continues if you close the browser.
6. **Watch progress (optional).** Open the running version's log. Every minute the notebook prints the last lines of `run.log`, and every 30 min a line `checkpoint: N of 36 jobs finished`.
7. **Download.** When the version finishes, open its Output tab and download `replay_matched_results.zip` and `replay_matched_results.sha256`. Send me the ZIP, or upload it here, for integration.

You do not need to set any paths. The notebook finds the project in `/kaggle/input`, copies it to `/tmp/few-continual-graph-rl`, and writes only to `/kaggle/working`.

## 4. Resume if a session stops early

- The notebook saves the whole run folder as **one** file, `/kaggle/working/replay_matched_checkpoint.zip`, every 30 min and when the run ends.
- Only one file is saved because earlier Kaggle sessions appeared to lose files past a cap on the number of saved output files.

How to resume:

1. **If the stopped version produced output** (it ended with an error, or you stopped it): Add Input → Notebook Output → that version. Then Save & Run All again.
2. **If Kaggle stopped it at the 12 h limit:**
   - That version cannot be attached as Notebook Output. Kaggle attaches only versions that ended normally.
   - Download `replay_matched_checkpoint.zip` from its Output tab.
   - Upload it as a new dataset and attach it. Then Save & Run All again.
3. With `RESUME = 'auto'` (the default), the notebook picks the input checkpoint with the most finished jobs and continues it with `--resume`:
   - finished jobs are skipped;
   - a job that was interrupted mid-way restarts from its beginning;
   - results do not depend on the restart.
4. To force a fresh start, set `RESUME = None` in the settings cell.

## 5. Expected outputs

**`replay_matched_results.zip`** contains:

| Path | Content |
|---|---|
| `few-continual-graph-rl/results/continual/<timestamp>_seed0_replay_matched/` | `config.yaml`, `meta.json`, `summary.csv`, `summary_by_method.csv`, `sequence_magnitudes.csv`, `sequences/`, and `runs/<sequence>/<family>/uniform/seed<k>/` (36 folders with `A.csv`, `summary.json`, `curves.csv`, `train_log.csv`, `replay_counts.csv`, `model.pt`) |
| `few-continual-graph-rl/results/analysis_replay_matched/<timestamp>_seed0/` | `per_run.csv`, `methods.csv`, `by_sequence.csv`, `contrasts.csv`, `by_cluster.csv`, `summary.json`, `fig_replay_matched.png` |
| `replay_matched_logs/` | `install.log`, `checks.log`, `run.log`, `analysis.log`, `versions.json`, `validation.json` |

Also in `/kaggle/working`: `replay_matched_checkpoint.zip`, `replay_matched_results.sha256`, and `replay_matched_view/`, which holds copies of the summary, tables and figure for quick viewing.

## 6. Validation checks the notebook performs

| When | Check | On failure |
|---|---|---|
| Before training | All 643 bundled inputs present with the manifest's SHA-256 | Stops (exit 2 if a file is missing, 3 if a hash differs) |
| Before training | `tests/test_replay_matched.py` (5 tests, no training) | Stops |
| Before training | `run_continual.py --dry-run`: 36 jobs, each from the same stage-0 policy as Phase 3, none trained from scratch | Stops |
| After the run | All 36 jobs finished | Stops and asks you to resume |
| After the analysis | **PASS/FAIL** lines in cell 6, also in `validation.json`: 36 runs; `stage_steps` = 118,784 in every run; stage-0 column identical to Phase 3 (pairing); the reference contrast uniform − PR reproduces `analysis_final` exactly | Reported, not stopped. A FAIL must be reported with the result. |

**Expected reference values:**
- uniform − PR = −0.0127, CI [−0.0272, −0.0011];
- pre-registered decision unchanged: INCONCLUSIVE.

## 7. What was verified before delivery

All checks ran in a clean extraction of the ZIP. **No training or simulation was run.**
- The ZIP's SHA-256 matches `SHA256SUMS_replay_matched`.
- Manifest check: 643 of 643 files present with the manifest's SHA-256.
- `pytest tests/test_replay_matched.py`: 5 passed. The tests check:
  - the config against the protocol;
  - the bundled inputs;
  - that all 36 jobs' sequences, references, M pairs and 9 stage-0 policies load;
  - the analysis wording rules;
  - that the reference contrast reproduces `analysis_final` exactly.
- Dry run: 36 jobs, all from the same stage-0 policies as Phase 3.
- The notebook is valid nbformat 4 and all its code parses.
- The notebook's find-project, checkpoint and resume code was exercised on a mock `/kaggle` layout with fake job files.
- The package contains no `data/` folder and no absolute paths from the container are needed: the runs load their regimes from the bundled sequence files.

## 8. Caveat to report with the results (protocol amendment A1)

The matched runs will use Kaggle's torch build. Uniform-40k and periodic retraining were trained in the container. Phase 4 measured training-history differences of up to 0.05 between these platforms.

Both contrasts therefore include a platform component that this design cannot separate. State this next to any matched-replay result.
