# Running the compute-matched replay extension on Kaggle: 5 batches, about 2 h each

- **Package:** `FEW_replay_matched_kaggle.zip`. Its SHA-256 is in `SHA256SUMS_replay_matched`.
- **Notebooks:** `replay_matched_batch1.ipynb` to `replay_matched_batch5.ipynb` and `replay_matched_analyze.ipynb`. They are inside the ZIP under `notebooks/` and are also delivered separately.
- **Protocol:** `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md`, with amendments A1 (execution platform) and A2 (batched execution).
- **Status:** exploratory. The pre-registered periodic-retraining decision stays **INCONCLUSIVE**.

## Status

| Done (preparation; no training or simulation was run) | Still to do (by you, on Kaggle) |
|---|---|
| Protocol, config, analysis script; inputs bundled with SHA-256 (643 files) | Run the 5 batch notebooks (36 training runs in total) |
| Fixed batch split (`configs/extension/replay_matched_batches.json`) | Run the analysis notebook |
| Static checks and 9 no-training tests (§7) | Read and report the results |

**The experiment has NOT been run.**

## 1. Why batches, and the realistic runtime

Profile of the existing logs, with no new runs:

| Quantity | Value | Source |
|---|---|---|
| Time split per job | rollout 56%, PPO update 33%, evaluation and loading 11% | Container logs of the 36 uniform-40k runs |
| Kaggle vs container speed | **3.84–3.96× slower** (rollout 4.3–4.5×) | PR runs with the same families and the same 598,016 steps: Kaggle natural PR vs container controlled PR |
| One session, all 36 jobs | **about 6.2–8.0 h** | 7.06 CPU-h in the container × 3.5–4.4, spread over 4 workers |
| One batch of 7–8 jobs | **about 1.3–1.8 h of training + about 10 min of setup** | Same estimate, per batch, with greedy scheduling over 4 workers |

**Correction:** my earlier estimate of 5–6 h used D1's 2.6× ratio, which does not hold for this workload.

The jobs are CPU-bound: each runs single-threaded, and the 4 workers fill Kaggle's 4 CPUs. The only change that keeps every result identical is to run more sessions at once. Splitting cannot change results, because each job seeds itself.

| Kaggle option | Estimate | Verdict |
|---|---|---|
| **CPU sessions, 5 batches in parallel** | **about 1.5–2.0 h wall** for everything, then 5–10 min of analysis | **Recommended** |
| CPU sessions, fewer at once (if Kaggle limits concurrent sessions) | Each sitting is still about 1.5–2.0 h. Total wall ≈ ceil(5 / sessions at once) × 2 h; batches can run on different days. | Fine; nothing is lost |
| GPU session | No speed-up: the code runs on the CPU, so the GPU sits idle. A P100 session has only 2 CPUs (reported), so one batch would take about 3–3.5 h and spend GPU quota (30 h a week). | **Do not use** |

**I could not verify how many sessions Kaggle lets you run at once** (no official figure found). Kaggle shows your running sessions, so start the 5 batches and watch whether any is queued.

## 2. Requirements per session

| Resource | Requirement |
|---|---|
| Accelerator | **None (CPU)**, 4 CPUs |
| Internet | **On** (`pip install torch_geometric`) |
| Storage | Input: a few MB. Work: up to a few hundred MB in `/tmp`. Output: about 3–5 MB per batch, about 10–20 MB for the analysis. |

## 3. Steps

1. **Upload the package.** Datasets → New Dataset → upload `FEW_replay_matched_kaggle.zip`. Kaggle may unpack it; the notebooks handle both forms.
2. **Create 5 notebooks**, one per batch:
   - File → Import Notebook → `replay_matched_batch1.ipynb`, and likewise for 2–5.
   - In each: Add Input → the dataset; Accelerator **None**; Internet **On**.
   - Do not edit `BATCH`; it is preset in each notebook.
3. **Start all 5:** Save Version → **Save & Run All (Commit)**. You can close the browser; each one prints a line per minute and saves a checkpoint every 30 min.
4. **When all 5 have finished**, create a 6th notebook from `replay_matched_analyze.ipynb`:
   - Add Input → the dataset, plus **Notebook Output** of each of the 5 batch notebooks.
   - Save & Run All. It takes a few minutes.
5. **Download** `replay_matched_results.zip` and `replay_matched_results.sha256` from the analysis notebook's Output, and send them to me.

No paths need to be set. The code is copied to `/tmp`, and only result files are written to `/kaggle/working`.

## 4. Resume

- Each batch saves `replay_matched_batch<k>_checkpoint.zip` every 30 min. At the end it writes `replay_matched_batch<k>_results.zip` and removes the checkpoint.
- If a batch session stops early:
  - Rerun that batch's notebook with its earlier output attached (Add Input → Notebook Output).
  - If Kaggle stopped it at its time limit, that version cannot be attached. Download the checkpoint ZIP, upload it as a dataset, and attach that instead.
- With `RESUME = 'auto'`, the notebook continues the **same batch** from the most advanced input copy:
  - finished jobs are skipped;
  - a job that was cut off restarts from its beginning;
  - results are the same either way.
- The analysis notebook stops with a clear message if any batch is missing or incomplete.

## 5. Expected outputs

| Notebook | File to keep | Contents |
|---|---|---|
| batch k | `replay_matched_batch<k>_results.zip` | `few-continual-graph-rl/results/continual/<timestamp>_seed0_replay_matched/` (the batch's 7–8 runs: `A.csv`, `summary.json`, `curves.csv`, `train_log.csv`, `replay_counts.csv`, `model.pt`; plus `config.yaml` with the batch name) and `replay_matched_batch<k>_logs/` (including `versions.json` with the CPU model) |
| analyze | `replay_matched_results.zip` | All 5 batch run folders, `results/analysis_replay_matched/<timestamp>_seed0/` (`per_run.csv`, `methods.csv`, `by_sequence.csv`, `contrasts.csv`, `by_cluster.csv`, `summary.json`, `fig_replay_matched.png`), and the analysis logs including `validation.json` |

## 6. Validation the notebooks perform

| Where | Check | On failure |
|---|---|---|
| Each batch, before training | All 643 bundled inputs present with their SHA-256; `tests/test_replay_matched.py` passes; dry run of the batch: each job starts from the Phase 3 stage-0 policy | Stops |
| Each batch, at the end | All of the batch's jobs finished | Stops and asks you to resume |
| Analysis, before analysing | All 5 batches present, each complete, each once | Stops and lists what is missing |
| Analysis, after analysing | **PASS/FAIL**: 36 runs; `stage_steps` = 118,784 everywhere; stage-0 column identical to Phase 3; reference uniform − PR equals `analysis_final` (−0.0127, CI [−0.0272, −0.0011]) | Reported; a FAIL must be reported with the result |

## 7. What was verified before delivery

No training or simulation was run. The checks below ran in a clean extraction of the ZIP:
- `tests/test_replay_matched.py`, 9 tests, all passed. They check:
  - the config against the protocol;
  - the bundled inputs;
  - that all 36 jobs' inputs load;
  - the analysis wording rules;
  - that the reference contrast reproduces `analysis_final`;
  - that the batches cover the 36 jobs exactly once;
  - that the batch dry run plans only that batch's jobs;
  - that pooling 2 folders gives the same rows as 1 folder.
- The natural-PR tests (13) still pass after the `run_continual.py` change.
- Dry runs of all 5 batches.
- All 6 notebooks are valid nbformat 4, and their code parses.
- The batch resume and analysis gathering logic was exercised on a mock `/kaggle` layout with fake job files.

## 8. Caveat to report with the results (protocol amendments A1 and A2)

- The matched runs come from Kaggle's torch build. Uniform-40k and periodic retraining were trained in the container (up to 0.05 training-history differences were measured between these platforms in Phase 4).
- Batches may also run on different Kaggle CPU models; each batch records its model.
- The contrasts therefore include a platform component that this design cannot separate.
