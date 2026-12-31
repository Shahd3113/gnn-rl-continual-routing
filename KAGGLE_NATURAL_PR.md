# Running the natural-sequence PR extension on Kaggle

This file explains how to run the 9 new periodic-retraining (PR) runs on Kaggle: 3 natural sequences × seeds 0–2. All you need is:

- this project ZIP;
- your existing Phase 3 outputs.

**What is not done:**
- Phase 3 is not re-run.
- The 36 controlled PR runs are not re-run.
- No stage-0 policy is trained.

The notebook stops if any required checkpoint is missing or differs from the Phase 3 files. Your Phase 3 input is only read, never changed. (Kaggle inputs are read-only anyway.)

The protocol was fixed before any run. It is in `docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md`, with the Kaggle amendment A1 in §8.

## 1. What you need

| Item | Where it comes from |
|---|---|
| `FEW_natural_pr_kaggle.zip` | This delivery. It holds the whole project: code, configs, tests, docs, the notebook, the frozen final analysis and the 12 small Phase 2 stage-0 files. It does **not** hold the Phase 3 run. |
| Your Phase 3 outputs | Already on Kaggle, as a dataset or notebook output. It must contain the Phase 3 run folder `20261214T144744Z_seed0` with `sequences/`, `pretrained/` and `runs/` (see §3). It can be a plain folder or a `.zip` inside the input. |

## 2. Steps

1. **Upload the project as a dataset.**
   - Kaggle → *Datasets* → *New Dataset*.
   - Upload `FEW_natural_pr_kaggle.zip`.
   - Choose any title, for example `few-natural-pr-project`, and keep it private.
   - Kaggle extracts the ZIP. The notebook handles the extracted folder and the raw ZIP alike.
   - Optionally, check the SHA256 before uploading (§6).
2. **Create the notebook.**
   - Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook*.
   - Choose `notebooks/natural_pr_kaggle.ipynb` from the ZIP (also delivered on its own).
   - Alternatively, paste the `# %%` blocks of `notebooks/natural_pr_kaggle.py` into cells, one block per cell.
3. **Attach the inputs** (right panel → *Input* → *Add Input*):
   - the project dataset from step 1;
   - your Phase 3 outputs dataset or notebook output.

   If your Phase 3 notebook output has several versions, pick the version that contains the full run (see §3).
4. **Session options** (right panel):
   - *Accelerator*: **None** (CPU). A GPU is not used.
   - *Internet*: **On**. It is needed once, for `pip install torch_geometric`.
   - *Persistence*: optional.
5. **Interactive check first.** This takes about 2–4 min and trains nothing.
   1. In the settings cell, set `RUN_FULL = False`.
   2. Run all cells.
   3. Cell 3 must end with `OK: 138 Phase 3 files and 12 Phase 2 files present, SHA256 ...`.
   4. Cell 4 must end with:
      ```
      9 jobs would run (1 method(s) x 3 sequence(s) x 3 seeds); nothing was trained or written.
      OK: every job starts from the same stage-0 policy as the reference run.
      ```
      Every row must show `sha256 ok` in the column "same as reference run", and no row may show `TRAIN_FROM_SCRATCH`.
   5. Optionally, set `RUN_SMOKE = True` for a tiny-budget code-path run, which takes about 5–20 min. Its output is not a result.
6. **The real run.**
   1. Set `RUN_FULL = True` (and `RUN_SMOKE = False`).
   2. Click *Save Version* → *Save & Run All (Commit)*.

   The commit runs in the background, so the browser can be closed.
7. **Collect the results.** When the version finishes, its *Output* tab has:
   - `natural_pr_results.zip`, with the run, the analysis and the logs. Its SHA256 is printed in cell 9.
   - The same files unpacked, under `few-continual-graph-rl/results/`.

**If the commit stops early** (timeout or error):
1. Add that version's output as an input.
2. Set `RESUME_RUN` to the run folder inside it, for example `/kaggle/input/<that-output>/few-continual-graph-rl/results/continual/<id>_pr_natural`.
3. Commit again.

Finished jobs are skipped.

## 3. Expected Kaggle folder structure

The notebook searches `/kaggle/input` recursively, so the dataset names and the depth of nesting do not matter.

```
/kaggle/input/
├── <your-project-dataset>/                        (FEW_natural_pr_kaggle.zip, auto-extracted)
│   └── few-continual-graph-rl/
│       ├── pyproject.toml  requirements*.txt  README.md  KAGGLE_NATURAL_PR.md  RELEASE_COMMIT
│       ├── src/few/...  scripts/...  configs/...  tests/...  notebooks/...  docs/...
│       ├── configs/extension/natural_pr_inputs.json      SHA256 of every input file used
│       └── results/
│           ├── analysis_final/20261220T210115Z_seed0/    frozen controlled-PR analysis (read only)
│           ├── d1_freeze/20261220T060204Z_seed0/         frozen D1 thresholds (unchanged)
│           └── single_regime/20261213T232208Z_seed0/{abilene,geant}/sage_ppo_fdist/seed{0,1,2}/
│                                                         Phase 2 stage-0 policies (model.pt, summary.json)
└── <your-phase3-outputs>/                         (any layout; e.g. .../results/continual/)
    └── ... 20261214T144744Z_seed0/                  Phase 3 run (folder, or inside a .zip)
        ├── sequences/Q-NAT-D/{abilene,geant}/  sequences/Q-NAT-T/as733s577/     regimes + Dijkstra references
        ├── pretrained/as733s577/seed{0,1,2}/model.pt                             AS-733 stage-0 policies
        ├── runs/Q-NAT-{D,T}/<fam>/{ft,uniform,dfr}/seed{0,1,2}/{A.csv,summary.json}   paired baselines
        └── summary.csv
```

The files that are checked are the 138 Phase 3 files and the 12 Phase 2 files listed in `configs/extension/natural_pr_inputs.json`. Other files in your input are ignored.

**Phase 2 stage-0 policies (Abilene, GÉANT):**
- If they are among your inputs, for example inside the same repository copy, those are used.
- Otherwise the byte-identical copies bundled in the project are used.

Either way they are SHA256-checked.

After the commit, `/kaggle/working/` (the saved output) holds:

```
/kaggle/working/
├── natural_pr_results.zip                        everything below, for download
├── natural_pr_logs/  versions.json  inputs_located.json  install/inputs/tests/dry_run/run/analysis .log
└── few-continual-graph-rl/results/
    ├── continual/<UTC>_seed0_pr_natural/           the 9 runs (config.yaml, summary.csv, runs/<seq>/<fam>/pr/seed<k>/)
    └── analysis_natural_pr/<UTC>_seed0/            per_run.csv by_sequence.csv contrasts.csv overhead.csv
                                                    comparison_with_controlled.csv summary.json fig_natural_pr.png
```

With `TRIM_OUTPUT = True` (the default), the copied project code is removed from `/kaggle/working` at the end, which keeps the output to a few hundred files. The code is already in your input dataset.

## 4. Runtime and hardware

| Step | CPU time (estimate) |
|---|---|
| Install, locate, tests, dry run | 2–4 min |
| Optional smoke | 5–20 min |
| **9 PR runs** (4 workers) | **about 1–2 h in this project's 4-core container; plan for 2–4 h on Kaggle** |
| Analysis + packaging | under 1 min |

- **CPU only:** Accelerator *None*, 4 cores, under 4 GB RAM. No GPU is needed or used.
- **Kaggle limits:** a commit can run for up to 12 h, so the run fits with a wide margin.
- **How the estimate was made:** on the container, the controlled PR runs took 630–920 s per sequence. The AS-733 graph (300 nodes) is about 3× fine-tuning's 1,120 s, so roughly 50–70 min per AS-733 run. Its 3 seeds run in parallel and set the wall time. Earlier phases ran about 1.5–2× slower on Kaggle than on the container.

These runtimes are estimates, not measurements of this extension.

## 5. What can stop the notebook (on purpose)

| Message | Meaning | What to do |
|---|---|---|
| `Project not found in /kaggle/input` | The project dataset is not attached. | Attach it (step 3). |
| Locator exit code 2, `MISSING` | A required Phase 3 file, such as an AS-733 `model.pt`, is not in your inputs. | Attach the Phase 3 output that has the full run. Nothing was trained. |
| Locator exit code 3, `SHA256 MISMATCH` | The input file differs from the Phase 3 file the protocol pairs with. | Attach the correct version. Do **not** set `ALLOW_HASH_MISMATCH`, because the runs would no longer be paired. |
| Dry run exit code 1 | A job would not start from the Phase 3 stage-0 policy, for example `TRAIN_FROM_SCRATCH`. | Do not run. Report the table printed above the error. |
| Analysis `PAIRING CHECK FAILED` | The stage-0 evaluation on Kaggle differs from Phase 3 by more than 0.02 (PAIR_TOL, amendment A1). | Keep the output. The run is not paired, so do not report its contrasts. |

## 6. Checksum

The checksum is in `SHA256SUMS_kaggle`, next to the ZIP. To verify it:
- on Linux or macOS: `sha256sum FEW_natural_pr_kaggle.zip` (or `shasum -a 256`);
- on Windows: `certutil -hashfile FEW_natural_pr_kaggle.zip SHA256`.
