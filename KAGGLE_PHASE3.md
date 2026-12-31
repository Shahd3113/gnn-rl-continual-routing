# Running Phase 3 on Kaggle

The ZIP `few-continual-graph-rl-phase3.zip` holds the full repository:
- `src/`, `scripts/`, `configs/`, `tests/`, `notebooks/` and `docs/`;
- the processed data in `data/processed/`;
- every committed result run in `results/`, including:
  - the Phase 2 single-regime policies (`model.pt`, seeds 0–4), which Phase 3 starts from;
  - the Phase 2 calibration table, from which Phase 3 rebuilds its regimes;
  - **all Phase 3 runs** (status below).

Nothing has to be downloaded. You do not need the Phase 1 or Phase 2 datasets.

The Word report and slides are in `docs/report/`. The Mamba assessment is `docs/research/MAMBA_ASSESSMENT.md`.

## Status of the Phase 3 experiments (at ZIP time)

| Experiment | Run folder | Status |
|---|---|---|
| E0 simulator validation | `results/e0_validation/20261212T215006Z_seed0` (Phase 1) | complete |
| Pilot (Germany50, FT, seed 0) | `results/continual/20261214T135855Z_seed0_pilot` | complete |
| E1 zero-shot absorption (5 policies × 5 seeds × 3 topologies) | `results/absorption/20261214T143509Z_seed0` | complete |
| E2 + E4 continual sweep: 6 sequences × 3 methods × 5 seeds on 1–3 topologies = **225 jobs** | `results/continual/20261214T144744Z_seed0` | **complete, 225/225** (`status.csv` lists every job) |
| Analysis (H1, H2, method comparisons, Gate A, figures) | `results/analysis_phase3/20261214T205318Z_seed0` | complete |

**Pending: nothing.** The sweep ran from the code of commit 5038ddc: its `meta.json` code hash `7ce48c621084ad02` equals that commit's source hash. It took 20.1 CPU-hours in total, 6.1 h wall-clock on 4 cores.

Check the status yourself at any time; the script only reads files:

```bash
python scripts/sweep_status.py results/continual/20261214T144744Z_seed0
```

A job counts as finished when its `runs/<sequence>/<family>/<method>/seed<k>/summary.json` exists. `run_continual.py --resume` uses the same test to skip jobs, so a resume never repeats a finished job. A job that was cut off mid-run writes nothing, so it is simply run again from its start. Every job is seeded: re-running one gives the same accuracy matrix (checked here on a smoke job).

## Steps

1. **Upload the ZIP as a Kaggle dataset.** Kaggle → *Datasets* → *New Dataset* → drag in `few-continual-graph-rl-phase3.zip` → name it (for example `few-phase3`) → *Create*. Keep it private.
2. **Import the notebook.** Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → `notebooks/phase3_continual.ipynb` from the unpacked ZIP.
3. **Attach the dataset.** Right panel → *Input* → *Add Input* → `few-phase3`.
4. **Turn on Internet** (*Settings* → *Internet on*). It is needed only for `pip install torch_geometric`.
5. **Accelerator: None (CPU).** The code runs on CPU, and a GPU does not speed up these small graphs.
6. **First run: `SMOKE = True`** (about 5 min plus 2–3 min of tests). This checks the environment.
7. **Then set the first code cell for full mode:**
   ```python
   SMOKE = False
   RUN_ABSORPTION = False      # E1 is complete; True would recompute it (~30 min)
   RUN_CONTINUAL = True
   CONTINUAL_RESUME = 'results/continual/20261214T144744Z_seed0'
   PREVIOUS_RUN = None
   ```
   - The notebook prints the sweep status and writes `status_before_resume.csv`.
   - With the shipped (complete) sweep it prints `sweep already complete: nothing to run`, then runs the analysis on all 225 jobs.
   - If jobs are pending (for example you deleted some to re-run them), it runs only those, then writes `summary.csv` and the analysis.
8. **Run all.** For long runs use *Save Version* → *Save & Run All (Commit)*, so that the outputs are kept when the session ends.

### If a Kaggle session stops in the middle of a resume

1. Open the stopped version's *Output* and create a dataset from it (*Output* → *New Dataset*), or download `few-continual-graph-rl/results/continual/20261214T144744Z_seed0` and upload it as a dataset.
2. Attach that dataset as a second input.
3. Set `PREVIOUS_RUN` to the path of the copied run folder, i.e. the folder that holds `config.yaml`. For example: `PREVIOUS_RUN = '/kaggle/input/<your-output-dataset>/20261214T144744Z_seed0'`.
4. Run all again. Files the earlier session finished are copied in (existing files are never overwritten), the status is printed, and only the remaining jobs run.

### A completely fresh sweep instead

Set `CONTINUAL_RESUME = None`. The notebook then starts a new run directory with all 225 jobs, about 6 h on 4 cores. You can split it over two sessions with `CONTINUAL_PART = 'A'` (Q-S1, Q-S2, Q-S3) and `'B'` (Q-MIX, Q-NAT-D, Q-NAT-T, including the AS-733 pre-training). The analysis merges the newest runs that together cover all sequences.

## What happens

- `pytest -q` should report `63 passed`.
- `scripts/eval_absorption.py` writes `results/absorption/<run_id>/`: `regimes.csv`, `absorption.csv` (one row per policy × regime) and `summary_by_cell.csv`.
- `scripts/run_continual.py` writes `results/continual/<run_id>/`:
  - `sequences/`: the stage regimes, their M, and the Dijkstra reference episodes;
  - `runs/<sequence>/<family>/<method>/seed<k>/`: `A.csv`, `train_log.csv`, `curves.csv`, `dfr_log.csv`, `replay_counts.csv`, `summary.json` and the final `model.pt`;
  - `summary.csv` for the whole run, written when every job is done.
- `scripts/sweep_status.py <run>` lists finished and pending jobs.
- `scripts/analyze_phase3.py` writes `results/analysis_phase3/<run_id>/`: all tables, `report.json` (H1, H2, method comparisons, Gate A) and the figures.

## Saving the outputs

```python
!cd /kaggle/working && zip -qr phase3_outputs.zip few-continual-graph-rl/results/absorption few-continual-graph-rl/results/continual few-continual-graph-rl/results/analysis_phase3
```

## Without the notebook

```bash
pip install -e . torch_geometric
pytest -q
python scripts/sweep_status.py results/continual/20261214T144744Z_seed0
python scripts/run_continual.py --resume results/continual/20261214T144744Z_seed0
python scripts/analyze_phase3.py --absorption results/absorption/20261214T143509Z_seed0 --continual results/continual/20261214T144744Z_seed0
```

Smoke versions: `python scripts/eval_absorption.py --variant smoke`, `python scripts/run_continual.py --variant smoke`, `python scripts/analyze_phase3.py --smoke`.

## Troubleshooting

- `Phase 3 repository not found`: the Phase 3 dataset is not attached. The notebook looks for `src/few/continual/runner.py`.
- `no single-regime model for ...`: the ZIP's `results/single_regime/` folders are missing. They hold the stage-0 policies.
- Small numeric differences from our runs: PyTorch kernels differ between versions and CPUs. Regimes, magnitudes and Dijkstra references are NumPy-only and exactly reproducible. If you re-run jobs on Kaggle, the new rows are not bit-identical to ours. Record that next to the results; do not mix the two silently.
