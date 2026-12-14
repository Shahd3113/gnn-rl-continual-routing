# Running Phase 3 on Kaggle

The ZIP `few-continual-graph-rl-phase3.zip` holds the full repository:
- `src/`, `scripts/`, `configs/`, `tests/`, `notebooks/` and `docs/`;
- the processed data in `data/processed/`;
- every committed result run in `results/`. These include the Phase 2 single-regime policies (`model.pt`, seeds 0–4), which Phase 3 starts from, and the Phase 2 calibration table, from which Phase 3 rebuilds its regimes.

Nothing has to be downloaded. You do not need the Phase 1 or Phase 2 datasets.

The Word report and slides are in `docs/report/`.

## Steps

1. **Upload the ZIP as a Kaggle dataset.** Kaggle → *Datasets* → *New Dataset* → drag in `few-continual-graph-rl-phase3.zip` → name it (for example `few-phase3`) → *Create*. Keep it private.
2. **Import the notebook.** Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → `notebooks/phase3_continual.ipynb` from the unpacked ZIP.
3. **Attach the dataset.** Right panel → *Input* → *Add Input* → `few-phase3`.
4. **Turn on Internet** (*Settings* → *Internet on*). It is needed only for `pip install torch_geometric`.
5. **Accelerator: None (CPU).**
6. **Choose the size** in the first code cell:
   - `SMOKE = True`: tiny versions of everything, about 5 min plus 2–3 min of tests.
   - `SMOKE = False`: full runs.
     - E1 (zero-shot absorption): about 15 min here, about 30 min on Kaggle.
     - Continual sweep: 225 runs (6 sequences × 3 methods × 5 seeds, on 1–3 topologies each). That is about 5–6 h on 4 cores here and probably 10–12 h on Kaggle, which is at Kaggle's 12-hour limit. Run it in **two sessions**:
       - first session: `CONTINUAL_PART = 'A'` (Q-S1, Q-S2, Q-S3);
       - second session: `CONTINUAL_PART = 'B'` (Q-MIX, Q-NAT-D, Q-NAT-T, including the AS-733 pre-training), with `RUN_ABSORPTION = False`.
       Download the `results/` of the first session and add them as an input, or simply compare each part with ours.
   - `RUN_ABSORPTION = False` / `RUN_CONTINUAL = False`: no recomputation. The analysis then uses the committed full runs that came in the ZIP.
7. **Run all.** For long runs, use *Save Version* → *Save & Run All (Commit)*.

## What happens

- `pytest -q` should report `62 passed`.
- `scripts/eval_absorption.py` writes `results/absorption/<run_id>/`: `regimes.csv`, `absorption.csv` (one row per policy × regime) and `summary_by_cell.csv`.
- `scripts/run_continual.py` writes `results/continual/<run_id>/`:
  - `sequences/`: the stage regimes, their M, and the Dijkstra reference episodes;
  - `runs/<sequence>/<family>/<method>/seed<k>/`: `A.csv`, `train_log.csv`, `curves.csv`, `dfr_log.csv`, `replay_counts.csv`, `summary.json` and the final `model.pt`;
  - `summary.csv` for the whole run.

  An interrupted run can be continued with `python scripts/run_continual.py --resume results/continual/<run_id>`.
- `scripts/analyze_phase3.py` writes `results/analysis_phase3/<run_id>/`: all tables, `report.json` (H1, H2, method comparisons, Gate A) and the figures.

## Saving the outputs

```python
!cd /kaggle/working && zip -qr phase3_outputs.zip few-continual-graph-rl/results/absorption few-continual-graph-rl/results/continual few-continual-graph-rl/results/analysis_phase3
```

## Without the notebook

```bash
pip install -e . torch_geometric
pytest -q
python scripts/eval_absorption.py --variant smoke
python scripts/run_continual.py --variant smoke
python scripts/analyze_phase3.py --smoke
```

Drop `--variant smoke` / `--smoke` for the full runs. To run part of the sweep, add `--sequences Q-S1 Q-S2 Q-S3` to `run_continual.py`.

## Troubleshooting

- `Phase 3 repository not found`: the Phase 3 dataset is not attached. The notebook looks for `src/few/continual/runner.py`.
- `no single-regime model for ...`: the ZIP's `results/single_regime/` folders are missing. They hold the stage-0 policies.
- Small numeric differences from our runs: PyTorch kernels differ between versions and CPUs. Regimes, magnitudes and Dijkstra references are NumPy-only and exactly reproducible.
