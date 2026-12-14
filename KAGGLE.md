# Running Phase 2 on Kaggle

The ZIP `few-continual-graph-rl-phase2.zip` holds the full repository: `src/` (package `few`), `scripts/`, `configs/`, `tests/`, `notebooks/`, `docs/`, `pyproject.toml`, `requirements.txt`, the committed result runs in `results/`, and **the processed data in `data/processed/` (about 40 MB)**. Nothing has to be downloaded. You do not need the Phase 1 dataset; if it is still attached the notebook ignores it.

The regime library (`results/shift_calibration/<run>/regimes/`, about 65 MB) is not in the ZIP. The calibration script regenerates it.

## Steps

1. **Upload the ZIP as a Kaggle dataset.** Kaggle → *Datasets* → *New Dataset* → drag in `few-continual-graph-rl-phase2.zip` → name it (for example `few-phase2`) → *Create*. Kaggle unpacks it; the repository ends up at `/kaggle/input/few-phase2/few-continual-graph-rl/`. Keep it private.
2. **Import the notebook.** Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → upload `notebooks/phase2_shifts_policies.ipynb` from the unpacked ZIP on your computer.
3. **Attach the dataset.** Right panel → *Input* → *Add Input* → `few-phase2`.
4. **Turn on Internet.** Right panel → *Settings* → *Internet on*. Kaggle's image has PyTorch but not PyTorch Geometric. The notebook runs `pip install torch_geometric` (pure Python, a few seconds). No data is downloaded.
5. **Accelerator: None (CPU).** The policies are small: one forward pass on a batch of 16 subgraphs takes about 1 ms on one CPU thread. A GPU would be slower here because of transfer overhead. The scripts use `device: auto`, so they also run if a GPU is attached.
6. **Choose the size** in the first code cell:
   - `SMOKE = True`: tiny versions of both experiments. About 3–5 min in total, including tests.
   - `SMOKE = False`: the full configs. Calibration takes about 20 min on 4 cores here, so expect about 40 min on Kaggle. Training is 54 runs (3 topologies × 6 methods × 3 seeds); expect about 1.5 h here and about 3 h on Kaggle. Kaggle's limit is 12 h per session.
   - `RUN_CALIBRATION` and `RUN_TRAINING` switch the two experiments on or off separately. With a flag off, the notebook shows the newest committed run of that experiment instead.
7. **Run all.** For the full run, use *Save Version* → *Save & Run All (Commit)*. It then runs in the background and keeps the outputs.

## What happens

- The notebook finds the Phase 2 repository under `/kaggle/input/` and copies it to `/kaggle/working/few-continual-graph-rl/`, because inputs are read-only. It then runs `pip install -e .` and installs `torch_geometric`.
- `pytest -q` should report `50 passed`.
- `scripts/calibrate_shifts.py` writes to `results/shift_calibration/<run_id>/`. The files are:
  - `magnitudes.csv`: one row per shifted regime;
  - `bins.json`, the M tertiles per setting;
  - summary tables;
  - `gravity_calibration.json`.
- `scripts/train_single_regime.py` writes to `results/single_regime/<run_id>/<topology>/<method>/seed<k>/` the files `train_log.csv`, `model.pt`, `test_episodes.csv` and `summary.json`. It also writes `summary.csv` and `summary_by_method.csv` for the whole sweep.
- Every run directory also holds `config.yaml` and `meta.json` with the seed, git commit or code hash, package versions and hardware.

## Saving the outputs

```python
!cd /kaggle/working && zip -qr phase2_outputs.zip few-continual-graph-rl/results -x '*/regimes/*'
```

Download `phase2_outputs.zip` from the *Output* panel. Drop the `-x` part if you also want the regime library.

## Without the notebook

In `/kaggle/working/few-continual-graph-rl`:

```bash
pip install -e . torch_geometric
pytest -q
python scripts/calibrate_shifts.py --variant smoke
python scripts/train_single_regime.py --variant smoke
```

Drop `--variant smoke` for the full runs.

## Troubleshooting

- `Phase 2 repository not found`: the Phase 2 dataset is not attached. The notebook looks for `src/few/shifts/stale_routing.py` next to `pyproject.toml` at any depth under `/kaggle/input/`.
- `No module named torch_geometric`: Internet is off.
- Results differ slightly from ours: PyTorch kernels can differ across versions and CPUs. The calibration (NumPy only) is exactly reproducible for the same seed.
- `git_commit` shows `unavailable`: Kaggle dropped `.git`. `code_hash` in `meta.json` still identifies the code.
