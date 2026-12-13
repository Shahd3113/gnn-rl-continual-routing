# Running Phase 1 on Kaggle

The ZIP holds the full repository: `src/` (package `few`), `scripts/`, `configs/`, `tests/`, `notebooks/`, `docs/`, `pyproject.toml`, `requirements.txt` and the committed result runs in `results/`. Raw and processed data are **not** included (about 1 GB); the notebook downloads them from the original sources.

## Steps

1. **Upload the code as a Kaggle dataset.** Kaggle → *Datasets* → *New Dataset* → drag in `few-continual-graph-rl-phase1.zip` → give it a name (for example `few-phase1`) → *Create*. Kaggle unpacks the ZIP; the repository ends up at `/kaggle/input/few-phase1/few-continual-graph-rl/`. Keep it private.
2. **Create a notebook from the project notebook.** Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → upload `notebooks/phase1_data_sim_validation.ipynb` from the unpacked ZIP on your computer.
3. **Attach the dataset.** In the notebook's right panel: *Input* → *Add Input* → choose your dataset `few-phase1`.
4. **Turn on internet.** Right panel → *Settings* → *Internet on* (Kaggle asks for a verified phone number once). Needed to download SNDlib, SNAP AS-733 and Topology Zoo data and to `pip install` the package.
5. **Accelerator:** *None* (CPU) is enough. Phase 1 uses no GPU.
6. **Choose the size.** In the second cell keep `SMOKE = True` for a quick check (about 1–2 min after the download) or set `SMOKE = False` for the full E0 validation and throughput runs (about 3 min more).
7. **Run all** (*Run* → *Run all*).

## What happens

- The notebook finds the repository under `/kaggle/input/`, copies it to `/kaggle/working/few-continual-graph-rl/` (inputs are read-only) and runs `pip install -e .`.
- `scripts/prepare_data.py` downloads about 130 MB, unpacks and processes it (about 1–2 min) into `data/processed/`. If a source is unreachable it prints the exact URL, file name and target folder for a manual download.
- `pytest -q` should report `25 passed`.
- `scripts/validate_sim.py` and `scripts/benchmark_throughput.py` write to `results/e0_validation/<run_id>/` and `results/throughput/<run_id>/`. Each run directory also holds `config.yaml` and `meta.json` (seed, git commit or code hash, package versions, hardware).

## Saving the outputs

Everything is written under `/kaggle/working/few-continual-graph-rl/`. To download it, add a cell:

```python
!cd /kaggle/working && zip -qr phase1_outputs.zip few-continual-graph-rl/results few-continual-graph-rl/data/manifests
```

then download `phase1_outputs.zip` from the *Output* panel (or use *Save Version* → *Save & Run All* to keep it with the notebook version).

## Without the notebook

From a Kaggle terminal or `!` cells, in `/kaggle/working/few-continual-graph-rl`:

```bash
pip install -e . -r requirements.txt
python scripts/prepare_data.py
pytest -q
python scripts/validate_sim.py --variant smoke
python scripts/benchmark_throughput.py --variant smoke
```

Drop `--variant smoke` for the full runs.

## Troubleshooting

- `Repository not found`: the dataset is not attached, or the ZIP was unpacked one level deeper. The notebook searches `/kaggle/input/**/pyproject.toml`, so any depth works as long as `src/few/` sits next to `pyproject.toml`.
- Download errors / `URLError`: internet is off in *Settings*.
- `git_commit` shows `unavailable`: Kaggle dropped the `.git` folder; `code_hash` in `meta.json` still identifies the exact code.
