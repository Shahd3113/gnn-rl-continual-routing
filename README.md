# few-continual-graph-rl

Shift-aware Forgetting Early Warning (FEW) for continual graph reinforcement learning on evolving communication networks.

- Specification: `docs/proposal_v3.md`
- Progress and decisions: `docs/IMPLEMENTATION_LOG.md`
- AI-assistance disclosure: `docs/AI_ASSISTANCE.md`
- Phase 0 literature work: `docs/phase0_novelty_search.md`

Status: Phase 0 (literature) and Phase 1 (data, simulator, E0 validation, baselines, throughput) complete. Phase 2 (shift generators, stale-routing magnitude calibration, single-regime GNN/MLP PPO and imitation policies) complete. Phase 3 (pilot, E1 zero-shot absorption, E2 forgetting per shift type, E4 fine-tuning / uniform replay / DFR; course deliverable) in progress.

## Running Phase 1

```bash
pip install -e . -r requirements.txt
python scripts/prepare_data.py            # download + process data (needs internet)
pytest -q
python scripts/validate_sim.py --variant smoke
python scripts/benchmark_throughput.py --variant smoke
```

Drop `--variant smoke` for the full configs. Results go to `results/<experiment>/<run_id>/`.
The notebook `notebooks/phase1_data_sim_validation.ipynb` runs the same steps on Colab or Kaggle.

## Running Phase 2

```bash
pip install -e . -r requirements.txt
pytest -q
python scripts/calibrate_shifts.py --variant smoke      # regime library + stale-routing magnitude M
python scripts/train_single_regime.py --variant smoke   # single-regime PPO / imitation policies
```

Drop `--variant smoke` for the full configs (`configs/experiments/shift_calibration.yaml`, `single_regime.yaml`).
The notebook `notebooks/phase2_shifts_policies.ipynb` runs the same steps.


## Running Phase 3

```bash
python scripts/eval_absorption.py --variant smoke     # E1: zero-shot absorption of single-regime policies
python scripts/run_continual.py --variant smoke       # E2 + E4: sequences x {fine-tuning, uniform replay, DFR}
python scripts/analyze_phase3.py --smoke              # tables, statistics (H1, H2), Gate A, figures
```

Drop `--variant smoke` / `--smoke` for the full configs (`configs/experiments/absorption.yaml`, `continual.yaml`).
The notebook `notebooks/phase3_continual.ipynb` runs the same steps. The course report and slides are in `docs/report/`.

**Kaggle step-by-step instructions: Phase 4 [`KAGGLE.md`](KAGGLE.md); Phase 3 [`KAGGLE_PHASE3.md`](KAGGLE_PHASE3.md).**
