# Running Phase 4 (FEW) on Kaggle

The ZIP `few-continual-graph-rl-phase4.zip` holds the full repository:
- code, configs, tests, notebooks and docs;
- the processed data;
- every committed result run, including:
  - the Phase 2 single-regime policies (the h = 1 histories);
  - the Phase 2 calibration table (the source of the events);
  - the complete Phase 3 sweep (the h = 3 and h = 5 histories are rebuilt from its Q-MIX DFR seed-0 job);
  - all Phase 4 runs so far (status below).

Nothing has to be downloaded. The Phase 3 instructions are in `KAGGLE_PHASE3.md`.

## Status of the Phase 4 experiments (at ZIP time)

| Step | Run folder | Status |
|---|---|---|
| Smoke (abilene, h ∈ {1,3}, 2 seeds) | `results/fews_events/20261215T002123Z_seed0_smoke` | complete |
| Label-reliability pilot (§7.1): GÉANT, 20 events, h = 1, 6 seeds, adapt + retrain, 240 label jobs | `results/fews_events/20261215T002417Z_seed0_pilot` | complete (1.45 h on 4 cores) |
| Reliability analysis + stop rule | `results/fews_reliability/20261215T015137Z_seed0_pilot` | complete: y_G reliable, **y_F triggers the stop rule** |
| Event dataset: 115 events × h ∈ {1,3,5} × 3 seeds; adapt at every h, retrain at h = 1; 1,380 label jobs | — | **pending.** Decide on the y_F stop rule first (`docs/IMPLEMENTATION_LOG.md`, Phase 4, open question 1). About 7 h on 4 cores. |
| E5 + Gate B | — | **pending** (needs the event dataset) |

## Steps

1. **Upload the ZIP as a private Kaggle dataset**, for example named `few-phase4`.
2. **Import** `notebooks/phase4_fews.ipynb`, **attach** the dataset and **turn Internet on** (needed for `pip install torch_geometric`). Accelerator: none (CPU).
3. **First run: `SMOKE = True`.** It takes about 5 minutes, plus about 2 minutes of tests (75 should pass). It runs the whole chain at tiny sizes: events, features, labels, reliability and E5.
4. **Full mode:**
   ```python
   SMOKE = False
   RUN_PILOT = False        # the pilot is complete in the ZIP; True re-runs it (~1.5 h)
   RUN_EVENTS = True
   EVENTS_RESUME = None     # None = start the event dataset in a new run folder
   PREVIOUS_RUN = None
   ```
   - The event dataset takes about 7 h on 4 cores, longer than one interactive session. Use *Save Version* → *Save & Run All (Commit)*.
   - The run is resumable at every step:
     - histories, events and features are skipped when their files exist;
     - a label job is skipped when its `summary.json` exists.
5. **If the session stops (for example at Kaggle's 12 h limit):** nothing finished is lost. Every finished step and label job is a file in that version's output, under `few-continual-graph-rl/results/fews_events/<run_id>/`. The run id looks like `20261216T0121..Z_seed0`.
   1. **Get that version's output into an input.** Use the output of the version that ran the event dataset, not a later or earlier one.
      - **Most reliable:**
        1. Open that version → *Output*.
        2. Download the folder `few-continual-graph-rl/results/fews_events/<run_id>`, or *Download All* (a zip).
        3. Kaggle → *Datasets* → *New Dataset* → upload it (folder or zip both work) → attach it to the notebook.
      - *Add Input* → *Notebook output* also works, but only if Kaggle attaches that exact version. It may attach the newest version that finished cleanly, for example a smoke run, which has no event run.
   2. Keep the Phase 4 ZIP dataset attached as well.
   3. In the first code cell set:
      ```python
      SMOKE = False
      RUN_PILOT = False
      RUN_EVENTS = True
      PREVIOUS_RUN = 'auto'
      EVENTS_RESUME = None
      ```
   4. **Check first (seconds):** run only the first three cells interactively. The third cell lists every event run in the attached inputs, with its number of finished label jobs. Your run should be listed under its run id with hundreds of finished jobs. If no full run is attached, the cell stops at once and prints what is attached.
   5. *Save Version* → *Save & Run All (Commit)*. The notebook:
      - copies the finished files in (never overwrites);
      - prints a progress table with a rough time left, computed from the finished jobs' own timings;
      - runs only the rest, printing one line per finished label job.
   6. If that session also hits 12 h, repeat with its output.

## What happens

- `scripts/run_fews_events.py` writes `results/fews_events/<run_id>/`:
  - `histories/<family>/`: `history.json`, `h{h}/model.pt`, `A_rebuilt.csv`;
  - `events/<family>/<event_id>/`: the regime and its Dijkstra references;
  - `features/<family>/<event_id>_h{h}.json`;
  - `labels/<family>/<event_id>/h{h}/<action>/seed{s}/`: `summary.json`, `train_log.csv`, `dfr_log.csv`;
  - `events.csv`, `features.csv` and `labels.csv` at the end.
- `scripts/analyze_fews_reliability.py --events <run>` writes `results/fews_reliability/<run_id>/`: `reliability.csv`, `all_splits.csv`, `icc.csv`, `report.json` (stop-rule verdict) and the figure.
- `scripts/analyze_fews_e5.py --events <run> --reliability <rel run>` writes `results/fews_e5/<run_id>/`: `scores.csv`, `h5_comparisons.csv`, `tier_comparison.csv`, `decisions.csv`, `shap*.csv`, `oof/`, `gate_b.json` and the figures.

## Without the notebook

```bash
pip install -e ".[fews]" torch_geometric
pytest -q
python scripts/run_fews_events.py --variant smoke
python scripts/run_fews_events.py                 # full event dataset (~7 h, 4 cores)
python scripts/run_fews_events.py --resume results/fews_events/<run_id>
python scripts/analyze_fews_reliability.py --events results/fews_events/20261215T002417Z_seed0_pilot
python scripts/analyze_fews_e5.py --events results/fews_events/<run_id> --reliability results/fews_reliability/20261215T015137Z_seed0_pilot
```

## Saving the outputs

```python
!cd /kaggle/working && zip -qr phase4_outputs.zip few-continual-graph-rl/results/fews_events few-continual-graph-rl/results/fews_reliability few-continual-graph-rl/results/fews_e5
```

## Notes

- PyTorch kernels differ between versions and CPUs, so labels re-run on Kaggle are not bit-identical to ours. Record where each run was made; do not mix them silently.
- Germany50 has no natural traffic-matrix events, so the temporal protocol uses Abilene and GÉANT.
