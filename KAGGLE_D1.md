# Running D1 step P4 (calibration topologies) on Kaggle

You need two files:
- `few-continual-graph-rl-d1.zip`: the input dataset (code, the 20 processed Topology Zoo networks, all earlier results);
- `notebooks/d1_p4_calibration.ipynb`: the notebook you run (also inside the ZIP).

The guide for Phase 4 is `KAGGLE.md`. It works the same way: checkpoint ZIP, `SESSION_HOURS`, `PREVIOUS_RUN = 'auto'`.

**This notebook runs only the 10 calibration topologies and the freeze step.** No test-topology data is produced. The test topologies (P5) run only after the frozen folder is committed, and with your approval.

## Session 1

1. Kaggle → *Datasets* → *New Dataset* → upload `few-continual-graph-rl-d1.zip`. Name it, e.g., `few-d1`, set it to private, then *Create*.
2. Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → `d1_p4_calibration.ipynb`.
3. Settings:
   - *Add Input* → `few-d1` (nothing else);
   - *Internet* on;
   - *Accelerator* none (CPU).
4. Optional, about 5 min: with `SMOKE = True`, click *Run All*. You should see:
   - 86 tests passed;
   - a tiny run on the two spare networks (Globenet, Renater2010);
   - `STOP RULE triggered`. This is expected: the smoke run has 1 seed.
5. In the first code cell, set:
   ```python
   SMOKE = False
   PREVIOUS_RUN = None      # session 1: new run
   SESSION_HOURS = 11.3
   ```
6. *Save Version* → *Save & Run All (Commit)*.
7. When the version ends, its *Output* lists:
   - `d1_checkpoint.zip`;
   - `d1_p4_results.zip`. This one is empty until the run is complete.

## Session 2 (if needed)

1. *Edit* the same notebook.
2. *Add Input* → *Your Work* → this notebook's output. Keep `few-d1`.
3. Set `PREVIOUS_RUN = 'auto'`.
4. *Save & Run All*.

The third cell prints the run it resumes from, for example `20261220T…Z_seed9  N finished label jobs  (zip: …/d1_checkpoint.zip)`. Finished calibrations, base policies, events, features and labels are skipped.

When the event dataset is complete, the notebook runs `analyze_d1.py freeze`. It does two things:
- checks the label-quality stop rules (addendum §3.3);
- if they pass, fixes the thresholds.

Send me `d1_p4_results.zip` from that session.

## Expected time (measured, then extrapolated)

Timing run `results/d1_events/20261219T173646Z_seed9_timing`: full budgets, spare network Globenet (67 nodes, near the top of the calibration sizes), 2 events, 1 seed, on a 4-core container.

| Step | Measured |
|---|---|
| Calibration of M (103 regimes) | 429 s |
| Base policy (300k PPO steps) | 308 s |
| h = 3 history (2 DFR stages) | 123 s |
| References | 8 s |
| Features per (event, h) | about 5 s |
| Adapt label job (20,480 steps) | 26.5–31.9 s (mean 28.6 s, n = 4) |
| Retrain label job (100,352 steps) | 134 s (n = 1) |

Per topology: step 1 takes about 14.5 min on one core. There are 24 feature jobs, 72 adapt jobs (12 events × h ∈ {1, 3} × 3 seeds) and 18 retrain jobs (6 events × 3 seeds).

| Run | Jobs | Estimate on this container (4 cores) | Kaggle estimate |
|---|---|---|---|
| P4: 10 calibration topologies | 900 label jobs + 240 feature jobs | about 4.0 h | about 10–11 h: **plan for 2 sessions** |
| P5: 8 test topologies | 720 label jobs + 192 feature jobs | about 3.1 h | about 8 h: probably 1 session |

How the Kaggle figure was obtained:
- It uses a factor of about 2.6. Phase 4 needed 16.5 Kaggle hours for work estimated at about 6.4 h on this container with the same per-job times.
- This factor is inferred, not measured for D1.
- Most calibration and test networks are smaller than Globenet, so these estimates are probably on the high side.
- From session 2 on, the notebook prints a time-left estimate based on your own finished jobs.

# D1 step P5 (test topologies) on Kaggle

You need `few-continual-graph-rl-d1-p5.zip` (a new dataset: it contains the committed P4 freeze) and `notebooks/d1_p5_test.ipynb`. It works the same way as P4.

1. Upload the ZIP as a new private dataset, e.g. `few-d1-p5`. Import `d1_p5_test.ipynb`. Settings: *Add Input* → `few-d1-p5` only; *Internet* on; CPU.
2. Optional, about 5 min: with `SMOKE = True`, *Run All*. You should see:
   - `frozen folder OK: … | committed in: f206d79 …`;
   - 86 tests passed;
   - a smoke results table with the line "these numbers mean nothing".
3. First code cell: `SMOKE = False`, `PREVIOUS_RUN = None`, `SESSION_HOURS = 11.3`. Then *Save & Run All (Commit)*.
4. If the version ends with `EVENT DATASET NOT COMPLETE YET`: attach that version's output, keep `few-d1-p5`, set `PREVIOUS_RUN = 'auto'`, run again.
   - The third cell lists every event run it finds. The P4 run shows `splits=['calibration']` and is never resumed. Only a run with `splits=['test']` is.
5. When the event dataset is complete, the notebook runs `analyze_d1.py test` with the frozen thresholds unchanged and prints the pre-registered decisions. Send me `d1_p5_results.zip`.

The setup cell installs scikit-learn 1.6.1 and LightGBM 4.6.0, the versions used for the freeze. It stops if the frozen folder is not the committed one, unchanged.

**Expected time:** P4 took 10.5 h on Kaggle for 10 topologies (mean 46 nodes). The 8 test topologies are smaller (mean 32 nodes), so P5 should take about 7–8.5 h: probably **one session**.
