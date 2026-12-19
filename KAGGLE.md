# Running Phase 4 (FEW) on Kaggle: step-by-step guide

You need two files:
- `few-continual-graph-rl-phase4.zip`: the input dataset (code, data and all earlier results);
- `phase4_fews.ipynb`: the notebook you run.

Nothing else has to be downloaded. The Phase 3 guide is `KAGGLE_PHASE3.md`.

**Current step (D1 P4, calibration topologies): see `KAGGLE_D1.md`.** This file documents the completed Phase 4 run.

## What is already done (in the ZIP)

| Step | Run folder | Status |
|---|---|---|
| Label-reliability pilot (GÉANT, 20 events, 6 seeds, 240 label jobs) | `results/fews_events/20261215T002417Z_seed0_pilot` | complete |
| Reliability analysis + stop rule | `results/fews_reliability/20261215T015137Z_seed0_pilot` | complete: y_G reliable, **y_F triggers the stop rule** (open decision, `docs/IMPLEMENTATION_LOG.md`) |
| **Event dataset:** 115 events × h ∈ {1,3,5} × 3 seeds; adapt at every h, retrain at h = 1; 345 feature jobs + 1,380 label jobs | `results/fews_events/20261217T230931Z_seed0` | complete on Kaggle in 2 sessions (11.3 h + 5.2 h); files added to the repository 2026-12-19 |
| **E5 + Gate B** | `results/fews_e5/20261218T164810Z_seed0` | complete on Kaggle: **H4 not met** for y_G or y_F (`docs/IMPLEMENTATION_LOG.md`); files added to the repository 2026-12-19 |

## Why it takes several sessions, and how the notebook handles it

The event dataset needs more than one 12 h Kaggle session. Your first try showed two problems; both are handled now.

1. **Files saved in `/kaggle/working` were lost.** Kaggle keeps only a limited number of output files (reported: about 500), and the repository has thousands. So the run folders were saved empty.
   - Now the code runs from `/tmp`.
   - The event run is saved as **one** file, `fews_checkpoint.zip`, in `/kaggle/working`: every 30 minutes and at the end of each session.
   - At the very end, the results go into `phase4_results.zip`.
2. **A version stopped by Kaggle at 12 h cannot be attached as *Notebook output*.** Kaggle then attaches an older version instead.
   - Now the notebook stops the run itself after `SESSION_HOURS = 11.3`. It saves the checkpoint, skips E5, and the version **ends normally**.

Each session prints its progress: one line per 10 events or features and one line per label job. Before resuming, it also prints a table of finished jobs with a rough time left.

## Session 1: start

1. **Upload the dataset.** Kaggle → *Datasets* → *New Dataset* → upload `few-continual-graph-rl-phase4.zip` → name it, e.g. `few-phase4` → private → *Create*. Kaggle unzips it; that is fine.
2. **Create the notebook.** Kaggle → *Code* → *New Notebook* → *File* → *Import Notebook* → `phase4_fews.ipynb`.
3. **Settings** (right panel):
   - *Add Input* → `few-phase4`. Attach nothing else.
   - *Internet*: on (needed for `pip install torch_geometric`).
   - *Accelerator*: none (CPU).
4. **Optional, about 5 min:** leave `SMOKE = True` and click *Run All* once, to check the environment (75 tests should pass).
5. **Set these values in the first code cell.** Edit them in place; if you replace the whole cell with this block, that works too, because missing settings get their defaults.
   ```python
   SMOKE = False
   RUN_PILOT = False        # the pilot is complete in the ZIP
   RUN_EVENTS = True
   PREVIOUS_RUN = None      # session 1: start a new event run
   EVENTS_RESUME = None
   SESSION_HOURS = 11.3
   ```
6. *Save Version* → *Save & Run All (Commit)*. You can close the browser.
7. **When the version ends** (normally after about 11.5 h), open it → *Output*. It should list `fews_checkpoint.zip` (a few MB) and `phase4_results.zip`. The log ends with `EVENT DATASET NOT COMPLETE YET` if more sessions are needed.

## Session 2, 3, …: continue

1. Open the same notebook → *Edit*.
2. *Add Input* → *Your Work* → *Notebooks* → this notebook. That attaches the output of the version that just ended, including `fews_checkpoint.zip`. Keep `few-phase4` attached.
3. Set in the first cell:
   ```python
   PREVIOUS_RUN = 'auto'
   ```
   Leave the other settings as in session 1.
4. **Check (about 1 minute):** run only the first three cells. The third prints something like:
   ```
   event runs found under /kaggle/input:
     20261218T0930xxZ_seed0     212 finished label jobs   (zip: /kaggle/input/.../fews_checkpoint.zip)
   resuming from: /tmp/previous_runs/20261218T0930xxZ_seed0
   ```
   - In session 2, "0 finished label jobs" is normal if session 1 only got through histories, events and features.
   - If no line without `_smoke` or `_pilot` appears, the cell stops and lists what is attached. Send me that output.
5. *Save Version* → *Save & Run All (Commit)*.
6. Repeat until a session's log shows `labels.csv` written and E5 results. That session's output has `phase4_results.zip` with the event dataset, the reliability run and E5.

**If a version is stopped by Kaggle anyway** (for example after a crash), its `fews_checkpoint.zip` is at most 30 minutes old:
1. Download it from the version's *Output*.
2. Upload it as a new dataset and attach it instead of the notebook output.

`PREVIOUS_RUN = 'auto'` finds it there too.

## Expected time

| Step | Time on 4 cores |
|---|---|
| Histories (rebuild h = 3, 5) | about 4 min |
| Events | about 1 min |
| Features (345 jobs) | about 30–40 min |
| Label jobs (1,380) | the bulk of the time |

- Measured here: an adapt job took about 30 s and a retrain job about 150 s.
- Kaggle's first session ran 11.8 h without finishing, so plan for **2–3 sessions**.
- From session 2 on, the progress table gives a time left computed from your own finished jobs.

## What the outputs contain

- `fews_checkpoint.zip`: the whole event run folder `results/fews_events/<run_id>/`:
  - `histories/`, `events/`, `features/`;
  - `labels/<family>/<event_id>/h{h}/<action>/seed{s}/summary.json`;
  - at the end, `labels.csv` and `features.csv`.
- `phase4_results.zip`: the reliability run, the E5 run (`results/fews_e5/<run_id>/`: `scores.csv`, `h5_comparisons.csv`, `decisions.csv`, `gate_b.json`, figures…) and, when complete, the event dataset.
- Send me `phase4_results.zip` from the final session for the Phase 4 report.

## Without the notebook

```bash
pip install -e ".[fews]" torch_geometric
pytest -q
python scripts/run_fews_events.py                       # new event run
python scripts/run_fews_events.py --resume results/fews_events/<run_id>
python scripts/analyze_fews_e5.py --events results/fews_events/<run_id> --reliability results/fews_reliability/20261215T015137Z_seed0_pilot
```

## Notes

- PyTorch kernels differ between versions and CPUs, so labels computed on Kaggle are not bit-identical to ones computed elsewhere. Keep all label jobs of one event dataset on the same platform.
- Germany50 has no natural traffic-matrix events, so the temporal protocol uses Abilene and GÉANT.
