# Disclosure of AI assistance

This project uses an AI coding assistant (Claude, by Anthropic, running as Claude Code).
This file records which parts were produced with its assistance. It is updated every phase.

| Phase | Artefact | AI role | Human role |
|---|---|---|---|
| — | `docs/proposal_v3.md` | Not produced in this repository. It was supplied by the student as the specification | Author / owner of the proposal |
| 0 | `docs/phase0_novelty_search.md` | Ran the web searches, downloaded and read the arXiv papers, checked reference metadata, drafted the search log, per-paper records, novelty table and suggested claim wording | To review; must verify the claims against the papers and repeat the database searches (Scholar, IEEE Xplore, ACM DL, Scopus) by hand |
| 0 | `notebooks/phase0_reproduce.ipynb` | Written and executed by the assistant | To review and re-run |
| 0 | `docs/IMPLEMENTATION_LOG.md`, `docs/AI_ASSISTANCE.md`, `README.md`, `.gitignore` | Drafted | To review |
| 1 | `src/few/**`, `scripts/*.py`, `configs/experiments/*.yaml`, `tests/*`, `pyproject.toml` | Written by the assistant: data download and parsing, simulator, Gymnasium environment, reference simulator, baselines, harness, run logging, tests | To review the code, especially the modelling choices listed as deviations in the implementation log |
| 1 | `notebooks/phase1_data_sim_validation.ipynb` | Written and executed (smoke mode) by the assistant | To review and re-run (full mode) |
| 1 | `results/e0_validation/*`, `results/throughput/*` | Produced by running the scripts above; no number was typed in by hand | To re-run and check |
| 2 | `src/few/shifts/**`, `src/few/policies/**`, `scripts/calibrate_shifts.py`, `scripts/train_single_regime.py`, `configs/experiments/shift_calibration.yaml`, `configs/experiments/single_regime.yaml`, `configs/shifts/gravity_calibration.json`, `tests/test_shifts.py`, `tests/test_policies.py`, Phase 1 code changes (absolute demand scale, fixed normalisers, paired P_norm) | Written by the assistant: regimes and S1/S2/S3 generators, gravity calibration, stale-routing magnitude with local repair, descriptive measures, GraphSAGE / GATv2 / neighbour-MLP actor-critics, CleanRL-style PPO, DAgger imitation, training and calibration scripts, tests | To review, especially the modelling choices listed as deviations in the implementation log |
| 2 | `notebooks/phase2_shifts_policies.ipynb` | Written and executed (smoke mode) by the assistant | To review and re-run (full mode) |
| 2 | `results/shift_calibration/*`, `results/single_regime/*` | Produced by running the scripts above; no number was typed in by hand | To re-run and check |
| 3 | `src/few/continual/**`, `src/few/shifts/library.py`, `src/few/eval/batched.py`, `src/few/utils/stats.py`, `scripts/eval_absorption.py`, `scripts/run_continual.py`, `scripts/analyze_phase3.py`, `configs/experiments/absorption.yaml`, `configs/experiments/continual.yaml`, `tests/test_continual.py` | Written by the assistant: regime regeneration, stage sequences, scenario memory, uniform replay, DFR, batched evaluation, continual metrics, statistics, analysis and figures | To review, especially the deviations listed in the implementation log |
| 3 | `notebooks/phase3_continual.ipynb` | Written and executed (smoke mode) by the assistant | To review and re-run (full mode) |
| 3 | `results/absorption/*`, `results/continual/*`, `results/analysis_phase3/*`, `results/single_regime/*seeds34` | Produced by running the scripts above; no number was typed in by hand | To re-run and check |
| 3 | `docs/report/*` (Word report and slides) | Drafted by the assistant from the result files; every number is taken from those files | The course deliverable: the student must review, edit and take responsibility for the text, claims and interpretation |
| 3 | `scripts/sweep_status.py`, `tests/test_sweep_status.py`, resume cells of `notebooks/phase3_continual.ipynb`, `KAGGLE.md` | Written by the assistant so the sweep can be resumed on Kaggle; read-only status, no change to how jobs run | To review |
| — | `docs/research/MAMBA_ASSESSMENT.md` | Written by the assistant from the proposal, the Phase 0–3 results and a web literature search (sources listed in the file); nothing implemented | To review and decide; check every cited paper before citing it |
| 4 | `src/few/early_warning/**`, `scripts/run_fews_events.py`, `scripts/analyze_fews_reliability.py`, `scripts/analyze_fews_e5.py`, `configs/experiments/fews_events.yaml`, `tests/test_early_warning.py`, `on_stage_end` hook in `src/few/continual/runner.py`, `FEATURE_BLOCK` in `src/few/eval/harness.py` | Written by the assistant: shift events and histories, adapt/retrain actions and labels, pre-update FEW features, label reliability, E5 predictor, baselines, protocols, decisions, intervals, SHAP | To review, especially the deviations listed in the implementation log |
| 4 | `notebooks/phase4_fews.ipynb` | Written and executed (smoke mode) by the assistant | To review and re-run (full mode) |
| 4 | `results/fews_events/*_pilot`, `results/fews_reliability/*` | Produced by running the scripts above; no number was typed in by hand | To re-run and check |
| — | `docs/research/RESEARCH_PIVOT_REPORT.md` | Written by the assistant: audit, label analysis of the Kaggle logs, web literature search (sources and verification status marked in the file), candidate directions, feasibility and recommendation | To review; the researcher chose the direction (D1). Check every cited paper before citing it |
| — | `docs/proposal_v4_addendum_D1.md` | Drafted by the assistant as a pre-registration for the direction the researcher accepted | To review and approve before any confirmatory data is produced; owner of the hypotheses |

Rules followed: no experimental result is generated, estimated or filled in by the assistant; every number in results files must come from code that actually ran, with the run's config, seed and commit logged.
