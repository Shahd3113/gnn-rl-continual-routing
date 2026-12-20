# Implementation status and validation report

**Date:** 2026-12-20. This file says what is implemented, what was run, and how each part was checked. Numbers come from committed result folders; nothing here is estimated unless marked.

## 1. Assignment components (Project 7: Continual Graph RL for Evolving Networks)

| # | Requirement | Status | Where | Validation |
|---|---|---|---|---|
| M1 | RL agent that learns while the graph changes and keeps earlier performance | **Done** | `src/few/env`, `src/few/policies` (GraphSAGE edge-aware actor-critic, CleanRL-style PPO), `src/few/continual/runner.py` | E0 simulator validation; 225 + 36 continual runs; unit tests |
| M2 | Evolving graph, not a static dataset | **Done** | S1 topology, S2 attribute, S3 demand shifts (`src/few/shifts`); natural sequences Q-NAT-D (real Abilene/GÉANT traffic windows) and Q-NAT-T (real AS-733 snapshots) | Magnitude calibration `results/shift_calibration/20261213T230140Z_seed0` |
| M3a | No-memory baseline | **Done** | `ft` | Phase 3, 225/225 runs |
| M3b | Continual-learning methods | **Done** | `uniform` replay, `dfr` replay | Phase 3, same run |
| M3c | **Periodic retraining** baseline | **Done (new)** | `pr`: re-initialise and retrain from scratch every 2 stages on all stored data | 36 runs, paired with Phase 3 on stage 0 (§3) |
| M3d | No-adaptation baseline | **Done** | `frozen` = stage-0 column of every `A.csv` (no new run needed) | `scripts/analyze_final.py` |
| M4 | Average reward over time, forgetting, adaptation speed, performance after topology change, memory/compute overhead | **Done** | `acc_time`, `acc_final`, `forgetting`, `adapt_steps`, `zero_shot`/`learned`, `stored_scenarios`, `env_steps_total`, `wall_seconds` | `results/analysis_final/<run>/methods.csv` |
| M5 | Code, configs, data prep, train, eval, baselines, plots, checkpoints, seeds, environment | **Done** | `scripts/`, `configs/experiments/*.yaml`, `results/*/<run>/{config.yaml,meta.json}`, `model.pt` checkpoints | Clean-environment check (§4) |
| M6 | README with title, team, install, dataset links, exact commands | **Done except team** | `README.md` | Team names/IDs must be filled in by the team |
| M7/M8 | Word report, slides | Builders exist (`docs/report/build/`); **deprioritised** | — | Not built with final data |
| M9 | AI/reuse statement, honest negative results, verified citations | **Done** | `docs/AI_ASSISTANCE.md`, `docs/research/VERIFIED_REFERENCES.md` | — |
| opt. | Generalisation to unseen topologies; keep-or-adapt decision (D1); forgetting predictor (FEW) | **Done** | `results/d1_*`, `results/fews_*` | Independent recomputation; pre-registered, frozen before test |

Not implemented, by decision: a temporal GNN encoder (the encoder is per-snapshot; time is handled by the continual process), Mamba (excluded by the team), live-network evaluation (see `docs/research/REAL_WORLD_DATA_FEASIBILITY.md`).

## 2. Frozen results (unchanged in this phase)

- **Phase 3 E4** (`results/analysis_phase3/20261214T205318Z_seed0`): final ACC FT 0.861, uniform 0.870, DFR 0.865; forgetting 0.0175 / 0.0085 / 0.0098; no Holm-significant difference.
- **Phase 4 Gate B failed**: the learned FEW predictor does not beat the zero-shot score.
- **D1** (`results/d1_test/20261220T155614Z_seed0`):
  - H1 not refuted (mean miss 0.185, 95% CI [0.077, 0.300]; 3 of 8 topologies above ε = 0.2);
  - H4′ not supported (p = 0.125);
  - H2 and H3 fail.

Regression check for the new code: re-running the Phase 3 smoke with the PR code gives **bit-identical** `A.csv` for FT, uniform and DFR (6/6 files) to the smoke committed before the change.

## 3. Periodic retraining (PR) and the final comparison

- **Decision rule:** pre-specified in commit `0f80e9dc` and in `scripts/analyze_final.py` (commit `c4cb1b24`), both before any PR result existed.
- **Run:** `results/continual/20261220T185718Z_seed0_pr`, 36 runs = 4 controlled sequences × 3 families × seeds 0–2.

**Analysis:** `results/analysis_final/20261220T210115Z_seed0`, with figure `fig_final_acc_vs_steps.png`. 36/36 runs, n = 36 paired units; mean and bootstrap 95% CI.

| Method | Final ACC | ACC over time | Forgetting | Env steps | Wall s | Stored scenarios |
|---|---|---|---|---|---|---|
| No adaptation | 0.769 [0.728, 0.813] | 0.804 | 0 | 0 | — | 0 |
| Fine-tuning | 0.853 [0.825, 0.881] | 0.862 | 0.017 | 204,800 | 239 | 0 |
| Uniform replay | 0.858 [0.838, 0.882] | 0.866 | 0.011 | 204,800 | 262 | 160 |
| DFR replay | 0.858 [0.837, 0.881] | 0.864 | 0.009 | 204,800 | 277 | 160 |
| Periodic retraining | 0.871 [0.851, 0.893] | 0.876 | 0.017 | 598,016 | 791 | 12,000 |

**Pre-specified decision: INCONCLUSIVE.**

| Contrast | Difference | 95% CI | p_NI | Holm |
|---|---|---|---|---|
| uniform − PR | −0.0127 | [−0.0272, −0.0011] | 0.143 | 0.144 |
| DFR − PR | −0.0128 | [−0.0231, −0.0042] | 0.072 | 0.144 |

- Non-inferiority of replay at margin 0.02 is not shown, and not rejected.
- Descriptively, PR is about 0.013 better in final ACC, at 2.9× the environment steps, about 3× the wall time and 75× the memory.

**Verification:**
- Independent recomputation (`scripts/verify_final_independent.py`: own code, own bootstrap with 20,000 resamples) gives the same means and the same decision.
- Stage-0 pairing holds for all 36 units.
- FT/uniform/DFR rows equal the Phase 3 `summary.csv` to within 3e-16, so these methods are unchanged.

**Not run:** PR on the 3 natural sequences (optional; it needs a pairing fix for Q-NAT-T, see the feasibility note).

## 4. Clean-environment validation (2026-12-20)

**Setup:** a `git archive` copy of the repository in a new directory, with a fresh virtualenv:

```bash
pip install -e ".[fews]" -r requirements.txt
```

Caveat: torch, torch-geometric and scikit-learn came from the container's system site-packages (`--system-site-packages`), not from a fresh download. The exact versions are in `requirements-lock.txt`.

| Step | Command | Result |
|---|---|---|
| Unit tests | `python -m pytest -q` | **89 passed**, 2 min |
| Data download + processing | `python scripts/prepare_data.py` | Downloaded from the original hosts. All processed files are identical to the originals: traffic and AS-733 files byte-for-byte; topology JSONs differ only in the absolute source path in `provenance`. Raw SHA-256 values match the manifest. About 2.5 min |
| D1 data | `python scripts/prepare_d1_data.py` | 20 topologies; manifest identical except the download-source label. About 5.5 min |
| Smoke: E0, throughput, calibration, single-regime, absorption | `bash scripts/reproduce.sh smoke` | All pass (3–9 s each) |
| Smoke: continual (FT/uniform/DFR) | `run_continual.py --variant smoke` | Pass. `A.csv` **bit-identical** to the committed smoke `results/continual/20261214T135810Z_seed0_smoke` (6/6 files) |
| Smoke: PR | `run_continual.py --variant pr_smoke` | Pass. **Bit-identical** to `results/continual/20261220T185539Z_seed0_pr_smoke` |
| Smoke: FEW events | `run_fews_events.py --variant smoke` | Pass, 209 s |
| Smoke: D1 events | `run_d1_events.py --variant smoke` | Pass, 2 min (needs `prepare_d1_data.py` first) |
| Recompute Phase 3 analysis | `analyze_phase3.py` | `report.json` and all 17 CSVs identical to `results/analysis_phase3/20261214T205318Z_seed0` |
| Recompute D1 freeze | `analyze_d1.py freeze ...` | `frozen.json` thresholds and decisions identical. The scores differ by ≤ 1e-15 (floating point), so the pickle hash differs |
| Recompute D1 test | `analyze_d1.py test ...` | `results.json`, `per_topology.csv`, `regret.csv` identical; `test_scores.csv` within 1e-16 |

**Release-package check:**
- **Setup:** `FEW_project7_main.zip` and `FEW_project7_processed_data.zip`, built from commit `deba9932`, were extracted into an empty directory with a new virtualenv. These commands were run from there:
  - `bash scripts/reproduce.sh tests` gives **89 passed**.
  - `bash scripts/reproduce.sh check` takes 20 s. The regenerated files are byte-identical to the committed ones: Phase 3 `report.json`, `A_all.csv` and E2/E4 tables; final-comparison `per_run.csv`, `methods.csv`, `by_sequence.csv`, `decision.json`; D1 `results.json`, `per_topology.csv`, `regret.csv`. D1 `frozen.json` matches apart from the pickle hash. The independent verifier gives INCONCLUSIVE.
  - `bash scripts/reproduce.sh smoke` runs all 9 pipelines in about 5 min. Continual smoke 6/6 and PR smoke `A.csv` are byte-identical to `FEW_project7_smoke_reference.zip`.
- **Bug found by this check (fixed in `deba9932`):** `analyze_phase3.py` without arguments picked up the PR run as input. Its default now skips it, and the commands name the inputs.
- **Later commits:** they change documentation only.

**Determinism:** for a fixed seed and the same package versions, training on CPU reproduced bit-for-bit across two separate environments (the smoke checks above). Full runs were not re-executed in the clean copy, because of their cost (hours).

## 5. Known limitations

- **Simulated dynamics.** Every result comes from the project's queueing simulator, driven by real topologies and real traffic matrices where these exist. It was validated against M/D/1 theory and a packet-level reference, not against measurements.
- **Kaggle runs.** Phase 4 and D1 event datasets were produced on Kaggle (`notebooks/d1_p4_calibration.ipynb`, `d1_p5_test.ipynb`). The local smoke variants exercise the same code.
- **Small effects, low power.** Phase 3 differences between methods are small. D1 has n = 8 test topologies.
- **Report and slides** have not yet been rebuilt with the final numbers.
