# Fine-Tuning, Replay, or Retraining? Continual Learning for Packet Routing with Graph Neural Networks and Reinforcement Learning Under Non-Stationary Shifts

Code, configurations, pre-registration documents and result files for the paper of the same title (submitted to *Neurocomputing*).

**Authors:** Shahd I. Eldeihy, Ali Hamdy, Mohamed S. Omar, Ahmed B. Zaky (corresponding author)
Department of AI and Data Science, Egypt-Japan University of Science and Technology, Alexandria, Egypt.

The project started as course project 7, "Continual graph RL for evolving networks". The experiments added after review (cluster-level re-analysis, ns-3 check, latency-aligned reward, cumulative drift, decomposition of periodic retraining, architecture and DFR ablations) are described in `docs/research/REVISION_PROTOCOL.md` and `docs/research/REVISION_RESULTS.md`.

## What this repository does

- **The agent.** A packet-routing agent (a GraphSAGE encoder trained with PPO; the PPO code is our own, in CleanRL style) routes packets on real networks.
- **The changes.** The network changes over time:
  - links and nodes fail or are added (S1, topology);
  - link capacities and latencies change (S2, attributes);
  - traffic demand changes (S3);
  - real traffic-matrix windows and real AS-graph snapshots change (natural sequences).
- **What we measure:**
  - how much the policy forgets earlier conditions;
  - how fast it adapts;
  - what each method costs in compute and memory.
- **The five methods compared:**

  | Method | Description |
  |---|---|
  | No adaptation | The stage-0 policy, frozen |
  | Fine-tuning | No memory |
  | Uniform replay | Continual learning with uniform replay |
  | DFR | Drift- and forgetting-aware replay |
  | Periodic retraining | From scratch, on all data seen so far |

- **The keep-or-adapt test.** A pre-registered held-out study (D1) tests whether a cheap zero-shot check can decide *when* adaptation can be skipped, with a calibrated miss rate, on 8 unseen Topology Zoo networks.

**We do not claim novelty for combining a GNN with PPO.** See the report for related work, including GNN-DRL routing and continual graph MARL.

**Negative results are reported as found.** The FEW predictor (Phase 4) did not beat a zero-shot check, and several D1 hypotheses failed. See `docs/IMPLEMENTATION_LOG.md`.

## Requirements and installation

- Python ≥ 3.10. Tested on 3.13; Kaggle used 3.13 / 3.12.
- CPU only; 4 cores is enough. Graphs have ≤ 300 nodes (the AS-733 subgraph); the SNDlib and Zoo networks have 12–68.
- Disk: about 2 GB with data and results.

```bash
pip install -e ".[fews]" -r requirements.txt     # or, for the exact tested versions:
# pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q          # 89 tests
```

**One-command reproduction** (`scripts/reproduce.sh`, run from the repository root):

| Level | Command | Time (4 CPU cores) | What it does / expected output |
|---|---|---|---|
| tests | `bash scripts/reproduce.sh tests` | ~2 min | `89 passed` |
| data | `bash scripts/reproduce.sh data` | ~8 min, needs internet | `data/processed/...`; manifests in `data/manifests/` (raw SHA-256 checked) |
| check | `bash scripts/reproduce.sh check` | ~1 min | Re-derives the Phase 3, final-comparison and D1 numbers from the included raw results into new `results/analysis_*`, `results/d1_*` folders; they should match the committed ones |
| smoke | `bash scripts/reproduce.sh smoke` | ~10 min (after `data`) | Tiny end-to-end run of every pipeline; output folders end in `_smoke` and are **not** results |
| full | `bash scripts/reproduce.sh full` | hours (prints commands only) | The full experiment commands below |

`docs/IMPLEMENTATION_STATUS.md` records the clean-environment validation of these levels.

**Exact versions** used for the runs are recorded in every run's `meta.json`:

| Package | Development container | Kaggle |
|---|---|---|
| torch | 2.15.0 | 2.11.0 |
| torch_geometric | 2.8.1 | 2.8.1 |
| numpy | 2.5.3 | 2.1.3 |
| gymnasium | 1.4.0 | 1.2.0 |
| scikit-learn | — | **1.6.1** (required to load `results/d1_freeze/*/models.pkl`) |
| lightgbm | — | 4.6.0 |

## Packages

| Package | Contents | Needed for |
|---|---|---|
| `FEW_project7_main.zip` | Source, configs, tests, notebooks, docs, all experimental result folders with `config.yaml`/`meta.json`, and the policy checkpoints (`model.pt`). Smoke and timing outputs are removed | Everything |
| `FEW_project7_processed_data.zip` (optional) | `data/processed/` and `data/manifests/`; unzip over the repository | Running without internet, in place of `reproduce.sh data`. These are derived from the public datasets below; check their terms before any public redistribution |
| `FEW_project7_smoke_reference.zip` (optional) | The committed `*_smoke` / `*_timing` outputs; unzip over the repository | Only for the bit-identity check of the smoke runs. **These are not results** |

The packages are built from a commit with `bash scripts/make_release.sh` (`release/SHA256SUMS` lists their hashes, and `RELEASE_COMMIT` gives the commit).

## Data (downloaded by script)

| Dataset | Use | Link |
|---|---|---|
| SNDlib: Abilene, GÉANT, Germany50 (topologies, capacities, traffic matrices) | Base networks and natural traffic sequences | https://sndlib.put.poznan.pl/ (formerly sndlib.zib.de) |
| Internet Topology Zoo | 18 unseen networks for D1 (10 calibration + 8 test) | http://www.topology-zoo.org/ (mirror: https://github.com/sk2/topologyzoo) |
| SNAP AS-733 (autonomous-system graphs, 733 daily snapshots) | Natural topology-evolution sequence (Q-NAT-T) | https://snap.stanford.edu/data/as-733.html |

```bash
python scripts/prepare_data.py        # SNDlib + Topology Zoo base files + AS-733 -> data/ (needs internet)
python scripts/prepare_d1_data.py     # the 18 Zoo networks selected in configs/d1/topologies.json
```

If a download fails, the scripts print manual instructions. No data are invented.

## Exact commands

Every script takes `--variant smoke`, a tiny version that runs in minutes. Use it first.

Results go to `results/<experiment>/<run_id>/`, with:
- `config.yaml`;
- `meta.json` (seed, git commit, package versions, hardware).

| Step | Command | Run used in the report |
|---|---|---|
| Simulator validation (E0) | `python scripts/validate_sim.py` | `results/e0_validation/20261212T215006Z_seed0` |
| Shift library + magnitude calibration | `python scripts/calibrate_shifts.py` | `results/shift_calibration/20261213T230140Z_seed0` |
| Single-regime policies (stage-0 checkpoints) | `python scripts/train_single_regime.py` and `--variant seeds34` | `results/single_regime/20261213T232208Z_seed0`, `.../20261214T134947Z_seed3_seeds34` |
| E1 zero-shot absorption | `python scripts/eval_absorption.py` | `results/absorption/20261214T143509Z_seed0` |
| E2/E4 continual: fine-tuning, uniform replay, DFR (225 runs) | `python scripts/run_continual.py` | `results/continual/20261214T144744Z_seed0` |
| Phase 3 analysis + figures | `python scripts/analyze_phase3.py --absorption results/absorption/20261214T143509Z_seed0 --continual results/continual/20261214T144744Z_seed0` | `results/analysis_phase3/20261214T205318Z_seed0` |
| **Periodic retraining** (36 runs, paired with Phase 3) | `python scripts/run_continual.py --variant pr --reuse-sequences results/continual/20261214T144744Z_seed0` | `results/continual/20261220T185718Z_seed0_pr` |
| **Final comparison** (all baselines) + figure | `python scripts/analyze_final.py --pr results/continual/20261220T185718Z_seed0_pr` | `results/analysis_final/20261220T210115Z_seed0` (verify: `python scripts/verify_final_independent.py results/continual/20261220T185718Z_seed0_pr results/analysis_final/20261220T210115Z_seed0`) |
| Phase 4 FEW event dataset | `python scripts/run_fews_events.py` | `results/fews_events/20261217T230931Z_seed0` |
| Phase 4 label reliability, E5 / Gate B | `python scripts/analyze_fews_reliability.py --events ...`; `python scripts/analyze_fews_e5.py --events ...` | `results/fews_reliability/20261219T170241Z_seed0`, `results/fews_e5/20261218T164810Z_seed0` |
| D1 feasibility (design data) | `python scripts/analyze_d1_feasibility.py --events results/fews_events/20261217T230931Z_seed0` | `results/d1_feasibility/20261219T170417Z_seed0` |
| D1 calibration events (P4, Kaggle) | `python scripts/run_d1_events.py --splits calibration` | `results/d1_events/20261219T194456Z_seed9` |
| D1 freeze thresholds | `python scripts/analyze_d1.py freeze --cal results/d1_events/20261219T194456Z_seed9 --design results/fews_events/20261217T230931Z_seed0` | `results/d1_freeze/20261220T060204Z_seed0` |
| D1 test events (P5, Kaggle) | `python scripts/run_d1_events.py --splits test` | `results/d1_events/20261220T083721Z_seed9` |
| D1 confirmatory test | `python scripts/analyze_d1.py test --test results/d1_events/20261220T083721Z_seed9 --frozen results/d1_freeze/20261220T060204Z_seed0` | `results/d1_test/20261220T155614Z_seed0` |
| Report + slides | see `docs/report/build/README.md` | `docs/report/` |

**Notebooks.** `notebooks/` holds Kaggle/Colab notebooks for each phase. Step-by-step Kaggle guides are in `KAGGLE_PHASE3.md`, `KAGGLE.md` (Phase 4) and `KAGGLE_D1.md` (D1 P4/P5).

**Compute.** The table below covers the Phase 3 and periodic-retraining runs, on one CPU core per run.

| Run | Time |
|---|---|
| One continual sequence | 290–340 s (fine-tuning / replay) |
| The 225-run Phase 3 sweep | 6.1 h on 4 cores (development container) |
| One periodic-retraining sequence | 540–1,190 s (two retrains from scratch, 300k steps each) |
| The 36-run periodic-retraining sweep | 2.0 h on 4 cores (development container) |
| D1 P4 (Kaggle CPU) | 10.5 h |
| D1 P5 (Kaggle CPU) | 8.1 h |

## Reproducibility

- **Seeds.** Environment, learner and evaluation seed blocks are disjoint (`src/few/eval/harness.py`). Methods are compared with common random numbers: the same regimes, test seeds and stage-0 checkpoint.
- **Splits.** Test seeds and the D1 test topologies were never used for training or tuning.
- **Frozen protocol.** The D1 thresholds were frozen and committed (`frozen.json` SHA-256 `fda366a2…`) before the test topologies were run.
- **Checkpoints.**
  - Stage-0 policies: `results/single_regime/*/<family>/sage_ppo_fdist/seed*/model.pt`.
  - Final policy of every continual run: `results/continual/*/runs/<seq>/<family>/<method>/seed*/model.pt`.
  - Load with `few.continual.runner.load_model`.
- **Deviations** from the specification are marked `# DEVIATION:` in the code and listed in `docs/IMPLEMENTATION_LOG.md`.

## Documentation

- `docs/proposal_v3.md`: original specification.
- `docs/proposal_v4_addendum_D1.md`: D1 pre-registration, with dated amendments A1 and A2.
- `docs/IMPLEMENTATION_LOG.md`: every phase, decision, deviation and result.
- `docs/research/`: novelty search, pivot report, and the final audit and plan.
- `docs/report/`: Word report and PowerPoint slides.

## Reuse and AI-assistance statement

- **Reused code and data:**
  - PyTorch, PyTorch Geometric, Gymnasium, NetworkX, scikit-learn, LightGBM, SHAP and matplotlib, as libraries;
  - the datasets listed above, under their own terms.
- **Our own code:** the PPO implementation follows the CleanRL single-file style but is written for this project. No RL library code is copied.
- **AI assistance.** An AI coding assistant (Claude, Anthropic) wrote most of the code, configs, analysis scripts and documentation drafts under the team's direction. The team reviewed and ran it. Every reported number comes from a result file in `results/`. Details: `docs/AI_ASSISTANCE.md`.

## How to cite

If you use this code or the result files, please cite the paper:

> S. I. Eldeihy, A. Hamdy, M. S. Omar, A. B. Zaky, Fine-Tuning, Replay, or Retraining? Continual Learning for Packet Routing with Graph Neural Networks and Reinforcement Learning Under Non-Stationary Shifts, submitted to *Neurocomputing*.
