# Exploratory extension: compute-matched uniform replay — results

- **Date:** 2026-12-21.
- **Status:** EXPLORATORY.
- **Protocol:** `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md`, with amendments A1 and A2.
- **Pre-registered controlled PR decision:** INCONCLUSIVE (`results/analysis_final/20261220T210115Z_seed0`). **It is unchanged.** This experiment cannot change it.

## Provenance (verified)

**Runs**
- The researcher ran 5 batch sessions on Kaggle (CPU, 4 CPUs each, torch 2.11.0+cpu), in parallel. All started between 05:41 and 05:46 UTC and ended between 06:42 and 06:55 UTC, so each took 59–69 min.
- Run folders, one per batch:

  | Folder | Batch |
  |---|---|
  | `results/continual/20261221T054328Z_seed0_replay_matched` | 1 |
  | `results/continual/20261221T054129Z_seed0_replay_matched` | 2 |
  | `results/continual/20261221T054203Z_seed0_replay_matched` | 3 |
  | `results/continual/20261221T054556Z_seed0_replay_matched` | 4 |
  | `results/continual/20261221T054527Z_seed0_replay_matched` | 5 |

**Analysis**
- Folder: `results/analysis_replay_matched/20261221T074702Z_seed0`. It was run in a 6th Kaggle session (CPU model Intel Xeon @ 2.20 GHz). Its Kaggle logs are in `kaggle_logs/`.

**Checks**
- The upload `results_7.zip` has SHA-256 `64b571b65f9b113b4481ee1202053594fcf0266ba091cabeb5169924d2aba998`. The inner `replay_matched_results.zip` has SHA-256 `860382fc69de4c20b01db69c097760b127e32015ea7767939d883387462694fc`, which matches the `.sha256` file written on Kaggle.
- The code hash of all 5 runs is `337d5c9d537ea650`. That equals the hash of the release commit `ce29c4ee`, which the package was built from and which the Kaggle log names.
- Each batch folder holds exactly its batch's jobs from `configs/extension/replay_matched_batches.json` (7, 7, 8, 7, 7 = 36). Every run has `stage_steps` 118,784 and `eval_every_updates` 10.
- **Integrity checks (protocol §4), all PASS:**
  - 36 runs;
  - `stage_steps` correct in every run;
  - the stage-0 column is identical to Phase 3 (maximum difference 0.0, so the pairing holds);
  - the reference contrast uniform − PR reproduces `analysis_final` exactly.
- **Re-analysis in the container:** `analyze_replay_matched.py`, run on the 5 folders, gave all 6 tables byte-identical. That duplicate output was deleted.
- **Independent recomputation** from the raw `A.csv` files (outside the script): C-a +0.0022, C-b +0.0149, stage-0 difference 0.0.

## Results

### Final ACC, mean over 36 paired units

| Method | Training steps | Stored scenarios | Final ACC | ACC over time | Forgetting |
|---|---|---|---|---|---|
| FT | 204,800 | 0 | 0.8528 | 0.8617 | 0.0167 |
| Uniform replay (40k/stage) | 204,800 | 160 | 0.8584 | 0.8662 | 0.0109 |
| DFR | 204,800 | 160 | 0.8584 | 0.8641 | 0.0091 |
| Periodic retraining (PR) | 598,016 | 12,000 | 0.8711 | 0.8755 | 0.0168 |
| **Uniform replay, compute-matched** | 593,920 | 160 | **0.8733** | **0.8794** | 0.0123 |

### Contrasts

Bootstrap settings: 2,000 resamples, seed 0. The unit CI resamples 36 units; the cluster CI resamples the 12 sequence × family clusters.

| Contrast | Mean | Unit 95% CI | Cluster 95% CI | Clusters < 0 |
|---|---|---|---|---|
| **C-a: matched − PR** (main readout) | **+0.0022** | [−0.0089, +0.0120] | [−0.0073, +0.0131] | 6 / 12 |
| C-b: matched − uniform-40k | +0.0149 | [+0.0065, +0.0239] | [+0.0019, +0.0280] | 4 / 12 |
| Reference: uniform-40k − PR (= analysis_final) | −0.0127 | [−0.0272, −0.0011] | [−0.0285, +0.0008] | 7 / 12 |

### Fixed wording for C-a (protocol §3, applied by rule)

> "With matched training compute, replay reached PR's controlled final ACC; PR's advantage is consistent with a compute effect."

The rule's condition holds: the mean is ≥ 0 and the upper bounds of both CIs are ≥ 0.

### Heterogeneity (descriptive, mean per group)

| Group | C-a (matched − PR) | C-b (matched − uniform-40k) |
|---|---|---|
| abilene | +0.0009 | +0.0105 |
| geant | +0.0109 | +0.0321 |
| germany50 | −0.0054 | +0.0019 |
| Q-S1 | −0.0014 | +0.0074 |
| Q-S2 | +0.0074 | +0.0298 |
| Q-S3 | −0.0080 | +0.0188 |
| Q-MIX | +0.0107 | +0.0034 |

## What this shows and does not show

**What it shows (exploratory)**
- Uniform replay given the same number of training steps as periodic retraining, but with 1/75 of its stored scenarios (160 vs 12,000) and no restart from scratch, reached PR's final ACC on the 12 controlled sequences: +0.0022, with both CIs covering 0.
- The controlled-setting gap between PR and replay at the original budget (−0.0127) is therefore consistent with a **compute** effect. It does not require PR's restart or its full memory.
- Giving replay more compute raised its final ACC by +0.0149; both CIs exclude 0. Most of that gain comes from GÉANT and from the Q-S2 and Q-S3 sequences.

**What it does not show**
- **Equivalence of replay and PR.** There is no equivalence test, and the CIs (about ±0.01) are wide relative to the effects.
- **Anything confirmatory.** The pre-registered decision stays INCONCLUSIVE.
- **Restart vs memory.** The design separates compute from restart + memory together; it cannot separate restart from memory.
- **Generalisation** beyond the 12 controlled sequences, the 3 SNDlib families and the simulator.

**Platform caveat (amendment A1, must accompany C-a and C-b)**
- The matched runs ran on Kaggle (torch 2.11.0+cpu). Uniform-40k and PR ran in the container.
- C-a and C-b therefore include a platform component this design cannot separate. Phase 4 measured training-history differences of up to 0.05 between these platforms.
- The stage-0 evaluation, which involves no training, was identical (difference 0.0).
- C-b in particular, "more compute helps replay", compares a Kaggle run with a container run. It is the readout most exposed to this caveat.

**Batch CPU models (amendment A2)**
- Each batch recorded its CPU model in its own `versions.json`. Those batch logs were not part of the uploaded analysis ZIP; they are inside the 5 `replay_matched_batch<k>_results.zip` files on Kaggle.
- The received run metadata shows the same platform string, 4 CPUs and torch 2.11.0+cpu for all 5 batches.
- The analysis session ran on an Intel Xeon @ 2.20 GHz.

**Wall time**
- The `wall_seconds` in `methods.csv` (matched 1,940 s per job) were measured on Kaggle. The other methods' wall times were measured in the container. Do not compare them; compare training steps.
- The runtime estimate for one batch was 1.3–1.8 h of training. The batches took 59–69 min in total. Actual Kaggle speed for this workload was about 2.75× slower than the container, against the 3.5–4.4× assumed, so the estimate was conservative.
