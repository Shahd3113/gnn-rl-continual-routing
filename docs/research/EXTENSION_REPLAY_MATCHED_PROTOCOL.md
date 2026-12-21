# Exploratory extension: compute-matched uniform replay (protocol)

- **Date:** 2026-12-21.
- **Approval:** the researcher approved this run on 2026-12-21.
- **Committed before:** any run of this variant exists.
- **Status:** EXPLORATORY. This is not a confirmatory test. The pre-registered controlled PR decision (INCONCLUSIVE; `results/analysis_final/20261220T210115Z_seed0`) is **unchanged whatever this run shows**.
- **Design source:** `docs/audit/3_HOUR_EXPERIMENT_DECISION.md`.

## 1. Question

Is periodic retraining's controlled advantage over uniform replay (+0.0127 final ACC) explained by PR's 2.92× training steps? Or does it persist once replay receives the same step budget?

This run separates **compute** from **restart + full memory**. It cannot separate restart from memory.

## 2. Design (fixed)

| Item | Setting |
|---|---|
| Method | `uniform` replay with **all** Phase 3 settings unchanged (memory 160, replay fraction 0.25, 16 envs × 128 steps, learning rate annealed per stage, fresh optimiser per stage, last iterate deployed) |
| Per-stage budget | `stage_steps` 118,784 (58 PPO updates) |
| Total steps | 5 × 118,784 = 593,920, vs PR's 598,016 (−0.7%) |
| Evaluation cadence | `eval_every_updates` 10, the same as PR's. It only logs validation curves; it never selects what is deployed. |
| Sequences | Q-S1, Q-S2, Q-S3, Q-MIX × abilene, geant, germany50 |
| Seeds | 0, 1, 2 (36 runs) |
| Pairing | `--reuse-sequences results/continual/20261214T144744Z_seed0`, so regimes, test seeds and stage-0 policies are the ones Phase 3 and PR used |
| Machine | This container (same machine and torch as Phase 3 and PR) |

**No tuning:** no setting is chosen after seeing any result.

**Disclosed repeated use:** the test seeds are the same ones used by Phase 3, by PR and by the natural extension.

## 3. Readouts (fixed before the run)

Analysis script: `scripts/analyze_replay_matched.py`, committed with this protocol.

For each contrast below the script reports:
- the mean paired difference in final ACC;
- a **unit** percentile bootstrap 95% CI (36 units, 2,000 resamples, seed 0);
- a **cluster** percentile bootstrap 95% CI (12 sequence × family clusters, resampled whole, 2,000 resamples, seed 0);
- the number of clusters with a negative mean.

It also reports ACC over time and forgetting.

**Contrasts**
- **C-a:** matched − PR (main readout).
- **C-b:** matched − uniform-40k (Phase 3 uniform, same seeds): does more compute help replay?

**Fixed wording for C-a, applied by rule:**

| Condition | Wording |
|---|---|
| Mean ≥ 0 **and** both CIs have upper bound ≥ 0 | "With matched training compute, replay reached PR's controlled final ACC; PR's advantage is consistent with a compute effect." |
| Cluster CI upper bound < 0 | "PR's advantage persisted at matched compute; it is consistent with a restart/full-memory effect, not compute alone." |
| Otherwise | "Matching compute did not resolve the difference (mixed/uncertain)." |

## 4. Integrity checks

- Every run's stage-0 column equals Phase 3 uniform's stage-0 column for the same unit (pairing).
- Every run reports the configured `stage_steps` of 118,784.
- There are 36 runs.

## 5. Stop rule

Once the first jobs finish, project the total wall time. If the projection exceeds **2.75 h**, stop the run and report; it can be resumed with `--resume <run dir>`.

## Amendment A1 (2026-12-21): execution platform. No design, readout or wording change.

The original text above is kept unchanged.

1. **What happened.** On the researcher's instruction, the run started in the assistant's container at 04:49 UTC was stopped at about 04:53 UTC. No job had finished: 0 of 36. Its folder is kept, marked ABORTED, at `results/aborted_local/20261221T044946Z_seed0_replay_matched`. It is not a result and is not to be resumed or analysed.
2. **Where it runs instead.** The researcher runs the experiment on Kaggle (CPU) with the package `FEW_replay_matched_kaggle.zip`. The design (§2), readouts and wording (§3) and the integrity checks (§4) are unchanged.
3. **Two consequences to disclose:**
   - **(a) Platform difference.** §2 says the runs use the same machine and torch version as Phase 3 and PR. On Kaggle they will not. The matched runs will come from Kaggle's torch build, while uniform-40k and PR come from the container (Phase 4 measured training-history differences of up to 0.05 between these platforms).
     - C-a (matched − PR) and C-b (matched − uniform-40k) therefore include a platform component that this design cannot separate.
     - The stage-0 pairing check (§4) still applies. The natural-PR extension on Kaggle reproduced stage-0 scores exactly (difference 0.0).
     - This caveat must be stated next to any C-a or C-b result.
   - **(b) Stop rule.** The 2.75 h rule in §5 was a compute-budget rule for the container. On Kaggle the budget is the session limit. If a session ends early, the notebook resumes the run and skips finished jobs; a job that was interrupted mid-way restarts from its beginning. This changes no result.

## Amendment A2 (2026-12-21): batched execution across Kaggle sessions. No design, readout or wording change.

The original text and A1 are kept unchanged.

1. **Why.**
   - The researcher has about 2 h of Kaggle runtime available.
   - Measured Kaggle speed for this workload is 3.84–3.96× slower than the container. This is the PR wall time on the same families at the same step count; rollout speed is 4.3–4.5× slower.
   - So all 36 jobs in one session would take about 6.2–8.0 h. A1's figure of 5–6 h, based on the D1 ratio of 2.6×, was too low.
2. **What changes: only where and in which order jobs run.**
   - The 36 jobs (unchanged: 12 sequences × seeds 0–2, `stage_steps` 118,784, everything else as in §2) are split into 5 fixed batches in `configs/extension/replay_matched_batches.json` (7–8 jobs each). The split comes from per-job cost estimates (`scripts/make_replay_matched_batches.py`) and was fixed before any run.
   - Each batch runs in its own Kaggle session; sessions may run at the same time.
   - `scripts/run_continual.py --batch-file/--batch` selects a batch's jobs and nothing else.
   - Every job seeds itself (`runner.run_sequence`: `set_seeds(run_seed)`, then `run_seed * 100 + j` per stage), so no job's result depends on the batch, the order or the worker.
3. **Analysis.** `scripts/analyze_replay_matched.py` pools the 5 batch folders (`--matched` takes several folders; a unit found twice stops the analysis). The readouts, bootstrap settings, integrity checks (§4) and fixed wording (§3) are unchanged.
4. **Additional disclosure.** Different sessions may run on different Kaggle CPU models. Each batch records its CPU model in `versions.json`; report them with A1's platform caveat.
5. **Not changed for speed.** No change to the number of runs, seeds, step budgets, evaluation cadence or analysis criteria.
   - The workload is about 56% environment rollout, 33% PPO update and 11% evaluation and loading (container logs of uniform-40k). No code-level speed-up of the simulator or PPO was made, because none can be shown to leave results unchanged without running it.
   - GPU sessions are not used: the code runs on the CPU, and GPU sessions offer fewer CPUs.
