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
