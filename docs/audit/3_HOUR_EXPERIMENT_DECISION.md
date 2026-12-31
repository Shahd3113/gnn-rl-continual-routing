# Three-hour experiment decision

- **Date:** 2026-12-21.
- **Status:** design only. **Nothing has been run.** Running requires your explicit approval.

## 1. Candidates

| Candidate | Scientific question | Expected runtime | Required inputs | Expected value | Risks | Adds new evidence? |
|---|---|---|---|---|---|---|
| **C1. Compute-matched uniform replay** on the 12 controlled sequences, seeds 0–2 (36 runs) | Is PR's controlled advantage (+0.013 over uniform) explained by its 2.92× training steps, or by the restart plus full memory? | **About 2.0 h** in this container on 4 workers (range 1.8–2.2 h; derivation in §3) | Phase 3 sequences and stage-0 policies (`results/continual/20261214T144744Z_seed0`), all already present | **High.** It removes the main confound in the only CL-vs-retraining comparison, the reviewer's first objection. | Runtime overrun (abort rule). Uniform at 2.9× steps may overfit the newest stage; that would itself be informative. It separates compute from restart + memory, but **not** restart from memory. | Yes: new runs |
| C2. Post-hoc sensitivity analyses (cluster bootstrap; PR's final-stage structure; leave-one-family-out) | Are the descriptive conclusions robust to the unit of analysis? | Under 10 min, no training | Existing per-run CSVs | Medium. Already done in the audit [audit-computed]; it just needs writing up as post-hoc. | Garden of forking paths if over-used | No new data; only re-analysis |
| C3. Compute-matched FT **and** DFR (plus uniform) | As C1, for every CL method | About 6 h | As C1 | Slightly higher than C1 | **Over budget**; delays writing | Yes |

**Rejected**
- **C3:** over budget. C1 answers the main question with the simplest replay method.
- **C2 as "the experiment":** it adds no new evidence. Do it anyway, labelled post hoc, during writing.
- **Not considered:**
  - new datasets, EWC, ns-3: more than 3 h;
  - reruns of Phases 1–3, the 36 PR runs or the 9 natural runs: forbidden by the brief.

## 2. Recommendation: A. Run one additional experiment (C1)

C1 is not chosen because it is easy. It addresses the single largest validity threat that can be fixed within budget.

### What changes in the paper

| Outcome (fixed in advance; exploratory, not confirmatory) | Paper wording |
|---|---|
| matched − PR ≥ 0 (point estimate), with unit and cluster CIs covering 0 or above | "With matched training compute, replay reached PR's controlled final ACC; PR's advantage is consistent with a compute effect." |
| matched − PR < 0, with the cluster CI entirely below 0 | "PR's advantage persisted at matched compute; it is consistent with a restart/full-memory effect, not compute alone." |
| Anything else | "Matching compute did not resolve the difference (mixed/uncertain)." |

The **pre-registered PR decision stays INCONCLUSIVE** whatever happens. C1 is reported in its own exploratory subsection.

## 3. Design

- **Method:** `uniform` replay. Everything is unchanged (memory 160 scenarios, replay fraction 0.25, 16 envs × 128 steps, learning rate annealed per stage, fresh optimiser per stage, last iterate deployed) **except** the per-stage budget:

  | | Per stage | Total |
  |---|---|---|
  | C1 | `stage_steps` 118,784 (58 updates × 2,048) | 593,920 |
  | PR | — | 2 × 299,008 = 598,016 |

  The C1 total is −0.7% of PR's.
- **Evaluation:** `eval_every_updates: 10`, the same cadence as PR's `pr_eval_every_updates`. Evaluations only feed the logged validation curves; deployment never uses them.
- **Sequences:** Q-S1, Q-S2, Q-S3, Q-MIX × abilene, geant, germany50. Seeds 0, 1, 2. Reused with `--reuse-sequences results/continual/20261214T144744Z_seed0`, so the runs are paired with Phase 3, PR and uniform-40k (same container and torch version as both).
- **Comparisons (all exploratory):**
  1. matched − PR;
  2. matched − uniform-40k (does more compute help replay at all?).

  For each: mean, unit bootstrap 95% CI over 36 units (2,000 resamples), **cluster** bootstrap 95% CI over 12 sequence–family clusters, signs per cluster, ACC over time, and forgetting.
- **No tuning.** No hyper-parameter is chosen after seeing any result. The test seeds are the same ones already used (disclosed as repeated use).

### Runtime derivation

| Item | Value |
|---|---|
| uniform-40k in the controlled set (container, 4 workers) [audit-computed from `results/analysis_final/20261220T210115Z_seed0` per_run] | 2.62 CPU-h total; 262 s per run |
| Step ratio | 2.92× → about 765 s per run, 7.6 CPU-h |
| Wall time | 7.6 CPU-h / 4 workers ≈ **1.9 h**, plus about 5% overhead |
| Cross-check: PR's own 36 runs, same container, similar step count | **2.04 h** measured |

**Estimate: 1.8–2.2 h.**

**Abort rule.** After the first round of 4 runs finishes, project the total. If the projection is above 2.75 h, stop with `TaskStop` and report. `--resume <run dir>` allows continuing later.

## 4. Implementation plan (to do only after approval)

### Step 0: protocol commit, before any run

Add `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md`, dated, containing:
- this design;
- the three outcome readouts and their wording from §2;
- the statement that the INCONCLUSIVE decision is unchanged.

Commit it.

### Step 1: config

Append to `configs/experiments/continual.yaml` under `variants:`:

```yaml
  # EXPLORATORY (docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md): uniform replay with training steps
  # matched to PR (58 updates/stage x 5 = 593,920 vs PR 598,016). Run with
  # --reuse-sequences results/continual/20261214T144744Z_seed0 so it is paired with Phase 3 and PR.
  replay_matched:
    seeds: [0, 1, 2]
    methods: [uniform]
    sequences:
      - {name: Q-S1,  kind: controlled, shift: S1,  bin: large, families: [abilene, geant, germany50]}
      - {name: Q-S2,  kind: controlled, shift: S2,  bin: large, families: [abilene, geant, germany50]}
      - {name: Q-S3,  kind: controlled, shift: S3,  bin: large, families: [abilene, geant, germany50]}
      - {name: Q-MIX, kind: controlled, shift: MIX, bin: large, families: [abilene, geant, germany50]}
    continual: {stage_steps: 118784, eval_every_updates: 10}
```

`load_config` deep-merges variants (`src/few/utils/runlog.py::_deep_update`), so every other `continual` key keeps its base value.

### Step 2: analysis script

Add `scripts/analyze_replay_matched.py`, written and committed **before** the run. It:
- pairs by (sequence, family, seed);
- computes the contrasts in §3 with unit and cluster bootstraps;
- writes `results/analysis_replay_matched/<ts>/`.

### Step 3: check the job plan (seconds; trains nothing)

```bash
python scripts/run_continual.py --variant replay_matched --reuse-sequences results/continual/20261214T144744Z_seed0 --dry-run
```

`--dry-run` exists in `scripts/run_continual.py`. It prints and checks the job plan: 36 jobs, the reused sequences and the stage-0 policies.

### Step 4: full run (about 2 h; only after your approval)

```bash
python scripts/run_continual.py --variant replay_matched --reuse-sequences results/continual/20261214T144744Z_seed0
```

To resume after an interruption:

```bash
python scripts/run_continual.py --variant replay_matched --reuse-sequences results/continual/20261214T144744Z_seed0 --resume results/continual/<new>_replay_matched
```

### Step 5: analysis

```bash
python scripts/analyze_replay_matched.py --matched results/continual/<new>_replay_matched --pr results/continual/20261220T185718Z_seed0_pr --phase3 results/continual/20261214T144744Z_seed0
```

### Step 6: integrity checks, log, commit

- Check that stage-0 scores are identical to Phase 3 (pairing).
- Check `steps_total` = 593,920 for every run.
- Update `docs/IMPLEMENTATION_LOG.md` and `docs/AI_ASSISTANCE.md`, then commit.

**Expected outputs**
- 36 run folders, each with an A matrix, a history and `steps_total`;
- `per_run.csv`, `contrasts.csv` (unit and cluster CIs), `by_cluster.csv`, `summary.json`;
- one figure: ACC against training steps, with the matched replay point added.

## 5. If not approved: fallback B

Stop experimenting and write the paper. State as a primary limitation that "PR's controlled advantage is confounded with 2.9× training compute and 75× stored scenarios; a compute-matched control was not run." The manuscript roadmap is in `PAPER_READINESS_CHECKLIST.md` §3.
