# Final research audit: Project 7 / FEW

- **Date:** 2026-12-21. **Repository state audited:** commit `62ac287b`, clean tree.
- **Scope:** audit only. No result, protocol, pre-registration or methodology was changed, and no experiment was run. The one exception: a dated erratum to my own interpretation in `docs/research/EXTENSION_NATURAL_PR_RESULTS.md` (see §3.9). It adds text and keeps the original sentence.
- **Companion files** in `docs/audit/`:
  - `REQUIREMENT_TRACEABILITY_MATRIX.csv`
  - `EXPERIMENT_INVENTORY.csv`
  - `CONTRIBUTION_AND_NOVELTY_ASSESSMENT.md`
  - `3_HOUR_EXPERIMENT_DECISION.md`
  - `PAPER_READINESS_CHECKLIST.md`

**Evidence labels**

| Label | Meaning |
|---|---|
| **[file]** | Read directly from a committed file. |
| **[re-run]** | Reproduced byte-identically during verification. |
| **[audit-computed]** | Computed during this audit from committed per-run files by scripts outside the repository. Not written to `results/`. |
| **[interpretation]** | My judgement. |
| **[recommendation]** | What I propose. |

---

## 1. Requirements traceability (Part 1)

The full matrix is in `REQUIREMENT_TRACEABILITY_MATRIX.csv`: 31 rows covering the course requirements M1–M9, the optional items, the proposal hypotheses and experiments, and D1.

**Source caveat [file].** The original Project 7 assignment text is **not in the repository**. The only source for M1–M9 is the quotation table in `docs/research/FINAL_15H_AUDIT_PLAN.md` §1. Traceability to the course is therefore only as good as that transcription. Add the assignment PDF or text to `docs/` before submission.

**Status counts**

| Group | Fully | Partially | Not satisfied | Not verifiable |
|---|---|---|---|---|
| Course requirements (M1–M9, M4 split into five) | 8 | 5 | 0 | 0 |
| Optional course items | 0 | 0 | 3 | 0 |
| Proposal and D1 items (15: hypotheses, E4, ablations, statistics, simulator, split) | 0 | 5 (E4, D1-H1, statistics, simulator, split) | 9 | 1 (H6) |

### Answers

1. **Have we fulfilled the original requirements?**
   - **Course (implementation) requirements: yes, apart from small gaps.**
     - The team names are placeholders (README, `team.json`).
     - Adaptation speed is computed but uninformative.
     - The overhead table mixes machines.
     - The PR comparison is not compute-matched.
   - **The original research proposal (`docs/proposal_v3.md`): no.**
     - Every pre-registered positive hypothesis of Part A (H1, H2, H3) and Part B (H4, H5, H6) is unsupported or untested.
     - D1 confirmed only its validity hypothesis, and only on average over topologies.
2. **Did the scope gradually change?** Yes, in four steps:
   - from Part A attribution plus Part B FEW;
   - to D1, a calibrated keep-or-adapt rule (after the Gate B failure);
   - to a CL vs periodic-retraining comparison (after the 15 h audit, 2026-12-20);
   - to a natural-sequence descriptive extension.

   Each step was logged with a date. D1 amendment A1 was made **after** the P2 no-go and **before** any calibration or test data; it is disclosed in `docs/proposal_v4_addendum_D1.md`.
3. **Were objectives silently dropped?** Partly. These proposal items were never implemented and have **no dated amendment** that drops them:
   - Q-LONG and E3/H3 plasticity;
   - Q-REV;
   - the 2×2 interaction design;
   - EWC, shrink-and-perturb, and the joint-training upper reference;
   - GAT;
   - all §10 ablations;
   - ns-3/RouteNet validation;
   - p_fail > 0.

   They are mentioned as deferred or "do not attempt" in `FINAL_15H_AUDIT_PLAN.md` and `IMPLEMENTATION_STATUS.md`. That is disclosure, but not a formal amendment. E6/H6 was dropped **correctly**, by the Gate B rule. **[recommendation]** Add one dated scope note that lists every dropped item and its reason.
4. **Are the experiments sufficient to validate the claims?**
   - **Sufficient** for these modest claims:
     - adaptation beats no adaptation on controlled shifts;
     - FT forgetting is small;
     - replay is not significantly better than FT;
     - a zero-shot check is as informative as the learned predictors tested;
     - the topology-level CRC rule holds its risk only on average.
   - **Not sufficient** for these:
     - any claim about *why* PR wins in the controlled setting (compute is confounded);
     - any equivalence claim;
     - any generalisation beyond 3 SNDlib families, 1 AS graph and 1 simulator.
5. **Implementation vs scientific requirements.**
   - Implementation: M5–M8, plus the code side of M1–M4.
   - Scientific: the claim content of M1 and M3, all proposal hypotheses, and D1 H1–H4′.

   Completing the code (all methods run, all metrics computed) **does not** demonstrate the scientific claims. The CL methods do not show a significant benefit over FT, and the CL-vs-retraining question is unresolved.

---

## 2. Chronological timeline (Part 2)

Full per-experiment fields are in `EXPERIMENT_INVENTORY.csv`. The summary below repeats every negative result.

| # | Experiment | Outcome | What it does **not** show |
|---|---|---|---|
| 1 | Phase 1 / E0: simulator validation | Internally consistent (Pearson ≥ 0.9999). Queueing delay biased +8–14%. | External validity; no ns-3 check; no failures (p_fail = 0) |
| 2 | Phase 2: single-regime training, 54 runs × 3 seeds | Learnable. Static Dijkstra is already 0.96–1.00. Natural GÉANT M = 0. | That the task is hard, or that natural shifts are large |
| 3 | Phase 3 E1 (H1) | **Negative.** The GNN advantage disappears once F-dist is added (+0.162 → −0.002). | Any GNN-specific benefit; GAT never run |
| 4 | Phase 3 E2 (H2) | Forgetting 0.017 [0.008, 0.028]. **No difference by shift type** (Friedman p = 0.074). | Mechanism of forgetting |
| 5 | Phase 3 E4: frozen / ft / uniform / dfr, 225 jobs × 5 seeds | Adaptation ≫ frozen. **No Holm-significant difference** among FT 0.861, uniform 0.870 and DFR 0.865. Gate A pointed to a pivot; the researcher continued. | That DFR or replay helps |
| 6 | Phase 4 E5: FEW predictor | **Gate B FAILED** (ρ 0.271 vs zero-shot 0.356; y_F reliability 0.33). E6/H6 not run, by protocol. | Any FEW contribution |
| 7 | D1 P2 feasibility | **NO-GO.** Hurdle beat zero-shot on 1 of 3 families. Led to amendment A1. | — |
| 8 | D1 P4 calibration | Thresholds frozen and recomputed independently. | — |
| 9 | D1 P5 test (8 topologies) | H1 not refuted on average (0.185). **3 of 8 topologies exceed ε.** H4′, H2 and H3 **fail**. | Per-topology risk control; efficiency gain |
| 10 | Controlled PR, 36 runs | PR highest (0.871 vs 0.858). Pre-registered NI decision **INCONCLUSIVE** (Holm 0.144). | Whether the gain is compute, restart or memory |
| 11 | Natural PR, 9 runs (exploratory) | Controlled PR advantage does **not** recur (signs agree in 1/3 and 0/3 sequences). | Equivalence; any confirmatory statement |

**Overall pattern [interpretation].** The project produced one robust positive (adapting beats not adapting under controlled shift) and a sequence of **well-documented null or negative results**. Every proposed mechanism (GNN encoder, shift-type forgetting, FEW, DFR, grouped calibration) failed or showed no advantage over the simplest baseline.

---

## 3. Natural PR verification against the files (Part 3)

**Inputs checked**
- Run `results/continual/20261221T003055Z_seed0_pr_natural`.
- Analysis `results/analysis_natural_pr/20261221T035921Z_seed0`.
- Code hash `0b31a5a9ff1e6380`, which equals the hash of commit `66e9bb80`.
- Write-up `docs/research/EXTENSION_NATURAL_PR_RESULTS.md`.

**Correction to the prompt [file].** The prompt gives the results-ZIP SHA as ending "…d826e". The actual SHA-256 is `8c577f1980492f1cb4313c9610b5457a58d6ea6faa89546e23a6690e08d8266e`. It matches the Kaggle log; the prompt has a typo.

### 3.1 Final ACC per sequence [file][re-run]

| Sequence | frozen | ft | uniform | dfr | pr |
|---|---|---|---|---|---|
| Abilene | 0.9804 | 0.9809 | 0.9809 | 0.9814 | 0.9803 |
| GÉANT | 0.9201 | 0.9050 | 0.9082 | 0.9131 | 0.9092 |
| AS-733 | 0.6759 | 0.7555 | 0.7766 | 0.7861 | 0.7737 |

All values match `by_sequence.csv`. The AS-733 per-seed values recomputed from the A matrices match too.

### 3.2 Pooled final ACC [file]

| frozen | ft | uniform | dfr | pr |
|---|---|---|---|---|
| 0.8588 | 0.8805 | 0.8886 | 0.8935 | 0.8878 |

**Verified.** The pooled mean gives equal weight to the 9 units, so AS-733 (3 units) sets most of the spread between methods. Abilene differences are below 0.002.

### 3.3 Paired differences [file]

| Contrast | Mean | 95% CI |
|---|---|---|
| uniform − PR | +0.0008 | [−0.0015, 0.0033] |
| DFR − PR | +0.0058 | [−0.0058, 0.0176] |

**Verified.**

### 3.4 Bootstrap CIs and how to read them [file][audit-computed]

- The CIs are a **descriptive** percentile bootstrap over 9 units. They are **not** a formal equivalence (TOST) test and prove nothing statistically.
- The 9 units are only **3 independent sequence clusters**, each with 3 seeds that share the same sequence. The unit-level CI therefore overstates precision.
- With 3 clusters, a cluster bootstrap is degenerate (at most 10 distinct resamples), so no meaningful CI exists.

**Allowed wording:** "the controlled-setting PR advantage was not observed on the natural sequences; the paired differences were small and of mixed sign."

**Not allowed:** "replay is equivalent to PR", or "statistically indistinguishable" used as proof.

### 3.5 Training-step overhead [file]

- PR uses 2 × 299,008 = **598,016** steps, against 204,800 for FT, uniform and DFR. Ratio: **2.92×**. Verified.
- **Wall time in `overhead.csv` mixes machines.** PR's 4,357 s was measured on Kaggle; FT, uniform and DFR (508, 583, 615 s) were measured in this container during Phase 3. Do not report the wall-clock ratio from the natural run.
- Use the step ratio. If a time is needed, use the controlled run, where every method ran in the same container: [audit-computed] mean wall per run, uniform 262 s vs PR 791 s, about 3.0×.

### 3.6 Stored-scenario overhead [file]

- PR's mixture keeps every scenario seen: 12,000. Replay keeps 160. Ratio **75×**. Verified.
- This is memory **design**, not a measured RAM or disk footprint. Say "stored scenarios", not "memory usage".

### 3.7 GÉANT, no adaptation [file]

- frozen − PR = **+0.0109**, positive in 3 of 3 seeds (+0.0086, +0.0228, +0.0014).
- Frozen is also above FT, uniform and DFR on GÉANT.
- This agrees with Phase 2: GÉANT's natural windows have M = 0, so there is no stale-routing shift to adapt to, and adapting only adds noise.
- This is a correct, important negative: **adaptation can hurt when there is no shift**. It supports the keep-or-adapt motivation, although FEW and D1 did not provide a better trigger than zero-shot.

### 3.8 ACC over time and forgetting [file]

| Method | ACC over time | Forgetting |
|---|---|---|
| frozen | 0.866 | 0 |
| ft | 0.878 | 0.0093 |
| uniform | 0.882 | 0.0019 |
| dfr | 0.884 | −0.0006 |
| pr | 0.890 | 0.0033 |

- **Verified.**
- PR is highest on ACC over time but **not** on final ACC.
- Forgetting is negligible for every method; DFR's negative value means backward transfer within noise.

### 3.9 AS-733 late-stage decline [file][audit-computed]: **interpretive error found**

The diagonal A[j, j] for stages 1–5, per seed:

| Method | Seed values |
|---|---|
| **PR** | 0.56/0.82/0.88/**0.70/0.70**; 0.59/0.83/0.83/**0.70/0.69**; 0.60/0.81/0.83/**0.70/0.71** |
| FT | 0.63/0.69/0.67/0.76/0.84; 0.62/0.70/0.81/0.78/0.89; 0.64/0.75/0.67/0.75/0.84 |
| uniform | A[4,4] 0.75–0.83; A[5,5] 0.81–0.87 |
| DFR | A[4,4] 0.75–0.82; A[5,5] 0.81–0.87 |

**The decline is PR-specific.** Readout 6 of `EXTENSION_NATURAL_PR_RESULTS.md` (line 77) says: *"All methods share this stage-4/5 difficulty, which the stage-0 base M of 0.507 already reflected."* **That sentence is false.**

Structural explanation [interpretation]:
- At stage 4, PR retrains from scratch on a balanced mixture of 5 regimes, which dilutes the newest regime.
- At stage 5, PR does not train at all, so A[5,5] is a zero-shot score of the stage-4 model.
- With period 2 and K = 5, **PR's final stage is always a non-retrain stage**, in both the controlled and natural runs. This was pre-registered by design, but it is not disclosed in the report. It biases PR's *final* ACC slightly downwards and its *ACC over time* (helped by the strong stages 2–3) upwards.

**Action taken:** a dated erratum has been appended to the write-up, with the original sentence kept. No number changes. The report docx does not contain the false sentence.

### 3.10 Pairing and provenance [file][re-run]

- All 150 inputs pass their SHA-256 checks.
- The stage-0 score difference against Phase 3 is 0.0 in all 9 of 9 units, so the runs are paired.
- The code hash matches `66e9bb80`.
- A local re-run of the analysis gave all 6 tables and `summary.json` byte-identical.
- The Phase 3, controlled-PR and `analysis_final` folders are unchanged.
- The analysis folder's `config.yaml` contains Kaggle paths (expected).

---

## 4. Contribution and novelty (Part 4)

See `CONTRIBUTION_AND_NOVELTY_ASSESSMENT.md`.

---

## 5. Integrity and validity audit (Part 5)

| Check | Finding | Severity |
|---|---|---|
| Leakage / train-test separation | Continual methods are evaluated on per-regime test seeds, separate from training and validation scenario seeds. DFR probes use validation seeds. D1 thresholds were frozen on 10 calibration topologies before the 8 test topologies were run (commit `f206d79e`, then `683bc300`). **No leakage found.** | OK |
| Best-checkpoint selection on test | None. Every method deploys its last iterate; `best_probe` only feeds DFR's forgetting signal and uses validation probes. | OK |
| Unfair baselines | **Compute:** PR gets 2.92× the steps and 75× the stored scenarios (by the pre-registered design). Any "PR is better" reading is confounded. Major. | **Major** |
| | **Missing strong CL baselines:** no EWC, no shrink-and-perturb, no joint-training upper reference. | Major (for a journal) |
| | **Frozen is a weak no-adaptation baseline** on controlled shifts (0.769), but static/queue-aware Dijkstra is 0.96–1.00 single-regime. The paper must explain why a learned router is needed when the classical baseline is near-optimal (Phase 2). Reviewers will ask. | **Major** |
| Seed and pairing consistency | PR reuses the Phase 3 sequences and stage-0 policies (seeds 0–2), so the comparisons are paired. Phase 3 methods have 5 seeds, but the PR contrasts use only seeds 0–2, consistently. Frozen is identical across seeds in 1 of 12 controlled clusters and 1 of 3 natural ones (greedy evaluation of a shared stage-0 policy), as expected. | OK (disclose) |
| Metric aggregation | Units are pooled with equal weight. The controlled CI resamples 36 units, but the independent units are **12 sequence–family clusters**. [audit-computed] Cluster CIs: uniform − PR [−0.0284, +0.0008] (crosses 0); DFR − PR [−0.0267, −0.0002]. Only 20/36 and 22/36 units are negative. **The descriptive "PR better, both CIs below 0" is fragile.** The pre-registered INCONCLUSIVE decision stands either way. | **Major for wording** |
| Repeated use of test data | Phase 3 test seeds are reused across 3 analyses (Phase 3, final, natural). No tuning used them; all hyper-parameters were fixed before Phase 3. The analysis dry run on 12 partial PR runs is disclosed on file. | Minor (disclose) |
| Uncontrolled compute | See unfair baselines. Fixable with the one experiment proposed in `3_HOUR_EXPERIMENT_DECISION.md`. | **Major** |
| Statistics | Pre-registered tests, Holm correction and NI margin were all committed before results (`0f80e9dc`, `c4cb1b24`). An independent verifier reproduces them (`scripts/verify_final_independent.py`). Phase 3 Friedman p = 0.074 is reported as not significant. D1 H4′ at the minimum attainable p = 0.125 shows the test was underpowered by design. | OK, but power is low |
| Reproducibility | Code hash per run, lock file, release ZIPs with SHA256SUMS, byte-identical re-analysis. Torch-version sensitivity documented (up to 0.05 on Phase 4 histories). | Strong |
| Protocol deviations | Logged with `# DEVIATION:`: 3 seeds in single-regime runs; base load c8_u85; E2/E4 with GraphSAGE+F-dist only; short stage budget (A[j,j] < 1). D1 amendment A1 made after seeing P2. Dropped proposal items lack a formal amendment (§1). | Moderate |
| Unsupported generalisation | One flow-level simulator without ns-3 validation; 3 SNDlib families plus one AS-733 subgraph with synthetic attributes; p_fail = 0; natural windows from the train split only; GÉANT natural M = 0. **No real-network claim is supportable.** | **Major (scope)** |
| Literature | Phase 0 search incomplete: no Scholar, IEEE or Scopus; no forward citations (`docs/phase0_novelty_search.md`). The closest competitor, CGMARL (arXiv 2610.10302), must be discussed in depth. | **Major for Q1** |

### Critical issues that could cause rejection [interpretation]

1. **Near-optimal classical baseline.** Static Dijkstra scores 0.96–1.00, and learned routing is the premise. A reviewer will ask why RL is needed at all.
2. **Small effects with low power.** Differences of 0.005–0.013, from 3 seeds and 12 clusters, are mostly null.
3. **Compute confound** in the only CL-vs-retraining comparison.
4. **Missing standard CL baselines** (EWC, joint training) and ablations of DFR.
5. **Single simulator, no external validation, few topologies.**
6. **The proposed method (FEW) failed** its gate. A methods venue will read the work as "a proposed method that did not work".

None of these is an integrity violation. All are scope and power weaknesses, and all are disclosed or disclosable.

---

## 6. Three-hour decision (Part 6)

See `3_HOUR_EXPERIMENT_DECISION.md`.

**Recommendation: A.** Run one compute-matched uniform-replay control:
- 36 runs in this container, about 2.0 h (estimate range 1.8–2.2 h; abort if projected above 2.75 h);
- exploratory, with its own protocol committed before the run;
- **not executed**; it awaits your approval.

## 7. Readiness (Part 7)

See `PAPER_READINESS_CHECKLIST.md`.

**Verdict: READY TO WRITE AFTER ONE TARGETED EXPERIMENT.** If container time is not available, use fallback B: stop experiments, write the paper, and state the compute confound as a primary limitation.

---

## Update (2026-12-21): the recommended experiment has been run

The text above is kept unchanged.

- **Run:** the compute-matched replay control (option A, §6) was run by the researcher on Kaggle in 5 parallel batches (amendments A1 and A2).
- **Integrity checks:** all passed. The analysis was reproduced byte-identically in the container.
- **Results** (`docs/research/EXTENSION_REPLAY_MATCHED_RESULTS.md`):
  - matched − PR = +0.0022, unit CI [−0.0089, 0.0120], cluster CI [−0.0073, 0.0131];
  - matched − uniform-40k = +0.0149, unit CI [0.0065, 0.0239], cluster CI [0.0019, 0.0280].
- **Fixed wording:** "PR's advantage is consistent with a compute effect."
- **Effect on this audit:**
  - The compute confound listed in §5 as a major issue is now addressed descriptively. It is not resolved confirmatorily: the pre-registered decision stays INCONCLUSIVE.
  - A new platform caveat applies (Kaggle vs container).
- **Verdict:** **READY TO WRITE.** The paper's CL-vs-retraining section should report:
  - the INCONCLUSIVE pre-registered test;
  - the compute-matched control as exploratory, with its platform caveat;
  - the conclusion that, at matched compute, bounded-memory replay reached PR's level.
