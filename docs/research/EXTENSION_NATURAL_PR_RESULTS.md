# Exploratory extension: PR on the natural sequences — results

These results answer the readouts of `EXTENSION_NATURAL_PR_PROTOCOL.md` §5, as written before the run, with amendment A1 applied. They are descriptive only: there is no hypothesis test, and **the controlled-sequence decision stays INCONCLUSIVE**.

## Provenance

- **Where and how:** run by the researcher on Kaggle, on CPU with 4 cores, Python 3.13.18, torch 2.11.0+cpu and torch_geometric 2.8.1.
- **Notebook:** `notebooks/natural_pr_kaggle.ipynb`, project ZIP built from commit `66e9bb80`.
  - The run's `code_hash` is `0b31a5a9ff1e6380`, identical to that commit. `git_commit` shows "unavailable" because the ZIP has no `.git`.
- **Inputs:** all 138 Phase 3 files and 12 Phase 2 files were present, with identical SHA256.
  - The dry run showed all 9 jobs starting from the Phase 3 stage-0 policies.
  - Nothing from Phase 3, the controlled PR run, or any stage-0 policy was re-run.
- **Run:** `results/continual/20261221T003055Z_seed0_pr_natural`, with 9/9 jobs, taking 3.53 h in total.
- **Analysis:** `results/analysis_natural_pr/20261221T035921Z_seed0`.
  - Re-running `scripts/analyze_natural_pr.py` in the development container on the local Phase 3 copy gave **byte-identical** tables and `summary.json`.
- **Results ZIP:** `natural_pr_results.zip`, SHA256 `8c577f1980492f1cb4313c9610b5457a58d6ea6faa89546e23a6690e08d8266e`. This matches the hash printed in the Kaggle log.
- **Pairing check (A1):** the stage-0 column is identical to Phase 3 in 9/9 units, with a max abs diff of 0.0 against a tolerance of 0.02. The PyTorch version change did not move the stage-0 evaluation.

## Final ACC per sequence (mean over seeds 0–2)

| Sequence | No adapt. | FT | Uniform | DFR | PR |
|---|---|---|---|---|---|
| Q-NAT-D/abilene | 0.9804 | 0.9809 | 0.9809 | 0.9814 | 0.9803 |
| Q-NAT-D/geant | 0.9201 | 0.9050 | 0.9082 | 0.9131 | 0.9092 |
| Q-NAT-T/as733s577 | 0.6759 | 0.7555 | 0.7766 | 0.7861 | 0.7737 |
| **Pooled (9 units)** | 0.8588 | 0.8805 | 0.8886 | **0.8935** | 0.8878 |
| *Controlled, for reference (36 units)* | *0.7694* | *0.8528* | *0.8584* | *0.8584* | ***0.8711*** |

## Readouts (§5)

**1. Per-sequence replay − PR** (final ACC, paired over seeds; values are per seed, with seeds below 0 counted):

| Sequence | Uniform − PR | DFR − PR |
|---|---|---|
| abilene | +0.0006 (+0.0000, +0.0018, +0.0000; 0 below 0) | +0.0011 (+0.0014, +0.0018, +0.0000; 0 below 0) |
| geant | −0.0010 (+0.0009, −0.0001, −0.0038; 2 below 0) | +0.0039 (+0.0162, +0.0010, −0.0056; 1 below 0) |
| as733s577 | +0.0029 (−0.0048, +0.0076, +0.0057; 1 below 0) | +0.0124 (−0.0298, +0.0316, +0.0354; 1 below 0) |

With 3 seeds these differences are described only, never called significant. Abilene is at ceiling: every method scores 0.980–0.982.

**2. Sign agreement with the controlled result.** On the controlled sequences both replay − PR means were negative, meaning PR was ahead.
- Uniform − PR has the same sign on 1/3 natural sequences (GÉANT).
- DFR − PR has the same sign on 0/3.

The small controlled advantage of PR is **not reproduced** on the natural sequences.

**3. Pooled over the 9 units** (bootstrap 95% CI, 2,000 resamples, seed 0):
- Uniform − PR = +0.0008, CI [−0.0015, +0.0033].
- DFR − PR = +0.0058, CI [−0.0058, +0.0176].

Both CIs lie inside [−0.02, +0.02]. The wording fixed in advance applies to both:

> **"On the natural sequences, replay and PR were within the 0.02 margin (descriptive, 9 units)."**

The 9 units are 3 seeds × 3 sequences, so they are not independent, and the CI is descriptive only.

**4. Overhead, PR / replay.**
- Environment steps: 598,016 vs 204,800, so **2.92×**.
- Stored scenarios: 12,000 vs 160, so **75×**.
- Wall time on Kaggle: 4,357 s per sequence run vs 583 s for uniform and 615 s for DFR. The replay and FT times come from Phase 3 on a different machine, so this ratio is indicative only.

PR reaches about the same final ACC as replay at roughly 3× the training compute and 75× the memory.

**5. Q-NAT-D/GÉANT, no adaptation − PR:** +0.0109, with all 3 seeds above 0 (+0.0086, +0.0228, +0.0014). **PR also scores below no adaptation on GÉANT**, as FT, uniform and DFR did in Phase 3. So full retraining does not remove the cost of adapting on this sequence.

**6. Other metrics (pooled 9 units):**

| Method | ACC over time | Forgetting |
|---|---|---|
| No adaptation | 0.866 | 0 |
| FT | 0.878 | 0.009 |
| Uniform | 0.882 | 0.002 |
| DFR | 0.884 | −0.001 |
| PR | 0.890 (highest) | 0.003 |

- PR's higher ACC over time comes mostly from AS-733: 0.784 for PR vs 0.757 for uniform and 0.762 for DFR.
- On AS-733, every PR seed drops in the last two stages: A[j,j] ≈ 0.70 at stages 4–5 vs 0.82–0.88 at stages 2–3. All methods share this stage-4/5 difficulty, which the stage-0 base M of 0.507 already reflected.

## What this does and does not show

- **What it shows:** on 3 natural sequences, PR is neither clearly better nor clearly worse than replay at final ACC. Replay is level with PR, or slightly ahead, while using about one third of the training steps and 1/75 of the memory. This is consistent with the controlled result being INCONCLUSIVE rather than a robust PR advantage.
- **What it does not show:**
  - generalisation to real networks: the dynamics are simulated;
  - any confirmatory claim;
  - why the methods differ: PR's restart and its 2.9× compute are confounded, and no compute-matched replay control was run.
- **The pre-registered controlled decision is unchanged:** INCONCLUSIVE.

## Erratum (2026-12-21, final research audit)

The original text above is kept unchanged. No number in this document changes.

1. **Readout "ACC over time", AS-733 sentence.** The sentence "All methods share this stage-4/5 difficulty, which the stage-0 base M of 0.507 already reflected." is **wrong**.
   - Diagonal A[j,j] at stages 4–5 on AS-733 (recomputed from the per-run A matrices in `results/continual/20261221T003055Z_seed0_pr_natural` and `results/continual/20261214T144744Z_seed0`):
     - PR: 0.69–0.71;
     - FT: 0.75–0.78 at stage 4 and 0.84–0.89 at stage 5;
     - uniform and DFR: 0.75–0.83 at stage 4 and 0.81–0.87 at stage 5.
   - **The decline is specific to PR.**
   - Likely cause (interpretation): with period 2, PR's stage-4 retrain from scratch uses a balanced mixture of 5 regimes, which dilutes the newest regime. PR does not train at stage 5, so A[5,5] is a zero-shot score of the stage-4 model.
   - With K = 5 and period 2, PR's final stage is always a non-retrain stage, in this extension and in the controlled run alike. This follows from the pre-registered design and should be disclosed wherever PR's final ACC is reported.
2. **Wording.** "1/75 of the memory" means 1/75 of the **stored scenarios** (160 vs 12,000), a design quantity, not measured RAM or disk usage.
3. **Wall times.** The wall times in `overhead.csv` come from different machines: PR ran on Kaggle; FT, uniform and DFR are Phase 3 container times. Compare compute by training steps (2.92×), not by wall time.

Source: `docs/audit/FINAL_RESEARCH_AUDIT.md` §3.
