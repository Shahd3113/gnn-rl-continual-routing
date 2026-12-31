# Revision (Phase 5): results of the six review items

- **Date:** 2026-12-26.
- **Status:** every item is **EXPLORATORY**. Protocol: `docs/research/REVISION_PROTOCOL.md`, committed (in `8cd1fe0a`) before any R1, R2, R3, R5 or R6 run existed.
- **Earlier pre-registered decisions are unchanged:**
  - the controlled PR decision stays **INCONCLUSIVE** (`results/analysis_final/20261220T210115Z_seed0`);
  - FEW Gate B stays **failed**;
  - the D1 rule stays as frozen.
- **Wording rule** (fixed in the protocol): "higher" or "lower" only if the cluster bootstrap 95% CI excludes 0 **and** the Holm-adjusted exact sign-flip p < 0.05; otherwise "no clear difference". No equivalence is claimed anywhere.

## Provenance (verified)

**Runs**
- The researcher ran all 38 batch notebooks and `rev_ns3` on Kaggle: CPU sessions, 4 CPUs, Intel Xeon @ 2.20 GHz, Python 3.13.18, torch 2.11.0+cpu, torch_geometric 2.8.1, pandas 2.3.3.
- **Code:** all 38 batch runs and the ns-3 run carry code hash `8b88d05f7a5d08dc`, which is the hash of release commit `8cd1fe0a` (recomputed from `git archive 8cd1fe0a`).
- **Batch contents:** each batch folder holds exactly the jobs its batch file lists:
  - 38 batches, 540 jobs;
  - every job has 6 regimes × 6 stages and no missing value.
- **Settings:** every run's `config.yaml` equals the committed variant in `configs/experiments/continual.yaml`, except the expected keys `job_batch` and `reuse_sequences`.
- **Times:** the runs started between 2026-12-23 22:51 and 2026-12-26 04:52 UTC. Each batch took 0.8–1.9 h, below the planned estimates.

**Analysis**
- Folder: `results/analysis_revision/20261226T064714Z_seed0`, run in a separate Kaggle session (`rev_analyze`, release `565206b9`, code hash `30087ec9b271308d`). Kaggle logs are in `kaggle_logs/`.
- Its log reports all 7 variants complete (`missing: []`).
- **Checks:**
  - 36 jobs for each of the 15 variant/arm cells;
  - `sequence_hash_conflicts: 0`.

**Integrity**

| File | SHA-256 | Matches the Kaggle `.sha256`? |
|---|---|---|
| `rev_analysis_results.zip` | `268e1505…c535` | yes |
| `rev_ns3_results.zip` | `e33260f6…0d034` | yes |

- `IMPORT_MANIFEST.json` lists the SHA-256 of every imported file.
- **Omitted on import:** the `sequences/` folders of the non-chain runs. They are copies of the Phase 3 sequences (`reuse_sequences`), and all 8,424 files were checked byte-identical to `results/continual/20261214T144744Z_seed0/sequences` before omission. They remain in the original ZIP, which is kept unchanged.

**Re-analysis in the container**
- `scripts/analyze_revision.py` (HEAD, pandas 3.0.5), run on the 38 imported folders, reproduces all 22 contrasts exactly: maximum absolute difference 0.0, identical readings, identical checks.
- The R3 manipulation check also matches; one mean differs only in the 17th significant digit. This duplicate output was not kept.

**Execution notes (nothing was dropped)**
- `rev_chain_b4` first stopped in its install step: pip could not fetch build dependencies, so no project code ran. It was rerun in full.
- `rev_reward_latency_b2` and `rev_chain_b10` were first not run, because another batch's notebook was imported in their place. They were run on 2026-12-26.
- `rev_analyze` failed twice before this run, both times from bugs in the analysis script, now fixed in `565206b9` and `937c8088` with regression tests:
  - a duplicate column for the stage-0 metrics;
  - the R3 check with no `Q-CUM` rows.
- Neither bug touched any training output.
- `rev_analyze` keeps one output per (variant, batch). If a batch was run twice on different accounts, the other copy was not part of this analysis.

## Results

The 12 clusters are (sequence, family), with 3 seeds each (36 units). "Kaggle" contrasts compare two Kaggle arms. "Cross-platform" contrasts compare a Kaggle arm with a container run, which Phase 4 found can differ by up to 0.05 in training history.

### R1. Reward aligned with the latency evaluation (`rev_reward_latency` vs `rev_arch_sage`)

| Readout | Mean diff | Cluster 95% CI | Holm p (script) | Holm p (protocol: across the 3 metrics) | Reading |
|---|---|---|---|---|---|
| (c) final ACC | +0.0018 | [−0.0136, +0.0148] | 0.82 | 0.82 | no clear difference |
| (a) stage-0 single-regime P_norm | +0.0137 | [+0.0089, +0.0184] | 0.0005 | 0.0015 | **higher** |
| (b) its latency component | +0.0137 | [+0.0089, +0.0184] | 0.0005 | 0.0015 | **higher** |

- **(a) and (b) are not separate evidence.** The delivery component was 1.0 for every stage-0 policy on R_0, so the combined score equals its latency component in all 72 stage-0 rows.
- **Holm family.** The protocol says Holm across the three metrics of the contrast. The Kaggle run of the script adjusted each metric alone, a single test each. The script now follows the protocol (`HOLM_ACROSS_METRICS`, regression test). Rerun here on the 38 imported runs (`results/analysis_revision/20261226T072251Z_seed0`), every mean, CI and raw p is identical to the Kaggle output; only R1's stage-0 Holm p changes, from 0.0005 to 0.0015, and no reading changes.
- **Unit of analysis for (a) and (b).** The stage-0 score depends only on (family, seed): the four sequences of a family share R_0 and the stage-0 policy. So the 12 clusters hold four copies of each family's value, and the cluster CI and p above treat them as independent.

  A post-hoc check (`results/analysis_revision_posthoc/20261226T105509Z_seed0`) uses the 9 distinct policies, paired by seed:
  - mean +0.0137, bootstrap CI [+0.0079, +0.0190], exact sign-flip p 0.012 (Holm with (c): 0.035);
  - 8 of 9 policies are positive.

  Per family:

  | Family | Mean diff |
  |---|---|
  | abilene | +0.014 |
  | geant | +0.023 |
  | germany50 | +0.004 |

  All three are positive, but with 3 families the smallest attainable two-sided p is 0.25.
- **Final ACC split into its two factors** (post hoc, `results/analysis_revision_posthoc/20261226T105509Z_seed0`, Holm across the two). On the shifted regimes delivery is no longer always complete:

  | Factor (mean over the 6 regimes after stage 5) | Latency reward | Default reward | Diff [cluster 95% CI] | Holm p |
  |---|---|---|---|---|
  | Delivery ratio | 0.9761 | 0.9822 | −0.0061 [−0.0136, −0.0002] | 0.27 |
  | Paired latency ratio | 0.8872 | 0.8807 | +0.0065 [−0.0034, +0.0162] | 0.27 |

  Neither passes the rule. The factors moved in opposite directions and nearly cancelled. That is consistent with a latency–delivery trade after drift, but does not establish one.
- **Unit of analysis: kept as a stated limitation.** No extra seeds were added. The starting-score comparisons (R1, R6a) rest on 9 policies from 3 networks, and at network level no test can reach p < 0.25.
- **Summary:** training on the latency-aligned reward gave higher single-regime latency scores on R_0 (test seeds of the training regime). No clear difference remained in final ACC after five drift stages.

### R2. External simulator: ns-3 (pre-registered verdict rule)

| Readout | Value | Threshold for CONSISTENT |
|---|---|---|
| R2-a: Spearman ρ, fast-model vs ns-3 mean path delay (1,080 paths) | 0.9986 | ≥ 0.9 |
| R2-b: median \|fast/ns-3 − 1\| | 0.0101 | ≤ 0.25 |
| R2-c: sign agreement of policy − shortest-path delay (185 non-tied of 259 differing pairs) | 1.00 | ≥ 0.8 |
| **Verdict** | **CONSISTENT** | |

**Setup:** 3 families × 3 loads (0.6, 1.0, 1.1); 30 pairs; probe paths are the shortest path plus the greedy paths of three Phase 2 policies. No ns-3 result is missing. Folder: `results/rev_ns3/20261223T225117Z_seed0_full`.

**Disclosures**
- *Protocol's modelling differences:* continuous vs tick-boundary service; probes with vs without size; multi-hop vs per-arc background traffic.
- *Post-hoc: what the agreement mostly measures.* Queueing is only 2.7% of the fast-model path delay (mean static propagation delay 9.46 ms). So R2-a and R2-b mainly confirm the propagation part, which both simulators share by construction. On the queueing part alone (mean delay minus static delay), Spearman ρ is 0.87.
- *Scope.* The small queueing share belongs to the operating point of every experiment (busiest link at 85% utilisation), not to the check: at this load, path delay depends mostly on path length. Queueing and loss at heavy load were tested separately in R2-H (next section).
- *Post-hoc: the fast model queues less than ns-3* at every load:

  | Load | Fast model (ms) | ns-3 (ms) |
  |---|---|---|
  | 0.6 | 0.066 | 0.149 |
  | 1.0 | 0.250 | 0.312 |
  | 1.1 | 0.458 | 0.513 |

- *Post-hoc: losses are not validated.* No probe or background packet was lost in any ns-3 scenario, so the comparison says nothing about drop behaviour.
- *Descriptive:* in ns-3, the policy path was slower than the shortest path in 92% of the 185 non-tied pairs.

### R2-H. ns-3 at heavy load (amendment A1, pre-registered after R2 and before any R2-H run)

**Provenance.**
- One Kaggle session (`rev_ns3_heavy`), release `2786efdf`; the code hash `290107dd8b9ef678` equals the hash of that commit.
- The log shows the right package (`3 passed, 21 deselected` in the pre-run tests) and all 661 inputs verified.
- `rev_ns3_heavy_results.zip` SHA-256 matches its Kaggle `.sha256`.
- Folder: `results/rev_ns3_heavy/20261226T103618Z_seed0_full`, with `kaggle_logs/` and `IMPORT_MANIFEST.json`.
- **Recomputed here** from `paths.csv` with `scripts/rev_ns3_heavy.py`'s readout function: identical. This needs `float_precision="round_trip"` when reading the CSV; with pandas' default parser, last-digit rounding breaks ties and moves H-a in the fourth decimal.
- The first attempt picked up an older package copy and stopped before measuring anything (missing script). It was rerun with only the new package attached.

**Setup.**
- Loads 1.3, 1.6 and 2.0 × the training load; the busiest link at utilisation 1.10, 1.36 and 1.70; 1 to 4 overloaded links per scenario.
- 1,021 probe paths: 270 shortest paths and 751 policy paths. Policy paths whose greedy rollout dropped the packet at that load are left out, as in R2.
- Every path had at least 51 delivered fast-model probes and 106 delivered ns-3 probes, so all 1,021 enter the delay readouts.
- Runtime: 537 s of simulation.

| Readout | Value | Threshold for CONSISTENT |
|---|---|---|
| H-a: Spearman ρ of mean **queueing** delay | 0.889 | ≥ 0.8 |
| H-b: median \|fast/ns-3 − 1\| of total delay (Spearman of total delay 0.987) | 0.013 | ≤ 0.25 |
| H-d: sign agreement, policy − shortest path (188 non-tied of 235) | 0.995 | ≥ 0.8 |
| **Delay verdict** | **CONSISTENT** | |
| H-c: Spearman ρ of per-path probe loss (1,021 paths; 128 with loss ≥ 0.01 in at least one simulator) | 0.937 | ≥ 0.8 |
| H-c: median \|loss_fast − loss_ns3\| | 0.000 | ≤ 0.05 |
| **Loss verdict** | **CONSISTENT** | |

**Per (family, load), descriptive.**

| Family | Load | Max util | Overloaded links | Mean delay fast / ns-3 (ms) | Probe loss fast / ns-3 | ns-3 background loss |
|---|---|---|---|---|---|---|
| abilene | 1.3 | 1.10 | 1 | 17.69 / 17.61 | 0.026 / 0.011 | 0.015 |
| abilene | 1.6 | 1.36 | 2 | 19.21 / 18.87 | 0.078 / 0.038 | 0.062 |
| abilene | 2.0 | 1.70 | 2 | 18.27 / 18.11 | 0.084 / 0.047 | 0.105 |
| geant | 1.3 | 1.10 | 2 | 15.38 / 14.95 | 0.023 / 0.010 | 0.020 |
| geant | 1.6 | 1.36 | 2 | 16.82 / 16.33 | 0.079 / 0.042 | 0.065 |
| geant | 2.0 | 1.70 | 4 | 15.72 / 14.01 | 0.114 / 0.058 | 0.121 |
| germany50 | 1.3 | 1.10 | 1 | 6.35 / 6.33 | 0.013 / 0.009 | 0.012 |
| germany50 | 1.6 | 1.36 | 3 | 5.79 / 5.82 | 0.019 / 0.015 | 0.067 |
| germany50 | 2.0 | 1.70 | 4 | 5.84 / 5.39 | 0.014 / 0.011 | 0.155 |

**Disclosures**
- *Post-hoc: this time queueing is a real part of the delay.* Queueing is 28.8% of the fast-model delay and 26.7% of the ns-3 delay (2.7% in R2). The queueing-only Spearman ρ is 0.90, 0.89 and 0.87 at the three loads.
- *Post-hoc: the fast model now queues more than ns-3.*

  | Load | Fast model (ms) | ns-3 (ms) |
  |---|---|---|
  | 1.3 | 3.56 | 3.38 |
  | 1.6 | 4.30 | 4.04 |
  | 2.0 | 3.66 | 2.91 |

  This is the reverse of R2 at low load.
- *The loss criterion is weaker than it looks.* 880 of the 1,021 paths lost nothing in either simulator, so the pre-registered median |difference| over all paths is 0 almost by construction. The pre-registered rule was met and the verdict stands. But a post-hoc check on the 128 lossy paths shows:
  - Spearman ρ 0.887 (ranks still agree);
  - median |difference| 0.177;
  - mean loss 0.383 (fast) vs 0.206 (ns-3);
  - the fast model higher on 119 of 128 paths.

  So the fast model ranks paths by loss as ns-3 does but over-states the loss level on lossy paths, roughly by a factor of 1.9. The amendment predicted this direction: in ns-3, packets dropped upstream never reach downstream links.
- The ns-3 end-to-end background loss and the fast model's per-arc overflow fraction are different quantities and are not compared.
- The protocol's known modelling differences apply.

### R3. Cumulative drift (`rev_chain`)

**Manipulation check (pre-registered): PASSED.**
- Spearman(stage, M from R_0) is positive in 9 of 12 sequences (rule: ≥ 8).
- Mean M from R_0 rises from 0.056 at stage 1 to 0.219 at the last stage.
- Post-hoc profile: the median per-sequence Spearman is 0.30, and 3 sequences end below their stage-1 distance. So the drift grows on average, but not monotonically in most sequences.

The contrasts are therefore interpreted as specified. Final ACC means:

| Method | ft | uniform | dfr | pr |
|---|---|---|---|---|
| Final ACC | 0.8899 | 0.8920 | 0.8883 | 0.8931 |

| Contrast (Kaggle) | Mean diff | Cluster 95% CI | Holm p | Reading |
|---|---|---|---|---|
| uniform − ft | +0.0022 | [−0.0021, +0.0071] | 1.00 | no clear difference |
| dfr − ft | −0.0015 | [−0.0035, +0.0004] | 0.70 | no clear difference |
| dfr − uniform | −0.0037 | [−0.0076, −0.0002] | 0.51 | no clear difference |
| pr − uniform | +0.0010 | [−0.0078, +0.0094] | 1.00 | no clear difference |
| pr − dfr | +0.0047 | [−0.0049, +0.0151] | 1.00 | no clear difference |

### R4. Cluster-level statistics

- R4 was reported in the protocol (post-hoc, `results/analysis_cluster/20261222T230143Z_seed0`) and is unchanged.
- Every contrast in this document uses the same cluster-level procedure.

### R5. Controlled PR/replay decomposition (`rev_pr_factorial`)

Final ACC means (36 units each):

| Arm | Final ACC |
|---|---|
| pr_keep | 0.8698 |
| pr_reservoir | 0.8642 |
| pr_keep_reservoir | 0.8602 |
| uniform_unbounded | 0.8657 |
| *PR (container)* | 0.8711 |
| *Phase 3 uniform (container)* | 0.8584 |
| *matched uniform (Kaggle)* | 0.8733 |

| Contrast | Platform | Factor | Mean diff | Cluster 95% CI | Holm p | Reading |
|---|---|---|---|---|---|---|
| pr_keep_reservoir − pr_reservoir | Kaggle | re-init, bounded memory | −0.0040 | [−0.0214, +0.0104] | 1.00 | no clear difference |
| pr_keep_reservoir − pr_keep | Kaggle | memory, no re-init | −0.0097 | [−0.0165, −0.0030] | 0.16 | no clear difference |
| pr_keep − PR | cross | re-init, full memory | −0.0013 | [−0.0159, +0.0147] | 1.00 | no clear difference |
| pr_reservoir − PR | cross | memory, with re-init | −0.0069 | [−0.0166, +0.0017] | 0.53 | no clear difference |
| uniform_unbounded − Phase 3 uniform | cross | memory, for replay | +0.0072 | [+0.0000, +0.0179] | 0.42 | no clear difference |
| pr_keep_reservoir − matched uniform | Kaggle | schedule + mixture | −0.0131 | [−0.0274, −0.0010] | 0.40 | no clear difference |

- Two cluster CIs exclude 0 but fail the Holm criterion.
- No single PR factor is isolated as the source of a difference.
- No interaction or causal effect is claimed (protocol).

### R6a. Architecture (`rev_arch_gat`, `rev_arch_mlp` vs `rev_arch_sage`; in-run 300k pre-training, uniform replay)

| Contrast (Kaggle) | Metric | Mean diff | Cluster 95% CI | Holm p | Reading |
|---|---|---|---|---|---|
| GAT − SAGE | final ACC | −0.0166 | [−0.0317, −0.0033] | 0.058 | no clear difference |
| MLP − SAGE | final ACC | −0.0224 | [−0.0412, −0.0073] | 0.023 | **lower** |
| GAT − SAGE | stage-0 | +0.0013 | [−0.0015, +0.0041] | 0.43 | no clear difference |
| MLP − SAGE | stage-0 | +0.0094 | [+0.0053, +0.0140] | 0.001 | **higher** |

- **Final ACC means:** SAGE 0.8662, GAT 0.8496, MLP 0.8438.
- **Stage-0 unit of analysis** (post-hoc, as for R1): on the 9 distinct policies, MLP − SAGE is +0.0094, CI [+0.0045, +0.0147], p 0.0039 (Holm 0.0078), with all 9 policies positive. GAT − SAGE is +0.0013, p 0.55.
- **Summary:** the neighbour MLP scored slightly higher than SAGE on R_0 but ended lower after drift. GAT ended lower by a similar amount, but that did not pass the rule. This is a descriptive pattern; the design does not establish why.

### R6b. DFR components (`rev_dfr_ablation`; Phase 2 policies, Phase 3 sequences)

**Final ACC means:** dfr_drift 0.8563, dfr_forget 0.8594, dfr_flat 0.8560.

| Contrast | Platform | Mean diff | Cluster 95% CI | Holm p | Reading |
|---|---|---|---|---|---|
| dfr_drift − dfr_flat | Kaggle | +0.0003 | [−0.0024, +0.0032] | 1.00 | no clear difference |
| dfr_forget − dfr_flat | Kaggle | +0.0034 | [−0.0040, +0.0135] | 1.00 | no clear difference |
| dfr_drift − dfr_forget | Kaggle | −0.0031 | [−0.0112, +0.0032] | 1.00 | no clear difference |
| dfr_flat − Phase 3 uniform | cross | −0.0024 | [−0.0149, +0.0089] | 1.00 | no clear difference |

## What the revision adds, in one paragraph

- **R2 and R2-H:** the fast queue model agrees with ns-3 by the pre-registered rules.
  - At the operating load (R2), the agreement rests mostly on propagation delay.
  - At overload (R2-H), queueing delay also agrees (ρ 0.89) and paths are ranked alike by loss, but the fast model over-states the loss level on lossy paths (about 1.9×).
- **R1:** a latency-aligned reward improved the single-regime latency score of the starting policies, but not final continual ACC.
- **R3:** under cumulative drift, which passed its manipulation check, FT, uniform replay, DFR and PR showed no clear difference.
- **R5:** no single PR factor (re-initialisation, memory, schedule/mixture) showed a clear effect.
- **R6:**
  - the DFR weighting components showed no clear difference from each other or from a flat per-regime memory;
  - the neighbour MLP ended lower than GraphSAGE;
  - GAT did not differ clearly from GraphSAGE.
- **Overall:** apart from these, the revision gives no clear difference between continual methods. In line with the protocol, this is reported as inconclusive, not as equivalence.

## Files

| Path | Contents |
|---|---|
| `results/continual/*_rev_*` | 38 batch run folders (Kaggle) |
| `results/analysis_revision/20261226T064714Z_seed0` | pooled analysis (Kaggle): `contrasts.csv`, `per_run.csv`, `by_arm.csv`, `r3_magnitudes.csv`, `summary.json`, `kaggle_logs/`, `IMPORT_MANIFEST.json` |
| `results/rev_ns3/20261223T225117Z_seed0_full` | ns-3 validation (Kaggle), with `kaggle_logs/` |
| `results/analysis_revision/20261226T072251Z_seed0` | the same analysis rerun in the container with the protocol's R1 Holm family |
| `results/rev_ns3_heavy/20261226T103618Z_seed0_full` | R2-H ns-3 heavy-load check (Kaggle), with `kaggle_logs/` |
| `results/analysis_revision_posthoc/20261226T105509Z_seed0` | post-hoc checks (container, `scripts/analyze_revision_posthoc.py`): R1 Holm, stage-0 unit, R3 profile, R2 queueing share, R1 final-ACC factors, R2-H lossy paths |
| `results/analysis_revision_posthoc/20261226T072314Z_seed0`, `.../20261226T065955Z_seed0` | earlier post-hoc runs; their sections are identical in the run above, which supersedes them |
