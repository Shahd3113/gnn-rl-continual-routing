# Response to the reviewers (draft)

We thank the reviewers for six concrete requests. We addressed each one with new experiments or analyses.

**How the new experiments were run**
- One protocol (`REVISION_PROTOCOL.md`) was committed before any new run existed.
- All runs were made in Kaggle CPU sessions: 540 continual runs in 38 sessions, plus one ns-3 session.
- We label every new result **exploratory**. None of them changes an earlier pre-registered decision:
  - the replay-vs-retraining non-inferiority test stays inconclusive;
  - the forgetting-prediction gate stays failed.

**Statistics**
- Every new contrast is computed on the 12 sequence–network clusters: a cluster bootstrap 95% CI and an exact sign-flip test, Holm-adjusted within each experiment.
- A difference is called "higher" or "lower" only if the CI excludes zero **and** the Holm-adjusted p < 0.05. Otherwise we write "no clear difference", which is not a claim of equivalence.

**Where to find the changes:** Section 3 (methods), Section 4.1 (setup), the new Section 4.4 with Table 4, Sections 5–7, and Appendix Tables A.7–A.9.

---

## 1. Align the reward with the latency-based evaluation

**What we did.** We added a reward whose return for a delivered packet is 1 − 0.1 · latency / η, i.e. the quantity that the latency term of P_norm measures (Section 3.2). Two arms pre-trained their starting policies in the same run (300k PPO steps, seeds 0–2) and then ran uniform replay. They differed only in the reward.

**Result** (Section 4.4.2, Table 4)

| Readout | Latency reward | Default reward | Difference [cluster 95% CI] | Holm p | Reading |
|---|---|---|---|---|---|
| Single-regime score of the starting policies | 0.9788 | 0.9651 | +0.0137 [0.0089, 0.0184] | 0.0015 | higher |
| Final ACC after five drift stages | 0.8681 | 0.8662 | +0.0018 [−0.0136, 0.0148] | 0.82 | no clear difference |

- The delivery ratio was 1.0 for every starting policy, so the first row is also the latency component.
- The starting score has only nine distinct values (network × seed). On those nine, the difference was +0.0137 [0.0079, 0.0190], p = 0.012 (post hoc).
- **Final ACC split into its two factors** (post hoc): with the latency reward, delivery after drift was 0.9761 vs 0.9822 (−0.0061 [−0.0136, −0.0002]) and the paired latency ratio 0.8872 vs 0.8807 (+0.0065 [−0.0034, 0.0162]); Holm p = 0.27 for both. The factors moved in opposite directions and nearly cancelled, which is consistent with, but does not establish, a trade between latency and delivery.
- **Answer:** aligning the reward improved latency on the training regime, but the improvement did not carry through continual adaptation.

## 2. Validate with ns-3 or an external simulator

**What we did.** We rebuilt the base regime of each network in ns-3 3.44 (Section 4.4.1):
- the same topology, capacities, latencies, buffers and background demand;
- probes on 30 fixed pairs along the shortest path and the greedy paths of the three starting policies;
- loads of 0.6, 1.0 and 1.1 times the training load.

We pre-registered three readouts and a verdict rule.

**Result:** **consistent**.

| Readout | Value | Threshold |
|---|---|---|
| Spearman ρ of mean path delay (1,080 paths) | 0.9986 | ≥ 0.9 |
| Median relative error | 0.010 | ≤ 0.25 |
| Sign agreement of policy − shortest-path delay (185 non-tied pairs) | 1.00 | ≥ 0.8 |

**What this check does not show** (also in Section 6)
- Queueing was only 2.7% of the path delay, so the agreement mostly concerns propagation delay. On the queueing part alone, ρ was 0.87.
- Our simulator queued slightly less than ns-3 at every load.
- No packet was lost in any ns-3 scenario, so drop behaviour was not compared.
- The small queueing share is a property of the load at which all experiments run (busiest link at 85% utilisation), not of the check. The manuscript now states that at this load routing quality is mostly a matter of path length (Sections 4.4.1 and 6).

**Added: a heavy-load check of queueing and loss.** To test what the first check could not, we pre-registered a second ns-3 comparison as a protocol amendment. It was written after the first result was known and before it was run. It used the same networks, pairs and probe paths at 1.3, 1.6 and 2.0 times the training load, with 1 to 4 overloaded links per scenario.
- Over 1,021 probe paths, queueing was 29% of the delay in our simulator and 27% in ns-3.

| Readout | Value | Threshold |
|---|---|---|
| Spearman ρ of queueing delay alone | 0.889 | ≥ 0.8 |
| Median relative error of total delay | 0.013 | ≤ 0.25 |
| Sign agreement, policy − shortest path (188 pairs) | 0.995 | ≥ 0.8 |
| **Delay verdict** | **consistent** | |
| Spearman ρ of per-path probe loss | 0.937 | ≥ 0.8 |
| Median absolute loss difference | 0.000 | ≤ 0.05 |
| **Loss verdict** | **consistent** | |

- **The zero median is weak evidence:** 880 of the 1,021 paths lost nothing in either simulator.
- **On the 128 paths that lost packets** (post hoc), the ranking still agreed (ρ = 0.887). But our simulator lost more on 119 of them (mean 0.383 vs 0.206). It over-states loss levels, in the direction we predicted in the amendment: packets dropped upstream in ns-3 never reach later links.
- The manuscript reports this as agreement in delay and in the ranking of paths by loss, not in loss levels (Sections 4.4.1 and 6).

## 3. Add cumulative network-drift sequences

**What we did.**
- Four cumulative sequences per network, with R_j = g_j(R_{j−1}), using medium-magnitude generators. Q-CUM-MIX cycles the three shift types.
- Fine-tuning, uniform replay, DFR and periodic retraining, each on 36 runs.
- A pre-registered manipulation check that the distance from R_0 grows (Sections 3.3 and 4.4.3).

**Result**
- **The manipulation check passed:** the distance grew with stage in 9 of 12 sequences (8 required). The mean rose from 0.056 at stage 1 to 0.219 at stage 5. The growth was not monotone in most sequences.
- **The methods:** final ACC was 0.8899 (FT), 0.8920 (uniform), 0.8883 (DFR) and 0.8931 (PR). No contrast showed a clear difference; the largest mean difference was 0.0047.

## 4. Perform cluster-level statistical analysis

**What we did.** We re-analysed the earlier results at cluster level, post hoc (start of Section 4.4), and made the cluster level the primary statistic for every new result (Section 4.1):
- cluster = (sequence, network), 12 clusters;
- cluster bootstrap CI, exact sign-flip, Wilcoxon and sign tests, ICC(1), and Holm.

**Result**
- The intra-cluster correlation of the unit differences reached 0.73, so run-level resampling had understated the uncertainty.
- At cluster level, the uniform − PR interval includes zero (Table 2).
- The non-inferiority readout stays inconclusive (cluster-level Holm p 0.288).
- No E4 contrast reaches Holm p < 0.5, and a Friedman test on the 15 cluster means gives p = 0.82.
- No conclusion of the paper changes. All new results (Table 4) use the cluster-level procedure as their primary statistic.

## 5. Conduct controlled PR/replay comparisons

**What we did.** PR differs from replay in re-initialisation, memory size, and step schedule/mixture. Four arms each change one of these and keep the rest as in PR (Sections 3.5 and 4.4.4):
- continue instead of re-initialising;
- a 160-scenario reservoir instead of unbounded memory;
- both changes;
- uniform replay with unbounded memory.

**Result:** no contrast showed a clear difference.

| Contrast | Difference [cluster 95% CI] | Holm p |
|---|---|---|
| Bounded memory without re-initialisation | −0.0097 [−0.0165, −0.0030] | 0.16 |
| `pr_keep_reservoir` vs compute-matched replay | −0.0131 [−0.0274, −0.0010] | 0.40 |

- Both intervals exclude zero but fail the Holm criterion.
- **Answer:** no single factor was isolated as the source of PR's higher mean. Together with the earlier compute-matched control, PR's lead is consistent with its larger training budget, but this is not established.

## 6. Conduct architecture and DFR ablations

**Architecture** (Section 4.4.5): GraphSAGE, GATv2 and a neighbour-MLP (no message passing), with the same pre-training and uniform replay.

| Encoder | Final ACC |
|---|---|
| GraphSAGE | 0.8662 |
| GATv2 | 0.8496 |
| Neighbour-MLP | 0.8438 |

- **MLP vs GraphSAGE:** the MLP ended **lower** (−0.0224 [−0.0412, −0.0073], Holm p = 0.023), even though its starting score was slightly higher (+0.0094).
- **GATv2 vs GraphSAGE:** −0.0166 [−0.0317, −0.0033], Holm p = 0.058, so no clear difference under the rule.
- **Depth** was not ablated: the number of layers is tied to the 2-hop observation.

**DFR components:** we removed the forgetting term, removed the drift term, or flattened the weights (τ = 0, equal weights over per-regime memories).
- Final ACC was 0.8563, 0.8594 and 0.8560.
- No contrast between them, or against uniform replay, showed a clear difference (largest mean difference 0.0034).
- So these ablations give no evidence that DFR's weighting matters in this setting.

---

## Other changes to the manuscript

- **Abstract and highlights:** two sentences and one highlight summarise the revision results.
- **Section 1:** one sentence lists the revision experiments.
- **Section 5 (discussion):** the revision results did not change the main reading. Differences between adapting methods were small, and the one clear architectural effect favours message passing after drift.
- **Section 6 (limitations):**
  - simulator validity now describes the ns-3 check and its gaps;
  - the PR-confound item includes the one-factor arms;
  - the list of missing ablations no longer includes the architecture ablation.
- **Section 7 (conclusion):** updated. Future work now asks for an external check of queueing and loss under heavier load, in place of "validation in an external simulator".
- **Appendix:** Tables A.7–A.9 list the new settings, runs and outcomes.
- **References:** GATv2 (arXiv:2105.14491) and ns-3.

## Disclosures

- **Unit of analysis for the starting scores.** The protocol defined clusters as (sequence, network). The starting score depends only on network and seed, so the 12 clusters hold four copies of each network's value. We report the protocol's result in Table 4 and the analysis on the nine distinct policies in the text. Both give the same reading. With three networks no network-level test can reach p < 0.25; Section 6 states this limitation.
- **Holm family for R1.** The protocol states Holm across the three R1 readouts; the first version of our analysis script adjusted each readout separately. The script was corrected and rerun on the same runs; only R1's stage-0 Holm p changed (0.0005 to 0.0015). The manuscript reports the protocol's adjustment. The reading is unchanged.
- **Execution problems.** Two bugs in the analysis script stopped the first two pooled-analysis runs; both were fixed with regression tests and did not touch any training output. One training session first failed in its install step and was rerun. Two batches were initially not run and were run later. No result was dropped.
- **Platform.** All new runs used Kaggle; the earlier PR and Phase 3 runs used a container. Contrasts across the two platforms are marked in Table 4.
