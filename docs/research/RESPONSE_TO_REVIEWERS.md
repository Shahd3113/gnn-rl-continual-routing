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

**Where to find the changes:** Section 3 (methods, with a roadmap of all experiments in Section 3.1 and Table 1), Section 4.1 (runs and platforms), Section 4.8 with Table 7 (experiments E9–E14), Sections 5–7, and Appendix Tables A.1–A.4. The manuscript was also rewritten for the writing comments (last part of this response).

---

## 1. Align the reward with the latency-based evaluation

**What we did.** We added a reward whose return for a delivered packet is 1 − 0.1 · latency / η, i.e. the quantity that the latency term of P_norm measures (Section 3.3). Two arms pre-trained their starting policies in the same run (300k PPO steps, seeds 0–2) and then ran uniform replay. They differed only in the reward.

**Result** (Section 4.8.3, E11, Table 7)

| Readout | Latency reward | Default reward | Difference [cluster 95% CI] | Holm p | Reading |
|---|---|---|---|---|---|
| Single-regime score of the starting policies | 0.9788 | 0.9651 | +0.0137 [0.0089, 0.0184] | 0.0015 | higher |
| Final ACC after five drift stages | 0.8681 | 0.8662 | +0.0018 [−0.0136, 0.0148] | 0.82 | no clear difference |

- The delivery ratio was 1.0 for every starting policy, so the first row is also the latency component.
- The starting score has only nine distinct values (network × seed). On those nine, the difference was +0.0137 [0.0079, 0.0190], p = 0.012 (post hoc).
- **Final ACC split into its two factors** (post hoc): with the latency reward, delivery after drift was 0.9761 vs 0.9822 (−0.0061 [−0.0136, −0.0002]) and the paired latency ratio 0.8872 vs 0.8807 (+0.0065 [−0.0034, 0.0162]); Holm p = 0.27 for both. The factors moved in opposite directions and nearly cancelled, which is consistent with, but does not establish, a trade between latency and delivery.
- **Answer:** aligning the reward improved latency on the training regime, but the improvement did not carry through continual adaptation.

## 2. Validate with ns-3 or an external simulator

**What we did.** We rebuilt the base regime of each network in ns-3 3.44 (Section 4.8.2, E10):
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
- The small queueing share is a property of the load at which all experiments run (busiest link at 85% utilisation), not of the check. The manuscript now states that at this load routing quality is mostly a matter of path length (Sections 4.8.2 and 6).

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
- The manuscript reports this as agreement in delay and in the ranking of paths by loss, not in loss levels (Sections 4.8.2 and 6).

## 3. Add cumulative network-drift sequences

**What we did.**
- Four cumulative sequences per network, with R_j = g_j(R_{j−1}), using medium-magnitude generators. Q-CUM-MIX cycles the three shift types.
- Fine-tuning, uniform replay, DFR and periodic retraining, each on 36 runs.
- A pre-registered manipulation check that the distance from R_0 grows (Sections 3.4 and 4.8.4, E12).

**Result**
- **The manipulation check passed:** the distance grew with stage in 9 of 12 sequences (8 required). The mean rose from 0.056 at stage 1 to 0.219 at stage 5. The growth was not monotone in most sequences.
- **The methods:** final ACC was 0.8899 (FT), 0.8920 (uniform), 0.8883 (DFR) and 0.8931 (PR). No contrast showed a clear difference; the largest mean difference was 0.0047.

## 4. Perform cluster-level statistical analysis

**What we did.** We re-analysed the earlier results at cluster level, post hoc (Section 4.8.1, E9), and made the cluster level the primary statistic for every new result (Section 3.9):
- cluster = (sequence, network), 12 clusters;
- cluster bootstrap CI, exact sign-flip, Wilcoxon and sign tests, ICC(1), and Holm.

**Result**
- The intra-cluster correlation of the unit differences reached 0.73, so run-level resampling had understated the uncertainty.
- At cluster level, the uniform − PR interval includes zero (Table 2).
- The non-inferiority readout stays inconclusive (cluster-level Holm p 0.288).
- No E4 contrast reaches Holm p < 0.5, and a Friedman test on the 15 cluster means gives p = 0.82.
- No conclusion of the paper changes. All new results (Table 7) use the cluster-level procedure as their primary statistic.

## 5. Conduct controlled PR/replay comparisons

**What we did.** PR differs from replay in re-initialisation, memory size, and step schedule/mixture. Four arms each change one of these and keep the rest as in PR (Sections 3.6 and 4.8.5, E13):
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

**Architecture** (Section 4.8.6, E14): GraphSAGE, GATv2 and a neighbour-MLP (no message passing), with the same pre-training and uniform replay.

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

- **Abstract and highlights:** the abstract summarises the additional experiments; the highlights were rewritten (see the writing part below).
- **Section 1:** a short paragraph lists the additional experiments.
- **Section 5 (discussion):** the revision results did not change the main reading. Differences between adapting methods were small, and the one clear architectural effect favours message passing after drift.
- **Section 6 (limitations):**
  - simulator validity now describes the ns-3 check and its gaps;
  - the PR-confound item includes the one-factor arms;
  - the list of missing ablations no longer includes the architecture ablation.
- **Section 7 (conclusion):** updated. Future work now asks for external checks on shifted regimes and with loss-sensitive scores.
- **Appendix:** Tables A.1–A.4 list the settings, feature sets and scores, runs, and the status of every hypothesis and experiment.
- **References:** GATv2 (arXiv:2105.14491) and ns-3.

## Disclosures

- **Unit of analysis for the starting scores.** The protocol defined clusters as (sequence, network). The starting score depends only on network and seed, so the 12 clusters hold four copies of each network's value. We report the protocol's result in Table 7 and the analysis on the nine distinct policies in the text. Both give the same reading. With three networks no network-level test can reach p < 0.25; Section 6 states this limitation.
- **Holm family for the reward experiment (E11).** The protocol states Holm across its three readouts; the first version of our analysis script adjusted each readout separately. The script was corrected and rerun on the same runs; only the stage-0 Holm p changed (0.0005 to 0.0015). The manuscript reports the protocol's adjustment. The reading is unchanged.
- **Execution problems.** Two bugs in the analysis script stopped the first two pooled-analysis runs; both were fixed with regression tests and did not touch any training output. One training session first failed in its install step and was rerun. Two batches were initially not run and were run later. No result was dropped.
- **Platform.** All new runs used Kaggle; the earlier continual-learning and PR runs used a container. Contrasts across the two platforms are marked in Table 7.

---

## Writing comments

**Internal codes and naming.**
- Every internal label is gone from the text and the figures: phase numbers, gate names, registration labels, table codes from our working files, and contrast codes.
- Section 3.1 and Table 1 now give one sequential scheme, introduced before any result: experiments E1–E14 and hypotheses H1–H10.
  - The table says which experiments are confirmatory, exploratory, descriptive or post hoc.
  - The registration documents keep their own labels; a mapping is stored with the code.
- **The two decision points.** The former "Gate B" is now stated as hypothesis H5 and its stopping consequence. The former "Gate A" is described as an interim checkpoint after E3–E4: what it asked, what it found, and that we continued as planned (Section 3.1).
- **The untested hypothesis** that appeared only in the limitations is now described there as a planned test (adaptation speed over 12-stage sequences) that was not run.

**Identifiers in prose.**
- The base-setting tag is spelled out as maximum capacity 8 packets per tick with the busiest link at 85% utilisation.
- The four calibration settings are named: capacity 8 or 2, utilisation 60% or 85%.
- The AS-733 series tag is replaced by "a 300-node subgraph of AS-733".

**Highlights.** These were rewritten:
- the first names the metric and its values (0.77 to 0.85–0.87);
- the last no longer uses "gate".

**Score direction of the keep-or-adapt rule** (Section 3.8, Eq. 8, Table A.2). The score is now defined explicitly as s = F_design(1 − zero-shot P_norm): the empirical distribution function of the zero-shot deficit over the 345 adapt events. A high s means more room to gain, and the rule keeps the policy when s ≤ τ. Section 4.7 explains why a stricter risk level lowers τ̂ and coverage.

**Two meanings of "retrain."** The pre-update prediction action is renamed **warm-start retraining** everywhere. Its difference from periodic retraining is stated where it is defined (Section 3.7).

**Undefined baselines and features.** Table A.2 now specifies:
- the five feature groups and every feature in them;
- the feature sets;
- the zero-shot score;
- the learned hurdle score (L2 logistic regression and its fitting);
- the argmax rule (objective, predictors, λ values).

The main text names both comparators where they are introduced (Section 3.8).

**Dangling references.**
- "306 regimes in each of four settings" now names the settings.
- "2 of 100 rows" is replaced by what the 100 comparisons are: five feature-set pairs, each over combinations of action, label, evaluation split and model. The text then names the two significant comparisons.

**Hypothesis order and the prime.** The keep-or-adapt hypotheses are now H7–H10, in their order of priority. Section 3.8 explains that the grouping hypothesis (H8) was promoted from a secondary, descriptive comparison to a primary test by an amendment committed before any calibration data existed. That promotion is what the prime marked.

**Figure 5.** The figure now shows 95% bootstrap CIs (10,000 resamples), matching the caption and the text: Q-S1 0.055 [0.020, 0.095].

**Compute-matched CI.** Table 2, Fig. 7 and Fig. 10 now give the 95% CI of compute-matched replay from its 36 runs, with the same procedure as the other methods: 0.8733 [0.8550, 0.8923], 2,000 resamples, seed 0.

**Figure quality.** All figures were regenerated from the same result files:
- **titles:** no titles inside figures;
- **labels:** typeset (P_norm, y_G, y_F, ρ*, ε, τ̂), with no snake_case identifiers;
- **names:** proper topology names, and contrasts named in words;
- **overlaps fixed:** the topology overview uses leader lines; in the storage figure, uniform replay and DFR share one label because their points coincide; the schedule figure no longer clips.

**Appendix numbering and position.**
- Appendix tables and figures restart at A.1.
- The appendix now comes before the references, so nothing follows the reference list.

**Authors.** Ali Hamdi was added as second author at the authors' request.
