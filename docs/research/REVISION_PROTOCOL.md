# Revision protocol (Phase 5): six review items

- **Date:** 2026-12-23.
- **Trigger:** the review of the manuscript, which asked for six things:
  1. align the reward with the latency-based evaluation;
  2. validate with ns-3 or another external simulator;
  3. add cumulative network-drift sequences;
  4. cluster-level statistics;
  5. controlled PR/replay comparisons;
  6. architecture and DFR ablations.
- **Committed before:** any run of items R1, R2, R3, R5 or R6 exists. R4 is a re-analysis of committed results, and its numbers were computed before this text was written (see R4).
- **Status:** every item is **EXPLORATORY**. No earlier pre-registered decision changes, whatever these runs show:
  - the PR decision stays **INCONCLUSIVE** (`results/analysis_final/20261220T210115Z_seed0`);
  - FEW Gate B stays **failed**;
  - the D1 rule stays as frozen.
- **Frozen inputs:** Phase 2 policies, Phase 3 / PR / natural-PR / replay-matched runs and the calibration run are read-only. They are bundled with SHA-256 (`configs/extension/revision_inputs.json`, 661 files) and checked before every Kaggle session.
- **Execution:** the researcher runs everything on Kaggle (CPU) with `FEW_revision_kaggle.zip`. Nothing in R1–R3, R5 or R6 was run in the assistant's container, apart from code-path checks at tiny budgets, which are not results and are not kept: `rev_smoke`, and the ns-3 smoke scenario.

## Common rules

- **Units and clusters.** A unit is (sequence, family, seed) with seeds 0–2, giving 36 units on the 4 sequences × 3 families. A cluster is (sequence, family), giving 12 clusters.
- **Primary statistic.** For every contrast a − b on final ACC (and the other metrics named below):
  - the mean paired difference;
  - a **cluster bootstrap 95% CI** (10,000 resamples of the 12 cluster means, seed 0);
  - an **exact sign-flip permutation p** on the 12 cluster means, Holm-adjusted within the item;
  - the unit-level bootstrap CI, reported for reference.
- **Wording, fixed by rule** (`scripts/analyze_revision.py`):
  - "higher" or "lower" only if the cluster CI excludes 0 **and** Holm p < 0.05;
  - otherwise "no clear difference";
  - no equivalence is claimed in either case.
- **Platform caveat.** A contrast between a Kaggle run and a container run (Phase 3, PR) is labelled *cross-platform*. Phase 4 measured training-history differences of up to 0.05 between the two platforms. Within-Kaggle contrasts are the primary readouts.
- **Repeated test seeds.** The test seeds are the same ones every earlier phase used.
- **No tuning.** No setting below may be chosen or changed after seeing a revision result.
- **Settings.** Every setting not named below equals Phase 3: PPO, stage steps, memory 160, replay fraction 0.25, evaluation sizes, and the 300k-step stage-0 budget. `tests/test_revision.py` checks this.

## R1. Reward aligned with the latency evaluation (`rev_reward_latency` vs `rev_arch_sage`)

**Change.** New option `EnvConfig.reward_mode = "latency"`:

| Event | Reward |
|---|---|
| Each hop | −0.1 · t / hop_norm, where t = the hop's ticks (queueing + propagation) and hop_norm = the family's fixed per-hop normaliser |
| Delivery | +1, minus the last hop's cost |
| Drop | −1 |

The undiscounted return of a delivered packet is therefore 1 − 0.1 · (end-to-end latency) / hop_norm, which is the quantity P_norm's latency term measures. The default reward is unchanged.

**Design**
- Both arms pre-train stage-0 policies in the run (300k PPO steps, SAGE + F-dist, seeds 0–2) and then run uniform replay on the 36 units. The arms differ only in the reward.
- `rev_arch_sage` (default reward, same in-run pipeline) is the control. Phase 2 policies are not used, because their training run differs from the in-run pipeline.

**Readouts** (one family, Holm across the three metrics of one contrast)
- (a) single-regime test P_norm of the stage-0 policy (A[0,0]);
- (b) its latency component (`p_norm_latency_paired`);
- (c) final ACC.

## R2. External simulator: ns-3 (`notebooks/revision/rev_ns3.ipynb`)

**What it validates.** The fast queue model that every P_norm comes from. It does **not** train or run RL inside ns-3.

**Design**
- Families abilene, geant and germany50, each at its base regime R_0 (the stage-0 training regime), at background-load multipliers 0.6, 1.0 (training load; busiest link at utilisation 0.85) and 1.1.
- 30 deterministic (s, d) pairs with shortest path ≥ 2 hops. Probe paths:
  - the static shortest path;
  - the greedy path of each Phase 2 stage-0 policy (seeds 0–2).

**Mapping** (`scripts/ns3_run_scenario.py`, ns-3 3.44 from PyPI)

| Project model | ns-3 |
|---|---|
| 1 tick | 1 ms |
| Capacity c packets/tick | point-to-point link at c × 8 Mb/s (1000-byte packets) |
| Latency L ticks | channel delay L ms |
| Buffer B packets | DropTail device queue of B packets (the traffic-control queue disc is removed) |
| Background traffic | Poisson UDP per (s, d) on the static shortest path, demand × scale |
| Probes | Poisson, 80-byte packets, 20/s per path, static host routes per probe |

**Pre-registered readouts** (pooled over family × load × path)
- R2-a: Spearman ρ between fast-model and ns-3 mean path delay.
- R2-b: median |fast/ns-3 − 1|.
- R2-c: sign agreement of delay(policy path) − delay(shortest path) between the two simulators, for policy paths that differ from the shortest path; |Δ_ns3| < 0.5 ms counts as a tie and is left out.

**Verdict rule**

| Condition | Verdict |
|---|---|
| ρ ≥ 0.9, error ≤ 0.25 and agreement ≥ 0.8 | CONSISTENT |
| Otherwise, ρ ≥ 0.7 | PARTIAL |
| Otherwise | INCONSISTENT |

**Known modelling differences, disclosed with any result**
- ns-3 is continuous-time; the project model serves packets at tick boundaries.
- ns-3 probes have a small size; the project's probes are weightless.
- Background traffic in the fast model is per-arc Poisson; in ns-3 it is real multi-hop flows (as in E0's reference simulator).

## R3. Cumulative drift (`rev_chain`)

**Design**
- New sequences Q-CUM-S1, Q-CUM-S2, Q-CUM-S3 and Q-CUM-MIX on the 3 families, with R_j = g_j(R_{j−1}). Each stage applies one more calibrated generator from the **medium** bin to the previous regime. Q-CUM-MIX cycles S1, S2, S3, S1, S2.
- Generators and magnitudes are chosen exactly as for the controlled sequences.
- R_0 and the stage-0 policies are those of Phase 3.
- Methods: ft, uniform, dfr and pr on 36 units.

**Manipulation check (pre-registered).** The design holds if both of these are true:
- Spearman(stage, M(R_0 → R_j)) is positive in ≥ 8 of the 12 sequences;
- mean M from R_0 at the last stage exceeds that at stage 1.

If the check fails, the R3 contrasts are reported as descriptive only, with the statement that cumulative drift was not achieved.

**Contrasts** (one Holm family): uniform − ft, dfr − ft, dfr − uniform, pr − uniform, pr − dfr.

## R4. Cluster-level statistics (post-hoc re-analysis; `scripts/analyze_cluster_level.py`)

**Status.** Post-hoc, at the reviewer's request. It was run on committed results in the same session in which this protocol was written, **before** this text. It cannot be pre-registered, and it changes no decision. Output: `results/analysis_cluster/20261222T230143Z_seed0`.

**Method.** Per contrast:
- the 12 (controlled set) or 15 (Phase 3 E4) cluster means of the paired differences;
- a cluster bootstrap CI;
- exact sign-flip, Wilcoxon and sign tests;
- ICC(1);
- Holm within each family;
- a cluster-level version of the PR non-inferiority readout.

**Results as computed**

| Item | Result |
|---|---|
| ft − frozen | +0.083, cluster CI [0.048, 0.120], Holm p 0.022 |
| uniform − PR | −0.0127, cluster CI [−0.0289, +0.0009] |
| DFR − PR | −0.0128, cluster CI [−0.0266, −0.0004], Holm p 0.70 |
| Cluster-level non-inferiority readout | p 0.165 / 0.144 (Holm 0.288 each): **inconclusive**, as at unit level |
| matched − uniform | +0.0149, cluster CI [0.0024, 0.0287], Holm p 0.45 |
| matched − PR | +0.0022, cluster CI [−0.0071, 0.0131] |
| E4 contrasts | none reaches Holm p < 0.5 |
| E4 Friedman on cluster means | p 0.82 |
| ICC(1) of the unit differences | up to 0.73 |

So unit-level resampling understated the uncertainty.

## R5. Controlled PR/replay decomposition (`rev_pr_factorial`)

PR differs from uniform replay in four ways: re-initialisation, unbounded memory, step budget/schedule, and replay mixture. Each arm changes one PR factor and keeps everything else as in PR:
- retrain at stages 2 and 4, 300k steps per retrain;
- the same mixture, n_rep = 16 − round(16/(j+1));
- deploy-only stages between retrains.

| Arm | Re-initialise | Memory |
|---|---|---|
| PR (existing, container) | yes | unbounded |
| `pr_keep` | **no** (continue current weights) | unbounded |
| `pr_reservoir` | yes | **reservoir 160**, as uniform |
| `pr_keep_reservoir` | **no** | **reservoir 160** |
| `uniform_unbounded` | Phase 3 uniform replay with a memory that keeps every scenario (budget 12,000) | |

**Contrasts** (one Holm family)
- Primary, within Kaggle:
  - pr_keep_reservoir − pr_reservoir: re-initialisation, at bounded memory;
  - pr_keep_reservoir − pr_keep: memory, without re-initialisation.
- Secondary, cross-platform:
  - pr_keep − PR;
  - pr_reservoir − PR;
  - uniform_unbounded − Phase 3 uniform.
- Within Kaggle:
  - pr_keep_reservoir − matched uniform (schedule and mixture at near-equal compute; the matched run is the Kaggle replay-matched extension).

Interaction or causal effects beyond these one-factor contrasts are not claimed.

## R6. Ablations

**R6a, architecture** (`rev_arch_gat`, `rev_arch_mlp` vs `rev_arch_sage`)
- GATv2 (2 heads, edge features) and the neighbour MLP (no message passing) against SAGE.
- All three use the same in-run 300k pre-training and uniform replay.
- Readouts: stage-0 P_norm and final ACC.
- Depth is not ablated: the number of layers is tied to the 2-hop observation.

**R6b, DFR components** (`rev_dfr_ablation`; Phase 2 stage-0 policies, Phase 3 sequences)

| Arm | Setting |
|---|---|
| `dfr_drift` | λ_f = 0 |
| `dfr_forget` | λ_d = 0 |
| `dfr_flat` | τ = 0: per-regime memory, equal regime weights, floor irrelevant |

- Contrasts (one Holm family):
  - dfr_drift − dfr_flat;
  - dfr_forget − dfr_flat;
  - dfr_drift − dfr_forget;
  - dfr_flat − Phase 3 uniform (cross-platform: per-regime vs pooled reservoir).
- Phase 3 DFR itself is not re-run, under the rule "do not rerun Phase 3"; any comparison with it is descriptive and cross-platform.

## Runtime and order (estimates, `configs/extension/revision/plan.json`)

Estimates come from committed container wall times × the measured Kaggle/container ratio of 3.9 (range 3.5–4.4) over 4 workers. Chain-sequence build time (600 s per sequence) and the GAT factor of 1.15 are assumptions. Batches are at most about 2.3 h.

| Tier | Items | Batches | Session-h (est.) |
|---|---|---|---|
| 1 | R2 ns-3 (1 notebook); R1 + R6a (`rev_arch_sage`, `rev_reward_latency`, `rev_arch_gat`, `rev_arch_mlp`); R6b `rev_dfr_ablation` | 1 + 8 + 5 | ~1 + 15.0 + 8.7 |
| 2 | R5 `rev_pr_factorial` | 13 | 27.2 |
| 3 | R3 `rev_chain` | 12 | 24.5 |

A variant is analysed only when all of its batches are present. Unrun variants are reported as not run, never as negative.

## Stop rules

- A batch that fails its pre-run checks is not run: input SHA-256, `tests/test_revision.py`, and the dry run where it applies.
- A session that stops is resumed from its checkpoint; finished jobs are skipped.
- No result may be dropped once produced.

## Amendment A1 (2026-12-26): heavy-load ns-3 check (R2-H)

**Why, and when.**
- This amendment was written **after** the R2 result was seen. A post-hoc check of R2 found that queueing is only 2.7% of path delay at the loads used, and that no packet was lost in any ns-3 scenario. So R2 mostly validates propagation delay and says nothing about loss (`docs/research/REVISION_RESULTS.md`).
- R2-H tests queueing and loss directly. Its readouts, thresholds and verdict rules below are fixed **before any R2-H run**.
- It is exploratory, like every revision item. It does not replace or re-word the R2 verdict (CONSISTENT), which stands as reported.

**Execution.**
- The researcher runs `notebooks/revision/rev_ns3_heavy.ipynb` on Kaggle (CPU, Internet on).
- In the assistant's container, the new code was checked only with a stub in place of ns-3: `tests/test_revision.py`, fast model at smoke size, no ns-3 run, no result kept.

**Design** (`scripts/rev_ns3_heavy.py`)
- **Same as R2:** families, base regimes R_0, the 30 (s, d) pairs, the probe paths (static shortest path + greedy paths of the Phase 2 stage-0 policies, seeds 0–2, computed at each load), the ns-3 mapping (`scripts/ns3_run_scenario.py`, unchanged), and the measurement settings (2 s warm-up, 20 s measurement, 20 probes/s; 300 fast-model probes per path).
- **New loads:** background-load multipliers **1.3, 1.6 and 2.0** times the training load. The busiest link then sits at utilisation of about 1.1, 1.36 and 1.7, so overloaded links drop packets in both simulators.
- **Fast-model probes** use the environment's drop rule: a probe reaching a link whose queue at the end of the previous tick is at the buffer size is dropped. This gives delay of delivered probes **and** probe loss. The R2 function is not changed.

**Pre-registered readouts** (pooled over family × load × path)

| ID | Readout | Paths used |
|---|---|---|
| H-a (primary) | Spearman ρ between fast-model and ns-3 mean **queueing** delay (mean delay − static propagation delay) | ≥ 30 delivered probes in both simulators |
| H-b | Median \|fast/ns-3 − 1\| of mean total delay (Spearman of total delay also reported) | as H-a |
| H-c | Spearman ρ between per-path probe loss rates; median \|loss_fast − loss_ns3\| | all paths with probes sent in both |
| H-d | Sign agreement of delay(policy path) − delay(shortest path); \|Δ_ns3\| < 0.5 ms is a tie and left out (as R2-c) | as H-a |

**Verdict rules, reported separately**

| Verdict | CONSISTENT | PARTIAL | INCONSISTENT | Other |
|---|---|---|---|---|
| Delay | H-a ≥ 0.8, H-b ≤ 0.25 and H-d ≥ 0.8 | otherwise, H-a ≥ 0.5 | otherwise | — |
| Loss | ρ ≥ 0.8 and median \|difference\| ≤ 0.05 | otherwise, ρ ≥ 0.5 | otherwise | NOT ASSESSABLE if fewer than 20 paths have loss ≥ 0.01 in at least one simulator |

**Descriptive, reported with any result**
- per (family, load): busiest-link utilisation, overloaded links, mean static/fast/ns-3 delay, mean probe loss in each simulator;
- ns-3 end-to-end background loss, and the fast model's per-arc overflow fraction. These two are different quantities and are not compared as one.

**Known differences expected to matter at overload, disclosed in advance**
- The fast model gives every link its full per-arc Poisson arrival rate. In ns-3, packets dropped upstream never reach downstream links. The fast model is therefore expected to over-state downstream queueing and loss when several links are overloaded.
- The differences listed for R2 also apply: tick-boundary vs continuous service, probe size, per-arc vs multi-hop background.

**Use in the paper.** Whatever the verdicts, the result is reported in Section 4.4.1 and the limitations, with the readouts above. A PARTIAL or INCONSISTENT verdict narrows the validity statement to the operating load of the experiments.
