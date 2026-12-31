# Proposal v4 addendum: D1. Certified keep-or-adapt decisions under topology shift

*Pre-registration. Written 2026-12-19 after the researcher accepted direction D1 (see `docs/research/RESEARCH_PIVOT_REPORT.md`). No confirmatory data exists yet. This addendum does **not** replace `docs/proposal_v3.md`: v3.1's hypotheses H1–H6, gates and outcomes stand as recorded, including the negative results H4 not met and H5 mostly rejected (Gate B).*

## 0. Status of what came before

- Part A (Phase 3) and Part B (Phase 4) results are reported as they are. Part B is written up as a negative result under Gate B.
- The 115 Phase 4 events (Abilene, GÉANT, Germany50; 1,380 per-seed labels) are the **design data** of this study.
  - They may be used to choose the model form and fit the score model.
  - They are **never** used for calibration or confirmation.
- Everything in §3–§7 below is fixed before any calibration or test data is produced.
  - Changes after that point are listed as dated deviations in `docs/IMPLEMENTATION_LOG.md` and are reported alongside the pre-registered version.

## 1. Research question

For a GNN routing policy that meets a shifted version of a network it has not been calibrated on, can a pre-adaptation rule decide to **keep** the zero-shot policy (skip adaptation) on as many events as possible, while guaranteeing that the share of *materially beneficial* adaptations it skips stays below ε, in expectation over unseen topologies?

## 2. Definitions

- **Event e** = (policy π_h with history h, shifted regime R_new), as in proposal v3 §7.1. It belongs to exactly one topology T(e).
- **Gain** g(e) = seed-mean y_G(adapt) (20,480 steps, DFR 25% replay), unchanged from v3.
- **Beneficial event:** b(e) = 1[g(e) > δ], with **δ = 0.01** (one point of P_norm).
- **Score** s(e) ∈ [0, 1], computed before any parameter update. A high value means adaptation is likely to be beneficial.
- **Rule** k_τ(e) = 1[s(e) ≤ τ]: keep if the score is at most τ, otherwise adapt.
- **Topology loss (miss rate):**
  L_T(τ) = Σ_{e∈T} b(e)·k_τ(e) / Σ_{e∈T} b(e), with L_T = 0 when T has no beneficial event.
  - L_T ∈ [0, 1] and is non-decreasing in τ.
- **Coverage** C_T(τ) = share of events in T that the rule keeps (adaptations saved).
- **Calibration:** conformal risk control (Angelopoulos et al., arXiv 2208.02814), applied with **topologies as the exchangeable unit**:
  - τ̂ = sup{τ : (n/(n+1))·mean_{T∈cal} L_T(τ) + 1/(n+1) ≤ ε}, over a grid of 201 τ values in [0, 1];
  - n = number of calibration topologies;
  - if the set is empty, τ̂ = −∞, so the rule always adapts.
  - Guarantee: E[L_{T_new}(τ̂)] ≤ ε for a new topology exchangeable with the calibration topologies. This assumption is stated in every claim.
- **Note on the pivot report.** §6.1 of the pivot report used a gain-forgone loss in P_norm units with a confidence bound. With ≤ 20 topologies and losses up to about 0.3, that bound is vacuous (it would need about 100 topologies for ε = 0.003). The bounded miss-rate loss is therefore pre-registered as primary. Gain forgone is a secondary, reported, non-guaranteed metric.

## 3. Data

### 3.1 Topologies (selection rule fixed now; executed by a committed script before any labels)

- **Source:** Internet Topology Zoo GraphML (mirror `raw.githubusercontent.com/sk2/topologyzoo`).
- **Cleaning:** largest connected component; parallel edges merged; self-loops removed; same capacity and latency rules as the existing Zoo loader (`load_zoo_topology`).
- **Eligibility:** 20 ≤ nodes ≤ 80 after cleaning, and ≥ 1.1 × nodes edges, so there is at least some path diversity for routing.
- **Exclusions:** Abilene and GÉANT (any Zoo version of them); Cogentco, GtsCe, Interoute and UsCarrier (already processed, all > 80 nodes).
- **Draw:** sort eligible names alphabetically; draw **18** with `numpy.random.default_rng(20261219)`; assign the first 10 drawn to **calibration**, the last 8 to **test**.
- If fewer than 18 are eligible, use all eligible networks, split 55/45. If fewer than 13 are eligible, stop and report back to the researcher.
- Demand: gravity model calibrated as in Phase 2 (`configs/shifts/gravity_calibration.json`), clearly labelled synthetic.

### 3.2 Events per new topology

- **Base policy and histories:** a GraphSAGE-PPO + F-dist policy trained on the base regime of that topology (Phase 2 budget), then continued by DFR on a Q-MIX-style sequence on that topology. Histories **h ∈ {1, 3}**.
  - h = 5 is dropped for compute.
  - y_F is noise at h = 1 in the design data, so h = 3 carries the forgetting analysis.
- **Controlled events:** S1, S2 and S3 × 2 magnitude bins (low, high; the v3 bin edges) × 2 draws = **12 events** per history.
- **Actions:** adapt at h ∈ {1, 3} on all 12 events; retrain (100,352 steps, DFR 50%) at h = 1 on 6 events (one draw per type × bin). Retrain is secondary.
- **Seeds:**
  - label seeds **{1000, 1001, 1002}**;
  - feature seed **2000**;
  - regime seed 3000;
  - all disjoint from every seed used in Phases 1–4 (rules 5 and 6), with common random numbers across actions.
- **Volume:**
  - 18 topologies × (24 adapt cells + 6 retrain cells) × 3 seeds = **1,620 label jobs**;
  - about 58 M environment steps, roughly the same as Phase 4 (55.8 M) but on larger graphs;
  - first estimate 25–35 CPU hours (3 Kaggle sessions), **to be replaced by a measured smoke-test estimate** before the full run (rule 3).
- **Environment:** pin the library versions of the Phase 4 Kaggle run (torch 2.11.0+cpu, Python 3.13), so design and confirmatory features come from the same stack. Log any difference as a deviation.

### 3.3 Label quality checks (reported before any calibration)

- Split-seed reliability of g on calibration topologies (seed 1000 vs the mean of 1001 and 1002).
  - If ρ_rel(g) < 0.4: stop and report back, as under the v3 §7.1 rule.
- Share of beneficial events per topology.
  - If fewer than 5 of the 10 calibration topologies have at least 2 beneficial events, the miss rate is too sparse: stop and report back.

## 4. Score models (fixed now)

- **Primary score (D1-hurdle):** L2 logistic regression predicting b(e), fitted on **design data only** (all 3 families, histories 1, 3 and 5, adapt action, seed-mean labels).
  - Inputs: the Phase 4 `few_zero_update` feature set plus history h, standardised with training-set statistics only.
  - Regularisation C chosen by leave-one-family-out log-loss on the design data, from the grid {0.01, 0.1, 1, 10}.
- **Secondary score:** LightGBM classifier on the same inputs, with Phase 4 default hyperparameters. Reported, not used for the primary test.
- **Zero-shot score (key baseline):** s_zs(e) = 1 − rank-normalised zero-shot P_norm on R_new. Lower zero-shot performance means more room to gain. This is the score form of the cheap check that matched FEW in Phase 4.
- **Second-stage regressor** (for regret and escalation only): ridge on the same inputs predicting g given b = 1, fitted on design data.

## 5. Hypotheses

**Primary hypotheses.** Holm across D1-H1 and D1-H2.

- **D1-H1 (validity).** With ε = **0.20** and α implicit in the conformal guarantee (marginal), the mean miss rate of the calibrated D1-hurdle rule over the 8 test topologies is ≤ ε.
  - Test: one-sided topology-level bootstrap (10,000 resamples of topologies).
  - **Failure** if the bootstrap lower 95% bound of the mean miss rate is above ε.
  - With 8 topologies this test has low power to *detect* violations. That limit is reported; a pass is described as "consistent with the guarantee", not as proof.
- **D1-H2 (efficiency).** At ε = 0.20, the mean test-topology coverage of D1-hurdle minus that of the zero-shot score (both calibrated by the same procedure on the same calibration topologies) is ≥ **0.10**.
  - Test: one-sided paired Wilcoxon over the 8 test topologies, p < 0.05, **and** a mean difference ≥ 0.10.

**Secondary hypotheses.** Holm within the secondary family.

- **D1-H3 (decision quality).** Mean regret per event against the oracle keep/adapt action (λ_F = 0, λ_c on the v3 grid) is lower for D1-hurdle + τ̂ than for the v3 Part B argmax rule with the zero-shot ridge predictor.
  - Test: paired Wilcoxon over test topologies.
- **D1-H4 (grouping matters).** Event-level split conformal (events pooled across calibration topologies, treated as exchangeable) gives a larger share of test topologies with L_T > ε than topology-level calibration. Reported descriptively, with counts.
- **ε = 0.10** is also reported (10 calibration topologies allow ε ≥ 1/11). It is secondary.

**Exploratory analyses** (labelled as such):
- retrain escalation arm;
- y_F at h = 3 as a secondary loss (this sets the D1 study's handling of y_F to option (d): y_G primary, y_F exploratory; the Phase 4 stop-rule question stays open for the Phase 4 write-up);
- gain forgone in P_norm units;
- per-family results;
- history dependence of g (input to direction D3).

## 6. Reporting rules

- Report every hypothesis outcome, including failures. Report D1-H2 even if D1-H1 fails.
- If D1-H2 fails while D1-H1 holds, the stated conclusion is: "the calibrated zero-shot check is as efficient as the learned score". This is not reframed as a success of the learned score.
- If the stop conditions in §3.3 trigger, no hypothesis is tested; report the measurement result instead.
- No calibration or test topology is used for model selection, feature selection or setting δ/ε. Test topologies are evaluated **once**, after calibration is frozen and committed.

## 7. Work plan (each step ends with a report to the researcher, then stops)

| Step | Content | Needs |
|---|---|---|
| P1 | This addendum, dated commit | done with this commit |
| P2 | Early feasibility check on design data (exploratory): leave-one-family-out AUC for b(e) of D1-hurdle vs zero-shot score; event-level risk–coverage curves. Go/no-go: if the D1-hurdle AUC is not at least 0.03 above the zero-shot AUC in at least 2 of 3 held-out families, report back before any new compute. | `phase4_results.zip` (features and labels) |
| P3 | Topology selection script (§3.1), event and label pipeline for new topologies, calibration and evaluation code, tests; smoke test with a measured time estimate | — |
| P4 | Calibration-topology runs on Kaggle; label quality checks (§3.3); freeze τ̂ and commit | Kaggle |
| P5 | Test-topology runs; single evaluation; report | Kaggle |

---

## Amendment A1 (2026-12-19): made after the P2 no-go, before any calibration or test data

*Decided by the researcher (option A) after step P2 (`results/d1_feasibility/20261219T170417Z_seed0`).*
*P2 found that the learned hurdle score does not beat the zero-shot score on held-out families (AUC difference ≥ 0.03 in only 1 of 3).*
*No data from the new topologies exists yet. The text of §0–§7 above is kept unchanged for the record. Where this amendment differs from it, this amendment applies.*

**A1.1 Primary score.**
- The primary score is now the **zero-shot score**: s_zs(e) = F_design(1 − P_norm_zero_shot(e)).
  - F_design is the empirical CDF (mid-rank for ties) of the 345 design-data values of 1 − P_norm_zero_shot.
  - It is frozen in `configs/d1/zero_shot_score_reference.csv` and implemented in `few.early_warning.d1.zero_shot_score`.
  - Values outside the design range map to 0 or 1.
- This replaces the within-set rank normalisation of §4, which would have used test-set information.
- The D1-hurdle (§4) becomes a **secondary** score. It is fitted exactly as in §4.

**A1.2 Primary hypotheses** (Holm across the two):
- **D1-H1 (validity)**, as in §5, but for the zero-shot score calibrated by topology-level conformal risk control (ε = 0.20).
- **D1-H4′ (grouping matters)**, promoted from secondary and made testable:
  - Two rules use the same score and the same 10 calibration topologies:
    - **event-level** conformal risk control: all calibration events pooled and treated as exchangeable; the loss is the pooled miss rate, with n = the number of pooled beneficial events;
    - **topology-level** conformal risk control (§2).
  - Metric: per-topology excess risk max(0, L_T − ε) on the 8 test topologies.
  - Test: one-sided paired Wilcoxon, testing whether event-level excess risk is greater than topology-level excess risk, p < 0.05. Counts of topologies with L_T > ε are also reported.
  - **Supporting analysis:** the same comparison by leave-one-topology-out over the 10 calibration topologies. It is labelled supporting, because those topologies also fix τ̂.

**A1.3 Secondary hypotheses** (Holm within the family):
- **D1-H2 (efficiency of the learned score)**, unchanged in form: hurdle coverage minus zero-shot coverage ≥ 0.10. Given P2, it is **expected to fail**. It is reported in all cases.
- **D1-H3 (regret)**, unchanged.
- The ε = 0.10 analysis is unchanged.

**A1.4 Reporting.**
- The intended headline, if D1-H1 holds, is: "A cheap zero-shot check, calibrated at topology level, gives a keep-or-adapt rule whose miss rate on unseen topologies is controlled; event-level calibration does not (if D1-H4′ holds); the learned pre-update features do not improve it (if D1-H2 fails)."
- No result may be described as a success of the FEW features unless D1-H2 holds.
- §3 (data and stop rules), §6 and §7 (steps P3–P5) are unchanged.

---

## Amendment A2 (2026-12-19): technical, found while building P3, before any data on calibration or test networks

*None of these changes touches a hypothesis, a threshold, the score or the topology lists.*

**A2.1 Seed values.**
- The seeds in §3.2 (label seeds 1000–1002) cannot be used as written. The simulator reserves training-seed ranges by *run-seed index*:
  - replay scenario seeds need run-seed indices below 20;
  - action environment seeds are (1000 + 10·seed)·1000 + i, and must stay below the evaluation range that starts at 10,000,000.
- Label seed 1000 would reach the evaluation range, and the replay memory would refuse it.
- **New values:**
  - label (action) seed indices **{6, 7, 8}**;
  - base and history policy seed index **9**. §3.2 fixed no history seed; this fills that gap.
- These indices are disjoint from every training or action run-seed index used in Phases 2–4 (0–5). Their replay-memory indices (16–18) and environment-seed ranges are disjoint from Phase 4's.
- Feature seed 2000, regime seed 3000 and selection seed 3000 are unchanged.
- `run_d1_events.check_seed_layout` enforces all of this, and a test covers it.
- **Note:** evaluation episodes (test, validation, feature and calibration blocks) use the same fixed blocks as Phases 1–4. They are disjoint from every training seed, which is what rule 5 requires.

**A2.2 Event shortfall rule.**
- On some Zoo networks, a shift type has fewer than 2 distinct regimes in a bin under the fixed Phase 2 edges. For example, in the smoke run, Globenet had no S1 or S2 regime with M ≤ 0.0125.
- Rule: such a (type, bin) cell is filled with the same type's distinct regimes nearest to that bin from outside it (lowest M for "small", highest M for "large"). A regime is never reused.
- The actual bin is kept in `bin`, and the requested bin in `bin_requested`, in `events.csv`.
- Bins only stratify the event draw. The D1 loss and hypotheses do not use them.

**A2.3 Smoke and timing runs.** These run only on the two spare networks drawn after the 18 (Globenet, Renater2010). No pipeline test produces data on calibration or test networks.

**A2.4 Settings fixed in the run config** (`configs/experiments/d1_events.yaml`; §3.2 implied them but did not state them):
- Phase 2 calibration protocol: 300 episodes, 3 repetitions, full generator set.
- Base-policy budget: 300,000 PPO steps.
- History: 2-shift Q-MIX at the large bin, Phase 3 DFR settings.
- Features: zero-update tier only, no probe tier.
