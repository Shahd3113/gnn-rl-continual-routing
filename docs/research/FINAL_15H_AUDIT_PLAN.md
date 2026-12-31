# Final 15-hour audit and plan (Project 7: Continual Graph RL for Evolving Networks)

- **Date:** 2026-12-20.
- **Status:** audit only. No code changed and no experiment launched. Everything below is based on files in this repository.
- **Every number** comes from a file named here, except one line that I computed during the audit and labelled **[audit-computed]**.

**Evidence labels used throughout:**

| Label | Meaning |
|---|---|
| **impl** | Code exists. |
| **exec** | It was run end to end with real budgets. |
| **verif** | Its outputs were cross-checked: independent recomputation, tests, or hash checks. |
| **rep** | It appears in a course deliverable (docx or pptx). |

---

## 1. Requirements

### Mandatory (assignment text)

| # | Requirement | Source |
|---|---|---|
| M1 | An RL agent trained while the graph changes, that keeps performance on earlier conditions. | Project 7 statement |
| M2 | A changing graph, not a static dataset. | "A static graph dataset does not by itself establish continual learning." |
| M3 | Compare **continual learning** against **periodic retraining** and **no-memory** baselines. | Project 7 statement |
| M4 | Report **average reward over time**, **forgetting**, **adaptation speed**, **performance after topology changes**, and **memory/compute overhead**. | Project 7 evaluation list |
| M5 | Runnable code, configs, data-prep, train, eval, baseline and plot scripts; checkpoints, seeds and environment details. | Deliverable A |
| M6 | A README with title, **team**, requirements, install, **dataset links** and exact commands. | Deliverable A |
| M7 | A Word report of **8–15 pages**, with the required sections. | Deliverable B |
| M8 | A PowerPoint deck of **8–12 slides**, with the required slide list. | Deliverable C |
| M9 | A reuse/AI statement; honest negative results; verified citations; no claim that GNN + PPO is novel. | Integrity rules |

The required report sections are: title page, abstract, introduction, related work, dataset and graph construction, methodology, experimental setup, results and analysis, discussion and limitations, conclusion, references, appendices.

### Optional (suggested, not required)

- A temporal GNN. The text says "suggested methods".
- DQN, which is listed as an alternative to PPO.
- Parameter isolation or regularisation; replay alone satisfies "replay, regularization *or* parameter isolation".
- A specific dataset source; SNAP, OGB and Topology Zoo are examples.

### Relevant to a paper but not to the grade

- The D1 pre-registered keep-or-adapt test.
- The FEW negative result.
- Shift-type attribution.
- These carry most of the rubric's "Results and insight" score (20%). They cannot substitute for M3/M4.

---

## 2. Audit table

| Component | Required | Implemented | Experimentally verified | Evidence / file | Remaining work |
|---|---|---|---|---|---|
| Packet-level routing env (Gymnasium), queue-aware Dijkstra reference, P_norm score | M1 | impl, exec | **verif** (E0 validation, tests) | `results/e0_validation/20261212T215006Z_seed0`; `src/few/...`; IMPLEMENTATION_LOG Phase 1 | — |
| Real topologies + traffic (SNDlib Abilene/GÉANT/Germany50, Topology Zoo, SNAP AS-733) | M2, M6 | impl, exec | verif (manifests and hashes in Phase 1) | `configs/`, `data/` manifests; `configs/d1/topologies.json` | **Dataset links must be in the README** (check, then add) |
| Evolving graph: S1 topology / S2 attribute / S3 demand shifts, plus natural sequences (Q-NAT-D traffic windows, Q-NAT-T AS-733 snapshots) | M2 | impl, exec | verif (magnitude calibration) | `results/shift_calibration`, `results/continual/.../sequence_magnitudes.csv` | — |
| GraphSAGE (edge-aware) PPO, hand-written in CleanRL style; MLP and imitation baselines | M1 | impl, exec | verif (Phase 2 single-regime) | `results/single_regime`; Phase 2 log | Justify **no temporal GNN** in the report: a snapshot encoder, with time handled by the continual process |
| **No-memory baseline** (fine-tuning, FT) | M3 | impl, exec | verif | `results/continual/20261214T144744Z_seed0` (225/225 jobs) | — |
| **Continual-learning methods** (uniform replay; DFR, forgetting-aware replay) | M3 | impl, exec | verif (E4 stats) | same run; `results/analysis_phase3/20261214T205318Z_seed0/report.json` | — |
| **No-adaptation baseline** (frozen R_0 policy) | M3, M4 | data **exist** (stage-0 column of every `A.csv`) | exec; **not tabulated** | [audit-computed] final mean P_norm over all regimes: **0.785** (frozen) vs FT 0.861, uniform 0.870, DFR 0.865 | Add it to the analysis script and report (about 20 minutes, no new run) |
| **Periodic retraining baseline** | **M3** | **NOT implemented** | — | `src/few/continual/runner.py`: `METHODS` = ft, uniform, dfr. The Phase 4 "retrain" action starts from current weights, so it is **not** periodic retraining from scratch | **CRITICAL GAP.** It needs a new method and a run (§6, §7) |
| Average reward over time | M4 | impl | exec | ACC (final) in `summary.csv`. [audit-computed] mean over stages of the mean on regimes seen so far: FT 0.868, uniform 0.873, DFR 0.870 | Define it in the report and add it to the analysis script |
| Forgetting, BWT | M4 | impl, exec | verif | `summary.csv` (forgetting_mean, bwt); E2: FT forgetting 0.017 [0.008, 0.028]; Friedman p = 0.074 | — |
| Adaptation speed | M4 | impl, exec | verif | `adapt_steps_*`; E4: FT 1,333, uniform 1,125, DFR 1,114 steps | — |
| Performance after topology change (zero-shot = A[j, j−1]; learned = A[j, j]) | M4 | impl, exec | verif | `zero_shot_mean`, `learned_mean`; E1 figure | — |
| Memory overhead | M4 | budget = 160 scenarios (replay); 0 for FT | exec | `configs/experiments/continual.yaml` | Report it as stored scenarios, plus bytes if cheap. Periodic retraining stores **all** data, which has to be stated |
| Compute overhead | M4 | `wall_seconds`, env steps | exec | FT 293 s, uniform 329 s, DFR 341 s per sequence (mean) | Add env-steps-per-method to the table |
| Generalisation to unseen topologies | Optional / paper | impl, exec | **verif** (D1 P5, recomputed independently) | `results/d1_test/20261220T155614Z_seed0` | — |
| FEW forgetting/benefit predictor (Phase 4) | Paper | impl, exec | verif; **Gate B failed (H4 not met; zero-shot ≥ FEW)** | `results/fews_*`; IMPLEMENTATION_LOG Phase 4 | Report it as a negative result |
| D1 keep-or-adapt with topology-level risk control | Paper | impl, exec | **verif** (thresholds and test numbers recomputed independently) | `results/d1_freeze/...`, `results/d1_test/...`; addendum A1/A2 | Report it honestly (§6) |
| Seeds, config, git commit, versions, hardware per run | M5 | impl | exec | `meta.json` / `config.yaml` in each run folder | List them in a README "Reproducibility" table |
| Checkpoints | M5 | exec | — | `results/continual/.../pretrained`; D1 base policies inside the Kaggle ZIPs | Say where the checkpoints are and how to load them |
| Plotting scripts | M5 | impl, exec | — | `scripts/` analysis + `docs/report/build/collect.py`; figures in `docs/report/figures` | A plot for periodic retraining vs CL (ACC vs compute) |
| README | M6 | **partial**: Phases 1–3 only, **no team** | — | `README.md` | Rewrite: title, team (user supplies), install, dataset links, exact commands per experiment, Phase 4/D1, reproducibility |
| Word report | M7 | **partial**: `FEW_PartA_Phase3_report.docx`, **9 pages** | — | Sections: Summary, RQs, Setup, E0, E1, E2, E4, Gate A, Deviations, Limitations | **Missing:** title page, abstract, introduction, related work, dataset/graph-construction section, methodology split, Phase 4/D1, discussion, conclusion, references, appendices. Rebuild needed |
| PowerPoint | M8 | **partial**: 12 slides, Phase 3 only | — | `FEW_PartA_Phase3_slides.pptx` | Rebuild to the required slide list (team, architecture, state/action/reward, baselines incl. periodic retraining, D1) |
| AI / reuse statement | M9 | exists | — | `docs/AI_ASSISTANCE.md` | Condense into the README and a report appendix |
| Citations verified | M9 | partial | [v] items verified by search earlier; [k] items are not | `docs/research/RESEARCH_PIVOT_REPORT.md` §2 | Verify every [k] citation used in the report against arxiv.org (allowed host) |
| Team names/IDs | M6, M7, M8 | **missing** | — | — | **The user must supply these** |

**Bottom line of the audit.** The science is far ahead of the deliverables. Three things are missing that the assignment explicitly requires:
1. the periodic-retraining baseline;
2. a tabulated no-adaptation baseline (the data already exist);
3. report, slides and README in the required structure.

---

## 3. Contribution candidates

### Candidate A: an empirical study of continual GNN-PPO routing under controlled and natural shifts, with all assignment baselines

| Field | Content |
|---|---|
| **Gap** | GNN routing work (Almasan et al. 1910.07421; GDDR 2104.09919; TAGRL 2509.04973) evaluates one-shot topology generalisation. The closest continual graph RL work (CGMARL, 2610.10302) is multi-agent navigation, its shift types are not magnitude-matched, it has no demand shift, and in it the graph changes the reward. |
| **RQ** | How do no-adaptation, FT, replay CL (uniform, DFR) and periodic from-scratch retraining trade off performance, forgetting, adaptation speed and compute on S1/S2/S3/mixed/natural sequences? |
| **Hypotheses** | Already pre-registered and tested: H1 absorption; H2 forgetting differs by shift type (**not supported**, p = 0.074); E4 CL vs FT (**no significant difference** after Holm). New, to be fixed before running: periodic-retraining comparison criteria (§5). |
| **Evidence** | 225/225 Phase 3 runs; E1/E2/E4 analysis and figures. |
| **Missing** | Periodic retraining; no-adaptation row; overhead table. |
| **Experiments** | One new method, run on the existing sequences with paired seeds. |
| **15 h feasible?** | **Yes**, if the run is about 2–3 h on 4 cores (§6). |
| **Reviewer objections** | "Forgetting is tiny (0.017), so CL is barely needed." "Only 3 families." "No temporal GNN." "Replay methods ≈ FT." |
| **Strengths** | Covers M1–M4 directly; controlled shift magnitude; real data; honest null results. |
| **Limitations** | Small effects; the novelty is application-level, not methodological. |

### Candidate B: pre-registered keep-or-adapt decisions with topology-level risk control (D1)

| Field | Content |
|---|---|
| **Gap** | Retrain/keep decisions (Regol et al. 2505.14903; RAR 2611.02251) and harmful-shift detection (2110.06177) are supervised and do not calibrate at the *group/topology* level; conformal risk control (2208.02814) assumes exchangeability, which topologies break. |
| **RQ** | Can a zero-shot score with a topology-level calibrated threshold skip adaptation while controlling the miss rate on unseen topologies? |
| **Hypotheses** | H1 (validity), H4′ (topology > event level), H2 (hurdle coverage), H3 (regret). All frozen in `docs/proposal_v4_addendum_D1.md`. |
| **Evidence** | P4 calibration (10 topologies) and P5 test (8 topologies), recomputed independently. |
| **Missing** | Nothing executable. More topologies would be needed for power, and that is not feasible. |
| **15 h feasible?** | Yes; it only needs writing. |
| **Reviewer objections** | "n = 8 topologies; H4′ cannot reach p < 0.05 with 3 non-zero differences." "Validity holds on average only; 3 of 8 topologies are above ε." "Coverage 0.448 means it skips little." |
| **Strengths** | Pre-registered; frozen before test; full negative results; decision-relevant. |
| **Limitations** | Low power; average-risk guarantee only; a single simulator. |

### Candidate C: a negative result: learned pre-update predictors do not beat a cheap zero-shot check (FEW, Phase 4 + D1 H2/H3)

| Field | Content |
|---|---|
| **Gap** | Pre-update forgetting prediction exists in supervised CL (Hidekel & Raviv 2606.18024) and KL-based forgetting explanations exist (RL's Razor 2509.04259). Neither is tested for RL graph policies on unseen topologies. |
| **RQ** | Do internal-signal predictors (gradient, representation, probe) add value over zero-shot performance for keep/adapt/retrain decisions? |
| **Evidence** | Phase 4 Gate B failed (zero-shot ≥ FEW); D1 H2 failed (hurdle coverage 0.125 vs 0.448); H3 failed (D1 regret 0.0046 vs Part B 0.0040 at λ_c = 0). |
| **15 h feasible?** | Yes; writing only. |
| **Objections** | "Negative results from one simulator." "Label noise (ρ_rel 0.74–0.76) limits any predictor." |
| **Strengths** | Pre-registered; consistent across two independent test phases. |
| **Limitations** | Reliability ceiling; a single policy class. |

### Ranking

1. **A, as the backbone.** It is the only candidate that satisfies M3/M4, and it carries 50% of the rubric (formulation, implementation, design).
2. **B, as the main insight section.** It is pre-registered and held out, with a nuanced result; this is "Results and insight".
3. **C, as a supporting negative result**, folded into B's discussion.

The recommended contribution is **A + B in one report**. C is a paragraph and a table, not a separate claim.

---

## 4. Literature and novelty audit

All entries below have arXiv IDs or DOIs. **[v]** means verified by search in an earlier session. **[k]** means well known but **not yet re-verified**; each one gets checked on arxiv.org before it goes into the report (plan step A7).

| Work | Link | What it does | Relation to us |
|---|---|---|---|
| [v] Marzi et al., Continual Graph MARL (CGMARL / GRAFO / FROG), 2026 | arXiv 2610.10302 | Continual MARL over graph task sequences; TS/CS/GFS shift taxonomy; frozen graph encoder | **Closest competitor.** It rules out "first continual graph RL". We differ in: single-agent routing, fixed reward, a demand shift, magnitude-matched shifts, a periodic-retraining comparison, and keep/adapt decisions. |
| [v] Almasan et al., DRL + GNN routing | arXiv 1910.07421 | GNN + DRL routing that generalises to unseen topologies | Shows GNN + RL routing is **not novel** (do not claim it). |
| [v] GDDR | arXiv 2104.09919 | GNN DRL routing | Same. |
| [v] TAGRL | arXiv 2509.04973 | Topology-aware GNN RL routing | Same; one-shot generalisation. |
| [v] MARL routing generalisability | arXiv 2402.05027 | Generalisation of routing MARL | Not continual. |
| [k] RouteNet | arXiv 1901.08113 | GNN performance model for networks | Background. |
| [v] Park et al., continual learning for forwarding in mobile wireless networks | arXiv 2509.23913 | CL fine-tuning of DRL forwarding | **Close application neighbour.** The fine-tune trigger is manual; no periodic-retraining comparison found in the parts read. |
| [v] Regol et al., When to retrain a ML model (ICML 2025) | arXiv 2505.14903 | Cost-aware retraining decisions | Close to D1; supervised. |
| [v] Retrain, Alert, or Rollback? | arXiv 2611.02251 | Multi-action drift response | Same action set; not RL. |
| [v] Podkopaev & Ramdas, harmful shift detection (ICLR 2022) | arXiv 2110.06177 | Alarms only on harmful shifts | Conceptual twin of keep/adapt. |
| [k] Angelopoulos et al., Conformal Risk Control | arXiv 2208.02814 | Distribution-free control of a monotone risk | The tool D1 uses. |
| ~~arXiv 2603.21172~~ | — | **Removed (correction).** Its real topic is selective prediction for LLMs, not threshold validity under shift; see `VERIFIED_REFERENCES.md` | Not cited |
| [v] Shenfeld et al., RL's Razor | arXiv 2509.04259 | Forgetting ∝ KL on the new task | Background for forgetting. |
| [v] Hidekel & Raviv, Catastrophic forgetting is low-rank (ICML 2026 workshop) | arXiv 2606.18024 | Pre-update NTK forgetting prediction | Precedent for C. |
| [v] Lee, Goldt, Saxe, CL in teacher-student (ICML 2021) | arXiv 2107.04384 | Task similarity vs forgetting | Background for H2 (shift type). |
| [v] Kerschke et al., Automated algorithm selection | doi 10.1162/evco_a_00242 | Per-instance selection | Keep/adapt **is** algorithm selection; acknowledge it. |
| [k] Schulman et al., PPO | arXiv 1707.06347 | PPO | Method citation. |
| [k] Hamilton et al., GraphSAGE | arXiv 1706.02216 | Inductive GNN | Method citation. |
| [k] Rolnick et al., Experience replay for continual learning (CLEAR) | arXiv 1811.11682 | Replay in continual RL | CL baseline citation. |
| [k] Kirkpatrick et al., EWC | doi 10.1073/pnas.1611835114 | Regularisation CL | Related work (not implemented). |
| [k] Khetarpal et al., Towards continual RL: a review | arXiv 2012.13490 | Continual RL survey | Related work. |
| [k] Agarwal et al., statistical precipice | arXiv 2108.13264 | RL evaluation statistics | Bootstrap CIs. |
| [k] Dohare et al., loss of plasticity (Nature 2024) | doi 10.1038/s41586-024-07711-7 | Plasticity loss | Discussion. |

**Novelty statement that survives review.** We do not claim a new architecture or a new CL algorithm (DFR is a replay variant). The contribution is:
- an empirical, shift-type-controlled study of continual GNN-PPO routing on real topologies and traffic, against no-adaptation, no-memory, replay and periodic-retraining baselines; and
- a pre-registered, held-out-topology test of a risk-controlled keep-or-adapt rule, with its negative and partial results.

---

## 5. Primary research question

**RQ (primary).** For a GraphSAGE-PPO packet-routing policy exposed to a sequence of topology, link-attribute and demand shifts on real networks, how do replay-based continual learning, fine-tuning without memory, no adaptation and periodic from-scratch retraining compare in average performance over time, forgetting, adaptation speed, and memory/compute cost?

**RQ (secondary, pre-registered, already tested).** Can a zero-shot score, with a threshold calibrated at topology level, decide when to skip adaptation while keeping the missed-benefit rate ≤ ε on unseen topologies?

| Element | Definition |
|---|---|
| Independent variable | Method ∈ {frozen, FT, uniform replay, DFR, periodic retraining (PR)}; shift type (S1/S2/S3/MIX/NAT) as a stratifier. |
| Dependent variables | Final ACC (mean P_norm over all regimes after the last stage); average-over-time ACC; mean forgetting; adaptation steps; env steps; wall seconds; stored scenarios. |
| Unit of analysis | A run = (sequence, family, seed); paired across methods by common random numbers. D1: a topology. |
| Statistics | Paired differences with a bootstrap 95% CI over runs (2,000 resamples); Holm across the method contrasts; the same machinery as E4. |
| **Support** (to be frozen before the PR run) | "CL matches periodic retraining at lower compute" holds if, for the best replay method, the 95% CI of (ACC_replay − ACC_PR) has a lower bound > −0.02 **and** replay uses fewer env steps. |
| **Falsification** | If the CI upper bound < −0.02, PR is reliably better and the CL claim is rejected. Any CI that crosses −0.02 is reported as inconclusive. |
| Margin justification | 0.02 P_norm is about the Phase 3 forgetting scale (FT mean 0.017). It must be fixed in writing **before** the run. If you prefer another margin, choose it now, not after the run. |

**Titles**

1. *Fine-Tune, Replay, or Retrain? Continual GNN-PPO Routing under Controlled Topology, Capacity and Demand Shifts*
2. *Continual Graph Reinforcement Learning for Evolving Networks: Shift-Controlled Baselines and a Pre-registered Keep-or-Adapt Test*
3. *When Do GNN Routing Policies Need to Adapt? Continual-Learning Baselines and Negative Results on Predicting Adaptation Benefit*

---

## 6. Experimental gap analysis

| Item | Status | Class | Action |
|---|---|---|---|
| No-adaptation baseline | Data exist (A[:, stage 0]); not tabulated | **Critical** (cheap) | Add to the analysis: no new run |
| Periodic retraining | **Absent** | **Critical** | New method + run (below) |
| No-memory CL baseline (FT) | Done | — | — |
| CL baseline (uniform replay) | Done | — | — |
| Proposed method (DFR) | Done; ≈ uniform | — | Report it honestly as not better |
| Average reward over time | Computable now | Important | Add to the analysis |
| Forgetting | Done | — | — |
| Adaptation speed | Done | — | — |
| Post-change performance | Done (zero-shot / learned) | — | — |
| Memory and compute overhead | Partly (wall s, budget) | Important | Table: env steps, wall s, stored scenarios, parameters |
| Unseen topologies | Done (D1 P5, 8 topologies) | — | — |
| Ablations | Phase 2 (MLP vs GNN, F-dist), replay share/budget? | Optional | Use the existing Phase 2 ablations; no new ones |
| Regularisation / parameter-isolation CL (EWC etc.) | Absent | Optional | **Do not attempt**; state as a limitation |
| Temporal GNN | Absent | Optional | Do not attempt; justify |
| More test topologies for D1 power | — | **Impossible** in 15 h (P5 took 8.1 h) | Limitation |

### Periodic-retraining design: minimal, to be approved

- **Method `pr`.** At stages 2 and 4 (period P = 2), re-initialise the network. Train from scratch for **300,000 steps**, the same budget as the stage-0 base policy, on a balanced mixture of all regimes seen so far (an unlimited memory of past scenarios). Between retrains the policy is deployed without updates.
- **Scope.** The 12 controlled sequences (Q-S1/S2/S3/MIX × abilene/geant/germany50), **seeds 0–2**. That is 36 runs, paired with the existing FT, uniform and DFR runs (same scenario seeds and test instances).
- **Cost estimate.** 36 × 2 retrains × about 300–400 s ≈ 6–8 core-hours, so **about 2 h on this container's 4 cores**, plus about 1.5 h to implement, test and smoke-test.
- **Optional, if time allows.** The 3 natural sequences (9 runs, about 0.5 h).
- **Alternatives.** P = 1 (retrain at every stage) is about 2.5× the cost (about 5 h). A budget-matched variant (40,960 steps from scratch) is cheap but is a strawman; I do not recommend it as primary.
- **Risk.** Joint training needs the existing replay-mixing code path, which I have **not** yet read in detail. If that path cannot express a balanced mixture, the fallback is per-stage sampling of a regime uniformly among those seen, which also has to be decided before running.

### Interpreting D1 P4/P5 accurately (ε = 0.20 is primary)

| Hypothesis | Correct wording | Do not write |
|---|---|---|
| **H1 validity** | **Not refuted.** The bootstrap 5th percentile of the mean miss rate is 0.077 ≤ ε. The point mean is 0.185 with a bootstrap range [0.077, 0.300]; P(mean ≤ ε) = 0.62; **3 of 8 topologies exceed ε** (Shentel 0.60, Darkstrand 0.286, Funet 0.286). | "risk is controlled", "guaranteed", "demonstrated validity" |
| **H4′** (topology > event level) | **Not supported**: p = 0.125 (Holm 0.25). The direction favours topology level on all 3 non-zero differences. With 8 topologies and 5 zero differences, 0.125 is the **smallest achievable p**, so the test was underpowered by design. | "topology-level calibration is better" |
| **H2** (hurdle coverage) | **Fails**: 0.125 vs 0.448. | — |
| **H3** (regret vs Part B ridge) | **Fails at every λ_c.** | — |
| **ε = 0.10 (secondary)** | The topology-level threshold collapses (τ = 0.005, coverage 0.026), so validity holds **trivially**. Event level breaks ε on 5 of 8. The direction holds on 6 of 6 non-zero differences (unadjusted p = 0.031; **descriptive only**). | Any confirmatory claim |
| **Practical reading** | Coverage 0.448 means the rule skips adaptation on about 45% of events, at an average missed-benefit rate near ε. That is useful but fragile at the per-topology level. | — |

---

## 7. Hour-by-hour plan (15 h)

**Rules for the plan:**
- The frozen D1 protocol and its numbers are untouched.
- Nothing is tuned on test data.
- The PR criteria (§5) are written down, as a dated note in the log, before the PR run starts.

| Hours | Group | Action | Output | Inputs | Type | Depends on | Stop condition |
|---|---|---|---|---|---|---|---|
| 0.0–0.3 | A | **You:** approve the PR design and the margin; send team names and IDs | Decision | This file | Decision | — | Answer received |
| 0.3–0.5 | A | Log the pre-specified PR criteria (IMPLEMENTATION_LOG, a dated entry) | Log entry | §5 | Doc | 0.0 | Committed before any PR code runs |
| 0.5–2.0 | A | Implement `pr` in `run_sequence`, add tests, smoke-test (tiny budget, 1 sequence) | Code + pytest pass + smoke folder | runner.py, memory.py | Code | 0.3 | Tests pass; smoke A.csv is well formed |
| 2.0–4.5 | A | **Run PR** (36 runs, 4 workers, resumable) in the background | `results/continual/<id>_pr` | Phase 3 pretrained/seeds | Compute | 2.0 | All 36 done or a 3 h hard cap (then report only what finished) |
| 2.0–3.0 | A | (in parallel) Rewrite the README: title, team, install, dataset links, exact commands per phase, reproducibility table, AI statement | README.md | Logs, configs | Doc | team IDs | Every command checked against the scripts |
| 3.0–4.0 | A | (in parallel) Verify every [k] citation on arxiv.org / doi | Verified reference list | §4 | Lit | — | Every reference resolves; unresolved ones are dropped |
| 4.0–4.5 | B | (in parallel) Add frozen-baseline, average-over-time and overhead columns to the analysis | Updated analysis script + CSV | Existing A.csv | Code | — | Numbers reproduce the audit values |
| 4.5–6.0 | B | PR analysis: paired CIs vs FT, uniform and DFR, the support/falsification decision, an ACC-vs-compute figure | `results/analysis_final/<id>` | PR run | Analysis | 2.0–4.5 | Decision stated as supported / rejected / inconclusive |
| 6.0–10.0 | A | Build the Word report (8–15 pages, all required sections) from the build scripts | `docs/report/<final>.docx` | Everything above | Doc | 4.5–6.0 | Page count 8–15 checked by PDF render; every number traced to a file |
| 10.0–12.0 | A | Build slides (10–12) | `.pptx` | Report | Doc | 6.0–10.0 | Rendered and checked visually |
| 12.0–13.0 | A | Number audit: a script compares every report/slide number with the CSV/JSON | Check log | Report, results | QA | 10–12 | Zero mismatches |
| 13.0–14.0 | A | Reproducibility pass: fresh-venv install + smoke commands from the README | Log | README | QA | 12–13 | The smoke commands run |
| 14.0–15.0 | — | Buffer, final ZIP, commit | Submission ZIP | All | Pack | — | Done |
| (not done) | C | EWC / parameter isolation, temporal GNN, more D1 topologies, P = 1 PR | Future-work section | — | — | — | Listed only |

**If the PR run fails or overruns:**
- Report the runs that finished, and say so explicitly.
- If none finished, report PR as "implemented but not executed" and say so plainly. That is still a compliance gap, but an honest one.

---

## 8. Paper blueprint (report sections)

| Section | Source files | Missing | Safe claims | Claims to avoid |
|---|---|---|---|---|
| Title page | — | Team names / IDs | — | — |
| Abstract | Written **last** | PR result | Placeholders below | Any number before verification |
| 1 Introduction | proposal_v3 §1, addendum D1 | — | Networks change; GNN-RL routing is well studied for one-shot generalisation; continual behaviour and the keep/adapt decision are less studied **in routing** | "first continual graph RL" (CGMARL); "novel GNN + PPO" |
| 2 Related work | §4 here | Verified refs | Positioning table | Unverified citations |
| 3 Data and graph construction | Phase 1 log, manifests, `configs/d1/topologies.json` | Dataset links | SNDlib / Zoo / SNAP AS-733; how graphs and traffic matrices are built; S1/S2/S3 generators; magnitude M | — |
| 4 Methodology | Phase 2/3 logs | — | MDP (state = 2-hop subgraph with features, action = masked next hop, reward); GraphSAGE + PPO; FT, uniform, DFR, PR; D1 rule | Calling DFR a contribution if it does not beat uniform |
| 5 Experimental setup | configs, seeds | PR config | Sequences, budgets, seeds, CRN, statistics, hardware | — |
| 6 Results | E1/E2/E4 CSVs, PR analysis, D1 results.json | PR numbers | Forgetting is small (FT 0.017); CL methods do not differ significantly from FT; frozen 0.785 vs adapted ~0.86–0.87; D1 table as in §6 | "replay reduces forgetting significantly" (it is not significant after Holm); "risk is controlled" |
| 7 Discussion and limitations | — | — | Absorption explains the small CL gains; low power for D1; one simulator; 3 families for CL | Generalising beyond the tested topologies |
| 8 Conclusion | — | — | — | — |
| References | §4 | Verification | — | — |
| Appendices | Deviations, hyperparameters, AI statement | — | — | — |

**Abstract draft** (placeholders in [brackets] are filled only from the verified analysis):

> We study continual graph reinforcement learning for packet routing when the network changes. A GraphSAGE policy trained with PPO faces sequences of controlled topology, link-attribute and demand shifts, plus natural traffic and AS-graph evolution, on real topologies (SNDlib, Topology Zoo, SNAP AS-733). We compare no adaptation, fine-tuning without memory, uniform and forgetting-aware replay, and periodic retraining from scratch. Adaptation raises final performance from 0.785 to [0.86–0.87] (P_norm). Forgetting under fine-tuning is small ([0.017]), and replay methods do not differ significantly from fine-tuning. Periodic retraining [result] at [X×] the compute. In a pre-registered held-out test on 8 unseen topologies, a zero-shot keep-or-adapt rule with topology-level calibration skipped adaptation on [45%] of events, with a mean missed-benefit rate of [0.185] against a target of 0.20. Validity was not refuted on average, but 3 of 8 topologies exceeded the target, and the predicted advantage over event-level calibration was not supported (p = 0.125). Learned predictors did not beat the zero-shot check.

---

## 9. Reviewer simulation

**R1: continual learning / RL**
- (a) "Forgetting is about 0.017. Is this even a continual-learning problem?" *Fix:* report it as a finding (absorption), with the frozen baseline showing that adaptation **is** needed (0.785 → 0.86), but that retention is cheap.
- (b) "No periodic-retraining or joint-training reference." *Fix:* PR (Critical).
- (c) "Only replay; no regularisation or parameter isolation." *Fix:* a limitation, and cite EWC/CLEAR.
- (d) "PPO with 3–5 seeds." *Fix:* bootstrap CIs and paired CRN (already in place); report effect sizes.

**R2: graph ML / networking**
- (a) "GNN + DRL routing is not new." *Fix:* do not claim it; cite Almasan and GDDR.
- (b) "Packet-level simulator fidelity?" *Fix:* E0 validation against queueing references (exists); state the limits.
- (c) "Why no temporal GNN?" *Fix:* the state is a per-decision snapshot, and time is handled by continual updates; listed in future work.
- (d) "Only 3 families for CL." *Fix:* D1 adds 18 unseen Zoo topologies (10 calibration, 8 test), only for the decision study.

**R3: statistics**
- (a) "D1 n = 8; H4′ cannot reach significance." *Fix:* state the minimum achievable p; no claim.
- (b) "H1 'holds' with 3 of 8 above ε." *Fix:* use the exact wording from §6 and report the per-topology table.
- (c) "Was the PR margin chosen after seeing results?" *Fix:* log the criteria before the run, with a commit hash.
- (d) "Multiple comparisons." *Fix:* Holm, as already done.

**Ranked fixes**
1. The PR baseline.
2. The frozen baseline table.
3. Report restructure, with the exact D1 wording.
4. Overhead table.
5. Verified citations.
6. The limitations section (CL families, D1 power, simulator).

---

## 10. Final decision

| Item | Decision |
|---|---|
| Contribution | A + B: a shift-controlled empirical study of continual GNN-PPO routing with all required baselines, plus a pre-registered held-out keep-or-adapt test with honest partial and negative results |
| Primary RQ | §5 |
| Title | Title 1 (fall back to Title 2 if PR is not executed) |
| Remaining experiments | **Only** periodic retraining (36 runs; 9 more optional); no-adaptation and overhead are analysis-only |
| Must do | PR; frozen-baseline table; README; report rebuild (8–15 pages); slides (10–12); citation verification; number audit |
| Do NOT attempt | EWC / other CL algorithms; temporal GNN; more D1 topologies; any re-analysis of D1 test data with new thresholds; Mamba; tuning anything on test |
| Biggest scientific risk | PR beats every CL method on ACC, making CL valuable only for compute. That is acceptable **if reported honestly**. A second risk: forgetting is so small that method differences stay within noise |
| Biggest compliance risk | Missing PR baseline and out-of-date report/slides (required sections, team, page count) |

**Checklist**
- [ ] Team names/IDs supplied
- [ ] PR criteria logged before the run
- [ ] PR implemented, tested, smoke-tested
- [ ] PR run complete (or partial, reported as such)
- [ ] Frozen, average-over-time and overhead columns
- [ ] README complete (title, team, install, dataset links, commands, reproducibility, AI statement)
- [ ] Citations verified
- [ ] Report 8–15 pages with all sections
- [ ] Slides 8–12 with all required content
- [ ] Number audit passed
- [ ] Final commit + ZIP
