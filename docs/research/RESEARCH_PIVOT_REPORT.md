# Research Pivot Report: FEW / Phase 4 outcome and the next contribution

*Date: 2026-12-18. Scope: audit plus literature and direction analysis only. The repository and all result files were **not** modified during this investigation, no Phase 5 work was started, and no new experiments were run. The only computations were summary statistics on labels parsed from the Kaggle logs you sent.*

---

## 0. Executive summary

1. **What the project has actually shown.**
   - **Phase 3:** fine-tuning on network shifts produces small but real forgetting (FT forgetting 0.017, 95% CI [0.008, 0.028]). Topology shift (S1) is the largest at 0.055. The effect of shift type is borderline (Friedman p = 0.074), and no E4 contrast survives Holm.
   - **Phase 4:** the pre-update predictor (FEW) **does not** beat the cheap baselines. Pre-registered H4 is **not met** for either label:
     - y_G: FEW ρ = 0.271, below the threshold of 0.6 and below the zero-shot baseline's 0.356.
     - y_F: FEW ρ = 0.187, below the threshold of 0.429 and below the M_only baseline's 0.371.
   - H5 (FEW features add value over a nested baseline) is not supported for the main label y_G. The one significant gain is retrain y_F over descriptors.
   - Per the proposal, Gate B therefore means Part B is reported as a **negative result**. This report does not change that.
2. **Why it failed. These are my diagnoses from the labels, not yet confirmatory.**
   - **(a) The adaptation-gain label is zero-inflated.** About 72–74% of events have |y_G| < 0.005 and the median is exactly 0, so a rank-correlation target is dominated by ties.
   - **(b) y_F at history h = 1 is essentially noise.** No event exceeds 0.01, and split-seed reliability is 0.135.
   - **(c) The same shift gives a very different adaptation benefit depending on the policy's history.** Spearman of adapt y_G across histories is only 0.13–0.35.
   - **(d) Zero-shot performance already contains most of the predictable signal.** This is the "cheap zero-shot check is enough" outcome that the proposal's own risk table anticipated.
3. **Your lead ("predict, before adapting, whether adaptation will help on an unseen topology: zero-shot / adapt / abstain") is not new relative to this project.** It is essentially Part B's triage rule, and the data already says it is weak *when framed as regression and ranking*. It is also close to several active 2025–2026 lines:
   - TTA "helps / harms / inactive";
   - "when to retrain";
   - harmful-shift detection;
   - selective prediction, conformal risk control and learning to defer.

   **As a bare question it is not a publishable pivot.**
4. **Recommended direction (Section 7). D1: "Certified keep-or-adapt decisions for GNN routing policies under topology shift."**
   - **What it is:** replace "predict the size of the gain" with a *decision* that has a **distribution-free, topology-level guarantee on the regret of not adapting**. It is built from a hurdle (zero-inflated) model of adaptation benefit and evaluated by regret against the oracle action, not by Spearman.
   - **Reuse:** about 75–80% of the existing code.
   - **Honest novelty: moderate.** The components exist. The contribution is the combination needed for one specific, hard setting: grouped, non-exchangeable topologies; RL policies whose outcome labels are noisy; and a cost-asymmetric three-action decision.
   - **Confirmation needs fresh data:** new seeds and new held-out topologies. The 1,380 existing labels can only be used for exploration and design.
5. **Runner-ups:**
   - **D3** asks *why the same shift helps one policy and not another* (history-conditioned plasticity / interference). It is scientifically the most novel, but riskier.
   - **D4** is a measurement and benchmark paper on outcome labels for RL adaptation. It is the safest to publish, but it is mostly an experimental contribution.

---

## 1. Project audit (Section A)

### 1.1 Implemented vs only proposed

| Component | Status | Evidence |
|---|---|---|
| Packet-level routing simulator + Gymnasium env, Dijkstra baselines | **Implemented and validated** | Phase 0/1 (E0), tests |
| Datasets: Abilene, GÉANT, Germany50 (SNDlib) | **Implemented** | manifests; Topology Zoo held-out set **deferred** (not used yet) |
| Shift generators: S1 topology, S2 attributes, S3 demand; regime spec | **Implemented** | Phase 2 |
| GraphSAGE-PPO (CleanRL style), F-dist variant, neighbour-MLP, imitation baseline | **Implemented** | Phase 2 |
| Continual runner: FT, uniform replay, DFR; E1 absorption, E2/E4 | **Implemented and run** | Phase 3, commit 192f1d0 |
| Event framework: histories h ∈ {1,3,5}, 115 events, actions adapt/retrain, labels y_G, y_F, c | **Implemented and run** (Kaggle, 2 sessions, 1,380 per-seed labels) | commit ef39cb7 onward; `results/fews_events/20261217T230931Z_seed0` (in your ZIP only) |
| Pre-update features: descriptors, behaviour, representation (CKA, Mahalanobis), gradient interference, value, probe tier | **Implemented and run** | same |
| Predictors (ridge, LGBM), baselines, protocols loto / lotype / temporal / history, Gate B, SHAP, triage decisions | **Implemented and run** | `results/fews_e5/20261218T164810Z_seed0` (in your ZIP only) |
| Calibration / ECE of the triage, full H5 table, reliability on all 115 events | **Computed on Kaggle but not reviewed by me** | `phase4_results.zip` not yet received |
| Phase 5 (deployment-style triage experiments, held-out Topology Zoo) | **Only proposed** | — |
| Mamba direction | **Not agreed, not implemented** | — |

### 1.2 Hypotheses and gates: outcomes as pre-registered

| Item | Criterion | Outcome | Status |
|---|---|---|---|
| Gate A (Phase 3) | Forgetting is shift-dependent and substantial | Forgetting is small; shift effect borderline (p = 0.074); E4 n.s. after Holm | **Pivot indicated**; you chose to continue (recorded) |
| H4, y_G | FEW ρ ≥ ρ* = min(0.6, 0.75·√rel), where rel is label reliability (here rel 0.850, ceiling 0.922 → ρ* = 0.6) | FEW 0.271 [0.160, 0.375]; the best baseline (zero-shot) reaches 0.356 | **Not met** |
| H4, y_F | ρ ≥ ρ* (rel 0.328, ceiling 0.573 → ρ* = 0.429) | FEW 0.187 [0.094, 0.275]; M_only 0.371 | **Not met** |
| H5 | FEW features add over a nested baseline | y_G: zero_shot+grad+rep vs zero_shot −0.012 (p_holm = 1). Only retrain y_F few_zero_update vs descriptors +0.355 (p_holm = 0.01) | **Mostly rejected** |
| H6 | Triage within 2 points of the oracle | Oracle-action accuracy at λ_c = 0: zero_shot ridge 0.609 vs mean 0.435. At λ_c = 0.1 both ≈ 0.85–0.90 because "keep" dominates | **Not assessable as a FEW success.** The cheap baseline carries it. |
| Gate B | H4 not met → Part B written as a negative result | — | **Triggered** |

**These outcomes stand.** Nothing below re-labels them as positive.

### 1.3 Label audit (my exploratory analysis of the 1,380 log-parsed labels)

**Caveats:**
- The labels were parsed from the printed logs and rounded to 3 decimals.
- The authoritative CSVs are in `phase4_results.zip`, which has not been received yet.

| Finding | Number | Consequence |
|---|---|---|
| y_G is zero-inflated | 72% (adapt h1), 74% (h3), 73% (h5), 63% (retrain) of events have \|y_G\| < 0.005; the median is 0; 44% of adapt-h1 per-seed values are exactly 0 | Spearman on y_G is mostly ranking ties and noise. The natural target is a **hurdle**: P(benefit) × E[benefit given benefit]. |
| Adaptation helps materially only in a minority of events | y_G > 0.01 for 13% / 17% / 14% of events (h1/h3/h5); retrain 27%. Mean positive part ≈ 0.011–0.013 (adapt), 0.030 (retrain) | "Keep zero-shot" is the right default most of the time. The value of a predictor lies in **finding the minority** of events where adapting is worth it. |
| y_G reliability is decent | Split-seed ρ 0.55–0.73; within-cell seed sd 0.0045 vs between-cell sd 0.052 | The y_G failure is **not** just noisy labels. |
| y_F at h1 is noise | 0% of events > 0.01; split-seed ρ 0.135 | Any y_F analysis at h1 should be dropped (this matches your open option (c)). |
| y_F grows with history | Share of events with y_F > 0.01: 0% (h1), 31% (h3), 64% (h5) | Forgetting is a *history* phenomenon, consistent with Phase 3. |
| The benefit depends on the policy's history | Spearman of adapt y_G across histories: h1–h3 0.128, h1–h5 0.346, h3–h5 0.215 | The same (topology, shift) gives a different benefit to different policies. This is the basis of D3. |
| Retrain dominates adapt when the gain is large | Retrain better by > 0.02 in 17% of events; adapt better by > 0.02 in 1%; Spearman(adapt, retrain gain) = 0.674 | The action set is effectively ordered: keep < adapt < retrain. |
| Family heterogeneity | Share of events with adapt y_G > 0.02: germany50 0.14–0.20, geant 0.05–0.15, abilene 0.025–0.075 | Topology-level grouping matters. Exchangeability across topologies cannot be assumed. |

### 1.4 Deviations and validity threats already on record

- **Library-version deviation.** Kaggle used torch 2.11 while Phase 3 used 2.15. Re-trained h3/h5 histories differ from Phase 3 by up to 0.05. The Phase 4 dataset is internally consistent, but Phase 3 and Phase 4 numbers must not be mixed in a single test.
- **Only 3 topology families.**
  - LOTO with 3 folds gives a very coarse estimate of cross-topology generalisation.
  - Every confidence interval above is over events, not over topologies; the topology-level effective n is 3.
  - **This is the single largest validity threat to any cross-topology claim, old or new.** The deferred Topology Zoo held-out set is needed.
- **Three seeds**, CPU only.

### 1.5 Engineering vs experimental vs methodological contribution: what exists today

- **Engineering (real, substantial, but not a research contribution by itself):**
  - simulator, shift library, continual-RL runner;
  - event and label pipeline with resumable Kaggle execution.
- **Experimental (publishable as evidence):**
  - Phase 3 measurement of forgetting under network shifts;
  - Phase 4 negative result showing that pre-update internal signals do not beat a zero-shot check;
  - the label-structure findings in §1.3.
- **Methodological:** none yet. FEW's predictor is a standard supervised meta-model over standard features: CKA, Mahalanobis, gradient cosine, and so on. Its difficulty to build does not make it novel.

---

## 2. Literature review (Section B)

**Verification status:**
- **[v]** = verified by search in this investigation.
- **[k]** = well-known paper cited from my own knowledge. The ID should be double-checked before citing.
- **[p]** = cited in your proposal; I could not verify it this session.

### 2.1 When does adaptation help? (closest to your lead)

| Paper | Contribution | Relation / gap |
|---|---|---|
| [v] Majumdar & Saha, *When Test-Time Adaptation Helps, Harms, or Becomes Inactive: A Condition-Level Study on CIFAR-10-C*, arXiv [2608.22233](https://arxiv.org/abs/2608.22233) (2026) | Characterises the help / harm / inactive regimes of TTA by corruption condition | **Direct overlap with "when is adaptation worth it".** It is supervised vision with label-free TTA and the shift drives the outcome. In our data the *policy history* drives much of it (§1.3), which is a difference worth testing. |
| [v] *When is Test-Time Adaptation Identifiable From Unlabeled Evidence?*, arXiv [2609.11235](https://arxiv.org/abs/2609.11235) (2026) | Identifiability of the adapt/no-adapt decision from unlabeled evidence (I could not read the full abstract) | Theory overlap with any "decide before adapting" claim. **Must be read in full before claiming novelty.** |
| [v] Zhao et al., *On Pitfalls of Test-Time Adaptation*, ICML 2023, arXiv [2306.03536](https://arxiv.org/abs/2306.03536) | Shows TTA often harms; model selection for TTA is unreliable | Motivates abstention. Supervised only. |
| [v] *On the Learnability of TTA: A Recovery Complexity Perspective*, ICML 2026, arXiv [2605.28057](https://arxiv.org/abs/2605.28057) | Learnability theory for TTA | Theory; not RL. |
| [v] *Monitoring Risks in Test-Time Adaptation*, arXiv [2507.08721](https://arxiv.org/abs/2507.08721) | Sequential risk monitoring during TTA | Close to a "certified" decision. It monitors *during* adaptation, not before. |
| [v] *When Does TTA Help Precipitation Nowcasting?* (NeurIPS 2026); [v] *The Illusion of Progress? TTA for VLMs*, arXiv [2506.24000](https://arxiv.org/abs/2506.24000); [v] Tempora, arXiv [2602.06136](https://arxiv.org/abs/2602.06136); [v] TTA for non-stationary time series, arXiv [2602.00073](https://arxiv.org/abs/2602.00073) | Domain studies showing TTA helps only conditionally | Show that "when does adaptation help" is crowded as an *empirical* question. |
| [v] TTT++ (NeurIPS 2021) | When self-supervised TTT helps | Early "when it helps" analysis. |

### 2.2 When to retrain, alert or roll back (decision-theoretic)

| Paper | Contribution | Gap |
|---|---|---|
| [v] Regol et al., *When to retrain a machine learning model*, ICML 2025, arXiv [2505.14903](https://arxiv.org/abs/2505.14903) | Uncertainty-aware forecasting of performance to choose when to retrain under cost | **Very close to keep/retrain triage.** Supervised, temporal, single model. |
| [v] *Retrain, Alert, or Rollback?*, arXiv [2611.02251](https://arxiv.org/abs/2611.02251) (2026) | Multi-action response to drift | **Same action-set idea.** Not RL; not topology-level generalisation. |
| [v] Mahadevan & Mathioudakis, CARA, arXiv [2310.04216](https://arxiv.org/abs/2310.04216) | Cost-aware retraining | Cost-aware; tabular. |
| [v] Empirical retraining policies study, arXiv [2608.19488](https://arxiv.org/abs/2608.19488); [v] cost-sensitive Bayesian retraining, arXiv [2604.06438](https://arxiv.org/abs/2604.06438); [v] MLOps retraining, arXiv [2512.11541](https://arxiv.org/abs/2512.11541); [k] Žliobaitė et al. 2015 (retraining ROI) | Retraining policy design | Same family. |

### 2.3 Harmful-shift detection and OOD performance prediction

| Paper | Contribution | Gap |
|---|---|---|
| [v] Podkopaev & Ramdas, *Tracking the risk of a deployed model and detecting harmful distribution shifts*, ICLR 2022, arXiv [2110.06177](https://arxiv.org/abs/2110.06177) | Alarms only for shifts that *hurt*, with a controlled false-alarm rate | **Conceptual twin of "is this shift worth acting on".** Needs labels; supervised. |
| [v] *Sequential Harmful Shift Detection Without Labels*, arXiv [2412.12910](https://arxiv.org/abs/2412.12910) | Label-free version using an error proxy | Our zero-shot P_norm is a proxy of this kind. |
| [k] Rabanser et al., *Failing Loudly*, arXiv 1810.11953 | Shift-detection benchmark | Detects shift, not harm or benefit. |
| [v] Garg et al., ATC, ICLR 2022, arXiv [2201.04234](https://arxiv.org/abs/2201.04234); [v] Baek et al., Agreement-on-the-Line, arXiv [2206.13089](https://arxiv.org/abs/2206.13089) | Predict OOD accuracy without labels | Predict *performance*, not *gain from adapting*. |

### 2.4 Selective prediction, conformal risk control, learning to defer

| Paper | Contribution | Gap / overlap |
|---|---|---|
| [k] Geifman & El-Yaniv, *Selective classification for DNNs*, arXiv 1705.08500 | Risk–coverage guarantees | Single predictor, i.i.d. |
| [k] Angelopoulos et al., *Conformal Risk Control*, arXiv 2208.02814; [k] *Learn then Test*, arXiv 2110.01052 | Distribution-free control of a monotone loss / multiple risks | **The tool D1 would use.** Requires exchangeability; our topologies violate it. |
| [v] Selective Conformal Risk Control, arXiv [2512.12844](https://arxiv.org/abs/2512.12844); [v] SCoRE, arXiv [2603.24704](https://arxiv.org/abs/2603.24704) | Selection with risk control | Closest methodological overlap for an abstaining triage. |
| [v] arXiv [2603.21172](https://arxiv.org/abs/2603.21172) | Calibrated thresholds lose validity under shift | **The exact difficulty in our setting.** Motivates group-level (topology) calibration. |
| [k] Madras et al., arXiv 1711.06664; [k] Mozannar & Sontag, arXiv 2006.01862; [v] L2D cost benchmark, arXiv [2607.27143](https://arxiv.org/abs/2607.27143) | Learning to defer | "Abstain" in your lead = defer to an expensive option (retrain or a human). L2D is supervised classification. |

### 2.5 Transferability estimation and algorithm selection

- [v] LEEP, arXiv [2002.12462](https://arxiv.org/abs/2002.12462); [v] LogME / encoder selection, arXiv [2210.11255](https://arxiv.org/abs/2210.11255); [v] "Newer is not always better", arXiv [2110.06893](https://arxiv.org/abs/2110.06893); [v] transferability benchmark, arXiv [2504.20121](https://arxiv.org/abs/2504.20121).
  - **Gap:** none found for RL policies or graph policies. These estimators assume a labelled target task with a classification head.
- [v] Kerschke, Hoos et al., *Automated Algorithm Selection: Survey and Perspectives*, Evolutionary Computation 27(1), 2019, doi [10.1162/evco_a_00242](https://doi.org/10.1162/evco_a_00242).
  - Our keep/adapt/retrain triage **is per-instance algorithm selection**. A reviewer will say so, and the framing should acknowledge it.

### 2.6 Forgetting, interference and plasticity theory

- [v] Shenfeld, Pari, Agrawal, *RL's Razor*, ICLR 2026, arXiv [2509.04259](https://arxiv.org/abs/2509.04259).
  - Forgetting scales with the KL moved on the new task. Our probe tier's KL feature is a direct application.
  - It is **not** a novelty source.
- [v] Lee, Goldt, Saxe, *Continual learning in the teacher-student setup: impact of task similarity*, ICML 2021, arXiv [2107.04384](https://arxiv.org/abs/2107.04384).
  - Intermediate task similarity gives maximal forgetting.
  - This is a theory to test against our history dependence (D3).
- [p] Hidekel & Raviv, NTK-based forgetting predictor (arXiv 2606.18024 per the proposal). **Not verifiable this session.**
- [k] Loss of plasticity: Dohare et al., Nature 2024, doi 10.1038/s41586-024-07711-7; [k] Lyle et al., arXiv 2303.01486; [k] Nikishin et al. (primacy bias), arXiv 2205.07802.
  - Plasticity decays with training history, which is a candidate mechanism for "the same shift helps h1 but not h5".
- [v] *Continual RL Is an Integration Problem*, arXiv [2610.41809](https://arxiv.org/abs/2610.41809).

### 2.7 RL transfer, adaptation and graph / continual MARL

- [v] PRFT (adapting RL policies via predicted rewards), arXiv [2407.16842](https://arxiv.org/abs/2407.16842); [v] predictive representations for skill transfer, arXiv [2604.07016](https://arxiv.org/abs/2604.07016); [v] DEFT, arXiv [2209.12412](https://arxiv.org/abs/2209.12412); [k] Kirk et al., zero-shot generalisation survey, arXiv 2111.09794.
- [v] Marzi et al., *Continual Graph Multi-Agent RL* (CGMARL, GRAFO, FROG), arXiv [2610.10302](https://arxiv.org/abs/2610.10302), Oct 2026.
  - **Closest new neighbour of the whole project.** It studies continual RL over attributed-graph task sequences, with a frozen graph encoder.
  - It is on navigation, not routing, and does not predict adaptation value. Any claim of "first continual graph RL" is now **false**.
- [v] MEAL benchmark, ICML 2026, PMLR v306 ([link](https://proceedings.mlr.press/v306/tomilin26a.html)).

### 2.8 GNN routing and topology generalisation

- [v] Almasan et al., DRL+GNN routing, arXiv [1910.07421](https://arxiv.org/abs/1910.07421); [v] GDDR, arXiv [2104.09919](https://arxiv.org/abs/2104.09919); [v] real-time routing challenges, arXiv [2106.09754](https://arxiv.org/abs/2106.09754); [v] TAGRL, arXiv [2509.04973](https://arxiv.org/abs/2509.04973); [v] spatio-temporal RL routing, arXiv [2507.22174](https://arxiv.org/abs/2507.22174); [v] MARL routing generalisability, arXiv [2402.05027](https://arxiv.org/abs/2402.05027); [v] hybrid GNN-RL, Applied AI Letters 2026, doi [10.1002/ail2.70040](https://doi.org/10.1002/ail2.70040); [k] RouteNet, arXiv 1901.08113.
  - **Gap:** none of these address continual adaptation, forgetting, or *deciding whether* to adapt to a new topology.
  - That gap is real, but it is an application gap: "first in routing". It is not a methodological gap.

### 2.9 OOD on graphs, invariance, meta-learning, decision-focused learning

- [k] GOOD benchmark, arXiv 2206.08452; [k] IRM, arXiv 1907.02893; [k] MAML, arXiv 1703.03400.
- [v] Elmachtoub & Grigas, *Smart "Predict, then Optimize"*, Management Science 68(1), 2022, arXiv [1710.08005](https://arxiv.org/abs/1710.08005); [v] Mandi et al., DFL survey, arXiv [2307.13565](https://arxiv.org/abs/2307.13565).
- [k] Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, arXiv 2108.13264 (verified earlier).
- [k] Hurdle / zero-inflated models: Mullahy, J. Econometrics 1986.

### 2.10 Bottom line of the review

**Novelty conflicts.** "Predicting when adaptation is worth it" is now an **active and crowded** question:
- TTA help/harm studies (2023–2026);
- identifiability (2609.11235);
- retraining decisions (2505.14903, 2611.02251);
- harmful-shift detection (2110.06177, 2412.12910).

**Remaining white space:**
1. **RL policies.** Labels come from expensive, noisy rollouts, and the decision changes future data.
2. **Group-level (topology-level) distribution shift** in the calibration of such decisions.
3. **Policy-history-dependent benefit**, which none of the TTA studies consider.
4. **Graph-structured decision problems** (routing), where all existing work is single-shot generalisation.

---

## 3. Evaluation of your lead: "Predicting When Adaptation Is Worth It"

| Question | Answer |
|---|---|
| Is it new relative to FEW? | **No.** Part B already predicts ŷ_G, ŷ_F and c and picks a* = argmax(ŷ_G − λ_F ŷ_F − λ_c c) over keep / adapt / retrain. "Zero-shot / adapt / abstain" is the same rule plus an abstain option. |
| Is it new relative to the literature? | **Only weakly.** It overlaps with TTA help/harm (2608.22233, 2609.11235), retraining decisions (2505.14903, 2611.02251) and L2D/selective prediction. The RL + topology setting is new; the question is not. |
| Does our data support it as currently framed? | **No, as a regression/ranking problem** (H4/H5 failed). **Maybe, as a detection/decision problem.** Only 13–17% of events have a material gain, and a hurdle-style detector evaluated by regret has never been tested here. This is a *new hypothesis*, not a rescue of H4. |
| What would make it publishable? | A methodological piece that the literature lacks: a **guarantee** (risk control over topologies), a **mechanism** (why the benefit depends on history), or a **measurement standard** for noisy RL adaptation labels. These become D1, D3 and D4. |

---

## 4. Candidate directions (Section C)

**Rules applied:**
- Each direction must contribute a method, theory or measurement, not just a feature, architecture or tuning change (Section 4 of your request).
- None depends on H4 having succeeded.
- H4/H5 remain reported as negative in every direction.

### D1. Certified keep-or-adapt decisions under topology shift (hurdle + risk control)
- **Research question:** can we *guarantee*, at the level of unseen topologies, that "keep the zero-shot policy" decisions forgo at most ε of the achievable gain, while abstaining (escalating to adapt or retrain) as rarely as possible?
- **Method contribution:**
  1. A hurdle decision model: P(adapt helps by > δ) and E[gain | helps], instead of a ranking regressor.
  2. Topology-grouped conformal / Learn-then-Test calibration of the keep threshold. Exchangeability is assumed *between topologies*, not between events, using a leave-one-group-out calibration (a group-weighted conformal variant).
  3. A three-action escalation (keep → adapt → retrain) with an ordered-risk constraint.
  4. Evaluation by **regret relative to the oracle action** and by risk–coverage, not by Spearman.
- **Hypotheses (new, to be pre-registered):**
  - D1-H1: on held-out topologies, realised gain-forgone ≤ ε at nominal level 1 − α.
  - D1-H2: at that risk level, coverage (the share of events safely kept) is higher than for zero-shot-threshold and always-adapt rules.
  - D1-H3: the hurdle model has lower regret than the regression-based triage (FEW Part B).
- **Baselines:**
  - always-keep; always-adapt; always-retrain;
  - zero-shot P_norm threshold (the cheap check);
  - FEW Part B argmax rule;
  - uncalibrated hurdle;
  - standard (event-level) split conformal, which should break under topology shift;
  - ATC-style performance prediction;
  - Podkopaev–Ramdas-style harmful-shift test.
- **Metrics:**
  - realised risk vs ε;
  - coverage;
  - regret (in P_norm units) vs oracle;
  - compute saved in steps;
  - per-topology violation rate.
- **Feasibility:** high.
  - Reuses the event pipeline, features and labels for design.
  - New implementation is small: calibration plus evaluation.
  - Confirmation needs new topologies (Topology Zoo) and new seeds.

### D2. Decision-focused triage (regret-trained, not prediction-trained)
- **Research question:** does training the triage on the decision loss (SPO+ / ranking-regret) beat predict-then-optimise when labels are zero-inflated and noisy?
- **Method:** an SPO+-style surrogate over the three-action cost vector, with label-noise-aware weighting from split-seed reliability.
- **Hypotheses:** lower regret than predict-then-optimise at matched features; the advantage grows with zero-inflation.
- **Baselines:** Part B, the hurdle model, zero-shot threshold.
- **Metrics:** regret and normalised regret.
- **Feasibility:** high, but novelty is **low**. DFL on a known problem is an application, and it overlaps D1. **Better used as an ablation inside D1.**

### D3. History-conditioned adaptation benefit: why the same shift helps one policy and not another
- **Research question:** what property of a policy's *training history* determines whether a given topology shift is worth adapting to? Plasticity loss, representation saturation, and teacher–student-style similarity are the candidate mechanisms.
- **Method contribution:**
  - A controlled design that crosses (shift × history) with the shift held fixed, which the existing event design almost has.
  - A mechanistic test of three competing explanations, each with a pre-registered measurable:
    1. plasticity loss: dormant-unit fraction, effective rank, gradient norm;
    2. Lee–Goldt–Saxe similarity: intermediate similarity giving maximal interference;
    3. KL movement, as in RL's Razor.
  - Interventions (plasticity reset, shrink-and-perturb) that should *restore* the benefit if the mechanism is causal.
- **Hypotheses:**
  - D3-H1: the variance in y_G explained by history × shift interaction exceeds that of the shift main effect. This is what the exploratory cross-history ρ of 0.13–0.35 suggests.
  - D3-H2: one named mechanism predicts the interaction out-of-sample.
  - D3-H3: an intervention on that mechanism changes the benefit in the predicted direction.
- **Baselines:** shift-only models (the TTA-literature assumption), descriptors-only.
- **Metrics:** variance decomposition (mixed model), intervention effect sizes with CIs.
- **Feasibility:** medium. New training runs are needed (interventions), but they fit the CPU budget at a reduced scale.

### D4. Measuring RL adaptation outcomes: reliability, zero-inflation and attenuation-corrected evaluation
- **Research question:** how should "benefit of adapting" and "forgetting" be measured in RL so that predictors can be evaluated fairly?
- **Method:**
  - A measurement framework covering split-seed reliability, the attenuation ceiling (already used in Gate B), zero-inflation diagnostics, and the minimum seeds/episodes needed for a target reliability.
  - Applied to FEW and to public continual-RL benchmarks (e.g., MEAL / CGMARL if their code is available).
- **Hypotheses:** standard single-seed labels give inflated or deflated predictor rankings, and the corrected protocol changes conclusions in at least one published comparison.
- **Feasibility:** high for our own data; medium for external benchmarks.
- **Novelty:** experimental and methodological. It extends Agarwal et al. 2021 from aggregate scores to *per-event labels*.

### D5. Zero-shot sufficiency: absorption guarantees for GNN routing policies
- **Research question:** under which shift magnitudes and kinds does a GraphSAGE routing policy *provably or empirically* absorb a topology change, so that zero-shot is within ε of adapted?
- **Method:** a stability bound relating graph-perturbation distance (spectral or edit distance on the message-passing operator) to the change in policy output, checked empirically against y_G ≈ 0 events.
- **Hypotheses:** the predicted absorption region contains ≥ 90% of the observed |y_G| < δ events, with a low false-absorption rate.
- **Baselines:** descriptor thresholds.
- **Feasibility:** medium. The theory may be loose; GNN stability bounds exist (Gama et al.), so the novelty lies in linking them to an *adaptation-value* decision.

### D6. Escalation economics: when to retrain instead of fine-tune
- **Research question:** can we detect the minority of events where retrain dominates adapt (17%)? Is the "large-gain" regime structurally different, for example a topology-induced feature mismatch?
- **Method:** an ordered-action model (keep < adapt < retrain) with cost; a stopping-time view of fine-tuning (adapt first, escalate if the early learning curve predicts a large gain). This is related to learning-curve extrapolation.
- **Feasibility:** high, using existing labels.
- **Novelty:** low to moderate. It is close to 2611.02251 and to CARA, and **better folded into D1** as its escalation arm.

### D7. Forgetting accrual with history and the predictive sufficiency of distance-to-replay (M_only)
- **Research question:** M_only (Mahalanobis distance of the new regime to the replay buffer) predicts y_F at ρ 0.37 (loto) and 0.62 (temporal). Is forgetting under DFR replay essentially a *coverage-of-replay* phenomenon?
- **Method:** a theoretical link between replay-buffer coverage and forgetting under DFR, tested via controlled buffer ablations.
- **Hypotheses:** forgetting is monotone in the uncovered mass and invariant to shift type once coverage is controlled.
- **Feasibility:** medium. Needs new runs at h3/h5, since y_F is noise at h1.
- **Novelty:** moderate. It overlaps with the replay-selection literature.

### D8. Transferability estimation for graph RL policies
- **Research question:** can a LEEP/LogME analogue be computed from value-head features on a few unlabeled rollouts of the new topology, so that we can rank candidate source policies by how well they will transfer?
- **Method:** a value-function-based evidence estimator. This is a *source selection* problem: pick which stored policy to start from. It differs from Part B.
- **Feasibility:** medium. It needs a library of source policies; we have histories h1/h3/h5 × 3 seeds × 3 families as an initial pool.
- **Novelty:** moderate. No RL transferability estimator was found in the search.
- **Risk:** the value head may be uninformative. SHAP shows behaviour features dominate, not value features.

### D9. Topology-level calibration of any network ML decision (a methodological note)
- **Research question:** do event-level conformal guarantees fail when the deployment unit is a new topology, and how many topologies are needed?
- **Feasibility:** high. **Overlaps D1**; best kept as D1's core lemma and experiment rather than a separate paper.

### D10. Shift-type transfer of forgetting predictors (lotype)
- y_F is more predictable across shift types (0.40–0.51) than across topologies (0.19).
- **Research question:** is the forgetting signal shift-type-specific or topology-specific?
- **Feasibility:** high, but it is analysis, not a method. It is an **experimental appendix**, not a paper.

---

## 5. Feasibility table (Section 5)

**Column meanings:**
- **Reuse %** is my estimate of how much of the existing code and data is reused *validly*: no leakage, no re-use of confirmatory data for exploration.
- **GPU** = "none" means it fits the current CPU/Kaggle budget.
- **Duration** is wall-clock for one person, including runs.

| Dir | Novelty | Closest overlap | Reuse % | New implementation | Data needed | GPU | Duration | Publication potential | Main risks |
|---|---|---|---|---|---|---|---|---|---|
| **D1** Certified keep/adapt | Moderate | SCoRE, CRC/LTT, 2603.21172, 2505.14903 | **75–80%** | Hurdle model, grouped calibration, regret eval (~1–2 kLOC) | Existing labels (design) + **new topologies (Topology Zoo) + new seeds** (confirmation) | None | 6–9 weeks | Mid venue / strong workshop (e.g. ML-for-networking, TMLR) | Few topologies → wide guarantees; "keep" may be trivially safe |
| D2 Decision-focused | Low | SPO+, DFL survey | 80% | Surrogate loss | Existing + new | None | 3–4 wks | Low alone | Small gain; reviewers call it an application |
| **D3** History-conditioned benefit | **High** | RL's Razor, Lee et al. 2021, plasticity loss | 55–65% | Mechanism metrics, interventions, crossed design | New runs (crossed shift × history, interventions) | None (slower) | 10–14 wks | High if the mechanism is found; experimental paper otherwise | The effect may be seed noise at small n; interventions may be null |
| **D4** Measurement of RL adaptation labels | Moderate (methodological / experimental) | Agarwal et al. 2021 | **80–85%** | Reliability / zero-inflation toolkit; external benchmark port | Existing + 3 more seeds; optional external benchmark | None | 5–7 wks | Workshop / datasets & benchmarks track | Seen as incremental; external code may be unavailable |
| D5 Absorption guarantees | Moderate | GNN stability (Gama et al.) | 60% | Bound + verification | Existing | None | 6–8 wks | Mid | Loose bounds |
| D6 Escalation economics | Low–mod. | 2611.02251, CARA | 80% | Ordered action model | Existing | None | 3 wks | Low alone (fold into D1) | Few retrain-dominant events (17%) |
| D7 Replay coverage → forgetting | Moderate | Replay selection literature | 60% | Coverage theory, buffer ablations | New h3/h5 runs | None | 6–8 wks | Mid | y_F small; reliability moderate |
| D8 RL transferability | Moderate | LEEP, LogME | 50% | Estimator, source library | Source-policy pool, new rollouts | None | 8–10 wks | Mid | Weak signal |
| D9 Topology-level calibration | Low–mod. | 2603.21172 | 85% | — | Same as D1 | None | (inside D1) | Fold into D1 | — |
| D10 Lotype transfer | Low | — | 90% | — | Existing | None | 1–2 wks | Appendix only | — |

**Maximal valid reuse:** D4 (80–85%) and D1 (75–80%). D1 has the best reuse-to-novelty ratio.

---

## 6. Validation plans for the top 3 (Section 6)

### 6.1 D1: Certified keep-or-adapt decisions

**Hypotheses.** All are new; the old H4/H5 remain negative.
- D1-H1 (validity): for an unseen topology T, P(gain forgone by "keep" > ε) ≤ α, averaged over held-out topologies.
- D1-H2 (efficiency): at matched (ε, α), the keep-coverage of the calibrated hurdle rule exceeds the calibrated zero-shot-threshold rule by ≥ 10 percentage points.
- D1-H3 (decision quality): regret of the hurdle rule ≤ regret of the Part B argmax rule. Report it either way.

**Formalisation.**
- Event e = (π_h, R_new), with action set A = {keep, adapt, retrain}.
- Realised gain g_a(e) = P_norm(R_new | a) − P_norm(R_new | keep), and cost c_a.
- Oracle a*(e) = argmax_a [g_a(e) − λ_F f_a(e) − λ_c c_a].
- Score s(e) = P̂(g_adapt(e) > δ | x(e)) from the hurdle's first stage.
- Rule: keep if s(e) ≤ τ.
- Loss L(e, τ) = max(0, g_adapt(e) − δ) · 1[s(e) ≤ τ] (gain forgone). It is monotone in τ.
- Choose τ̂ by **Learn-then-Test / conformal risk control at topology level:**
  - for each candidate τ, compute the topology-averaged risk R̂_T(τ) on calibration topologies;
  - take the largest τ whose upper confidence bound is ≤ ε.
- The guarantee is with respect to a new topology drawn exchangeably *from the population of topologies*. State this assumption explicitly; it is the honest limit.

**Design.**
- Training/design pool: the existing 115 events, for model form only.
- Calibration pool: Topology Zoo topologies T_cal (target ≥ 10), with fresh seeds.
- Test pool: disjoint Topology Zoo topologies T_test (target ≥ 8), with fresh seeds. **Never used for tuning.**
- Seeds disjoint from training seeds (rule 5); common random numbers across actions (rule 6).
- Graph sizes ≤ 500 nodes (rule 9).

**Baselines:** always-keep, always-adapt, always-retrain; zero-shot threshold (calibrated the same way); Part B argmax; event-level split conformal (expected to under-cover); harmful-shift test (Podkopaev–Ramdas style); ATC-style predicted performance.

**Ablations:**
- hurdle vs regression;
- grouped vs event-level calibration;
- feature groups (zero-shot only / + behaviour / + rep / + grad);
- δ ∈ {0.005, 0.01, 0.02};
- with or without the retrain escalation arm;
- decision-focused loss (D2) as a variant.

**Statistics:**
- Risk validity: binomial / Clopper–Pearson over test topologies, plus per-topology violation counts.
- Coverage differences: paired topology-level bootstrap.
- Regret: paired Wilcoxon over topologies with Holm across the pre-registered comparisons.
- Effect sizes with 95% CIs; Agarwal-style IQM where aggregates are used.

**Cross-topology evaluation:**
- leave-one-topology-out within calibration;
- final one-shot evaluation on T_test;
- report per family (backbone vs regional vs mesh).

**Failure criteria (pre-registered):**
- (i) Realised risk > ε + its 95% margin on T_test → validity fails.
- (ii) Coverage gain over the zero-shot threshold < 5 points → **efficiency fails.** The paper then becomes "the cheap zero-shot check is certifiably enough", which is a legitimate but different claim, to be reported as such.
- (iii) Fewer than 8 usable test topologies → no confirmatory claim.

**Minimum evidence for a paper:**
- validity holds on ≥ 8 held-out topologies;
- event-level conformal demonstrably under-covers (motivating the grouped method);
- a non-trivial coverage-at-risk curve.

**Early feasibility experiment (cheap; to run only after you approve):**
1. On the existing 460 event cells (3 families), fit the hurdle on 2 families and calibrate on the third, rotating.
2. Plot coverage vs ε for the hurdle vs the zero-shot threshold.
3. Check how many events fall in the "keep is safe" region at ε = 0.005.

- **Cost:** CPU, minutes; uses the authoritative CSVs from `phase4_results.zip`.
- **Status:** exploratory only, because these 3 families are also the design data.
- **Go/no-go:** if the hurdle does not beat the zero-shot threshold even here, drop D1's efficiency claim before spending on Topology Zoo runs.

### 6.2 D3: History-conditioned adaptation benefit

**Hypotheses:**
- D3-H1: in a mixed model y_G ~ shift + history + shift × history + (1 | topology) + (1 | seed), the interaction term explains more variance than the shift main effect.
- D3-H2: a pre-registered mechanism metric M(π_h), measured before adapting, moderates the effect. Candidates: (a) dormant-unit fraction / effective rank (plasticity), (b) KL distance moved (RL's Razor), (c) representation similarity of old vs new regime (Lee et al.). The test is the interaction M × shift-magnitude.
- D3-H3 (causal): an intervention that changes M (shrink-and-perturb or reset of the last layers for plasticity; a KL constraint for (b)) moves y_G in the direction predicted by H2.

**Formalisation.**
- y_G(s, h) = β_s + β_h + γ_{s,h} + ε.
- Report the variance share of γ against its split-seed reliability ceiling, so that noise is not mistaken for interaction.

**Design:**
- Fully crossed: 12 shifts × 3 histories × 5 seeds per topology family; held-out family for confirmation.
- Interventions on a subset: 4 shifts × 2 histories × 5 seeds.

**Baselines:** shift-only predictor, as assumed by TTA help/harm studies; history-only predictor; descriptor model.

**Ablations:** each mechanism metric alone; intervention strength.

**Statistics:**
- likelihood-ratio test for the interaction;
- reliability-corrected variance components;
- intervention effects with paired bootstrap CIs and Holm across mechanisms.

**Failure criteria:**
- the interaction is not above the noise ceiling → D3 reduces to a negative finding: "benefit is shift-driven after all", contradicting my exploratory signal;
- no mechanism moderates the effect → descriptive paper only.

**Minimum evidence:** the interaction is significant on held-out families, plus one mechanism that both predicts and responds to intervention.

**Early feasibility experiment:**
1. Recompute the cross-history Spearman and the variance decomposition on the authoritative CSVs, *with* the split-seed noise ceiling.
2. If γ's share does not exceed 25% of the between-cell variance after correction, deprioritise D3.

- **Cost:** CPU, minutes.

### 6.3 D4: Measurement standards for RL adaptation labels

**Hypotheses:**
- D4-H1: with 3 seeds, a material fraction of pairwise predictor comparisons (≥ 20%) flips sign when re-estimated with more seeds or with attenuation correction.
- D4-H2: rank metrics (Spearman) on zero-inflated labels mis-order predictors relative to a decision metric (regret) in ≥ 1 of the Phase 4 comparisons.

**Method:**
- a reliability estimator (split-seed, Spearman–Brown);
- an attenuation ceiling ρ_max = √(rel_x · rel_y);
- zero-inflation diagnostics;
- a seeds-needed calculator;
- regret-based evaluation as a companion to rank metrics.

**Design:** re-run Phase 4 labels with 6 seeds on a stratified subset of 40 events. This doubles as option (a) of your open y_F stop-rule decision.

**Baselines:** the standard protocol (3 seeds, Spearman).

**Statistics:** bootstrap over seeds and events; agreement measures (Kendall's W) between protocols.

**Failure criteria:** no flips and no mis-ordering → the paper reduces to "current practice is adequate", which is weak.

**Minimum evidence:** demonstrated conclusion changes on our data, plus ideally one external continual-RL benchmark.

**Early feasibility experiment:** simulate seed subsampling on the existing 3 seeds (leave-one-seed-out) and count the rank flips among Phase 4 predictor comparisons. CPU, minutes.

---

## 7. Ranking and recommendation (Section 7)

| Rank | Direction | Why |
|---|---|---|
| **1** | **D1: Certified keep-or-adapt decisions** | Best reuse with a real methodological component (topology-level risk control for adaptation decisions). It directly addresses your lead in a form the literature does not already cover. It survives either outcome: a certified "zero-shot is enough" is still a valid result. |
| 2 | D3: History-conditioned benefit | Highest scientific novelty, built on a signal no TTA study considers. Riskier: the signal is exploratory, and the mechanism may not replicate. A natural second paper, or a section of D1 if the early check is strong. |
| 3 | D4: Measurement standards | Safest; uses what the project already does well (reliability, ceilings). The contribution is more experimental than methodological. |

### Recommended: D1

- **Why it is novel (honestly):**
  - Its *ingredients* exist: hurdle models, conformal risk control / LTT, selective decisions, retraining decisions.
  - No work found applies **risk-controlled abstention to the adapt/no-adapt decision for RL policies**, with **calibration at the level of unseen topologies**, where event-level exchangeability fails (cf. 2603.21172).
  - The overlap with 2609.11235 (identifiability of TTA decisions) and SCoRE must be checked in full before submission.
  - Novelty is **moderate, not high**. Present it as a methodological contribution in a specific hard setting, not as a new paradigm.
- **What is preserved:**
  - simulator, shift library, histories, event framework, actions, label pipeline, features, LOTO protocol, Gate B machinery;
  - all Phase 3 and Phase 4 results, **including the negative H4/H5**, which become the motivation: rank prediction fails, so pose the decision with a guarantee.
- **What changes:**
  1. The target becomes a hurdle decision, not a Spearman ranking.
  2. The evaluation becomes risk–coverage and regret.
  3. Calibration is done at topology level.
  4. **New confirmatory data:** Topology Zoo topologies (calibration and test, disjoint) and fresh seeds.
  5. New pre-registered hypotheses D1-H1..H3, written into the proposal as a v4 addendum that keeps v3.1's hypotheses and outcomes intact.
- **Claim if successful:** "For GNN routing policies facing an unseen topology, a cheap pre-adaptation rule can skip adaptation on X% of topologies while provably forgoing at most ε of the achievable gain. Event-level calibration does not give this guarantee."
- **Evidence required:** §6.1's minimum evidence, on ≥ 8 held-out topologies never used for design or tuning.
- **Why it beats continuing FEW as is:**
  - FEW's central claim (internal signals predict forgetting and benefit better than cheap checks) has been tested and **rejected** by its own pre-registered gate.
  - Continuing it would mean re-tuning features or models until a threshold is crossed. That is exactly the "silent change of criteria" you ruled out.
  - D1 asks a different, sharper question that the negative result itself motivates, and it has a falsifiable guarantee.

### What not to claim (anywhere)

- That FEW predicts forgetting or benefit better than baselines. **It does not.**
- That this is the first continual graph RL work. CGMARL (arXiv 2610.10302) predates it.
- Any cross-topology generality from 3 families.
- Any result from the 1,380 existing labels as confirmatory for the new hypotheses.

---

## 8. Immediate next steps (nothing started)

1. **You:** upload `phase4_results.zip`.
   - **Me:** add the result files to the repository, review the full H5 table and ECE, compute reliability on all 115 events, and write the formal end-of-Phase-4 report with Gate B recorded as a negative result.
2. **You decide:**
   - (a) accept D1 as the pivot, or choose D3/D4;
   - (b) the y_F stop-rule option. I suggest (c) or (d) in light of the h1 noise; for D4, (a) is natural.
3. **If D1 is accepted:**
   - write the v4 addendum (new hypotheses, failure criteria) **before** any new data;
   - run the cheap early feasibility check (§6.1) on the authoritative CSVs;
   - only then prepare the Topology Zoo runs.

---

## Erratum and decision (added 2026-12-19, after delivery)

- **Decision:** the researcher accepted **D1** on 2026-12-19. The pre-registration is in `docs/proposal_v4_addendum_D1.md`.
- **Correction to §6.1:**
  - The gain-forgone loss (P_norm units) with an upper confidence bound gives vacuous guarantees with ≤ 20 topologies: it would need about 100 topologies for ε = 0.003.
  - The addendum therefore pre-registers a bounded per-topology **miss rate of beneficial adaptations** as the primary loss, calibrated by conformal risk control with topologies as the exchangeable unit, at ε = 0.20.
  - Gain forgone becomes a secondary, non-guaranteed metric.
- §8 wording slip: "CGMARL predates it" refers to arXiv 2610.10302.
