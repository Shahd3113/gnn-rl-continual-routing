# Phase 0 — Novelty search, close reading and updated novelty table

**Date of search:** 2026-12-12
**Proposal version checked against:** `docs/proposal_v3.md` (v3.1)
**Status:** literature work only. No experiments were run in Phase 0.

---

## 1. How the search was done (and what it could not do)

| Item | What happened |
|---|---|
| Google Scholar, IEEE Xplore, ACM DL, Scopus | **Not searched.** These hosts are not reachable from the cloud container (the network proxy refused scholar.google.com, api.semanticscholar.org and api.openalex.org). These databases must be searched by hand before submission; see §7. |
| Web search | Done with the agent's built-in web search tool (a general web index, US results). It returns about 10 links per query and **gives no total hit counts**, so the "hits" column below records how many returned links were relevant, not database hit counts. |
| arXiv full text | Allowed by the user during Phase 0. The full HTML of 7 papers was downloaded with `curl` and converted to text. Metadata for 25 arXiv IDs was read from their `/abs/` pages (§6). |
| Forward citations | **Not done.** No citation index was reachable. CGMARL (Oct 2026) and Hidekel & Raviv (Jun 2026) are recent enough that forward citations should be checked by hand in Google Scholar. |

So this is a **first-pass** search. It is enough to change two claims (see §4), but it does not replace the systematic search that Section 13 of the proposal asks for.

---

## 2. Search log

"Relevant" = returned links that touch at least two of {continual/forgetting, RL, graph/GNN, network routing, retraining decision, forgetting prediction}.

| # | Query (as sent) | Mode | Links returned | Relevant | Closest results |
|---|---|---|---|---|---|
| Q1 | predicting forgetting reinforcement learning graph neural network routing | extended | 9 | 3 | ER-GNN (2003.09908); Almasan et al. (1910.07421); thesis on forgetting in continual RL (2608.08673) |
| Q2 | "forgetting prediction" continual reinforcement learning | extended | 9 | 3 | RL Forgets! (2607.04364); 2608.08673; Continual learning as computationally constrained RL (2307.04345) |
| Q3 | when to retrain deep reinforcement learning routing network drift decision | extended | 9 | 3 | ADORN (2607.08443); DOTE retraining-frequency study (2303.00735); lifelong vehicle routing under drifting tasks (2601.22509) |
| Q4 | continual graph reinforcement learning topology traffic shift forgetting | extended | 9 | 4 | **CGMARL (2610.10302)**; DRIFT benchmark (2605.12998); Reinforced continual learning for graphs (2209.01556); streaming traffic RL (2212.12767) |
| Q5 | drift retraining decision graph neural network | standard | 10 | 2 | RCCDA (2505.24149); MalMoE (2602.10157) |
| Q6 | transferability estimation reinforcement learning graph | standard | 10 | 1 | APT-RL transferability metric (2311.06731); none graph-RL specific |
| Q7 | gradient interference gradient conflict predicts forgetting reinforcement learning | standard | 10 | 3 | RL's Razor (2509.04259); multi-domain RL perturbation analysis (2606.02398); geometry conflict in LLM post-training (2605.09608) |
| Q8 | Continual Graph Multi-Agent Reinforcement Learning FROG GRAFO citing | standard | 10 | 1 | Only the paper itself; no citing work found (paper is 2 months old) |
| Q9 | predict forgetting before fine-tuning NTK "Catastrophic Forgetting is Low-Rank" Hidekel Raviv | standard | 10 | 2 | Hidekel & Raviv (2606.18024); Jin & Ren (2406.14026) |
| Q10 | continual learning GNN deep reinforcement learning packet routing topology change catastrophic forgetting 2025 2026 | extended | 10 | 2 | Su et al. (2302.03534); continual DRL for jamming mitigation (2410.10521). **No paper on continual GNN-DRL packet routing found** |
| Q11 | "Retrain, Alert, or Rollback" concept drift decision framework | standard | 10 | 3 | RAR (2611.02251); When to Retrain empirical study (2608.19488); Cara (2310.04216) |
| Q12 | predicting adaptation benefit and forgetting of reinforcement learning policy under environment shift before update | extended | 9 | 2 | **Replay retention under dynamics shift (2609.18167)**; adaptive memory under sparse model changes (2611.21879) |

Proposal queries from Section 13 that map to these: Q1/Q10 ("predict* forgetting" AND RL AND graph/routing), Q2 ("forgetting prediction" AND continual RL), Q3 ("when to retrain" AND DRL AND routing), Q5 ("drift" AND "retraining decision" AND GNN), Q4 ("continual" AND "graph RL" AND topology/traffic AND shift), Q6 (transferability estimation), Q7 (gradient interference/conflict AND forgetting AND RL), Q8/Q9 (forward-citation proxies).

**Result in one line:** no paper was found that predicts forgetting, before any update, for graph RL policies across topologies, or that uses predicted forgetting of old conditions to choose an adaptation action. Two papers narrow the claims more than the proposal assumed: CGMARL (shift taxonomy) and the replay-retention paper (magnitude-driven decision). See §4.

---

## 3. Per-paper records (the fields Section 13 asks for)

Legend for "Predicts forgetting?": **pre** = before any gradient step, **during/after** = needs training on the new task, **no** = not predicted.

| Paper | Read | Task | Shift types, separated? | Predicts forgetting? | Tested on unseen envs? | Drives a decision? | Protocol |
|---|---|---|---|---|---|---|---|
| **CGMARL / GRAFO / FROG** — Marzi, Hendawy, Peters, D'Eramo, Cini, Alippi. arXiv 2610.10302v1, 7 Oct 2026 | **Full text incl. appendix** | Multi-agent formation navigation (GRAFO); InforMARL (MAPPO + UniMP graph attention) | **Yes, as a taxonomy:** Topology Switch (nodes+edges change), Connectivity Switch (edges only, fixed nodes), Graph Features Switch (fixed topology, static features change). Each type is run as a **different sequence on different graphs** (TS: 6 tasks, 3–7 agents; CS: 5 tasks, 6 agents; GFS: 4 tasks, 4 agents). No magnitude measure, no matching across types, **no demand/traffic shift**. In GRAFO the graph **changes the reward** (target positions) | **No.** Gives an upper bound on forgetting (Eq. 5/8) that splits it into a graph-representation and an action-prediction term; used to motivate freezing, not to predict | Only zero-shot transfer between two tasks (Tab. 1: GNN policy solves each task alone but transfers at ~0) | **No** adapt/retrain decision; no compute analysis | AFP, AF, AP (Eqs. 13–15) on % solved episodes; 10 seeds; task-incremental with task IDs and separate heads; L2, EWC, MAS ± FROG; k-percent tuning on first 2 tasks |
| **RL's Razor** — Shenfeld, Pari, Agrawal. arXiv 2509.04259 (**only v1, 4 Sep 2025, on arXiv**) | **Full text incl. appendix (v1)** | LLM post-training (Qwen 2.5 3B: math, science Q&A, tool use), OpenVLA-7B pick-and-place, ParityMNIST toy | New **task** (reward/data) on a fixed model; no environment-dynamics shift; no graphs | **After/during.** Forgetting ≈ f(E_{x∼τ}[KL(π₀‖π)]) on new-task inputs, measured on the fine-tuned model. "can be measured, and even influenced, during fine-tuning". Not computable before any update | No; correlations are within each setting | No; motivates KL-conservative training | Pareto fronts of new vs old performance over hyperparameter sweeps. Quadratic fit R² = 0.96 (ParityMNIST), 0.71 (LLM). Alternatives on MNIST (R², Tab. 1): reverse KL 0.93, TV 0.80, Fisher-weighted weight change 0.58, activation L2 0.55, weight L1 0.34 |
| **Hidekel & Raviv**, Catastrophic Forgetting is Low-Rank. arXiv 2606.18024v1, 16 Jun 2026. **ICML 2026 workshop** (not main track) | Abstract + contributions | Supervised continual adaptation (Split-MNIST, Split-CIFAR-10), PEFT | Class/task-incremental, no dynamics shift | **Pre.** Closed-form forgetting vector from the cross-task NTK, "before any new-task gradient step"; exact for frozen-backbone linear heads, local approximation otherwise | Held-out evaluation within the same benchmark | Motivates a spectral regulariser, not an adapt/keep decision | Cosine between predicted and realised forgetting vector |
| **Replay retention under dynamics shift**. arXiv 2609.18167 (Sep 2026) | Abstract, intro, decision section | Model-based RL (DreamerV3, TD-MPC2) locomotion; RWRL perturbations | Dynamics changes: permanent, recurring, none; varies **change magnitude** | Not forgetting directly. Predicts **whether old replay helps or hurts** from estimated change magnitude and an age–staleness AUC, estimated from actuator responses | No: "thresholds and the histories it is evaluated on both come from Walker"; authors say it should "be evaluated on previously unseen conditions" | **Yes:** keep vs. discard old replay (retrospective, threshold rule) | Agreement of selector with the better replay strategy on 24 saved histories |
| **Thesis: forgetting vs task similarity in continual RL**. arXiv 2608.08673 | Abstract, intro | Tabular Q-learning on graph shortest-path-like tasks | Task similarity on graphs (no separation of types) | Tests whether similarity explains forgetting: "no evidence of statistical significance that task similarity has an effect, independently, on forgetting" | No | No | 100 trials |
| **Multi-domain RL perturbation analysis**. arXiv 2606.02398 (current title: "Local Conflict, Targeted Repair: A Perturbation Analysis of Multi-Domain RL"; the search index shows an older title) | Abstract, contributions | RL post-training of LLMs across math, code, QA, writing | Domain sequence | **Explains, after the fact.** Key finding for us: "Full-model domain gradients can be nearly orthogonal despite substantial selective degradation" | No | Training-free rollback and short refresh | Accuracy recovery |
| **Park et al.**, Continual Learning to Generalize Forwarding Strategies for Diverse Mobile Wireless Networks. arXiv 2509.23913 | Abstract + fine-tuning passages | DRL packet forwarding in mobile wireless networks | Mobility/connectivity scenarios, not separated | No | Yes (18 real road-network scenarios) | Fine-tunes "when needed", but the trigger is **manual** (authors observe the base model does poorly, then fine-tune) | Delay, delivery rate, forwards |
| **ADORN** (2607.08443), **RAR** (2611.02251), **RCCDA** (2505.24149), **When to Retrain** (2608.19488), **Cara** (2310.04216) | Abstracts / search excerpts | Supervised predictors (ADORN: O-RAN forecasting) | Concept drift | No forgetting of old conditions in the objective | Varies | **Yes:** retrain/keep (ADORN Q-learning; RAR continue/retrain/alert/rollback; RCCDA Lyapunov threshold under a budget) | Utility minus update cost |
| **Jin & Ren** (2406.14026, NeurIPS 2025) | Metadata | LLM forgetting of upstream examples | Task fine-tuning | **After** (matrix completion from observed forgetting on other tasks) | Unseen tasks | No | — |
| **Lou et al.** (2605.09640, NeurIPS 2026) | Abstract | Visual class/domain-incremental learning with RL fine-tuning (GRPO) | Task sequence | KL from preceding-task policy correlates with forgetting (during training); used in a training method (RaPO) | — | No | — |

---

## 4. Updated novelty table and revised claims

### 4.1 What changes relative to proposal §2

| Proposal claim (§2.2) | Status after Phase 0 | Required change |
|---|---|---|
| **C1.** Protocol that separates topology, attribute and demand shift for continual GNN routing, with policy-independent magnitude | **Partly anticipated.** CGMARL already defines, for continual graph RL, a taxonomy that separates topology (TS/CS) from graph-feature (GFS) changes. | Cite CGMARL's TS/CS/GFS as prior taxonomy and map onto it: S1 ≈ TS (node edits) / CS (edge edits), S2 ≈ GFS. Claim only what CGMARL lacks: (i) **demand shift S3 as a third factor**; (ii) **matched, policy-independent magnitude** (stale-routing M) so types are compared within the same magnitude bin; (iii) a setting where the **reward function is fixed** across regimes (in GRAFO the graph changes the reward); (iv) single-agent routing on real topologies and real traffic. |
| **C2.** Attribution of absorption, forgetting and plasticity to shift type, with message passing and features isolated | **Still open.** CGMARL reports AF/AP per sequence, but its sequences differ in graph, size and number of tasks, so types are not comparable; it has a no-GNN ablation only for single-task performance (Tab. 3). | Keep. Add 2608.08673 as a precedent where task similarity did *not* significantly explain forgetting (tabular Q-learning on graphs). This makes H2's "no direction predicted" framing appropriate and a null result publishable. |
| **C3.** Pre-update predictor of per-action gain and forgetting for graph RL, leave-one-topology-out | **Still open, but the "pre-update" idea has a direct precedent.** Hidekel & Raviv predict the forgetting vector before any step (supervised, NTK). RL's Razor's predictor needs the trained policy. | Keep, worded as: "first-order / NTK-style pre-update forgetting prediction is known in supervised continual learning (Hidekel & Raviv); we test whether pre-update signals predict both gain and forgetting of **specific adaptation actions** for **RL graph policies**, **across unseen topologies**." Strongly consider an explicit NTK-style baseline (see open question Q2 below). |
| **C4.** Predicted-forgetting triage on a compute–retention Pareto front vs drift-triggered and scheduled retraining | **Still open, narrower.** Cost-aware retrain decisions exist (ADORN, RAR, RCCDA, Cara, When-to-Retrain); a magnitude-driven replay decision exists for model-based RL (2609.18167). None found uses predicted forgetting of old conditions for an RL controller, or tests on unseen topologies. | Keep. Add 2609.18167 to related work; it supports the recurrence motivation (λ_F) with evidence that forgetting old data is costly when regimes recur. |

### 4.2 Updated row set for proposal Table 2.1 (to replace / add)

| Area | Work | What it already does | What it does not do |
|---|---|---|---|
| Continual graph RL | CGMARL / GRAFO / FROG (Marzi et al., arXiv 2610.10302, Oct 2026) | Formal continual graph MARL; taxonomy TS / CS / GFS separating topology, connectivity and static graph-feature changes; shows forgetting; frozen-encoder FROG + L2/EWC/MAS; AFP/AF/AP | Demand shift; matched magnitude across types; fixed-reward setting; single-agent packet routing on real networks; forgetting prediction; adaptation decision; compute analysis |
| Replay decision under dynamics shift | Replay retention in model-based RL (arXiv 2609.18167, 2026) | Decides whether to keep old replay from estimated change magnitude and age–staleness; shows recurrence makes forgetting costly | Graph policies; prediction of forgetting or gain per action; generalisation to unseen conditions (stated by authors as future work) |
| Pre-update forgetting prediction | Hidekel & Raviv (arXiv 2606.18024, ICML 2026 workshop) | Closed-form NTK predictor of the forgetting vector before any gradient step; exact for linear heads | RL; graph policies; environment shift; gain prediction; decisions |
| Forgetting vs similarity in RL | Thesis, arXiv 2608.08673 | Tests task similarity vs forgetting on graph tasks with tabular Q-learning; finds no significant independent effect | Deep/GNN policies; separated shift types |
| Gradient geometry and forgetting in RL | arXiv 2606.02398 (2026) | Shows global gradient cosine can be near zero while degradation is large; localised conflict | Pre-update prediction; graph policies |
| Continual DRL for networks | Lozano-Cuadra et al. 2024 (satellite routing); Park et al. 2025 (forwarding, fine-tune "when needed" by manual judgement) | Continual DRL in networking | Separation of shift types; forgetting prediction; automatic adaptation decision |

### 4.3 Wording rule (unchanged)
Do not write "first" anywhere. With CGMARL using "the first CGMARL benchmark", a reviewer from that group is likely; we should position ourselves as complementary (routing, demand shift, matched magnitude, prediction, triage).

---

## 5. Close-reading notes that affect implementation

### 5.1 CGMARL (full read)
- **Metrics to adopt as secondary outputs** (cheap, aids comparability): AFP = (1/K)Σ_j R_{K,j}; AF = (1/(K−1))Σ_{j<K}(R_{K,j} − R_{j,j}) (negative = forgetting); AP = (1/K)Σ_j R_{j,j}. Note their AF uses R_{j,j}, our F_i uses max_{j<K} A_{i,j}. Both can be computed from the same A matrix. Recommendation: report both, mark ours primary.
- **No-GNN ablation precedent:** their Tab. 3 shows the no-message-passing variant fails single tasks. Our neighbour-MLP baseline plays the same role and should be reported the same way (single-regime performance first).
- **Frozen-encoder baseline (FROG):** directly applicable to our setting (freeze GraphSAGE after stage 1, adapt the head). It is not in proposal §6.2. Proposed as an optional extra CL method (open question Q3).
- **Hyperparameter tuning realism:** they tune CL methods only on the first 2 tasks (k-percent tuning). This matches our "tune on validation only" rule and can be cited.
- **Task IDs:** they use task-incremental learning with task IDs and separate heads. Our proposal implicitly uses a single head with no task ID (the router does not know the regime). That is harder and more realistic; state this difference in the paper.

### 5.2 RL's Razor (full read of v1)
- KL direction in the paper: **forward KL, E_{x∼τ}[KL(π₀‖π)]** on new-task inputs, π₀ = policy before fine-tuning. Proposal §7.2 second tier uses KL(π₀‖π) on R_new states, which **matches**.
- Measured on the **fine-tuned** model; the paper never claims pre-update prediction. Proposal §2.1 already states "during or after", which is correct.
- Their per-step analysis (App. C.3) correlates the cosine between each update and the old-task loss gradient with forgetting. This is the closest precedent for our gradient-interference feature, but it is computed **per training step**, not before training.
- Their LLM-scale fit (R² = 0.71) is much weaker than the toy (0.96). This is a reason to expect our labels to be noisy, which supports the ρ_rel-first design.
- arXiv shows only v1. **Venue "ICLR 2026" could not be confirmed** from arXiv metadata or from the search; verify on OpenReview before citing.

### 5.3 Other implications
- **Gradient interference feature (proposal §7.2):** 2606.02398 reports near-orthogonal full-model gradients alongside large degradation. A single global cosine may therefore be a weak feature. A cheap fix is to compute the cosine **per parameter block** (GNN encoder, policy head, value head) as well as globally. This is a small extension, not a change of design (open question Q4).
- **Recurrence (Q-REV, λ_F):** 2609.18167 gives external evidence that the cost of forgetting shows mainly when regimes recur. This supports Q-REV and the λ_F sweep as designed.

---

## 6. Reference check (proposal §18), against arXiv `/abs/` metadata

| Ref | Proposal says | arXiv metadata says | Action |
|---|---|---|---|
| 1 CGMARL | as cited | Title, 6 authors, 2026-10-07 confirmed; v1 only | OK |
| 2 RL's Razor | ICLR 2026 | Title/authors confirmed; v1 only (2025-09-04); no venue in comments | **Verify ICLR 2026 on OpenReview** |
| 3 Jin & Ren | arXiv 2024 | "NeurIPS 2025" in comments | Cite as NeurIPS 2025 |
| 4 Hidekel & Raviv | arXiv 2026 | "Accepted to the ICML 2026 Workshop on Continual Adaptation at Scale" | Cite as ICML 2026 workshop |
| 5 Lou et al. | KL drift ↔ forgetting in RL fine-tuning of multimodal LLMs | Visual class/domain-incremental learning with RL fine-tuning (GRPO); "Accepted by NeurIPS 2026" | Reword setting; add venue |
| 6 Almasan et al. | Computer Communications 2022 | arXiv metadata gives no venue | Verify journal version |
| 7 Lozano-Cuadra et al. | "verify title and venue" | **"Continual Deep Reinforcement Learning for Decentralized Satellite Routing"**, Lozano-Cuadra, Soret, Leyva-Mayorga, Popovski, 2024 | Use this title; venue still unverified |
| 8 Park et al. | "Continual learning for DRL-based forwarding across network scenarios" | **"Continual Learning to Generalize Forwarding Strategies for Diverse Mobile Wireless Networks"**, Park, Manfredi, Zhang, Liu et al., 2025 | **Fix title** |
| 9 He & Liu | "Understanding and Exploiting Plasticity for Non-stationary Network Resource Adaptation" | **"Silent Neuron Theory and Plasticity Preservation for Deep Reinforcement Learning in Adaptive Video Streaming"**, accepted by IEEE Transactions on Mobile Computing | **Fix title and venue**; the paper is about adaptive video streaming |
| 11 ER-GNN, 12 TWP | AAAI 2021 | TWP: "Accepted by AAAI 2021"; ER-GNN arXiv gives no venue | Verify ER-GNN venue |
| 13 Abbas et al. | CoLLAs 2023 (PMLR) | not on arXiv list checked | Verify on PMLR |
| 14 Lyle et al. | ICML 2023 | "Accepted to ICML 2023 (oral)" | OK |
| 15 Klein et al., 16 Plasticine | 2024 / 2025 | titles confirmed | OK |
| 18 RCCDA | 2025 | "Accepted to NeurIPS 2025" | Add venue |
| 19 ADORN | Subudhi et al. 2026 | confirmed, 2026-07-09 | OK |
| 20 RAR | no authors | **Sadeghian, Shafaei, Hadibeik, Khalaj**; submitted to Data Mining and Knowledge Discovery | Add authors; it is a preprint |
| 26, 27, 29, 30 | as cited | confirmed | OK |
| 10, 17, 21–25, 28 | not arXiv / not checked | — | Check by hand (PMLR, Neurocomputing, SDM, KDD, Networks, JSAC, CCR, PNAS) |

New references to add: arXiv 2609.18167; 2608.08673; 2606.02398; 2608.19488 (When to Retrain); 2310.04216 (Cara); 2607.04364 (RL Forgets!); 2605.12998 (DRIFT, supervised CGL benchmark, optional).

---

## 7. Still to do by hand (cannot be done from this container)
1. Run the Section 13 queries in **Google Scholar, IEEE Xplore, ACM DL, Scopus**, and record hit counts. IEEE Xplore matters most for networking work such as continual GNN-DRL routing in TNSM/JSAC.
2. Check **forward citations** of CGMARL, RL's Razor, Hidekel & Raviv and Almasan et al. in Google Scholar.
3. Confirm the venue of RL's Razor (OpenReview, ICLR 2026).
4. Set monthly arXiv alerts for: "continual" + "graph" + "reinforcement learning"; "forgetting" + "predict"; "retrain" + "drift" + "reinforcement learning".
