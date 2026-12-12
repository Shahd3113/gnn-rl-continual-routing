# Which Network Changes Make GNN Routing Policies Forget, and Can We Tell Before Adapting?
## Shift-Aware Forgetting Early Warning for Continual Graph Reinforcement Learning

**Project:** GNN + RL Undergraduate Project Assignment, Project 7 (Continual Graph RL for Evolving Networks), extended toward a Q1 journal submission
**Document type:** Research proposal and experimental protocol
**Status:** Proposal only. No experiments have been run, and nothing here is an empirical result.

---

## 0. Summary

A GNN routing policy trained with RL meets a changed network: links fail, capacities are upgraded, traffic moves. The operator has three options: keep the policy as it is, adapt it briefly while replaying some old experience, or run a larger retraining. Today that choice is made blindly. Either the policy is retrained on a schedule, or someone retrains after performance drops and only then finds out that adaptation erased what the policy knew about earlier conditions.

This project does two things.

**Part A — Attribution study.** On several real network topologies, with real traffic matrices where they exist, we apply three kinds of change separately: topology (S1), link attributes (S2) and traffic demand (S3). For each we measure how much a GNN–PPO routing policy keeps without any update (*absorption*), how much it forgets of earlier conditions after it adapts (*forgetting*), and how quickly it adapts (*plasticity*). A message-passing ablation and a feature ablation separate what the graph encoder contributes from what a hand-made distance feature contributes.

**Part B — Forgetting Early Warning (FEW).** Using signals that can be computed **before any gradient update** on the new condition (shift descriptors, zero-shot behaviour, representation shift, gradient interference), we train a light predictor of what each adaptation action would **gain** on the new condition and how much it would **forget** of earlier ones. It feeds a three-level triage that weighs the two against training cost: 🟢 keep, 🟡 short adaptation + replay, 🔴 larger retraining. The predictor is tested on **topologies it has never seen**. The triage is judged by the compute it saves at matched performance and retention, against always-retrain, periodic retraining, drift-detector triggers and an oracle.

Part A meets every requirement of the course assignment by itself. Part B turns the work from "what happened" into "what to do", which is the step needed for a journal paper.

---

## 1. Motivation

1. **The forgetting assumption has not been tested for graph routing policies.** GNN encoders such as GraphSAGE are inductive and are designed to run on graphs they have not seen. A topology change may therefore be absorbed with little loss, while a change in link attributes or traffic may not. Methods against forgetting are usually proposed without first showing which kind of change causes it.
2. **Supervised evidence says structure matters.** In node-wise continual graph learning, structural shift adds a second forgetting event on top of training on the new task (Su et al., CoLLAs 2024). Whether this carries over to RL, where the agent also shapes its own data, is open.
3. **Adaptation decisions are made blindly.** In practice a learned controller is retrained on a schedule or after performance drops. Neither rule knows in advance how much the policy would gain on the new condition or how much it would forget of old ones. Both quantities matter, because old conditions recur: links come back after repair, and traffic follows daily and weekly cycles.
4. **Operational value.** If gain and forgetting can be predicted from cheap signals before any update, an operator can skip unnecessary adaptation, choose a light update when it is enough, and reserve full retraining for changes that need it.

---

## 2. Related work and novelty boundary

### 2.1 Closest work by area

| Area | Work | What it already does | What it does not do |
|---|---|---|---|
| Continual graph RL | **CGMARL / GRAFO** (Marzi et al., arXiv 2610.10302, Oct 2026) | First benchmark for continual graph multi-agent RL; tasks differ in structure (e.g., power-grid topologies, formation layouts); shows forgetting occurs; proposes a frozen graph encoder (FROG) combined with existing CL methods | Single-agent packet routing; separation of topology, attribute and demand shift; prediction of forgetting; adaptation triage. **Read the full paper before submission**, in particular its shift definitions and metrics |
| GNN + DRL routing | Almasan et al. (Computer Communications 2022); RouteNet line | GNN routing that generalises to unseen topologies | Continual training; forgetting; plasticity |
| Continual DRL for networks | Lozano-Cuadra et al. (satellite routing, 2024); Park et al. 2025 (continual DRL forwarding); He & Liu 2025 (plasticity in network resource adaptation) | Continual or non-stationary DRL in networking | Separation of shift types; GNN message passing isolated; forgetting prediction |
| Continual graph learning (supervised) | ER-GNN, TWP (AAAI 2021); Su et al. (CoLLAs 2024) | Forgetting on evolving graphs. Su et al. show structural shift adds a second forgetting event | Sequential decision-making |
| Plasticity in deep RL | Abbas et al. 2023; Lyle et al. 2023; Klein et al. survey 2024; Plasticine 2025 | Diagnostics and mitigations for plasticity loss | Graph policies; graph-structured shift |
| Predicting forgetting | **RL's Razor** (Shenfeld, Pari, Agrawal; ICLR 2026): forgetting is predicted by KL(π₀‖π) on the new task, measured *during or after* fine-tuning. Jin & Ren (2024): predict which upstream examples an LLM forgets on unseen tasks via matrix completion. Hidekel & Raviv (arXiv 2606.18024, 2026): closed-form NTK predictor of the forgetting vector before any gradient step, exact for linear-head PEFT. Lou et al. (arXiv 2605.09640, 2026): KL drift correlates with forgetting in RL fine-tuning of multimodal LLMs | The core idea that forgetting is predictable is **not new** | RL policies on graphs; prediction from network-shift descriptors; prediction tested across unseen topologies; prediction used to choose an adaptation mode |
| When to retrain | Žliobaitė et al. 2015 (return-on-investment of updates); RCCDA (Piaseczny et al. 2025, Lyapunov budgeted updates); ADORN (O-RAN, 2026, Q-learning retraining decisions); "Retrain, Alert, or Rollback?" (arXiv 2611.02251, 2026); network digital-twin drift triggers | Cost-aware retraining decisions under concept drift, mostly for supervised predictors | **Retention of old conditions** as part of the decision; RL routing policies; triage driven by predicted forgetting rather than detected drift alone |

### 2.2 What is claimed, and what is not

**Not claimed as new:** GNN + PPO; experience replay; EWC; the idea that forgetting can be predicted; the idea that retraining should be cost-aware; any dataset.

**Claimed (provisional until the systematic search in Section 13):**
1. A controlled protocol that separates topology, attribute and demand shift for continual GNN routing, across several real topologies with real traffic where available, with shift magnitude measured independently of the learned policy.
2. A measured attribution of absorption, forgetting and plasticity to shift type, with message passing and hand-made features isolated.
3. A pre-update predictor of per-action gain and forgetting for graph RL policies, evaluated **leave-one-topology-out** and against a zero-shot-only predictor, with label reliability reported as its ceiling.
4. A predicted-forgetting triage for adaptation, evaluated on a compute–retention Pareto front against drift-triggered and scheduled retraining.

Do not write "first" anywhere in the paper.

---

## 3. Research questions and hypotheses

### Part A — Attribution
- **RQ1 (absorption).** How much normalised performance does a GNN–PPO routing policy keep, with no update, under S1, S2 and S3 at matched magnitude? How much of that comes from message passing, and how much from the distance feature?
- **RQ2 (forgetting).** After the policy adapts to a new regime, how much does it forget of earlier regimes under each shift type?
- **RQ3 (plasticity).** Does adaptation speed decline over long shift sequences, and do plasticity diagnostics track the decline?

### Part B — Early warning
- **RQ4 (predictability).** For each adaptation action, can its gain on the new regime and its forgetting of old regimes be predicted from signals available before any update? Does the prediction carry over to unseen topologies, unseen shift types and policies with longer training histories? Does it beat a predictor that uses the zero-shot drop alone?
- **RQ5 (value).** Does FEW-based triage reach the same performance and retention as always-retrain with less training compute, and does it beat drift-triggered and scheduled retraining on the compute–retention Pareto front?

### Hypotheses (to test; not findings)
- **H1.** Under S1, GNN–PPO absorbs more than the neighbour-MLP–PPO. The gap shrinks when the distance feature is given to both. *Rejected if* the paired 95% CI of the absorption gap includes zero with and without the feature.
- **H2.** At matched magnitude, forgetting differs between shift types. No direction is predicted. *Tested* with a paired Friedman test across S1/S2/S3 and Holm-corrected post-hoc comparisons.
- **H3.** Adaptation speed declines across a 12-stage sequence under plain fine-tuning.
- **H4.** On held-out topologies, the pre-update predictor reaches Spearman ρ ≥ ρ* between predicted and measured y_F(adapt+replay) and y_G(adapt+replay), where ρ* = min(0.6, 0.75 × √ρ_rel) and ρ_rel is the split-seed label reliability (Section 7.1). Below ρ*, Part B is reported as a negative result.
- **H5.** Gradient-interference and representation-shift features add predictive value beyond (a) the zero-shot drop alone and (b) shift descriptors alone (nested-model comparison on held-out topologies).
- **H6.** FEW triage uses significantly fewer training steps than always-retrain at a pre-registered tolerance of ≤ 2 percentage points loss in normalised delivery rate and in retention.

---

## 4. Problem formulation

### 4.1 Routing MDP
At time *t* the network is G_t = (V_t, E_t, X_t). An episode samples a source–destination pair (s, d) from the current traffic distribution D_t and injects one packet. At each step the packet is at node v_t. The agent selects a next hop a_t ∈ N_t(v_t). Background traffic drawn from D_t loads link queues. The episode ends at delivery, drop, or H_max hops (H_max = 4 × graph diameter, capped at 50).

### 4.2 Observation
- **Node:** is-current, is-destination, normalised degree, queue occupancy; *optional* hop distance to destination (experimental factor F-dist).
- **Edge:** normalised capacity, simulated propagation latency, current queue load.
- **Global:** mean link utilisation over a recent window.
- The policy sees a k-hop subgraph around the current node (k ∈ {2, 3}) plus the destination indicator.
- Future edges, future traffic and future failures are never observed.

### 4.3 Action and masking
Pick one available neighbour. The mask removes absent links, failed links and visited nodes. If no valid neighbour remains, the packet is dropped.

### 4.4 Reward
- Delivery: r = 1.0 − 0.01·h − 0.10·q
- Valid hop: r = −0.02 − 0.10·q
- Drop or failure: r = −1.0

Here *h* is normalised per-hop latency and *q* the normalised queue load of the chosen link. The reward **function** is identical across all regimes, γ = 0.99, and a ±50% weight sensitivity analysis is run.

### 4.5 Normalised performance
Raw delivery rate depends on how hard a regime is. Every reported score is therefore normalised **within its regime**:

P_norm(π, R) = metric(π, R) / metric(Dijkstra_R, R)

where Dijkstra_R is queue-aware Dijkstra re-planned on regime R. Delivery rate uses this ratio directly. Latency uses the inverse ratio. This removes regime difficulty from comparisons across shift types.

---

## 5. Data, simulator and shift protocol

### 5.1 Topologies and traffic

| Network | Source | Size (approx.) | Traffic | Role |
|---|---|---|---|---|
| Abilene | SNDlib / Abilene TM dataset | 12 nodes, 15 links | **Real** traffic matrices, 5-min resolution over months | Natural demand shift (diurnal, weekly) |
| GÉANT | SNDlib (TOTEM data) | 22–23 nodes, ~36–38 links | **Real** traffic matrices, 15-min resolution over months | Natural demand shift |
| Germany50 | SNDlib | 50 nodes, 88 links | Real/derived matrices (check availability) | Mid-size validation |
| 3–4 Topology Zoo networks (e.g., Cogent, GtsCe, Interoute, UsCarrier) | Internet Topology Zoo | 40–200 nodes | Gravity-model synthetic, calibrated on Abilene/GÉANT statistics | Held-out topologies for generalisation |
| AS-733 subgraphs | SNAP | 200–500-node subgraphs extracted by BFS from a fixed seed set | Gravity-model synthetic | **Natural topology drift** over 733 daily snapshots |

Before using any dataset, verify node/link counts, resolution and licence or terms on the source page; the figures above are approximate and partly from memory. Every simulated variable (capacity where not given, latency, failures, background traffic for synthetic networks) is labelled as synthetic in the report.

**Topology split for generalisation:** the networks are divided into *train topologies* (used to train policies and to generate predictor training data) and *held-out topologies* (used only to test the predictor and the triage). Leave-one-topology-out cross-validation is used for the predictor.

**Temporal split** for Abilene, GÉANT and AS-733: chronological 70/15/15 for train/validation/test. Never random.

### 5.2 Simulator
- Discrete-time packet-level simulator: per-link FIFO queues with capacity-dependent service, finite buffers, background traffic from D_t, random link failures with probability p_fail ∈ {0, 0.01, 0.05}.
- **Validation** (results go into the report):
  1. Single-link queueing delay versus the M/M/1 / M/D/1 closed form across utilisation levels.
  2. Network-wide delay versus a reference simulator (ns-3, or the OMNeT++-generated datasets of the GNNet / RouteNet challenges) on 2–3 small topologies; report correlation and error.
  3. Deterministic replay under fixed seeds.
- Common random numbers: all methods see identical requests, background traffic and failures in evaluation.

### 5.3 Shift types, defined by which part of the MDP they change

| Shift | What changes in the MDP | Generation (controlled) | Natural source |
|---|---|---|---|
| **S1 Topology** | Action sets N(v) and transition structure | Remove/add 5%, 10%, 20% of links or nodes (seeded); single-link and SRLG-style correlated failures | AS-733 snapshots separated by Δ days |
| **S2 Link attributes** | Transition dynamics: service rates and delays for the same topology | Capacity distribution changes (uniform ↔ heavy-tailed; degree-correlated ↔ anti-correlated); latency range changes | Simulated capacity upgrades |
| **S3 Demand** | Start-state distribution (which s–d pairs) and congestion dynamics; **the reward function is unchanged** | Gravity-model mass reassignment; hotspot moved to another region; load low/medium/high | Abilene/GÉANT real traffic matrices across time windows |

### 5.4 Measuring shift magnitude without the learned policy
1. **Stale-routing degradation (main measure):** compute queue-aware Dijkstra routes on the old regime, *freeze* the routing table, and evaluate it on the new regime. M = 1 − P_norm(frozen table, new regime). This measures how much the old solution stops working, independent of the learned policy and of how hard the new regime is.
   - **Removed links or nodes (S1).** A frozen table can point to a link that no longer exists. The main measure uses **local repair**: at the node where the next hop is missing, the packet takes the shortest detour (by current costs) to the next node on its original path that is still reachable, then resumes the frozen route; if no such node is reachable, it takes the shortest path to the destination. A **drop variant** (packet dropped at the missing link) is reported alongside. Without repair, any removed link would look like a very large shift.
   - **Added links or nodes.** The frozen table ignores them; packets destined for new nodes use local repair from the nearest node that has a frozen route.
2. **Descriptive measures (reported alongside):** graph edit fraction and Laplacian spectral distance for S1; Wasserstein distance between capacity distributions for S2; total-variation distance between demand distributions for S3.

Regimes are binned into small / medium / large magnitude by the main measure, so S1, S2 and S3 can be compared within the same bin.

### 5.5 Stage sequences (Part A)
| Sequence | Content | Purpose |
|---|---|---|
| Q-S1, Q-S2, Q-S3 | 6 regimes, one shift type only | Pure attribution |
| Q-MIX | 6 regimes, all types change | Realistic combined shift |
| Q-NAT-T | AS-733 contiguous blocks | Natural topology drift |
| Q-NAT-D | Abilene/GÉANT time windows | Natural demand drift |
| Q-REV | A→B→C→A→B→C | Recovery on revisited regimes |
| Q-LONG | 12 stages of Q-MIX | Plasticity (RQ3) |

A 2 × 2 design (S1 on/off × S3 on/off) at one magnitude tests interaction between shift types.

---

## 6. Policies and continual-learning methods

### 6.1 Encoders (same PPO, same budget)
- **GraphSAGE–PPO** (main); GAT–PPO (robustness check).
- **Neighbour-MLP–PPO:** a shared MLP scores each neighbour from [current-node features ‖ neighbour features ‖ edge features ‖ destination indicator] and a softmax runs over the neighbours. It sees the same local information without message passing, so GNN minus neighbour-MLP isolates message passing.
- Each encoder is run with and without the distance feature (factor F-dist).

### 6.2 Adaptation methods
Sequential fine-tuning; fine-tuning + uniform reservoir replay; fine-tuning + drift- and forgetting-aware replay (DFR, Section 6.3); EWC; shrink-and-perturb reset (plasticity baseline); retraining from scratch; joint training on all past regimes (non-deployable upper reference).

Replay always **re-runs the current policy** on stored old scenarios in the simulator, so PPO stays on-policy.

### 6.3 Drift- and forgetting-aware replay (DFR)
DFR is the replay rule used by the 🟡 and 🔴 actions. It is deliberately simple; the contribution of this project is the attribution study and the early warning, not the replay rule.

**Memory.**
- A fixed total budget B, counted in stored scenarios. One scenario = (graph snapshot ID or edit patch, attribute seed, demand seed).
- Scenarios are grouped by regime. In controlled sequences the regime is known. In natural sequences (AS-733, Abilene, GÉANT) regimes are found by k-means on a fingerprint vector (node and edge counts, degree quantiles, clustering coefficient, churn, capacity and demand summary statistics).
- Within a regime, scenarios are kept by reservoir sampling.

**Allocation at each replay draw.**
1. Drift d_k between the current regime and stored regime *k*: the stale-routing degradation M (Section 5.4) between the two.
2. Forgetting f_k: drop in normalised performance on regime *k*'s probe set since its best value.
3. Priority w_k = λ_d · norm(d_k) + λ_f · norm(f_k), with λ_d = λ_f = 0.5 at the start (tuned on validation).
4. Sample regime *k* with p(k) ∝ exp(τ · w_k), with a floor of 0.05 on every observed regime.
5. Sample a stored scenario from regime *k* and run the current policy on it in the simulator.

**Mixing.** Each PPO update uses a fixed share of replay episodes: 25% by default, 50% for the 🔴 action. Probe sets are reserved training-period episodes and are never used for gradient updates.

---

## 7. Part B: Forgetting Early Warning (FEW)

### 7.1 Shift events and labels
A *shift event* e = (current policy π with its training history, new regime R_new). Labels are measured **for each action the triage can take**, by applying that action to a copy of π:

```
For each shift event e and action a ∈ {keep, adapt+replay, retrain}:
  y_G(a) = P_norm(new regime | after a) − P_norm(new regime | zero-shot)
  y_F(a) = forgetting on old probe regimes after a
  c(a)   = training steps used by a
keep: y_G = y_F = c = 0 by definition.
Events are generated after 1, 3 and 5 training stages.
Label reliability (split-seed Spearman) is reported before any predictor
is trained; the H4 threshold is min(0.6, 0.75 × √reliability).
Zero-shot performance used as a feature and zero-shot performance used
to compute y_G are measured on disjoint seed sets.
```

- **Actions** are exactly those in Section 7.4: adapt+replay = 20k steps fine-tuning with DFR at 25% replay; retrain = 100k steps with DFR at 50% replay, starting from the current weights.
- **Old probe regimes** = every regime the policy was trained on before the event, weighted equally. y_F(a) is the mean drop in normalised performance across them.
- **Why gain, not zero-shot drop.** The zero-shot drop is computed from the same rollouts as the zero-shot features in Section 7.2, so predicting it would be trivial. The quantity a decision needs is what an action would *add*. Policies with low zero-shot performance have more room to gain, which is why a zero-shot-only predictor is a required baseline (Section 7.3).
- **Training history.** Events are generated from policies that have completed 1, 3 and 5 stages of a sequence. The triage in E6 acts on policies with long histories, and gradient interference depends on what the policy has already learned, so a predictor trained only on single-regime policies would not match deployment.
- **Label reliability.** Before any predictor is trained, each event's labels are measured with two disjoint seed groups. The Spearman correlation between the two groups (ρ_rel) is reported for y_G and y_F. ρ_rel measures label noise; the approximate ceiling for a predictor's correlation with the observed labels is √ρ_rel (classical attenuation bound; approximate for Spearman). ρ_rel describes a label averaged over one seed group; if the final labels average both groups, their reliability rises to 2ρ_rel / (1 + ρ_rel) (Spearman–Brown), and the ceiling is computed from that value instead. If ρ_rel < 0.4, labels are too noisy: increase seeds or adaptation length before continuing.
- **No shared noise between features and labels.** Zero-shot performance used as a feature and zero-shot performance used to compute y_G are measured on disjoint seed sets. Otherwise the same measurement noise would enter the feature with a positive sign and y_G with a negative sign, and the predictor would look better than it is (a regression-to-the-mean artefact).

**Event dataset:** for each train topology, about 40 base events (3 shift types × 3 magnitude bins × several draws, plus natural events from AS-733, Abilene and GÉANT) × 3 history lengths (1, 3, 5 stages) × 2 non-trivial actions × 3 seeds.

### 7.2 Pre-update features
All features use the current policy and a small batch of rollouts on R_new (e.g., 200 episodes), drawn with seeds disjoint from those used to compute y_G (Section 7.1). **No parameter update is made.**

| Group | Features | Cost |
|---|---|---|
| Shift descriptors | Edit fraction, spectral distance, capacity Wasserstein, demand TV, stale-routing degradation M | No rollouts |
| Behaviour | Zero-shot normalised delivery and latency; action-entropy change; disagreement rate with queue-aware Dijkstra on R_new | Evaluation rollouts only |
| Representation | Linear CKA between embeddings of old probe states and new states; Mahalanobis OOD score of new embeddings relative to old | Forward passes only |
| Gradient interference | Cosine between the PPO policy gradient on the R_new batch and on the old-probe batch; gradient-norm ratio. This is the empirical analogue of the cross-task kernel in NTK forgetting theory | One backward pass each, no step |
| Value | Value-prediction / TD error on R_new | Forward passes only |

**Second tier — cheap probe (reported separately):** take 5 gradient steps on a *copy*, then measure KL(π₀‖π) on R_new states (as in RL's Razor) and the drop on old probes. This costs a little training, so it is compared against the zero-update tier to see whether the extra signal is worth it.

### 7.3 Predictor
Kept small and interpretable: ridge regression and gradient-boosted trees predict y_G(a) and y_F(a) for each non-trivial action *a* (one model per target, with the action as an input feature). Feature importance by SHAP and by nested-model comparison (H5).

**Predictor baselines (all evaluated with the same protocols):**
- **Zero-shot only:** zero-shot normalised delivery and latency on R_new as the only inputs. This is the first comparison a reviewer will ask for.
- **Shift descriptors only.**
- **Stale-routing measure M alone.**
- **Mean predictor:** the training-set mean of each label (sanity floor).

**Evaluation protocols:**
1. **Leave-one-topology-out** (main).
2. **Leave-one-shift-type-out:** train on two types, test on the third.
3. **Temporal:** train on early AS-733 / Abilene events, test on later ones.
4. **History transfer:** train on events from 1-stage policies, test on 3- and 5-stage policies.

**Metrics:** Spearman ρ, R², MAE for y_G and y_F, each reported next to the label-reliability ceiling √ρ_rel; accuracy of the action the predictor would choose against the oracle action; calibration (expected calibration error) of predicted intervals.

### 7.4 Triage policy
| Level | Action | Training cost c(a) |
|---|---|---|
| 🟢 Keep | No update; monitor | 0 |
| 🟡 Adapt + replay | 20k steps fine-tuning with DFR (25% replay) | 20k steps |
| 🔴 Retrain | 100k steps with DFR (50% replay), from the current weights | 100k steps |

**Decision rule.** Keeping costs nothing and forgets nothing, but leaves the policy at its zero-shot level on the new regime. Adapting gains on the new regime but may forget old ones. The triage therefore weighs predicted gain against predicted forgetting and cost:

a* = argmax over a ∈ {keep, adapt+replay, retrain} of  ŷ_G(a) − λ_F · ŷ_F(a) − λ_c · c(a)

with keep scoring exactly 0. λ_F sets how much retention of old regimes matters (high when old conditions are expected to recur, e.g., links returning after repair or daily traffic cycles). λ_c sets the price of compute. Neither is tuned on held-out topologies: results are reported for a sweep of (λ_F, λ_c), giving a Pareto front of compute against performance and retention, not a single point.

### 7.5 Triage baselines
| Baseline | Description |
|---|---|
| Always keep | Never adapt |
| Always fine-tune | Fixed short fine-tune after every change |
| Always retrain | 🔴 action after every change |
| Periodic | Retrain every *k* changes |
| Performance trigger | Adapt when monitored delivery drops below a threshold (reactive) |
| Drift-detector trigger | ADWIN / Page–Hinkley on monitored performance or input statistics |
| Budgeted update policy | RCCDA-style threshold policy under a compute budget |
| Zero-shot triage | Same decision rule with the zero-shot-only predictor |
| Shift-descriptor triage | Same decision rule with the descriptor-only predictor |
| **Oracle triage** | Uses the true labels; upper bound |

### 7.6 Triage metrics
Total training steps and wall-clock; normalised performance on the new regime; retention on old regimes; SLA-like violations (time below 95% of Dijkstra-normalised delivery); compute saved vs always-retrain at matched tolerance (H6); regret against the oracle.

---

## 8. Baselines required by the assignment

| Assignment requirement | Baseline |
|---|---|
| Simple heuristic | Dijkstra (static costs) and queue-aware Dijkstra |
| RL without a GNN encoder | Neighbour-MLP–PPO |
| GNN-based non-RL | GraphSAGE trained by imitation of queue-aware Dijkstra |
| Proposed GNN + RL | GraphSAGE–PPO with continual methods |
| Ablation | F-dist on/off; message passing on/off; DFR components; FEW feature groups |

RL is not expected to beat Dijkstra on static additive costs. The questions concern adaptation, retention and adaptation cost under change.

---

## 9. Experiments

| ID | Question | Design | Main output |
|---|---|---|---|
| E0 | Simulator validity | Section 5.2 checks | Validation table |
| E1 | RQ1/H1 absorption | Train on R_old; zero-shot on S1/S2/S3 at 3 magnitudes; 2 encoders × F-dist on/off; all train topologies | Absorption vs magnitude curves per shift type |
| E2 | RQ2/H2 forgetting | Q-S1, Q-S2, Q-S3, Q-MIX, Q-NAT-T, Q-NAT-D with fine-tuning | A_{i,j} heatmaps; forgetting per shift type within magnitude bins |
| E3 | RQ3/H3 plasticity | Q-LONG; fine-tune vs replay vs shrink-and-perturb | Adaptation speed per stage + diagnostics |
| E4 | Continual methods | All methods on all sequences | Forgetting/average-performance table |
| E5 | RQ4/H4/H5 predictability | Label reliability first; then event dataset with leave-one-topology-out, leave-one-type-out, temporal and history-transfer protocols | ρ_rel; ρ, R², MAE vs the ceiling √ρ_rel; oracle-action accuracy; nested-model comparison against zero-shot-only and descriptor-only predictors |
| E6 | RQ5/H6 triage value | Streams of 30+ changes on held-out topologies; all triage baselines | Compute–retention Pareto fronts; compute saved at tolerance |
| E7 | Cost | All of the above | Wall-clock, memory, decision latency, predictor overhead |

### 9.1 Continual-learning metrics
With A_{i,j} the normalised performance on probe set *i* after stage *j* and *K* the final stage:
- **Forgetting:** F_i = max_{j<K} A_{i,j} − A_{i,K}
- **Zero-shot transfer:** A_{j,j−1}
- **Absorption ratio:** A_{j,j−1} / A_{j,j}
- **Adaptation speed:** steps to 90% of best validation normalised delivery
- **Recovery speed:** the same measure on revisited regimes (Q-REV)

### 9.2 Plasticity diagnostics
Dormant-unit ratio; effective rank of embeddings; weight and gradient norms; CKA drift on a fixed probe graph.

---

## 10. Ablations
1. F-dist on/off (main factor in E1–E2).
2. Message passing on/off (GraphSAGE vs neighbour-MLP).
3. k-hop radius 2 vs 3.
4. DFR: drift-only, forgetting-only, uniform; replay budget 8/16/32/64 per regime; replay fraction 10/25/50%.
5. FEW feature groups removed one at a time; zero-update tier vs cheap-probe tier.
6. FEW predictor class: ridge vs boosted trees.
7. Action length: adapt+replay at 10k vs 20k vs 40k steps (are predictions stable to how long the action runs?).
8. Reward weights ±50%.

---

## 11. Statistical protocol
- ≥ 5 seeds per configuration in Part A; ≥ 3 seeds per shift event for FEW labels.
- ≥ 30 paired evaluation scenario sets with common random numbers.
- Mean ± standard deviation and 95% paired bootstrap confidence intervals.
- Paired permutation or Wilcoxon tests; Friedman test for three-way shift comparison; Holm–Bonferroni correction across families.
- Equal environment-step and tuning budgets across learned methods; tuning on validation topologies and validation time windows only.
- Pre-register H1–H6, the H4 success threshold (ρ* = min(0.6, 0.75 × √ρ_rel)), the ρ_rel < 0.4 stop rule, the H6 tolerance (2 points), magnitude bins and the (λ_F, λ_c) sweep grid before running held-out evaluation (dated commit or OSF).
- Report every result, including failed hypotheses.

---

## 12. Compute plan
- Graphs ≤ 500 nodes and k-hop observation keep forward passes small; environments vectorised (8–32 parallel).
- **Part A (minimum):** 3 train topologies × 6 sequences × 3 methods × 5 seeds ≈ 270 runs of 300k steps.
- **Part B:** about 4 train topologies × 40 base events × 3 history lengths × 2 non-trivial actions × 3 seeds ≈ 2,880 adaptation runs (20k steps for adapt+replay, 100k for retrain), about 170M environment steps in total. Pre-trained histories are shared across events, so each history is trained once. Feature extraction is cheap.
- **Label-reliability pilot first:** 1 topology × 20 events × 1 history × 2 actions × 6 seeds (split into two groups of 3) to measure ρ_rel before scaling up.
- Rough throughput assumption: 300–1,000 environment steps per second per run with batched GNN inference. This must be measured in week 2 and the plan re-scaled. At 1,000 steps/s the Part B labels take about 48 GPU-hours; at 300 steps/s about 160. If throughput is low, cut in this order: retrain-action labels to 1 history length, then seeds to 2, then base events to 30 per topology. Cut topologies last, because cross-topology generalisation is the core claim.
- Software: PyTorch, PyTorch Geometric, Gymnasium, CleanRL-style single-file PPO, NetworkX, scikit-learn / LightGBM, SHAP, TensorBoard.

---

## 13. Novelty check before writing claims
Search Google Scholar, arXiv, IEEE Xplore, ACM DL and Scopus (if available). Record date, query, hits and the closest papers.

- "predict* forgetting" AND "reinforcement learning" AND (graph OR GNN OR routing)
- "forgetting prediction" AND "continual reinforcement learning"
- "when to retrain" AND ("reinforcement learning" OR DRL) AND (routing OR network)
- "drift" AND "retraining decision" AND "graph neural network"
- "continual" AND "graph reinforcement learning" AND (topology OR traffic) AND shift
- "transferability estimation" AND "reinforcement learning" AND graph
- "gradient interference" OR "gradient conflict" AND "forgetting" AND "reinforcement learning"
- Forward citations of CGMARL/GRAFO, RL's Razor, Hidekel & Raviv 2026, Almasan et al.

For each close paper, record: task; shift types and whether they are separated; whether forgetting is predicted, and when (before, during or after adaptation); whether prediction is tested on unseen environments; whether it drives a decision; and the evaluation protocol. If a paper already predicts forgetting before adaptation for graph RL across topologies, Part B narrows to the triage evaluation and the paper must say so.

---

## 14. Plan, gates and risks

### 14.1 Phases
| Phase | Weeks | Work | Output |
|---|---|---|---|
| 0 | 1 | Novelty search (Section 13); full reading of CGMARL and RL's Razor | Search log; updated novelty table |
| 1 | 2–3 | Data pipeline (Abilene, GÉANT, Zoo, AS-733 subgraphs); simulator; validation E0; Dijkstra baselines; throughput measurement | Validated environment |
| 2 | 4–5 | Shift generators; stale-routing magnitude calibration; GraphSAGE/neighbour-MLP PPO; imitation baseline | Regime library; single-regime policies |
| 3 | 6–8 | **Pilot** (train on one regime, zero-shot on S1/S2/S3), then the course scope: E0, E1, E2, and E4 with three methods only (fine-tuning, uniform replay, DFR) | **Course deliverable (Part A)**: code, Word report, slides |
| — | Gate A | Is there a clear difference between shift types, and is forgetting measurable? | Go / pivot decision |
| 4 | 9–11 | Label-reliability pilot; event dataset; FEW features; predictor and its baselines; E5 | ρ_rel; predictability results |
| — | Gate B | H4 met on held-out topologies? | Go to triage, or write Part B as a negative result |
| 5 | 12–14 | Triage; E6; E3; remaining ablations | Pareto fronts |
| 6 | 15–18 | Full-scale reruns, statistics, writing | Journal manuscript and artefact |

### 14.2 Risks
| Risk | Effect | Mitigation |
|---|---|---|
| No difference between shift types in the pilot | Part A's main story weakens | Reframe around natural drift (Q-NAT) and plasticity; the decision is made at week 6, not week 16 |
| Forgetting is negligible everywhere | y_F carries no signal | The triage reduces to predicting gain y_G against cost, which still decides when adaptation is worth it. Report the absence of forgetting as a finding |
| Labels are too noisy (ρ_rel < 0.4) | No predictor can pass H4 | Increase seeds or action length; if still noisy, report label noise itself as a finding about RL adaptation variance |
| Zero-shot-only predictor is as good as FEW | H5 rejected | Report it: a cheap zero-shot check would then be the practical recommendation, which is still useful to operators |
| FEW fails to transfer across topologies | H4 rejected | Report it; analyse which feature groups fail; fall back to per-topology prediction as a limited result |
| Labels depend on the action's length | Predictor learns an artefact | Ablation 7 |
| Too few real-traffic networks | Weak external validity | Calibrated gravity models; state the limitation plainly |
| Simulator realism questioned | Reviewer rejection | E0 validation against analytical queues and a reference simulator; all claims stated as conditional on the simulator |
| Concurrent work appears | Novelty loss | Monthly arXiv alerts on the Section 13 queries |
| Compute overrun | Incomplete grid | Section 12 cut order |

---

## 15. Expected contributions (if hypotheses hold; otherwise reported as negative evidence)
1. A protocol and open benchmark harness for continual GNN routing that separates topology, attribute and demand shift, with policy-independent magnitude measurement and normalised scoring.
2. An attribution of absorption, forgetting and plasticity to shift type, with message passing and hand-made features isolated.
3. A pre-update forgetting and adaptation-cost predictor for graph RL, validated on unseen topologies.
4. A predicted-forgetting triage that is compared on a compute–retention Pareto front with drift-triggered, scheduled and oracle strategies.

---

## 16. Target venues
Networking-oriented: IEEE Transactions on Network and Service Management; IEEE/ACM Transactions on Networking; Computer Networks (Elsevier); IEEE Journal on Selected Areas in Communications (special issues on ML for networking).
Method-oriented: IEEE Transactions on Neural Networks and Learning Systems; Neural Networks (Elsevier).

Check each journal's current quartile in JCR or SJR for the relevant subject category before choosing; quartiles were not verified here. Acceptance is not guaranteed. A workshop version of Part A (e.g., a continual-learning or ML-for-systems workshop) is a reasonable first step.

---

## 17. Repository structure

```
few-continual-graph-rl/
  README.md
  configs/
    topologies/        # abilene.yaml, geant.yaml, zoo_*.yaml, as733_sub.yaml
    sequences/         # q_s1, q_s2, q_s3, q_mix, q_nat_t, q_nat_d, q_rev, q_long
    triage/            # cost weights, thresholds search space
  data/
    raw/  processed/  manifests/
  src/
    data/              # loaders, splits, gravity model, subgraph extraction
    env/               # packet simulator, masking, reward, validation
    shifts/            # S1/S2/S3 generators, stale-routing magnitude
    policies/          # GraphSAGE-PPO, GAT-PPO, neighbour-MLP-PPO, imitation
    continual/         # finetune, reservoir, DFR, EWC, shrink-perturb, joint
    few/               # event generation, features, predictors, triage
    baselines/         # Dijkstra, queue-aware Dijkstra, drift detectors, RCCDA-style
    metrics/           # A_ij, forgetting, absorption, plasticity diagnostics
  scripts/
    prepare_data.py  validate_sim.py  calibrate_shifts.py
    train_partA.py  make_events.py  train_few.py  run_triage.py  make_figures.py
  results/
    tables/  figures/  logs/
  reports/
    proposal_v2.md  final_report.docx  slides.pptx  preregistration.md
```

---

## 18. References

1. T. Marzi, A. Hendawy, J. Peters, C. D'Eramo, A. Cini, C. Alippi. Continual Graph Multi-Agent Reinforcement Learning. arXiv:2610.10302, 2026. https://arxiv.org/abs/2610.10302
2. I. Shenfeld, J. Pari, P. Agrawal. RL's Razor: Why Online Reinforcement Learning Forgets Less. ICLR 2026. https://arxiv.org/abs/2509.04259
3. X. Jin, X. Ren. Demystifying Language Model Forgetting with Low-rank Example Associations. arXiv:2406.14026, 2024. https://arxiv.org/abs/2406.14026
4. I. N. Hidekel, D. Raviv. Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation. arXiv:2606.18024, 2026. https://arxiv.org/abs/2606.18024
5. M. Lou, H. Guo, L. Chen, Y. Yu. Overcoming Catastrophic Forgetting in Visual Continual Learning with Reinforcement Fine-Tuning. arXiv:2605.09640, 2026. https://arxiv.org/abs/2605.09640
6. P. Almasan et al. Deep Reinforcement Learning meets Graph Neural Networks: exploring a routing optimization use case. Computer Communications, 2022. https://arxiv.org/abs/1910.07421
7. Lozano-Cuadra et al. Continual deep reinforcement learning for satellite routing. 2024. https://arxiv.org/abs/2405.12308 (verify title and venue)
8. Park et al. Continual learning for DRL-based forwarding across network scenarios. 2025. https://arxiv.org/abs/2509.23913 (verify title and venue)
9. Z. He, Z. Liu. Understanding and Exploiting Plasticity for Non-stationary Network Resource Adaptation. 2025. https://arxiv.org/abs/2505.01584
10. J. Su, D. Zou, C. Wu. On the Limitation and Experience Replay for GNNs in Continual Learning. CoLLAs 2024, PMLR 274. https://proceedings.mlr.press/v274/su25a.html
11. F. Zhou, C. Cao. Overcoming Catastrophic Forgetting in Graph Neural Networks with Experience Replay. AAAI 2021. https://arxiv.org/abs/2003.09908
12. H. Liu, Y. Yang, X. Wang. Overcoming Catastrophic Forgetting in Graph Neural Networks. AAAI 2021. https://arxiv.org/abs/2012.06002
13. Z. Abbas, R. Zhao, J. Modayil, A. White, M. C. Machado. Loss of Plasticity in Continual Deep Reinforcement Learning. CoLLAs 2023. https://proceedings.mlr.press/v232/abbas23a.html
14. C. Lyle et al. Understanding Plasticity in Neural Networks. ICML 2023. https://arxiv.org/abs/2303.01486
15. T. Klein et al. Plasticity Loss in Deep Reinforcement Learning: A Survey. 2024. https://arxiv.org/abs/2411.04832
16. Plasticine: Accelerating Research in Plasticity-Motivated Deep Reinforcement Learning. 2025. https://arxiv.org/abs/2504.17490
17. I. Žliobaitė, M. Budka, F. Stahl. Towards cost-sensitive adaptation: when is it worth updating your predictive model? Neurocomputing, 2015. (verify)
18. A. Piaseczny et al. RCCDA: Adaptive Model Updates in the Presence of Concept Drift under a Constrained Resource Budget. 2025. https://arxiv.org/abs/2505.24149
19. A. K. Subudhi et al. ADORN: Adaptive Drift handling for Open RAN using Reinforcement Learning. arXiv:2607.08443, 2026. https://arxiv.org/abs/2607.08443
20. Retrain, Alert, or Rollback? A Three-Response Decision Framework for Production ML Under Concept Drift. arXiv:2611.02251, 2026. https://arxiv.org/abs/2611.02251
21. A. Bifet, R. Gavaldà. Learning from Time-Changing Data with Adaptive Windowing (ADWIN). SDM 2007.
22. J. Leskovec, J. Kleinberg, C. Faloutsos. Graphs over Time (AS-733). KDD 2005. https://snap.stanford.edu/data/as.html
23. S. Orlowski, R. Wessäly, M. Pióro, A. Tomaszewski. SNDlib 1.0 — Survivable Network Design Library. Networks, 2010. http://sndlib.zib.de
24. S. Knight et al. The Internet Topology Zoo. IEEE JSAC, 2011. http://www.topology-zoo.org
25. S. Uhlig et al. Providing public intradomain traffic matrices to the research community (GÉANT/TOTEM). ACM CCR, 2006.
26. W. Hamilton, R. Ying, J. Leskovec. Inductive Representation Learning on Large Graphs (GraphSAGE). NeurIPS 2017. https://arxiv.org/abs/1706.02216
27. J. Schulman et al. Proximal Policy Optimization Algorithms. 2017. https://arxiv.org/abs/1707.06347
28. J. Kirkpatrick et al. Overcoming catastrophic forgetting in neural networks (EWC). PNAS 2017.
29. J. Ash, R. Adams. On Warm-Starting Neural Network Training (shrink-and-perturb). NeurIPS 2020. https://arxiv.org/abs/1910.08475
30. S. Kornblith et al. Similarity of Neural Network Representations Revisited (CKA). ICML 2019. https://arxiv.org/abs/1905.00414

*Entries 7, 8, 17, 23–25 and some author lists were taken from search results or memory, not from the papers themselves. Check every bibliographic detail against the original before citing.*
