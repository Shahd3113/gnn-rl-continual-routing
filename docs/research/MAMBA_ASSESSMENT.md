# Should Mamba be part of the FEW project? A research assessment

Status: **assessment only, nothing implemented.** No code, config or result of the experimental pipeline was changed for this document. The decision is the researcher's.

Date: 2026-12-14. Basis: proposal v3.1 (`docs/proposal_v3.md`), the code and results of Phases 0–3, and a web literature search on the same date (sources at the end). The search was a quick scan, not the systematic novelty check of proposal §13. "Not found" below means *not found in this scan*, not *does not exist*.

---

## 1. Short answer

**Do not add Mamba to the core of the paper.** Replacing the GraphSAGE encoder would invalidate Phases 2–3. Adding Mamba as one more encoder would answer a question the paper does not ask. Both add cost and reviewer surface without strengthening the two claimed contributions: attributing forgetting to shift type, and predicting forgetting before adaptation.

**One use has real research value: memory-based (in-context) adaptation as a fourth adaptation mode.** The final Phase 3 result (small forgetting, no significant type difference, Gate A pointing to a pivot) makes its *zero-gradient-cost gain* the main selling point, not its avoidance of forgetting. A policy with a recurrent state could adapt to a new network regime by updating its hidden state instead of its weights. That would be a *keep*-like action with some of the gain of *adapt*, and no weight-level forgetting by construction. It fits the paper's central question ("keep, adapt or retrain?") better than any encoder swap.

Two conditions apply:
- It must be framed as **in-context adaptation**, with Mamba as one memory model. A GRU control is mandatory, because published RL memory benchmarks often favour GRUs.
- It belongs **after Gate B**, as a Phase 5 extension or a follow-up paper. It should not enter Part A.

If the aim is a stronger single paper soon, the better investment is finishing Part B (FEW) as specified.

---

## 2. What Mamba would have to fit into

| Component (as implemented) | Property that matters for Mamba |
|---|---|
| Routing MDP (§4): one packet per episode, a decision at every hop | Episodes are short: a handful of hops, bounded by the hop limit. The observation already contains the live queue state. The per-hop decision is close to Markov, so there is little long history inside an episode to model. |
| Observation (§4.2): k-hop neighbourhood (k = 2) with node, edge and destination features, plus the F-dist feature | Graph inputs are small, local and **unordered**. Mamba's main advantage, linear-time modelling of very long *ordered* sequences, does not apply to them. |
| Encoder (§6.1): GraphSAGE vs neighbour-MLP, each with and without F-dist | The encoder factor exists **to isolate message passing**: H1 is "GNN minus neighbour-MLP". A third encoder family does not serve that contrast. |
| Continual methods (§6.2–6.3): FT, uniform replay, DFR; adaptation = gradient updates | All current adaptation happens **in weights**. No adaptation mode uses activations or memory. This is the gap Mamba could fill (§4 below). |
| FEW (§7): ridge / boosted trees on hand-crafted pre-update features; H4 ceiling √ρ_rel; H5 nested feature groups | The predictor is deliberately small and interpretable. There are only a few thousand events, and the labels are noisy. |
| Triage (§7.4): keep / adapt+replay / retrain | **Keep** costs nothing but gains nothing. **Adapt** gains but may forget. An action between the two is missing. |

The proposal says the paper does **not** claim a new architecture (§2.2). Its contributions are a protocol, an attribution, a predictor and a triage. Any Mamba component must strengthen one of these four, or it is a detour.

---

## 3. Candidate roles, assessed

| # | Role | Phase | Replace / complement / baseline | Novelty | Feasibility and cost | Effect on the paper | Verdict |
|---|---|---|---|---|---|---|---|
| R1 | **Graph-Mamba encoder** instead of GraphSAGE | 2–3 | Replace | Low: Graph-Mamba encoders already exist [1–3]. | Re-run Phases 2–3 (single-regime policies, E1, the 225-job E2/E4 sweep). Needs a node ordering of each k-hop neighbourhood. | **Harmful.** It invalidates H1's message-passing contrast and every Phase 3 result. Imposing an order breaks permutation invariance [3, 4], which is exactly what topology shift (S1) tests. | Reject |
| R1b | Graph-Mamba as an **extra encoder** (robustness check, like GAT) | 3 or 6 | Complement / baseline | Low | About one extra Phase 3 sweep per encoder, plus a CPU-only selective-scan implementation (the official kernels need CUDA) [15]. | Neutral to weak. An encoder bake-off is not a research question of this paper. | Optional at most; low priority |
| R2 | **Recurrent (Mamba) policy over hops** within an episode | 2–3 | Replace the feed-forward head | Low | Moderate | Little to gain: episodes are short and near-Markov. Long-context strengths are unused, and a GRU would do the same. | Reject |
| R3 | **Mamba memory across episodes → in-context adaptation to shifts** | 5 (after Gate B) or follow-up paper | Complement: a new adaptation mode and triage action | **Moderate to high in this domain.** In-context RL with SSMs exists [9–11], but I found no study of in-context adaptation of routing policies to network shift, and none that attributes it by shift type. | **High cost.** Meta-training over many regimes with long contexts, a GRU control, held-out topologies kept clean. On the order of several Phase 3 sweeps; GPU strongly preferred. | **Strong *if* it works.** It adds a principled answer to "adapt without forgetting": no weight change, so no weight forgetting. It also extends triage with a zero-gradient action. | **The only role worth considering**, with the conditions in §5 |
| R4 | **Mamba sequence encoder inside the FEW predictor** (pre-shift telemetry, training history) | 4 | Complement (a "learned features" arm next to hand-crafted ones) | Low to moderate | Cheap to train, but the data is small: about 40 base events × 3 histories × 2 actions × 3 seeds per topology. | Likely negative: overfitting, loss of the interpretability the proposal requires (SHAP, H5), and gains capped by the label-reliability ceiling √ρ_rel. | Not now; reconsider only if ρ_rel is high and hand-crafted features plateau |
| R5 | **Mamba drift detector / traffic forecaster** as a triage baseline | 5 | Baseline | Low: spatio-temporal Mamba forecasters are a crowded area [12–14]. | Moderate; only Q-NAT-D (Abilene, GÉANT) has real traffic sequences. | Makes the triage comparison fairer (a learned detector next to ADWIN and Page–Hinkley), but adds no novelty. | Optional strong baseline in Phase 5 |

### Why R1/R1b is not a contribution

The H1 test is GraphSAGE versus neighbour-MLP, with and without F-dist. On the final E1 run, the absorption gap at S1 nearly vanishes once F-dist is given (see the Phase 3 report). So the answer to "what makes the policy absorb topology change" is already about **inputs, not architecture**. A third architecture would not change that conclusion; it would only make the encoder table wider. Graph-Mamba's out-of-distribution and size generalisation is also unstudied as far as I could find [3, 4]. Using it in a paper whose core is topology shift would invite questions the paper cannot answer.

### Why R4 is premature

FEW's success criterion is H4: Spearman ρ ≥ min(0.6, 0.75 √ρ_rel) on held-out topologies. With a few thousand noisy events, a learned sequence encoder is more likely to fit seed noise than signal. The proposal also requires nested-feature evidence (H5), and an end-to-end encoder cannot give it. Revisit only if Phase 4 shows high label reliability and the hand-crafted features fall short of the ceiling.

---

## 4. The research gap R3 addresses

**Observation from this project.** Every adaptation mode in the proposal and the code (fine-tuning, replay, DFR, EWC, retraining) changes the **weights**. Forgetting is therefore possible in principle and has to be managed: replay, DFR, or the triage choosing *keep*.

**What the final Phase 3 run says** (`results/analysis_phase3/20261214T205318Z_seed0`, all 225 jobs):
- Fine-tuning forgetting is **measurable but small**: 0.017 P_norm, 95% CI [0.008, 0.028].
- It does **not differ significantly by shift type**: Q-S1 0.055, Q-S2 0.010, Q-S3 −0.009; Friedman p = 0.074.
- Replay lowers mean forgetting (uniform 0.009, DFR 0.010), but **no method comparison is significant** after Holm correction.
- The pre-set Gate A criteria therefore point to the §14.2 pivot: reframe around natural drift and plasticity. If forgetting stays small, the triage leans on **gain versus cost**.

This changes the case for R3:
- **Weaker:** "no weight forgetting by construction" (H8) is worth less when weight forgetting is already small at this budget.
- **Stronger:** an adaptation mode that **gains on the new regime with zero gradient steps** (H7, H9) attacks the cost side of the triage directly, which is where the pivot puts the emphasis.
- **Still relevant:** post-shift gaps are large enough to be worth closing. Zero-shot P_norm on a new stage is 0.72–0.83 on the controlled sequences, against learned A[j, j] of 0.81–0.88, and many E1 large-bin cells are far below 1.

**Gap.** For GNN routing policies, it is not known whether a regime change can be absorbed **in activations instead of weights**. That means a policy whose recurrent state summarises recent experience (delivery outcomes, queue patterns, failed hops) and conditions its decisions on it, with no gradient step. Nor is it known for which shift type this works:
- **S1 (topology):** the observation already shows the new topology locally. Memory may add little.
- **S2 (link attributes):** slower links or changed capacities only show up in outcomes over time. Memory should help most.
- **S3 (demand):** load patterns build up over time. Memory may help, and may also be fooled by transient bursts.

This is a falsifiable, shift-type-specific hypothesis. It fits Part A's attribution framing directly.

**Why an SSM, and specifically Mamba, is a reasonable memory model here:**
- **Input-dependent forgetting.** Mamba's selective state update (input-dependent step size) lets the state decay quickly when the input signals a change and persist otherwise [5, 9]. This is the mechanism a policy needs to discard a stale regime after a shift. It also gives a measurable quantity, the effective state decay around a shift event. That quantity could itself serve as a pre-update FEW feature.
- **Long contexts at linear cost.** Cross-episode memory needs hundreds to thousands of steps of context. SSMs scale linearly with context length, where attention scales quadratically. SSMs also run fast in RL with parallel scans and state resets [9, 10].
- **Evidence it works in RL:** algorithm distillation with Mamba outperformed a transformer on continuous meta-RL tasks [10]; S5 matched or beat GRUs on POPGym memory tasks and ran faster [9]; Mamba-2 world models are competitive in model-based RL [11].

**What the evidence does *not* show.** On POPGym, GRUs were the strongest general memory model [16]. No source I found shows Mamba beating a GRU for *online on-policy* RL. Any Mamba claim therefore needs a GRU arm of equal size and budget. The honest framing is "memory-based adaptation, with SSM and GRU memories", and **not** "Mamba improves routing".

**Possible hypotheses (not findings):**
- **H7.** A memory policy (meta-trained across regimes) recovers part of the post-shift performance gap within N episodes **without gradient updates**. The recovered fraction differs by shift type, largest for S2.
- **H8.** Because its weights do not change, the memory policy keeps old-regime performance (forgetting ≈ 0 by construction). Its cost appears instead as **context interference**: lower performance right after a switch back to an old regime, which can be measured.
- **H9.** Adding "adapt in context" as a triage action moves the compute–retention Pareto front (E6) beyond keep / adapt / retrain.

---

## 5. Feasibility, cost and risks of R3

| Item | Assessment |
|---|---|
| Data / environment | No new data. Uses the existing simulator, regimes and sequences. Episodes must be grouped into a continuing stream so the memory state persists across packets. That is a new environment wrapper; the existing environment stays unchanged. |
| Training | Meta-training over a distribution of regimes from the *train* topologies only, so that the held-out topology rules (§11, rule 5) still hold. Common in-context RL recipes (RL², algorithm distillation) need many tasks and long contexts. That is several times the Phase 3 sweep, which took about 6 hours on 4 CPU cores for 225 jobs. |
| Hardware | The official `mamba-ssm` kernels need CUDA. On CPU, a pure-PyTorch selective scan works but is slow [15]. A Kaggle GPU would be the practical target. A GRU arm runs fine on CPU. |
| Validity of current work | **Unaffected if done as a separate arm.** Phases 1–3 results, configs and code paths stay as they are. New code would live in new modules (`few/policies/memory.py`, a stream wrapper, a new experiment config) and would not alter existing runs. |
| Main risks | (a) The memory policy fails to meta-train on the regime distribution: a common outcome. Mitigation: the GRU arm, and a reduced pilot first. (b) Mamba ≈ GRU, so the Mamba-specific claim disappears. The in-context adaptation finding would still stand. (c) Scope creep that delays Part B, the paper's main novelty. Mitigation: schedule after Gate B only. |
| Effect on novelty | If H7/H8 hold, it adds a third contribution type: a weight-free adaptation mode with an attribution by shift type. That is stronger than any encoder change. If they fail, it is a clean negative result, but one that costs a lot of compute. |

---

## 6. Recommendation

1. **Phase 3 / Part A: no change.** Keep GraphSAGE / neighbour-MLP. Do not add a Graph-Mamba encoder. Current results stay valid.
2. **Phase 4 (FEW): no Mamba.** Run Part B as specified. Revisit a learned sequence-feature arm (R4) only if label reliability is high and hand-crafted features fall short of the ceiling.
3. **After Gate B: optionally run a small R3 pilot.**
   - Setup: one train topology; S2 and S3 sequences only; GRU vs Mamba memory, equal parameters and budget; one held-out topology for evaluation.
   - Go criterion, pre-registered before the pilot: the memory policy recovers at least a set fraction of the post-shift gap without gradient updates, with a CI that excludes 0.
   - Only on a "go" does R3 become a Phase 5 arm (a fourth triage action, H7–H9), or the seed of a follow-up paper.
4. **Optional:** R5 as an extra learned drift-detector baseline in E6, if compute allows.

**Bottom line:** Mamba *as an architecture* would add complexity without research benefit here. *Memory-based adaptation*, for which Mamba is one well-motivated memory model, is a genuine gap that matches the paper's question. It is worth a pilot after Part B, not a change to the current pipeline.

---

## Sources

1. Behrouz & Hashemi, *Graph Mamba: Towards Learning on Graphs with State Space Models*, arXiv 2402.08678. https://arxiv.org/pdf/2402.08678
2. Ben Atitallah et al., *Exploring Graph Mamba: A Comprehensive Survey on State-Space Models for Graph Learning*, arXiv 2412.18322. https://arxiv.org/html/2412.18322v1
3. Xu, *Graph-Mamba: A Survey of Selective State Space Models for Graph Learning*, CMES 148(2). https://www.techscience.com/CMES/v148n2/68573/html
4. On the lack of a natural node ordering and generalisation: arXiv 2603.12499. https://arxiv.org/html/2603.12499v1
5. Cheng et al., *Mamba-CL: Optimizing Selective State Space Model in Null Space for Continual Learning*, arXiv 2411.15469. https://arxiv.org/abs/2411.15469
6. Zhao & Gong, *Learning Mamba as a Continual Learner*, arXiv 2412.00776. https://arxiv.org/abs/2412.00776v1
7. Lee & Mahmoodi, *Inf-SSM*, arXiv 2505.18604. https://arxiv.org/html/2505.18604v1
8. Ota, *Decision Mamba: Reinforcement Learning via Sequence Modeling*, arXiv 2403.19925. https://arxiv.org/html/2403.19925v1; Lv et al., *Decision Mamba (multi-grained SSM)*, arXiv 2406.05427. https://arxiv.org/html/2406.05427v3
9. Lu et al., *Structured State Space Models for In-Context Reinforcement Learning*, arXiv 2303.03982. https://arxiv.org/html/2303.03982v3
10. *Scaling Algorithm Distillation for Continuous Control with Mamba*, arXiv 2506.13892. https://arxiv.org/html/2506.13892v1
11. *Drama: Mamba-Enabled Model-Based Reinforcement Learning Is Sample and Parameter Efficient*, ICLR 2025, arXiv 2410.08893. https://arxiv.org/html/2410.08893v2
12. *STG-Mamba*, arXiv 2403.12418. https://arxiv.org/pdf/2403.12418v3.pdf
13. *HiSTM: Hierarchical Spatiotemporal Mamba* (cellular traffic), arXiv 2508.09184. https://arxiv.org/html/2508.09184v1
14. *DyG-Mamba*, arXiv 2408.06966 (https://arxiv.org/pdf/2408.06966); *DyGMamba*, TMLR 2025, arXiv 2408.04713 (https://arxiv.org/html/2408.04713v1)
15. lite-mamba (pure-PyTorch selective scan), PyPI. https://pypi.org/project/lite-mamba/0.2.6/
16. Morad et al., *POPGym: Benchmarking Partially Observable Reinforcement Learning*, ICLR 2023, arXiv 2303.01859. https://arxiv.org/abs/2303.01859
17. *Mamba for Wireless Communications and Networking: Principles and Opportunities*, arXiv 2508.00403. https://arxiv.org/html/2508.00403v1
18. *Mamba Meets Scheduling* (Mamba in DRL for job-shop scheduling), arXiv 2602.21546. https://arxiv.org/html/2602.21546v1
19. Dohare et al., *Loss of plasticity in deep continual learning*, Nature 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/
