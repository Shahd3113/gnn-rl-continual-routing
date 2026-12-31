# Contribution and novelty assessment

- **Date:** 2026-12-21.
- **Basis:** the audit in `FINAL_RESEARCH_AUDIT.md`.
- **Labels:** **[file]** means read from a committed file. **[interpretation]** is my judgement. **[recommendation]** is what I propose.

## 1. Central problem and gap

**Problem [interpretation].** A learned (GNN + PPO) router is deployed on a network that keeps changing: its topology, link attributes and demand all shift. When should it adapt, how should it adapt, and what does each option cost, compared with periodic retraining from scratch?

**Gap.**
- Most GNN-RL routing work (Almasan et al., arXiv 1910.07421; GDDR; TAGRL) tests generalisation to unseen topologies at one point in time.
- Continual-RL work is rarely evaluated on evolving network graphs. CGMARL (arXiv 2610.10302) is the closest work and must be compared in detail.
- No study we found reports, under paired seeds and **pre-registered** criteria:
  - forgetting;
  - continual learning vs retraining;
  - the cost of adapting.
- **Caveat:** the literature search was a first pass only. There was no Scholar, IEEE or Scopus access and no forward-citation search (`docs/phase0_novelty_search.md`). "No study we found" must stay the wording until the search is completed.

## 2. Contributions, honestly classified

| Type | Contribution | Strength |
|---|---|---|
| Empirical | Paired, pre-registered comparison of frozen, FT, uniform replay, DFR and periodic retraining on 12 controlled shift sequences and 3 natural sequences, with forgetting, ACC over time, steps and stored scenarios. | **Main contribution.** Moderate. |
| Empirical (negative) | Forgetting under these shifts is small (FT 0.017), so replay gives no significant gain over FT (E2/E4). | Solid but modest. |
| Empirical (negative) | The GNN advantage under topology shift disappears once a distance feature is added (E1: +0.162 → −0.002). | Useful, and possibly the most citable single finding. |
| Empirical (negative) | Learned keep-or-adapt predictors (FEW) do not beat a simple zero-shot check (Gate B; D1 H2/H3). | Useful negative. |
| Empirical (negative) | On natural traffic with no shift (GÉANT, M = 0), every adaptation method is worse than not adapting (frozen − PR +0.011, 3 of 3 seeds). | Small but clear. |
| Methodological | Topology-level conformal risk control for an adapt trigger. It holds the miss rate on average (0.185 ≤ 0.20) but not per topology (3 of 8 exceed). | Modest; the guarantee is marginal. |
| Methodological | DFR (drift + forgetting weighted replay). | **Weak.** It is a replay variant with no significant gain and no ablation. Do not claim it as a contribution. |
| Practical | Periodic retraining's small, inconclusive controlled gain (+0.013) costs 2.92× the steps and 75× the stored scenarios, and does not recur on natural sequences. | **The most practically useful message**, provided the compute confound is addressed or stated. |
| Reproducibility | Pre-registration with committed criteria before results, an independent verifier, byte-identical re-analysis, SHA-pinned packages, and dated amendments. | Strong; above typical practice. |

**Novel versus reproduced [interpretation]**
- **Not novel:** GNN + PPO routing; replay; periodic retraining; conformal risk control as a technique.
- **Novel in combination:** the paired, pre-registered cost-aware comparison on evolving network graphs, and the documented negative results.

## 3. Is the framing right?

The proposed title is *"Performance–Compute–Memory Trade-offs of Adaptation Strategies in Evolving Networks"*. Judgement [interpretation]:

- It is **acceptable but slightly overstated**.
  - "Trade-offs" suggests a mapped Pareto front. In fact we have 5 points per setting, and the performance axis shows differences mostly within noise.
  - "Evolving networks" suggests real networks. We have one simulator and 4 topologies.
- **The honest finding is:** under the shifts we could generate or observe, the extra compute and memory of retraining buys little or nothing, and simple fine-tuning forgets little.

Alternative title [recommendation]:

> *"Does Continual Learning Pay Off for GNN-based Routing under Network Change? A Pre-registered, Cost-aware Study"*

or

> *"Adapt, Replay, or Retrain? A Pre-registered Empirical Study of Learned Routing under Network Change"*

**Type of work:** an **empirical, reproducible study with negative results**, not a methods paper.

## 4. Claims

### Strongest claims

1. On controlled shifts, every adaptation method beats no adaptation by about 0.08–0.10 final ACC (frozen 0.769 vs 0.853–0.871).
2. Forgetting of plain fine-tuning is small (0.017 [0.008, 0.028]). Replay and DFR are not significantly better than FT (no Holm-significant contrast).
3. Periodic retraining scored highest in the controlled setting, but the pre-registered non-inferiority test of replay against it was **INCONCLUSIVE**. Retraining used 2.92× the steps and 75× the stored scenarios.
4. On natural sequences, the controlled PR advantage was **not observed** (descriptive, exploratory). On a no-shift network (GÉANT), every adaptation was worse than not adapting.
5. A zero-shot performance check was at least as informative as the learned keep-or-adapt predictors tested.
6. A topology-level calibrated trigger controlled the miss rate on average over 8 unseen topologies, but not on each topology.
7. The GNN's transfer advantage over an MLP is explained by a distance feature.

### Claims to avoid

| Avoid | Why |
|---|---|
| "First" / "novel framework" | Literature search incomplete; components are standard. |
| "Replay is equivalent to retraining" / "statistically indistinguishable" | No equivalence test; 3 natural clusters. |
| "PR is better than continual learning" | Decision INCONCLUSIVE; compute confounded; cluster CI for uniform crosses 0. |
| "DFR improves over replay" | No significant difference; no ablation. |
| "FEW predicts when to adapt" | Gate B failed. |
| "Guaranteed risk control per topology" | 3 of 8 topologies exceed ε. |
| "Validated on real networks" / "real-world deployment" | Simulator only; synthetic attributes; train-split windows. |
| "GNNs generalise across topology changes" | E1 shows the feature, not the GNN, carries transfer. |
| "Continual RL is unnecessary" (as a general claim) | Only these shifts, budgets and topologies were tested. |

## 5. Q1-journal assessment (kept separate)

**Scientific quality [interpretation]: decent.**
- The process is rigorous: pre-registration, pairing, independent verification, honest negatives.
- The evidence is narrow: one simulator, 3 SNDlib families plus AS-733, 3 seeds for the key PR contrast, mostly null effects.

**Acceptance probability at a Q1 networking journal as is [interpretation]: low to moderate.**

Venues named in the proposal: TNSM, ToN, Computer Networks, JSAC, TNNLS. Their quartiles were **not verified**; check them in SJR/JCR before submission.

Reviewers will most likely raise:
- the near-optimal Dijkstra baseline: why learn at all?
- the compute confound;
- the missing EWC and joint-training baselines;
- the limited topologies;
- no ns-3 validation;
- a failed headline method.

What raises acceptance probability most, from feasible to infeasible:
1. Frame the work as a pre-registered empirical study of when continual learning pays off, not as a method.
2. Remove the compute confound (the one 2 h experiment).
3. Add EWC and a joint-training reference (days of work, not hours).
4. Add more topologies and real failure events (weeks).

**Better-fitting venues [recommendation].** Venues and tracks that value negative results and reproducibility, for example:
- a reproducibility or "lessons learned" track;
- a workshop on ML for networking;
- a datasets-and-benchmarks style track;

or a Q2 journal, if a Q1 is not required.
