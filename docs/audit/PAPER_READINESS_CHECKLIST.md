# Paper readiness checklist

- **Date:** 2026-12-21.
- **Basis:** `FINAL_RESEARCH_AUDIT.md`.

## 1. Readiness table

| Dimension | Rating | Reason |
|---|---|---|
| Original requirements | **Mostly met** | Course deliverables M1–M9 are done. Gaps: team names, an uninformative adaptation-speed metric, mixed-machine wall times. The proposal's own hypotheses are unsupported or untested. |
| Research problem | **Clear** | When and how to adapt a learned router under network change, and at what cost. |
| Literature gap | **Weak / unverified** | First-pass search only (no Scholar, IEEE or Scopus; no forward citations). CGMARL (arXiv 2610.10302) needs a detailed comparison. |
| Novelty | **Low to moderate** | Empirical study; standard components; the novelty is the pre-registered, paired, cost-aware design and its negatives. |
| Methodology | **Good** | Paired seeds, committed criteria, independent verification. Weaknesses: one simulator; no failures; train-split natural windows. |
| Experimental coverage | **Thin** | 3 SNDlib families + AS-733; 3 seeds for PR. No EWC or joint-training reference; no ablations; no Q-LONG. |
| Baseline fairness | **Problem** | PR is compute-confounded (2.92× steps, 75× scenarios). The near-optimal Dijkstra baseline needs explicit discussion. |
| Statistical validity | **Adequate but low power** | Pre-registered NI test is INCONCLUSIVE. Cluster structure (12 / 3 clusters) weakens the descriptive CIs. |
| Reproducibility | **Strong** | Hashes, lock file, release ZIPs, byte-identical re-analysis. |
| Results and interpretation | **Mostly correct** | One interpretive error (AS-733 readout 6) is now corrected by erratum. The descriptive "PR better" wording must be softened. |
| Limitations | **Well documented, not yet consolidated** | Spread over many docs; needs one section in the paper. |
| Paper readiness | **Ready to write after one targeted experiment** | See §2. |

## 2. Answers

1. **Can we start writing?**
   - Yes. Sections 1–5 and all of the D1, Phase 3, natural and negative-result material can be written now.
   - Only the CL-vs-retraining discussion paragraph waits for C1 (about 2 h).
2. **Are the requirements fulfilled?**
   - Course requirements: yes, except the team names.
   - The original research hypotheses: no. They are honestly reported as unsupported.
3. **What is the strongest contribution?**
   - A pre-registered, paired, cost-aware comparison showing two things:
     - fine-tuning forgets little under these shifts, so replay adds no significant benefit;
     - periodic retraining's small, inconclusive gain costs about 3× the compute and 75× the stored scenarios, and does not recur on natural sequences.
   - Plus the negative findings on the GNN advantage and on learned keep-or-adapt predictors.
4. **What is the biggest weakness?**
   - Small effects on a narrow testbed (one simulator, four topologies, three seeds).
   - The compute confound in the retraining comparison.
   - A classical baseline (Dijkstra) that is already near-optimal.
5. **Is one experiment worth it?**
   - Yes: C1, compute-matched uniform replay, about 2 h in this container.
   - It removes the most direct reviewer objection that is fixable in budget.
   - It is exploratory and cannot change the INCONCLUSIVE decision.
6. **Which limitations must be acknowledged?**
   - A single flow-level simulator: no ns-3 validation, and queueing delay biased +8–14%.
   - p_fail = 0 (no failures).
   - Synthetic Zoo and AS-733 link attributes.
   - Natural windows drawn from the train split only; GÉANT has M = 0.
   - Only 3 seeds for PR and the single-regime runs; 12 and 3 independent clusters.
   - PR is compute- and memory-confounded (unless C1 runs).
   - PR's final stage is always zero-shot by design (period 2, K = 5).
   - No EWC, shrink-and-perturb or joint-training baselines; no ablations; no Q-LONG, Q-REV or GAT.
   - D1 controls risk on average only; 8 test topologies; H4′ test underpowered.
   - FEW failed Gate B; E6 was not run.
   - Torch-version sensitivity.
   - The literature search is incomplete.
   - The assignment text is not in the repository.
7. **What must be fixed before submission?**
   - (a) Add the team names: README, `team.json`, report and slides.
   - (b) Add the assignment text to `docs/`.
   - (c) Write one dated scope note listing the dropped proposal items.
   - (d) Erratum to `EXTENSION_NATURAL_PR_RESULTS.md` readout 6 — **done in this audit**.
   - (e) Report wall times only from same-machine runs; use step ratios across machines.
   - (f) Soften the descriptive PR wording; report the cluster bootstrap as a post-hoc sensitivity analysis.
   - (g) Disclose PR's structural zero-shot final stage.
   - (h) Complete the literature search (Scholar/IEEE/Scopus plus forward citations of CGMARL and Almasan) and verify the journal quartiles.
   - (i) Add a paragraph on why learned routing, given that Dijkstra is near-optimal.

**Verdict: READY TO WRITE AFTER ONE TARGETED EXPERIMENT.** If the experiment is not approved, fall back to B (stop and write, with the compute confound stated as a primary limitation).

## 3. Manuscript roadmap (used under either verdict)

1. **Title / framing:** "Adapt, Replay, or Retrain? A Pre-registered Empirical Study of Learned Routing under Network Change". This is an empirical, negative-results-friendly framing.
2. **Introduction:** the problem, the cost question, and contributions phrased as findings (see `CONTRIBUTION_AND_NOVELTY_ASSESSMENT.md` §4).
3. **Related work:**
   - GNN-RL routing (Almasan, GDDR, TAGRL);
   - continual RL (CLEAR, EWC, plasticity loss);
   - CGMARL;
   - conformal risk control;
   - (pending the completed search).
4. **Setting:**
   - simulator and its validation limits;
   - topologies and shifts S1/S2/S3;
   - the M magnitude;
   - natural sequences.
5. **Methods:** frozen, FT, uniform, DFR, PR (and matched replay if C1 runs); D1 calibrated trigger.
6. **Protocol:** pre-registration timeline (commits), pairing, metrics, statistics, amendments (D1 A1) and deviations.
7. **Results:**
   - (a) adapt vs not adapt;
   - (b) forgetting and replay;
   - (c) CL vs retraining: pre-registered INCONCLUSIVE, cost table, cluster sensitivity, C1;
   - (d) natural sequences (exploratory);
   - (e) GNN vs MLP / F-dist;
   - (f) keep-or-adapt: FEW Gate B and D1.
8. **Discussion:**
   - when continual learning pays off;
   - why Dijkstra is near-optimal;
   - costs.
9. **Limitations** (the consolidated list in §2, item 6).
10. **Conclusion and reproducibility statement:** code, hashes, packages.
