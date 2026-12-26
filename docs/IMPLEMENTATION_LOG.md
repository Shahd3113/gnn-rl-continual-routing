# Implementation log

One dated entry per phase: what was done, decisions, deviations, known issues.

---

## 2026-12-12 — Phase 0: novelty search and close reading

**Scope** (proposal §14.1, Phase 0): novelty search (§13); full reading of CGMARL and RL's Razor; search log and updated novelty table. No code, no experiments.

**Done**
- Repository created (`git init`), proposal v3.1 copied to `docs/proposal_v3.md` without changes.
- 12 web searches covering the §13 query list; log in `docs/phase0_novelty_search.md` §2.
- Full-text reading of CGMARL (arXiv 2610.10302v1, incl. appendix) and RL's Razor (arXiv 2509.04259v1, incl. appendix).
- Partial reading (abstract, contributions, key sections) of 2606.18024, 2609.18167, 2608.08673, 2606.02398, 2509.23913.
- arXiv metadata check of all 21 arXiv references in proposal §18, plus 4 new ones.
- Updated novelty table and revised wording for claims C1–C4.

**Decisions**
- The proposal file is left unchanged. Suggested edits to §2 and §18 are listed in `docs/phase0_novelty_search.md` §4 and §6, to be applied only once the user approves.

**Deviations from the proposal**
- §13 asks for Google Scholar, IEEE Xplore, ACM DL and Scopus with hit counts. None of these is reachable from the container. A general web-search tool was used instead, and it gives no hit counts. These databases still need to be searched by hand.
- Forward citations were not checked (no citation index reachable).

**Environment notes (relevant for Phase 1)**
- Container: Python 3.13.18, 4 CPU cores, **no GPU**.
- Network: arxiv.org, sndlib.zib.de, snap.stanford.edu and www.topology-zoo.org were added to the allowed hosts on 2026-12-12 with the user's approval. The host for the Abilene traffic-matrix dataset is not yet identified or allowed.

**Known issues**
- RL's Razor venue (ICLR 2026) not confirmed.
- Reference titles for refs 8 and 9 in the proposal are wrong (see novelty doc §6).

### 2026-12-12 — Phase 0 addendum: reproducible notebook
- Added `notebooks/phase0_reproduce.ipynb` (requests + bs4 + pandas, CPU only, needs arxiv.org). It logs run metadata, checks the 21 arXiv references in proposal §18 against arXiv metadata, and checks 15 quotes from `docs/phase0_novelty_search.md` against the papers' full text. Has a `SMOKE` flag.
- Smoke run: 12 s, passed (2 refs, 2 quotes). Full run `results/phase0/20261212T210640Z/`: 21/21 references fetched, 0 failed; 3 titles flagged (2405.12308 similarity 0.89 — proposal title is a shortened form; 2509.23913 and 2505.01584 — wrong titles); 15/15 quotes found.
- Downloaded paper texts are written to `results/phase0/<run_id>/papers/` but excluded from git (arXiv licences do not all allow redistribution).

### 2026-12-12 — Phase 1: data pipeline, simulator, E0 validation, baselines, throughput (proposal §14.1)

**Built**
- Package `few` (`pyproject.toml`, src layout). Modules: `few.data` (download, SNDlib parser, topologies, AS-733 subgraphs, chronological splits, processing), `few.env` (network instance and background load, fast queue model, Gymnasium routing environment, packet-level reference simulator, traffic regimes), `few.baselines.dijkstra` (static, queue-aware, random-valid), `few.eval.harness` (eval seeds, episode runner, P_norm), `few.utils.runlog` (seeds, run directories, metadata).
- Scripts: `scripts/prepare_data.py`, `scripts/validate_sim.py` (E0), `scripts/benchmark_throughput.py`. Configs in `configs/experiments/` each have a `smoke` variant.
- Notebook `notebooks/phase1_data_sim_validation.ipynb`: data → tests → E0 → throughput, `SMOKE` flag. Executed here in smoke mode without errors.
- Tests: 25 passing (`pytest -q`, about 2 s).

**Data (verified from the files)**
- Abilene 12 nodes / 15 links, real capacities, coordinates; 48,096 TMs (5 min), 2004-03-01 to 2004-09-10; split 33,667 / 7,214 / 7,215.
- GÉANT 22 / 36, coordinates, no capacities; 11,460 TMs, 2005-05-04 to 2005-08-31; 687 all-zero TMs marked invalid (valid per split 7,399 / 1,719 / 1,655).
- Germany50 50 / 88; 288 TMs of one day.
- Topology Zoo (GitHub mirror of raw sources): Cogentco 197 / 243, GtsCe 149 / 193, Interoute 110 / 146, UsCarrier 158 / 189 (largest connected component). No coordinates or link speeds in these files.
- AS-733: 733 daily snapshots, 1997-11-08 to 2000-01-02; three 300-node BFS subgraph sequences (seeds 286, 577, 2514); 16 anomalous days marked invalid.

**E0 validation (full run `results/e0_validation/20261212T215006Z_seed0/`)**
- Single link vs M/D/1, loads 0.1–0.9: all within tolerance (largest relative error 3.4% at load 0.1, −1.0% at 0.9).
- Network, fast model vs packet-level reference, Abilene and GÉANT at loads 0.3 / 0.6 / 0.85: per-path delay Pearson ≥ 0.9999, mean absolute relative delay error ≤ 0.58%, per-arc queue Pearson ≥ 0.990. The fast model overestimates queueing delay by 8–14% (e.g. Abilene 0.85: 0.93 vs 0.85 ticks).
- Toy-ring test (`tests/test_reference.py`) at higher per-link load: the fast model overestimates network-mean queue by about 16%, and some downstream arcs by up to about 2× (small absolute values). This is the known bias of the independence approximation; the test pins its direction and bound.
- Determinism: identical replay from the same seed; all policies see identical scenarios (CRN).
- External validation against ns-3 / RouteNet: **not run** (datasets not obtained).

**Capacity sensitivity (same run, load 0.85, 300 episodes)**: queueing share of static-Dijkstra latency is small on Abilene and GÉANT (Abilene 0.21 / 0.10 / 0.08 / 0.04 for capacity_max 1 / 2 / 4 / 8; GÉANT 0.10 / 0.08 / 0.08 / 0.04) and larger on Germany50 (0.42 / 0.29 / 0.24 / 0.14). Static Dijkstra's latency P_norm vs queue-aware: 0.96–0.99 on Abilene/GÉANT, 0.73–0.96 on Germany50. Mean utilisation is low (0.06–0.36) because the busiest link is scaled to the target and real TMs are concentrated.

**Throughput (full run `results/throughput/20261212T215104Z_seed0/`, 1 CPU core, no GNN)**: 2,306–4,879 env steps/s with the random policy and 1,471–1,987 with queue-aware Dijkstra, over 7 topologies and k = 2, 3; observation build 0.06–0.10 ms.

**Deviations from the proposal** (each marked `# DEVIATION:` in code where it applies)
1. Zoo network "Cogent" is named `Cogentco` in Topology Zoo.
2. SNDlib now serves from `sndlib.put.poznan.pl`; www.topology-zoo.org returned 503, so the GitHub mirror of raw Zoo sources is used. Zoo latencies and capacities are therefore synthetic (uniform draws), not geographic.
3. AS-733 subgraphs: BFS from a mid-degree seed with a degree cap of 100. Plain BFS from a hub gives a star of diameter 2.
4. Invalid-sample masks (all-zero GÉANT TMs, anomalous AS-733 days) added; invalid samples are never used.
5. Gravity-model calibration on Abilene/GÉANT statistics is deferred to Phase 2 (`regimes.py`, DEVIATION pending).
6. Fast simulator = independent per-arc FIFO queues with Poisson arrivals (independence approximation), unified timing rule hop = (q + a)//c + L. The routed packet does not occupy its own service slot (it is weightless, like the reference probes).
7. Drop when the queue is full (q ≥ B); reaching H_max and dead ends are drops with r = −1.
8. Link failures drawn once per episode at reset.
9. Static Dijkstra cost = latency + 0.01 (hop tie-break); queue-aware cost = q/c + latency.
10. Real capacities are scaled relative to the largest link and rounded to integers in 1..capacity_max.
11. Node features have no "visited" flag (visited nodes are masked out instead); without the optional distance feature the destination is invisible beyond k hops.
12. GNN throughput not measured: PyTorch cannot be installed in this container (download.pytorch.org is blocked).

**Known issues / open**
- Queueing contributes little to latency on Abilene and GÉANT at the proposal's loads, so S2/S3 shifts may hardly matter there. Capacity and load calibration needs a decision before Phase 2.
- The committed E0 and throughput runs were produced from commit 40bbd06 with a clean tree (see each run's `meta.json`). E0 numbers are identical to a first run from the uncommitted tree (seeded); throughput timings vary by a few percent between runs.

### 2026-12-14 — Phase 2: shift generators, stale-routing magnitude, single-regime policies (proposal §14.1, weeks 4–5)

**Built**
- `few.shifts`:
  - `regime` holds the `Regime` dataclass (topology, per-edge capacity/latency/buffer, demand, absolute demand scale, family; save/load; node-name alignment), `make_base_regime` and `family_norms`, which gives fixed feature and reward normalisers per family.
  - `bases` builds real-TM base regimes and gravity base regimes. The gravity masses are calibrated on the Abilene and GÉANT train splits, which resolves Phase 1 deviation 5 for all Phase 2 regimes. `bases` also builds TM-window regimes and AS-733 snapshot regimes with hash-stable attributes.
  - `s1_topology` has remove links/nodes, add links/nodes and SRLG failures.
  - `s2_attributes` has capacity redraws (heavy/uniform), capacity–degree correlation, latency rescale and capacity upgrade.
  - `s3_demand` has mass reassignment, hotspot and load level.
  - `stale_routing` gives M = 1 − P_norm of a frozen queue-aware-Dijkstra next-hop table, in two variants: local repair (main) and drop.
  - `descriptive` gives edit fractions, the Laplacian spectral distance, attribute W1 and demand TV.
- `few.policies`:
  - `batching` collates k-hop subgraph observations into PyG batches.
  - `encoders` has an edge-aware GraphSAGE, a GATv2 variant and a neighbour-MLP, each an actor-critic with a masked categorical over neighbours.
  - `ppo` is a CleanRL-style PPO with vectorised envs. Training seeds are checked to lie below the evaluation range.
  - `imitation` is DAgger on queue-aware Dijkstra.
- Phase 1 modules extended without changing Phase 1 behaviour when the new options are unset: `NetworkInstance.demand_scale`, `EnvConfig.norms`, and `p_norm_paired` with the CALIBRATION/VALIDATION seed blocks in the harness. Phase 1 smoke E0 was rerun and gave a bit-identical determinism digest.
- Scripts and configs (each config has a `smoke` variant):
  - `scripts/calibrate_shifts.py` + `configs/experiments/shift_calibration.yaml`;
  - `scripts/train_single_regime.py` + `configs/experiments/single_regime.yaml`.
- Notebook `notebooks/phase2_shifts_policies.ipynb`, with `SMOKE`, `RUN_CALIBRATION` and `RUN_TRAINING` flags. It was executed in smoke mode in a Kaggle-like layout (`/kaggle/input` → `/kaggle/working`) without errors.
- Tests: 50 passing. 18 are new in `tests/test_shifts.py` and 7 in `tests/test_policies.py`.
- Stack: torch 2.15.0 and torch_geometric 2.8.1 here, both on CPU.

**Shift calibration (full run `results/shift_calibration/20261213T230140Z_seed0/`)**
- Scale: 1,420 shifted regimes (1,224 controlled, 124 Abilene/GÉANT TM windows, 60 AS-733, 12 identity controls), each with 300 calibration-block episodes. 4 GÉANT window references were skipped because their TMs are all zero. Wall time 1,188 s on 4 workers.
- Base settings: capacity_max {2, 8} × busiest-link load {0.6, 0.85}. Gravity σ_log_mass = 1.375 (train split).
- Mean M by type (S1 / S2 / S3):

  | Setting | S1 | S2 | S3 |
  |---|---|---|---|
  | c2_u60 | 0.073 | 0.007 | 0.022 |
  | c2_u85 | 0.082 | 0.052 | 0.070 |
  | c8_u60 | 0.071 | 0.160 | 0.031 |
  | c8_u85 | 0.092 | 0.174 | 0.148 |

- Magnitude bins are tertiles of M per setting; the edges are in `bins.json`. At c8_u85 the large/medium/small counts are S1 36/70/29, S2 33/21/36, S3 33/11/37. At c8_u60, S3 has only 7 regimes in the large bin.
- Identity controls range from M = −0.037 to 0.009. This is the noise floor; the frozen mean-queue table is sometimes slightly better than myopic queue-aware Dijkstra.
- Sanity checks: capacity upgrade and uniform latency scaling give M ≈ 0.
- Natural shifts:
  - AS-733: M rises with the gap Δ, from 0.04–0.11 at 1 day to about 0.2 at 7 days and 0.44–0.51 at 30–180 days.
  - GÉANT windows: M = 0 (utilisation < 0.3).
  - Abilene windows: M ≈ 0 up to 72 h. At 168 h, two of three reference windows land on real traffic surges (load ratio 2.2 and 1.4), so M is about 0.4 there. This reflects those particular windows, not a trend with Δ.
- Spearman correlation of M with the descriptive measures at c8_u85:
  - S1: edit fraction 0.35, spectral distance 0.26;
  - S2: capacity W1 0.33, changed fraction 0.47;
  - S3: demand TV −0.04, load ratio 0.43.
- Repair vs drop at c8_u85 (S1): mean M 0.092 with repair vs 0.172 with drop. Dead ends make up 3.9% of the repair variant's episodes. They come from the visited-node mask and count as stale cost.

**Single-regime policies (full run `results/single_regime/20261213T232208Z_seed0/`)**
- Setup: base setting c8_u85, k = 2, no failures; 3 topologies × 6 methods × 3 seeds = 54 runs. PPO ran 299,008 env steps and DAgger 120,000. Testing is greedy on 500 test-block episodes, with all methods and baselines on identical scenarios (CRN).
- Runtime: 15,497 s of training in total (199–404 s per run, 4 workers).
- The meta shows commit `4b07771-dirty` because the run started before the Phase 2 commit. Its `code_hash` 9832209e1f87f08c equals the hash of the committed Phase 2 code (45b1861).
- P_norm_combined (delivery ratio × paired latency ratio vs queue-aware Dijkstra), mean ± std over 3 seeds:

  | | Abilene | GÉANT | Germany50 |
  |---|---|---|---|
  | sage_ppo | 0.978 ± 0.003 | 0.950 ± 0.003 | 0.696 ± 0.033 |
  | sage_ppo_fdist | 0.978 ± 0.000 | 0.956 ± 0.006 | 0.969 ± 0.002 |
  | mlp_ppo | 0.803 ± 0.000 | 0.775 ± 0.003 | 0.358 ± 0.023 |
  | mlp_ppo_fdist | 0.978 ± 0.000 | 0.964 ± 0.000 | 0.982 ± 0.004 |
  | sage_imitation | 0.984 ± 0.003 | 0.998 ± 0.001 | 0.752 ± 0.020 |
  | sage_imitation_fdist | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.996 ± 0.002 |
  | static Dijkstra | 0.992 | 0.998 | 0.956 |
  | random valid | 0.315 | 0.218 | 0.124 |

- Without the distance-to-destination feature (F-dist), both PPO and imitation fall short on Germany50: 0.70 for PPO and 0.75 for imitation. With k = 2 the destination is invisible from most nodes. Since imitation of the expert fails in the same way, the limit is in the observation, not in PPO. With F-dist every learned policy reaches 0.96–1.00.
- Static Dijkstra scores 0.96–1.00, so queue awareness adds little on these base regimes. This confirms the Phase 1 capacity-sensitivity finding.
- Greedy testing makes some seeds identical. For example, the three mlp_ppo seeds on Abilene take the same action in all 500 test episodes, although their weights and training logs differ. The std over seeds is therefore 0 in several cells.

**Deviations from the proposal** (marked `# DEVIATION:` in code or config)
1. S1 removals keep the graph connected. The achieved fraction is recorded; for example, remove 0.2 gives 0.194–0.205.
2. M is defined as 1 − (delivery ratio × latency ratio over seeds both policies delivered). Unpaired latency gave negative M through survivor bias.
3. The frozen table uses mean queues from a 2,000-tick simulation of the old regime. Repair is the main variant and drop is reported as well.
4. The spectral distance is W1 between normalised-Laplacian eigenvalue distributions, because graph sizes differ.
5. New links and nodes get empirical or geographic attributes. New-node demand is the mean row and column.
6. Hotspot and mass reassignment are renormalised to the same total demand, so only the load-level generator changes total load.
7. Demand scale is absolute per base regime, and feature and reward normalisers are fixed per family. Otherwise shifts would be re-normalised away.
8. The GraphSAGE layer is edge-aware (messages W[h_j ‖ e_uj]), since plain SAGEConv ignores link attributes.
9. Imitation is done with DAgger rather than plain behaviour cloning.
10. The base setting is c8_u85 instead of the proposal's medium load 0.6, because at 0.6 the S3 shifts barely reach the large-M bin.
11. Test evaluation is greedy.
12. 3 seeds per configuration. Proposal Part A asks for ≥ 5.
13. The regime library (`results/**/regimes/`) is gitignored. It can be regenerated from the config and seed.

**Open questions**
- Base setting and load: is c8_u85 accepted? Note that static Dijkstra is already near-optimal there.
- Should F-dist be the default for Phase 3? Without it, Germany50 policies are limited by the observation.
- Greedy vs sampled test evaluation, because greedy collapses the seed variance.
- Seeds: 3 vs ≥ 5.
- Abilene natural windows: keep the surge windows or filter them out?
- Negative M from the noise floor: clip it, or keep it and report it?
- Commit identity and GitHub remote: still the placeholder identity and no remote.
- External validation datasets: still not obtained.

### 2026-12-14 — Phase 3: pilot, E1 absorption, E2 forgetting, E4 continual methods (proposal §14.1, weeks 6–8)

**Built**
- `src/few/continual/`: stage sequences (star design), on-policy replay of stored seeded scenarios, reservoir memories (one shared for uniform replay, one per regime for DFR), DFR allocation, accuracy matrix A and the continual metrics (forgetting, ACC, BWT, zero-shot, learned, adaptation steps).
- Scripts:
  - `scripts/eval_absorption.py` (E1 and the pilot);
  - `scripts/run_continual.py` (E2 + E4; `--resume` skips finished jobs);
  - `scripts/analyze_phase3.py` (bootstrap CIs, paired bootstrap + Wilcoxon + Holm, Friedman, Gate A criteria, figures);
  - `scripts/sweep_status.py` (finished vs pending jobs; reads only).
- Notebook `notebooks/phase3_continual.ipynb`, smoke-tested in a Kaggle-like layout. In full mode it resumes the shipped sweep by default (`CONTINUAL_RESUME`, `PREVIOUS_RUN`).
- Course deliverables are built from the analysis by `docs/report/build/`:
  - Word report `docs/report/FEW_PartA_Phase3_report.docx`;
  - slides `docs/report/FEW_PartA_Phase3_slides.pptx`.
- Tests: 63 passed.

**Runs (all complete)**
- Pilot: `results/continual/20261214T135855Z_seed0_pilot`.
- E1: `results/absorption/20261214T143509Z_seed0`.
- E2/E4: `results/continual/20261214T144744Z_seed0`, 225/225 jobs, 20.1 CPU-h, 6.1 h wall-clock on 4 cores. Its code hash `7ce48c621084ad02` equals the source hash of commit 5038ddc. The meta.json git field reads `5a05a70-dirty` because the sweep started before the Phase 3 code was committed.
- Analysis: `results/analysis_phase3/20261214T205318Z_seed0`.

**Results**
- **E1 / H1** (n = 15 topology × seed units):
  - Zero-shot GNN − MLP gap under S1 without F-dist: +0.162 [0.131, 0.198], Holm p < 0.001. With F-dist: −0.002 [−0.008, 0.003].
  - The pre-registered rule does not reject H1, and the gap shrinks with F-dist.
  - Measured as the retained fraction of each policy's own in-regime score, the S1 gap without F-dist is −0.051 [−0.072, −0.032]: the GNN's raw lead reflects better in-regime skill.
  - Large shifts cost most, and large S2 shifts cost the most (GraphSAGE + F-dist: 0.63 vs 0.86 for S1 and 0.73 for S3).
- **E2 / H2:**
  - Fine-tuning forgetting is 0.017 P_norm, 95% CI [0.008, 0.028]: measurable but small.
  - By type: Q-S1 0.055, Q-S2 0.010, Q-S3 −0.009. Friedman χ² = 5.20 on 15 blocks, p = 0.074. H2 is not supported at the 5% level.
- **E4:**
  - Forgetting: FT 0.017, uniform 0.009, DFR 0.010.
  - Final ACC: 0.861, 0.870, 0.865.
  - None of the six paired comparisons is significant after Holm. Uniform − FT on forgetting: −0.009 [−0.019, 0.000].
- **Gate A:**
  - Forgetting measurable: yes.
  - Clear type difference: no.
  - The pre-set criteria indicate the §14.2 pivot: reframe around natural drift (Q-NAT) and plasticity.
  - **The decision is the researcher's and has not been taken.**

**Deviations** (each marked `# DEVIATION` in the code; Table 11 of the report)
- Star sequences: each stage is a calibrated shift of R_0. Stages are filled from outside the bin when a bin has too few distinct regimes (Abilene S2/S3).
- Forgetting counts only stages j ≥ i.
- Replay re-runs stored seeded scenarios.
- DFR uses max-normalisation, τ = 5, floor 0.05.
- E2/E4 use only GraphSAGE-PPO + F-dist.
- A fresh optimiser is used per stage, with 40,960 steps per stage.
- Evaluation is greedy.
- Q-MIX composes S1 + S2 + S3 per stage.
- Q-NAT-D's R_0 is the mean-traffic-matrix base.
- H1 is reported on the retained fraction as well as on zero-shot P_norm.

**Open questions**
- Gate A: go or pivot.
- The stage budget is short (learned A[j, j] < 1). A longer-budget check of forgetting may be needed before concluding that it is small.
- Greedy evaluation makes several seeds identical.
- Commit identity and remote (still the placeholder identity, no remote).

**Also added (no pipeline change):** `docs/research/MAMBA_ASSESSMENT.md`, a literature-based assessment of whether and where Mamba could contribute. Nothing was implemented.

### 2026-12-15 — Phase 4: FEW label reliability, event dataset, E5 predictor (proposal §14.1, weeks 9–11)

**Gate A decision.** The Phase 3 Gate A criteria indicated the §14.2 pivot. The researcher chose to go on to Phase 4 as planned. That decision is recorded here as theirs.

**Built**
- `src/few/early_warning/`:
  - `events.py`: shift events, meaning a policy with history h meeting a new regime R_new. Events are drawn from the calibration library (S1/S2/S3 × small/medium/large, distinct regimes, balanced over generators) plus natural traffic-matrix windows spread in time.
  - `actions.py`: the adapt and retrain actions (DFR replay on a copy of the policy) and the labels y_G, y_F and c.
  - `features.py`: pre-update FEW features measured on the old policy only, in their own seed block (`FEATURE_BLOCK = 3`):
    - descriptors (d_);
    - zero-shot behaviour (b_);
    - representation (r_);
    - gradient (g_);
    - value (v_);
    - a separate cheap-probe tier (p_, 5 PPO steps on a copy).
  - `reliability.py`: split-seed ρ_rel, Spearman–Brown, ceiling √ρ_rel, H4 threshold min(0.6, 0.75√ρ_rel), stop rule ρ_rel < 0.4, all-splits range, ICC(1,k).
  - `predictor.py`: E5 itself.
    - Models: ridge and LightGBM, plus a mean baseline.
    - Feature sets: the FEW tiers; baselines (zero-shot only, descriptors only, M only, mean); H5 nested sets.
    - Protocols: leave-one-topology-out (main), leave-one-shift-type-out, temporal (natural events), history transfer (h = 1 → h > 1).
    - Out-of-fold intervals from inner-fold residuals, paired bootstrap, oracle-action accuracy and regret over (λ_F, λ_c), SHAP.
- Scripts:
  - `scripts/run_fews_events.py`: histories → events → features → labels. Resumable (`--resume`) and `--stop-after`.
  - `scripts/analyze_fews_reliability.py`.
  - `scripts/analyze_fews_e5.py`: writes scores, H5 comparisons (Holm), the tier comparison, decisions, SHAP, `gate_b.json` and figures.
- Config `configs/experiments/fews_events.yaml` with `smoke` and `pilot` variants.
- Two small hooks with no effect on results:
  - `run_sequence(..., on_stage_end=...)` in the continual runner. It saves the h = 3 and h = 5 policies. Re-running Q-MIX DFR seed 0 reproduces the Phase 3 accuracy matrix (max difference 1.1e-16, checked in smoke).
  - `FEATURE_BLOCK` in the harness.
- Notebook `notebooks/phase4_fews.ipynb`; `tests/test_early_warning.py` (12 tests). Tests: 75 passed.

**Runs**
- Smoke: `results/fews_events/20261215T002123Z_seed0_smoke` (end to end in about 1.3 min).
- Label-reliability pilot (§7.1): `results/fews_events/20261215T002417Z_seed0_pilot`.
  - GÉANT; 20 events (17 controlled; 3 natural; S3-medium has only 1 distinct regime); h = 1; 6 seeds; adapt and retrain.
  - 240 label jobs; 5,235 s wall-clock on 4 cores.
  - Code hash `cb3bbb0101707bad` (uncommitted Phase 4 code on top of 192f1d0).
- Reliability: `results/fews_reliability/20261215T015137Z_seed0_pilot`. Seeds {0,1,2} vs {3,4,5}, 20 events.

  | action | label | ρ_rel [95% CI] | all-splits mean (range) | ceiling √ρ_rel | H4 threshold | stop rule |
  |---|---|---|---|---|---|---|
  | adapt | y_G | 0.850 [0.612, 0.960] | 0.810 (0.669–0.931) | 0.922 | 0.600 | not triggered |
  | adapt | y_F | 0.328 [−0.109, 0.696] | 0.281 (0.140–0.498) | 0.573 | 0.429 | **triggered** |
  | retrain | y_G | 0.767 [0.383, 0.958] | 0.725 (0.609–0.803) | 0.876 | 0.600 | not triggered |
  | retrain | y_F | 0.195 [−0.336, 0.637] | 0.178 (−0.005–0.353) | 0.442 | 0.332 | **triggered** |

  - y_F is small: its SD between events is 0.002 (adapt) and 0.005 (retrain), no larger than the within-event SD across seeds (0.003 and 0.007). ICC(1,3) for adapt y_F is negative.
  - At h = 1 the only old regime is the base. This fits Phase 3, where forgetting under one adaptation stage was small.
- **Full event dataset: not run yet.** Config: 115 events (abilene 40, geant 40, germany50 35); h ∈ {1, 3, 5}; 3 seeds; adapt at every h, retrain at h = 1. Estimate from the pilot timings (adapt ~30 s, retrain ~150 s per job): about 7 h on 4 cores. The y_F stop-rule decision has to come first (open question 1).
- **E5 / Gate B: not run yet.** It needs the event dataset. The pipeline was checked end to end on a synthetic three-topology dataset (`tests/test_early_warning.py`); those numbers are test fixtures only and were not kept as results.

**Deviations** (each marked `# DEVIATION` in the code)
- History h = number of regimes the policy has been trained on:
  - h = 1 is the Phase 2 policy;
  - h = 3 and h = 5 are the Q-MIX DFR seed-0 policy after stages 2 and 4. Histories therefore come from one training seed per topology.
- Action budgets are rounded to whole PPO updates: adapt 20,480 steps (10 updates), retrain 100,352 steps (49 updates).
- "CKA" between old and new states is implemented as covariance alignment of the policy's own embeddings. Linear CKA needs paired inputs, and the old and new states differ.
- Cut order §12, step 1: retrain labels only at h = 1.
- Germany50 has no natural traffic-matrix events.
- The pilot topology is GÉANT, chosen because it has both controlled and natural events.
- The held-out Topology Zoo test is deferred; LOTO over the three topologies is the main protocol.
- The shift type is not used as a feature: it is the grouping variable of one protocol.
- The probe tier (p_) is reported separately from the zero-update tier.

**Open questions**
1. **y_F stop rule (§7.1).** Choose one before the full event dataset is run:
   - (a) more label seeds, e.g. 6 instead of 3, which doubles the label cost to about 14 h;
   - (b) longer adapt actions;
   - (c) evaluate forgetting at h ∈ {3, 5} only, where there are more old regimes to forget;
   - (d) keep y_G as the primary label and report y_F as exploratory, with its measured ceiling.
   
   No option was applied. The shipped config is unchanged.
2. Where to run the ~7 h event dataset (here or on Kaggle via the resumable notebook).
3. The held-out Topology Zoo evaluation (deferred).
4. The Gate A pivot remains open as a research framing question.

**2026-12-16 follow-up (notebook only; no change to the experiment code).**
- The first full event-dataset session on Kaggle was stopped at the 12 h limit. The pre-run estimate of 7–8 h was too low for Kaggle.
- Fixes to `notebooks/phase4_fews.ipynb`:
  - Its resume copied an earlier session's files but skipped the run folder's top-level files. For a run created on Kaggle (not shipped in the ZIP) this left out `config.yaml`, so the resume could not start. It now copies `config.yaml`, `meta.json` and `events.csv`.
  - `PREVIOUS_RUN = 'auto'` finds the stopped run under `/kaggle/input`.
  - A progress table, with a time-left estimate from the finished jobs' own timings, is printed before and after the run.
  - Command output is streamed line by line, so the log shows progress. Before, it was printed only when the command ended, and nothing was printed when Kaggle stopped the session.
- Tested in a Kaggle-like layout on a deliberately interrupted run: 48 of 60 jobs done; only the 12 missing jobs ran; every cell finished.

**2026-12-17 follow-up (notebook only).**
- The first resume attempt on Kaggle stopped with "PREVIOUS_RUN = auto, but no event run folder was found" after about 15 min of setup.
- The search used `Path.glob('**')`. On Python 3.13 that does not follow symbolic links by default, so a run behind a linked input folder is invisible. Reproduced here with a linked folder: the old search found nothing, `glob.glob` found the run.
- The search now:
  - walks `/kaggle/input` following links;
  - also looks inside zip files (and extracts only the run folder);
  - lists every event run it finds with its number of finished label jobs;
  - runs in the third cell, before the slow repository copy. With nothing suitable attached it stops in seconds and prints what is attached.
- Tested in a Kaggle-like layout:
  - nothing attached: stops in 7 s with the listing;
  - run behind a linked folder: resumed, only the missing jobs ran, no cell errors;
  - run inside a zip: same.
- The guide now says to attach the output of the version that ran the event dataset. Kaggle's *Notebook output* input may attach a different, cleanly finished version instead.

**2026-12-17 follow-up 2 (notebook only).**
- The input listing showed that *Notebook output* had attached an earlier smoke version's output (smoke and pilot runs only), not the 12 h version. Kaggle attaches the newest version that ended normally, and the 12 h version was stopped by the time limit.
- The notebook now has a session time budget (`SESSION_HOURS = 11.3`). At that point it stops the event run, including its worker processes. Finished jobs are kept, E5 is skipped while the dataset is incomplete, and the version ends normally, so the next session can attach its output.
- Tested in a Kaggle-like layout:
  - with a 25 s budget, the run stopped after 22 of 60 jobs, no worker process was left, and the notebook ended with no cell errors;
  - the next session resumed from that output, finished the remaining jobs and ran E5, with no cell errors.
- The 12 h version already stopped by Kaggle has to be downloaded and uploaded as a dataset (`KAGGLE.md`).

**2026-12-17 follow-up 3 (Kaggle robustness; experiment computations unchanged).**
- The 12 h Kaggle output held the event run's top-level files but empty `histories/`, `events/`, `features/` and `labels/` folders. A Kaggle cap on the number of saved output files (reported at about 500; not confirmed in Kaggle's own documentation) would explain this, because the notebook ran the whole repository inside `/kaggle/working`.
- The researcher chose to restart the event dataset from scratch.
- Changes:
  - The notebook runs the code from `/tmp` and writes only `fews_checkpoint.zip` (every 30 min and at the end of each session) and `phase4_results.zip` to `/kaggle/working`.
  - A checkpoint leaves out files changed in the last 90 s (10 s after a stop) and unreadable JSON, so a half-written file is never saved; its job simply runs again.
  - Resume finds the checkpoint zip with `PREVIOUS_RUN = 'auto'`.
  - `scripts/run_fews_events.py` prints step and progress lines (output only).
- Tested in a Kaggle-like layout on the real full configuration with a 9 min budget:
  - session A started fresh, rebuilt the 3 histories (max difference vs Phase 3 1.1e-16), built all 115 events, started the features, stopped itself and saved the checkpoint;
  - session B found the checkpoint zip, skipped the finished work and continued;
  - no cell errors; `/kaggle/working` held 2 files.
- `KAGGLE.md` is rewritten as the run guide for this restart.

**2026-12-17 follow-up 4 (notebook only).**
- The first fresh session on Kaggle stopped with `NameError: T0` (and `time` in the watchdog thread). The first code cell had been replaced by the settings block from `KAGGLE.md`, which did not include the cell's first line `import time; T0 = time.time()`.
- The notebook now imports `time` where it is used and sets `T0` and defaults for every missing setting in the third cell.
- Tested with the first cell replaced by exactly that block, on the shipped ZIP: no errors; the run started, stopped at its time budget and saved the checkpoint.

**2026-12-18: Phase 4 runs on Kaggle (2 sessions) and E5 / Gate B.**
- Code at commit b2a375b (notebook 70b505d); CPU only, 4 cores, torch 2.11.0+cpu, Python 3.13.18.
- Session 1 (40,707 s): rebuilt the 3 histories; built 115 events and 345 feature rows; ran 935 of 1,380 label jobs, then stopped at the 11.3 h budget and saved the checkpoint.
- Session 2 (18,865 s): resumed from the checkpoint and finished all 1,380 label jobs, then ran E5.
  - It counted 933 finished jobs, not 935: the 10 s checkpoint margin left out the last 2 jobs, which ran again.
- Runs: event dataset `results/fews_events/20261217T230931Z_seed0`; reliability (pilot) `results/fews_reliability/20261218T120056Z_seed0_pilot`, the same numbers as the 2026-12-15 run; E5 `results/fews_e5/20261218T164810Z_seed0`.
  - These files are on Kaggle in `phase4_results.zip` and are not yet in this repository. The numbers below are copied from the notebook log.
- `# DEVIATION:` the h = 3/5 histories rebuilt on Kaggle differ from Phase 3 Q-MIX DFR seed 0. The largest gap in an accuracy-matrix entry is 0.044 (Abilene), 0.050 (GÉANT) and 0.049 (Germany50).
  - The same rebuild in this container matched to 1.1e-16. Phase 3 ran with torch 2.15.0; Kaggle uses torch 2.11.0.
  - The event dataset is internally consistent: its features and labels all use the histories rebuilt in session 1, and session 2 reused them.
- Mean labels:

  | action | h | y_G mean (sd) | y_F mean (sd) |
  |---|---|---|---|
  | adapt | 1 | 0.0102 (0.0420) | −0.0007 (0.0040) |
  | adapt | 3 | 0.0114 (0.0359) | 0.0079 (0.0269) |
  | adapt | 5 | 0.0107 (0.0449) | 0.0126 (0.0142) |
  | retrain | 1 | 0.0291 (0.0754) | −0.0012 (0.0063) |

- E5 main result, adapt action, leave-one-topology-out (`gate_b.json`):

  | label | FEW (LGBM, zero-update tier) ρ [95% CI] | best baseline ρ | ρ_rel | H4 threshold ρ* | H4 |
  |---|---|---|---|---|---|
  | y_G | 0.271 [0.160, 0.375] | zero-shot 0.356 | 0.850 | 0.600 | not met |
  | y_F | 0.187 [0.094, 0.275] | M_only 0.371 | 0.328 | 0.429 | not met |

- Other protocols are within the noted limits: leave-one-type-out and temporal give higher ρ for y_F (up to 0.62 for M_only with LGBM, temporal). The temporal and history protocols give unstable y_G values, from −0.52 to 0.55. The main protocol for Gate B is leave-one-topology-out.
- H5, nested comparisons (paired bootstrap, Holm). Adding gradient and representation features to zero-shot features or to descriptors gives no significant gain in the rows printed in the log; adapt y_G with ridge: −0.012 and −0.112.
  - The full table is in `h5_comparisons.csv`, which is not yet in the repository.
- Probe tier against the zero-update tier: no consistent gain. It is significant for some rows (e.g. the history protocol for y_G) and worse for others.
- Oracle-action accuracy: the predictors are close to the always-mean baseline, and at λ_c = 0 they are below 0.62.
  - At λ_c = 0.10, zero-shot LGBM reaches 0.904 and the mean baseline 0.852.
- SHAP group importance: the behaviour group is largest for both labels (y_G 0.0238, y_F 0.0056).
- **Gate B: H4 is not met for y_G or y_F** on held-out topologies.
  - Under the proposal (§Gate B and the risk table), Part B is written as a negative result rather than going on to the E6 triage.
  - The zero-shot-only predictor matches or beats FEW for y_G ("H5 rejected → a zero-shot check is the practical recommendation").
  - Whether to follow that is the researcher's decision.

**2026-12-18/19: Research pivot investigation and D1 pre-registration.**
- At the researcher's request, an audit and literature review of the project after Gate B. No code, config or result file was changed during it, and no experiment was run.
  - The only computations were summary statistics on the 1,380 per-seed labels parsed from the Kaggle logs, rounded to 3 decimals.
  - Report: `docs/research/RESEARCH_PIVOT_REPORT.md`.
- Main label findings (exploratory):
  - y_G is zero-inflated: about 73% of adapt events have |y_G| < 0.005, and the median is 0.
  - y_F at h = 1 is noise (split-seed ρ 0.135).
  - The same shift's adapt gain correlates only 0.13–0.35 across histories.
- Gate B stays a negative result, and H4/H5 stay as recorded.
- 2026-12-19: the researcher accepted direction D1 (certified keep-or-adapt decisions under topology shift).
  - Pre-registration: `docs/proposal_v4_addendum_D1.md`. It contains new hypotheses D1-H1..H4, δ = 0.01, ε = 0.20, a topology-level conformal risk control loss, a topology selection rule with seed 20261219, new disjoint seeds, stop rules, and steps P1–P5.
  - ε and δ were chosen with the design data (Phase 4 events) only. On that data, always-keep misses all beneficial events, and the always-keep gain forgone is about 0.009–0.011 P_norm.
  - The loss differs from §6.1 of the pivot report. The reason is recorded in the report's erratum.
- Next step P2 (feasibility check) needs `phase4_results.zip`, which has not yet arrived.
- 2026-12-19: the researcher approved `docs/proposal_v4_addendum_D1.md` as written (step P1 closed). From this point, any change to it is a dated deviation.

**2026-12-19: Phase 4 result files added; full-data reliability; D1 step P2 (feasibility check).**
- `phase4_results.zip` received. Added runs `results/fews_events/20261217T230931Z_seed0`, `results/fews_e5/20261218T164810Z_seed0` and `results/fews_reliability/20261218T120056Z_seed0_pilot`, copied unchanged.
  - All 1,380 labels in `labels.csv` match the values parsed from the notebook logs exactly (to the 3 decimals printed).
  - The earlier log notes that these files were "not yet in the repository" are now out of date.
- Reliability on the full dataset (all 115 events): `results/fews_reliability/20261219T170241Z_seed0`.
  - Seed 0 vs seeds {1, 2}. `# DEVIATION:` the groups are unequal (1 vs 2 seeds), whereas the script's Spearman–Brown step assumes equal groups. So the "both groups" value is approximate.
  - Results (pooled over histories): adapt y_G ρ_rel 0.632 [0.533, 0.718]; adapt y_F 0.677 [0.603, 0.745]; retrain y_G 0.729; retrain y_F 0.292 (below the 0.4 stop rule).
  - Per history (seed 0 vs mean of seeds 1–2): adapt y_G 0.693 / 0.564 / 0.632 (h = 1/3/5); adapt y_F 0.180 / 0.662 / 0.369.
  - The pooled y_F value is inflated by the differences between histories: y_F grows with h.
  - Gate B used the pilot reliability (0.850 / 0.328). With the full-data thresholds (ρ* 0.596 for y_G, 0.600 for y_F), **H4 is still not met** (FEW 0.271 and 0.187).
- Full H5 table (`h5_comparisons.csv`, leave-one-topology-out):
  - The only Holm-significant gain is retrain y_F: FEW zero-update LGBM vs descriptors +0.355 [0.148, 0.555], p_holm 0.010. **It is on a label whose reliability is 0.292, below the stop rule, so it is not interpreted.**
  - Adapt y_G few_zero_update vs M_only: +0.165 / +0.172, p_holm 0.09 / 0.08, not significant.
  - Every comparison against zero-shot is ≤ 0 for adapt y_G.
- Interval calibration (main protocol, adapt; `scores.csv`):
  - FEW's intervals are less well calibrated than the zero-shot baseline's. For y_G, interval ECE is 0.098 (LGBM) / 0.173 (ridge) for FEW vs 0.045 / 0.019 for zero-shot.
  - For y_F, FEW is 0.140 / 0.198 vs M_only 0.062 / 0.030.
- **D1 step P2** (`scripts/analyze_d1_feasibility.py`, `src/few/early_warning/d1.py`, `tests/test_d1.py`; run `results/d1_feasibility/20261219T170417Z_seed0`). Exploratory, on design data, as pre-registered in addendum §7.
  - Method: leave-one-family-out AUC for b(e) = 1[g > 0.01]. Hurdle = L2 logistic regression on `few_zero_update` + h, with C chosen by inner leave-one-family-out log-loss. It is compared with the zero-shot score.
  - AUC, hurdle vs zero-shot: Abilene 0.956 vs 0.859 (9 beneficial of 120); GÉANT 0.862 vs 0.867 (18 of 120); Germany50 0.839 vs 0.901 (24 of 105); pooled 0.890 vs 0.869.
  - Paired differences: +0.097 [−0.037, 0.342], −0.005 [−0.059, 0.051], −0.062 [−0.118, −0.013].
  - **Go/no-go: NO-GO.** Only 1 of 3 families passes the +0.03 margin.
  - Both scores detect beneficial adaptations well (AUC 0.84–0.96). The learned score does not add over the zero-shot check. That makes pre-registered D1-H2 (coverage gain ≥ 0.10 over zero-shot) unlikely.
  - Descriptive, with the best in-family τ (optimistic): the highest coverage at a miss rate ≤ 0.2 is 0.86 / 0.64 / 0.66 for the hurdle and 0.85 / 0.78 / 0.68 for zero-shot.
  - As the addendum requires, no new compute is started; the decision goes back to the researcher.
- 2026-12-19: **Amendment A1 to the D1 addendum** (researcher's option A after the P2 no-go). It was made before any calibration or test data exists.
  - The primary score becomes the frozen zero-shot score (empirical CDF of 1 − P_norm_zero_shot over the 345 design rows: `configs/d1/zero_shot_score_reference.csv`, `d1.zero_shot_score`, with a test).
  - Primary hypotheses: D1-H1 (validity) and D1-H4′ (event-level vs topology-level calibration: excess risk, paired Wilcoxon on the 8 test topologies).
  - D1-H2 (learned score) becomes secondary and is expected to fail.
  - `# DEVIATION:` this changes the pre-registered primary score and hypotheses. The original text is kept in the addendum, and A1 is appended below it with the date and the reason.

**2026-12-19: D1 step P3 (part 1): topology selection, committed before any data on these networks.**
- `scripts/select_d1_topologies.py` was run on the 261 GraphML files of the Topology Zoo archive (`sources/`, sparse clone of the Zoo author's GitHub repository). Output: `configs/d1/topologies.json`. Of the 261 files, 78 are eligible.
  - Calibration (10): EliBackbone, Missouri, PionierL3, HiberniaGlobal, Cwix, Karen, Garr201201, AsnetAm, Packetexchange, Esnet.
  - Test (8): Ntt, Agis, BeyondTheNetwork, Arpanet19728, Shentel, BtNorthAmerica, Darkstrand, Funet.
- `# DEVIATION` (clarification of addendum §3.1): only the latest dated version of each network is eligible. The Zoo holds e.g. 31 versions of GARR, and these are not independent topologies.
  - A first run parsed versions of unequal length wrongly (Arpanet 19728 compared as smaller than 196912), giving 77 eligible networks and a different draw.
  - That bug was fixed (versions are now compared as year, month) and covered by a test before anything was done with either draw. The draw above comes from the fixed script, and it is the only one used.
- `scripts/prepare_d1_data.py` downloaded the 18 files plus 2 spare networks (Globenet, Renater2010: the next two in the draw order, used only for the smoke and timing runs). It processed them into `data/processed/topologies/`.
  - The manifest with SHA-256 checksums is in `data/manifests/d1_topologyzoo.json`. Sizes match the selection table.
- 2026-12-19: **Amendment A2** (technical) appended to the addendum: seed indices {6, 7, 8} / 9 replace 1000–1002 (the simulator's reserved seed ranges), the event shortfall rule, smoke and timing runs on spare networks only, and the settings fixed in `configs/experiments/d1_events.yaml`. No hypothesis, threshold, score or topology list changed.
- D1 P3 code:
  - `scripts/run_d1_events.py`: per topology: calibration of M with fixed Phase 2 bin edges; base policy; 2-shift Q-MIX DFR history; events; features and labels through the Phase 4 `feature_task` / `label_task`, unchanged.
  - `scripts/analyze_d1.py`: `freeze` runs the §3.3 stop rules, scores, topology- and event-level CRC thresholds at ε 0.20 / 0.10 and the supporting leave-one-topology-out H4′, and writes models with hashes. `test` runs H1, H4′, H2 and H3 with Holm.
  - `src/few/early_warning/d1.py` holds the helpers.
  - Tests: `tests/test_d1.py`, plus `tests/test_d1_analysis.py`, an end-to-end freeze→test check on synthetic runs (not results).
- Smoke run `results/d1_events/20261219T173509Z_seed9_smoke` (2 spare networks, tiny budgets): all 4 steps finish.
  - `analyze_d1.py freeze` on it stops at the §3.3 rule, as it should with 1 seed and 2 topologies.
  - Its labels come from policies trained for 4,096 steps and mean nothing.
- Timing run `results/d1_events/20261219T173646Z_seed9_timing` (variant `timing`: full budgets, spare network Globenet only, 2 events, seed index 6, 4-core container). Total 1,025 s.
  - Step 1 per topology: calibration 429 s, base policy 308 s, history 123 s, refs 8 s.
  - Features: 4 jobs in 20 s.
  - Labels: adapt 26.5–31.9 s per job (n = 4), retrain 134 s (n = 1).
  - The run started from commit 441d0b4 with uncommitted P3 code (`-dirty` in `meta.json`). That code was committed unchanged as 6588179 before the run ended.
  - Extrapolation: P4 (10 topologies, 900 label jobs) about 4.0 h here and about 10–11 h on Kaggle; P5 (8 topologies, 720 jobs) about 3.1 h here and about 8 h on Kaggle.
  - The Kaggle factor of about 2.6 is inferred from Phase 4 (16.5 Kaggle hours against about 6.4 h estimated here). It was not measured for D1. Details are in `KAGGLE_D1.md`.
- Finding to report: on Globenet, calibration gave **no small-bin regimes** under the fixed Phase 2 edges [0.01246, 0.12044]. S1 had 24 large and 21 medium regimes, S2 14 / 16, S3 14 / 13.
  - So every "small" event on Globenet is filled from the medium bin by the A2.2 shortfall rule (`bin` vs `bin_requested` in `events.csv`).
  - The edges were set on SNDlib networks. The same may happen on the calibration and test networks.
  - No rule is changed: the A2.2 rule already covers it and every filled event is recorded.
- The P4 notebook `notebooks/d1_p4_calibration.ipynb` was checked in a mock Kaggle layout, from the ZIP:
  - smoke mode ran end to end in 176 s, with 86 tests passed;
  - the freeze stop rule fired as expected;
  - full mode with `SESSION_HOURS = 0.06` stopped at the budget and wrote `d1_checkpoint.zip`;
  - a second session with `PREVIOUS_RUN = 'auto'` found the run inside that zip and resumed it.
- The Kaggle guide is `KAGGLE_D1.md`. **P3 ends here. P4 (calibration runs on Kaggle) is not started; it waits for the researcher's approval.**

**2026-12-19: D1 step P4 approved by the researcher** ("Approve P4"). The calibration run (10 topologies, then `analyze_d1.py freeze`) is to be run on Kaggle with `notebooks/d1_p4_calibration.ipynb` and the ZIP built from commit a0d8113 (`KAGGLE_D1.md`). P5 (test topologies) is not approved yet; it needs the frozen folder committed first and a separate approval. To keep labels comparable, P5 should run on the same platform (Kaggle).

**2026-12-20: D1 step P4 run on Kaggle (one session, 37,696 s ≈ 10.5 h, 4 CPUs, ZIP commit a0d8113).** The numbers below are copied from the notebook log the researcher pasted. The run folders (`results/d1_events/20261219T194456Z_seed9`, `results/d1_freeze/20261220T060204Z_seed0`) are in `d1_p4_results.zip`, which has **not yet** been received, so nothing below has been checked against the files.
- Complete: 10/10 topologies, 120 events, 240 feature rows, 900 label jobs. Mean time per job was 68 s for adapt h1, 75 s for adapt h3 and 347 s for retrain h1, about 2.4 times the local timing. The total time was inside the 10–11 h estimate.
- The freeze stop rules (§3.3) **did not fire**:
  - seeds 6, 7, 8;
  - ρ_rel(y_G) = 0.738 over 240 pairs;
  - every one of the 10 topologies has ≥ 2 beneficial events. Counts: AsnetAm 4, Cwix 6, EliBackbone 14, Esnet 5, Garr201201 5, HiberniaGlobal 15, Karen 7, Missouri 3, Packetexchange 10, PionierL3 9.
- Frozen thresholds τ̂, as printed:
  - zero-shot (primary): topology level 0.63 and event level 0.705 at ε = 0.20; 0.005 and 0.63 at ε = 0.10;
  - hurdle logistic: 0.05 and 0.11 at ε = 0.20; 0.015 and 0.055 at ε = 0.10;
  - hurdle LGBM: 0.025 and 0.065 at ε = 0.20; 0.0 and 0.01 at ε = 0.10.
- Nothing has been run on the test topologies. P5 waits until (1) `d1_p4_results.zip` is received, checked and committed, and (2) the researcher approves.
- 2026-12-20: `d1_p4_results.zip` received. Both run folders were added to the repository unchanged: 3,793 files. Event run commit a0d8113, 900 label jobs. Checks:
  - `models.pkl` and the zero-shot reference match the SHA-256 values in `frozen.json`;
  - the row counts are complete (120 events, 240 features, 900 labels, 240 scored calibration rows);
  - the frozen thresholds were **recomputed independently** from `calibration_scores.csv` with plain NumPy, and all 12 agree;
  - 78 of 240 (event, h) rows are beneficial: 43 at h = 1, 35 at h = 3.
- Supporting leave-one-topology-out H4′ (`loto_h4_supporting.csv`; descriptive, not confirmatory), primary zero-shot score, ε = 0.20:
  - the topology-level τ is 0.63 in every fold. This was checked: the pooled mean miss rate steps from 0.096 at τ = 0.63 to 0.134 at τ = 0.635, above the 0.111 allowed with 9 topologies. So the constant τ is a feature of the data, not a bug;
  - held-out miss rate, topology level: mean 0.096; 1 of 10 topologies above 0.20 (AsnetAm 0.25);
  - held-out miss rate, event level: mean 0.294; 4 of 10 above 0.20 (Cwix 0.83, AsnetAm 0.75, Packetexchange 0.50, Garr201201 0.40);
  - event-level coverage is higher (it keeps more events). This direction agrees with D1-H4′; the confirmatory test is P5 on the 8 test topologies.
- At ε = 0.10 the topology-level zero-shot τ is 0.005, so in practice it almost always adapts (coverage near 0). Report this as a limitation of a 10-topology calibration at that ε, not as a finding.
- **Frozen folder committed before any test-topology data.** P5 waits for the researcher's approval.

**2026-12-20: D1 step P5 approved by the researcher** ("Approve P5"). Kit built; the run itself is on Kaggle.
- `notebooks/d1_p5_test.ipynb` was generated from the P4 notebook by checked string edits (builder script kept outside the repository). Changes from the P4 notebook:
  - it runs `run_d1_events.py --splits test`, then `analyze_d1.py test` with `results/d1_freeze/20261220T060204Z_seed0`;
  - on resume it accepts only event runs whose config has `splits: [test]`, so the P4 calibration run in the ZIP is never resumed;
  - it pins scikit-learn 1.6.1 and LightGBM 4.6.0, the freeze's versions;
  - it checks that `frozen.json` has its committed SHA-256 and that the folder is committed unchanged in git.
- Version note: `models.pkl` written with scikit-learn 1.6.1 does not load under 1.10 (`SimpleImputer` attribute error). Hence the pin. Locally the test step was run with 1.6.1.
- Checks in a mock Kaggle layout from the ZIP:
  - smoke mode ran in 127 s: frozen-folder check, 86 tests, smoke event run on the spare networks, `analyze_d1.py test` on it (numbers meaningless), results ZIP;
  - full mode with a 0.06 h budget stopped and saved `d1_p5_checkpoint.zip`;
  - the second session with `PREVIOUS_RUN = 'auto'` listed the P4 run as `splits=['calibration']`, skipped it, and resumed the test run.
- No test-topology result exists yet.

**2026-12-20: D1 step P5, confirmatory test on the 8 test topologies** (Kaggle, one session, 29,228 s ≈ 8.1 h, commit 683bc30; frozen folder `results/d1_freeze/20261220T060204Z_seed0` verified by the notebook before the run). Runs added unchanged: `results/d1_events/20261220T083721Z_seed9` (96 events, 192 features, 720 label jobs) and `results/d1_test/20261220T155614Z_seed0`.
- Checks, recomputed independently from the files:
  - zero-shot scores (max difference 1e-16);
  - beneficial labels (seed-mean y_G > 0.01; 58 of 192 rows: 31 at h = 1, 27 at h = 3);
  - per-topology miss rate and coverage;
  - bootstrap bounds (different RNG, same values to 3 decimals);
  - both Wilcoxon p-values.
- Label quality: ρ_rel(y_G) = 0.756; all 8 topologies have ≥ 2 beneficial events. No stop rule.
- **Pre-registered decisions (A1), primary ε = 0.20, frozen thresholds unchanged:**
  - **D1-H1 (validity): holds by the pre-registered rule, i.e. it is not refuted.** Mean topology miss rate 0.185. Bootstrap 5th/95th percentiles 0.077 / 0.300. P(bootstrap mean ≤ ε) = 0.62, Holm-adjusted p_fail = 0.62. Mean coverage 0.448.
    - The rule only declares failure when the lower bound exceeds ε. The upper bound is 0.30 > ε, so the data are also consistent with a true mean miss rate above 0.20. Validity is not demonstrated, only not refuted.
    - 3 of 8 topologies exceed ε: Shentel 0.60, Darkstrand 0.286, Funet 0.286. The guarantee is on the mean over topologies, not per topology.
  - **D1-H4′ (event-level vs topology-level): not supported.** Wilcoxon p = 0.125, Holm 0.25.
    - The excess-risk differences are positive on 3 topologies (Shentel 0.40, Darkstrand 0.286, Agis 0.10) and zero on 5. None is negative.
    - With only 3 non-zero differences, 0.125 is the smallest one-sided p the test can give, so it could not reach 0.05 on these data.
    - Event level: mean excess 0.170 vs 0.071; 4 vs 3 topologies above ε; coverage 0.557 vs 0.448.
  - **D1-H2 (secondary): fails**, as expected after P2. Hurdle coverage 0.125 vs zero-shot 0.448 (difference −0.32, p = 0.99).
  - **D1-H3 (secondary): fails at every λ_c.** The D1 rule's regret is higher than the Part B zero-shot ridge rule's (e.g. 0.0046 vs 0.0040 at λ_c = 0). Holm p = 1.0.
- Secondary ε = 0.10, not part of the primary Holm family:
  - H1 not refuted, but only because the topology-level threshold (0.005) keeps almost nothing: coverage 0.026;
  - the event-level rule keeps 0.448 of events with 5 of 8 topologies above ε;
  - the H4′ direction is the same: 6 positive differences, 0 negative, p = 0.031 unadjusted. Descriptive only.

**2026-12-20: Final phase, periodic-retraining (PR) baseline: criteria fixed before any PR code runs.** The user approved the design in `docs/research/FINAL_15H_AUDIT_PLAN.md` §6 (commit fba44847). Logged here before implementation; there are no PR results.
- **Why:** the assignment requires a comparison with periodic retraining. The Phase 4 "retrain" action starts from the current weights, so it is not periodic retraining from scratch.
- **Method `pr`:**
  - at stages 2 and 4 (period P = 2), re-initialise the network (same architecture as the stage-0 policy, fresh init) and train it with PPO from scratch for 300,000 environment steps (the Phase 2 stage-0 budget, same PPO settings) on a balanced mixture of all regimes seen so far (0..j);
  - past regimes are played as seeded scenario episodes drawn from an **unbounded** memory (every scenario of every past regime is available; memory overhead = all past data);
  - at stages 1, 3 and 5 the policy is deployed unchanged (no training).
- **Scope:** the 12 controlled sequences (Q-S1, Q-S2, Q-S3, Q-MIX × abilene, geant, germany50), seeds 0, 1, 2 = 36 runs. The sequences, test seeds, Dijkstra references and stage-0 policies are reused unchanged from `results/continual/20261214T144744Z_seed0`, so every PR run is paired with the FT, uniform and DFR runs of the same (sequence, family, seed). The 3 natural sequences (9 runs) are optional and added only if time allows; they are reported separately.
- **Primary comparison:** final ACC (mean P_norm over all 6 regimes after stage 5) of the best replay method against PR. The paired difference is ACC_replay − ACC_PR over the 36 runs, with a bootstrap 95% CI (2,000 resamples). "Best replay method" means uniform and DFR **both** tested, with Holm over the 2 contrasts; the claim needs to hold for at least one.
  - **Supported** ("replay CL matches periodic retraining at lower compute"): the CI lower bound is > −0.02 **and** replay uses fewer environment steps.
  - **Rejected:** the CI upper bound is < −0.02.
  - **Otherwise inconclusive.**
  - The margin 0.02 P_norm is fixed now; it is about the Phase 3 mean FT forgetting (0.017).
- **Also reported (descriptive, no test):** average-over-time ACC, forgetting, zero-shot after change, environment steps, wall seconds, stored scenarios, and the frozen (no-adaptation) baseline computed from the stage-0 column of the existing A matrices.
- **Adaptation speed for PR** is measured from scratch at retrain stages, so it is not comparable with fine-tuning methods; it is reported but not compared.
- **Implementation (commit c3a4858f):**
  - `pr` added to `src/few/continual/runner.py`; `--reuse-sequences` added to `scripts/run_continual.py`; variants `pr`, `pr_natural` and `pr_smoke`; 3 new tests (89 pass).
  - Regression check: re-running the Phase 3 smoke variant gives FT/uniform/DFR A matrices **bit-identical** to `results/continual/20261214T135810Z_seed0_smoke` (6 of 6 files).
  - Mixture: at a retrain at stage j, round(16/(j+1)) slots train on regime j in training mode and the rest play seeded scenarios of regimes 0..j−1, with the regime drawn uniformly (about 1/(j+1) of slots per regime).
  - PR evaluates validation every 10 updates during a retrain (FT/uniform/DFR: every 2), to save time; this only affects the adaptation curve.
- **Run launched** 2026-12-20 18:57 UTC on this container (4 cores): `results/continual/20261220T185718Z_seed0_pr`. Pairing checked on the first stage: the stage-0 values for Q-S1 abilene seeds 0-2 equal the Phase 3 values (0.975 / 0.922, 0.918, 0.922).
- **Analysis script** `scripts/analyze_final.py` committed before any PR result was read.
  - It makes the "Holm over 2 contrasts" rule operational: non-inferiority p = share of bootstrap means ≤ −0.02; a contrast is supported if Holm p < 0.025 (equal to the CI rule with one contrast, stricter with two) and replay uses fewer steps.
  - It was exercised only on the smoke output, which was then deleted.

**2026-12-20: Final phase, PR results (pre-registered decision: INCONCLUSIVE).**
- **Run:** `results/continual/20261220T185718Z_seed0_pr`. 36/36 runs, 18:57–20:59 UTC (2.0 h on 4 cores), no errors. Code at commit c3a4858f; `scripts/analyze_final.py` unchanged since c4cb1b24.
- **Disclosure:** during the run, the analysis script was dry-run once on the first 12 finished PR runs, to test the integration of the frozen and PR rows. The output was moved out of `results/`. No code, criterion or margin was changed afterwards (git shows no change to the analysis script, runner or config since c4cb1b24).
- **Analysis:** `results/analysis_final/20261220T210115Z_seed0`. n = 36 paired units; means with bootstrap 95% CI.

| Method | Final ACC | ACC over time | Forgetting | Env steps per sequence | Wall s per sequence | Stored scenarios |
|---|---|---|---|---|---|---|
| No adaptation (frozen) | 0.769 [0.728, 0.813] | 0.804 | 0 | 0 | — | 0 |
| Fine-tuning (no memory) | 0.853 [0.825, 0.881] | 0.862 | 0.017 | 204,800 | 239 | 0 |
| Uniform replay | 0.858 [0.838, 0.882] | 0.866 | 0.011 | 204,800 | 262 | 160 |
| DFR replay | 0.858 [0.837, 0.881] | 0.864 | 0.009 | 204,800 | 277 | 160 |
| Periodic retraining | **0.871** [0.851, 0.893] | **0.876** | 0.017 | 598,016 | 791 | 12,000 |

- **Primary decision (as pre-specified):**
  - uniform − PR = −0.0127, 95% CI [−0.0272, −0.0011], p_NI = 0.143, Holm 0.144 → **inconclusive**;
  - DFR − PR = −0.0128, 95% CI [−0.0231, −0.0042], p_NI = 0.072, Holm 0.144 → **inconclusive**;
  - **overall INCONCLUSIVE.** Non-inferiority of replay at margin 0.02 is not shown, and it is not rejected (both CI upper bounds are above −0.02).
- **Descriptive, no test:**
  - both CIs lie below 0: on these sequences PR reaches about 0.013 higher final ACC than replay;
  - PR costs, relative to replay, 2.9× the environment steps, 2.9–3.0× the wall time and 75× the stored scenarios.
  - Fine-tuning improves on no adaptation by +0.083 final ACC.
- **Independent verification:** `scripts/verify_final_independent.py` reads the raw `A.csv` files with its own code (no project imports) and its own bootstrap (seed 12345, 20,000 resamples).
  - It reproduces all five means exactly.
  - Its CIs are uniform [−0.0262, −0.0014], p_NI 0.131 and DFR [−0.0227, −0.0038], p_NI 0.072: the same decision.
  - It asserts, for every unit, that the PR stage-0 column equals the FT stage-0 column (pairing holds).
  - FT/uniform/DFR values in `per_run.csv` equal the Phase 3 `summary.csv` (max difference 3e-16).
- **Not done:** PR on the 3 natural sequences (optional `pr_natural`). It needs a small change so that Q-NAT-T reuses the Phase 3 `pretrained/` stage-0 policy; see `docs/research/REAL_WORLD_DATA_FEASIBILITY.md` §4.
- **Plot-only change after the results:** in `scripts/analyze_final.py`, FT/uniform/DFR (equal step counts) are now dodged horizontally in `fig_final_acc_vs_steps.png`, and their labels moved, because uniform and DFR overlapped exactly. No computation changed: `per_run.csv`, `methods.csv`, `by_sequence.csv` and `decision.json` are byte-identical to the first analysis run, which was not committed. The committed analysis is `results/analysis_final/20261220T210115Z_seed0`.
- **Bug found by the release check (fixed):**
  - `scripts/analyze_phase3.py` without arguments analyses the *latest* continual run, and after this phase that is the PR run. Its defaults now skip `*_pr` runs.
  - The README and `scripts/reproduce.sh` now name the Phase 3 inputs explicitly.
  - No committed result was affected: the committed Phase 3 analysis predates the PR run.

**2026-12-20: Exploratory extension, PR on the 3 natural sequences: implemented, NOT run (the user runs it).**
- **Protocol** fixed before any run: `docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md`. It is descriptive only. It does not touch the Phase 3 pre-registration, the controlled PR decision (INCONCLUSIVE), D1 or Phase 4.
- **Pairing bug fixed before running.** With only `--reuse-sequences`, `run_continual.py` would have pre-trained 3 *new* AS-733 stage-0 policies, because they are not Phase 2 policies. The Q-NAT-T runs would then not have been paired with Phase 3. New:
  - `--reuse-pretrained <run>` reuses `<run>/pretrained/<family>/seed<k>/model.pt` after checking that the checkpoint's regime equals stage 0;
  - `require_pretrained: true` (variant `pr_natural`) stops instead of pre-training;
  - `--dry-run` prints the plan and compares each stage-0 checkpoint with Phase 3's `summary.csv` without training or writing.
  - The dry run on `pr_natural` reports 9 jobs, all matching Phase 3 (abilene/geant: Phase 2 policies; AS-733: Phase 3 pre-training).
- **Analysis:** `scripts/analyze_natural_pr.py` (descriptive; stops unless the PR stage-0 column equals FT's for every unit). Tests: `tests/test_natural_pr.py`, 8 tests, no training; they use a synthetic PR run built from Phase 3 FT matrices.
- **Default behaviour of `run_continual.py` is unchanged.** `analyze_phase3.py`'s default input now skips any `*_pr*` run.

## 2026-12-20: natural-sequence PR extension made Kaggle-ready (not run)

Context: the main project is not on Kaggle, only the Phase 3 outputs. So the project now ships as one lean ZIP, `FEW_natural_pr_kaggle.zip`, built by `scripts/make_kaggle_natural_pr_zip.sh`.

- **ZIP contents:** code, configs, tests, docs and notebooks, plus the frozen `analysis_final`, `d1_freeze` and the 12 Phase 2 stage-0 files.
- **Not in the ZIP:** the Phase 3 run, which is read from the Kaggle input.

Changes:
- **`configs/extension/natural_pr_inputs.json`** (built by `scripts/make_natural_pr_manifest.py`): the SHA256 of the 138 Phase 3 files and 12 Phase 2 files the extension reads.
- **`scripts/locate_natural_pr_inputs.py`:** finds those files under `/kaggle/input`, as a folder or inside a .zip, and checks every hash. It stops with exit code 2 if a file is missing and 3 if a file differs. It never writes to the inputs.
- **`run_continual.py`:**
  - `--pretrained-runs` points at the located Phase 2 policies.
  - `--expect-manifest` makes the dry run compare each stage-0 checkpoint's SHA256.
  - Reused folders are copied without their read-only permissions.
- **`analyze_natural_pr.py`:** the pairing check tolerates a stage-0 drift of at most 0.02 and reports it. This covers a different PyTorch build on Kaggle; see protocol amendment A1, logged before any run.
- **`notebooks/natural_pr_kaggle.ipynb` / `.py`** (generated by `scripts/make_kaggle_natural_pr_notebook.py`) and **`KAGGLE_NATURAL_PR.md`**.

Validation in the development container, without the real run:
- All notebook cells were run in a simulated Kaggle layout: a read-only input holding the extracted project dataset, plus the Phase 3 run nested in a separate input.
  - The dry run showed all 9 jobs as `sha256 ok`.
  - Cells 6–10 were run with the tiny-budget `pr_natural_smoke` variant in place of the real budgets. This covered run → analysis (pairing diff 0.0) → tables → results ZIP → output trim (91 files left).
  - The Phase 3 input was byte-identical afterwards.
- Full test suite: 102 passed. The 9 real runs have not been executed.

## 2026-12-21: natural-sequence PR extension, results from Kaggle

- **Run:** the researcher ran `notebooks/natural_pr_kaggle.ipynb` on Kaggle (CPU, 4 cores, 3.53 h). Results ZIP SHA256 `8c577f19…d8266e`.
  - The run's code_hash `0b31a5a9ff1e6380` equals commit 66e9bb80.
  - Inputs were SHA256-verified: 150/150.
  - Pairing: stage-0 identical to Phase 3 in 9/9 units (diff 0.0).
- **Copied unchanged** into `results/continual/20261221T003055Z_seed0_pr_natural` and `results/analysis_natural_pr/20261221T035921Z_seed0`.
- **Re-checked:** the analysis was re-run locally on the local Phase 3 copy, and all 6 tables plus `summary.json` were byte-identical. The duplicate output was deleted.
- **Readouts (protocol §5, wording fixed in advance):**
  - Pooled uniform − PR = +0.0008, CI [−0.0015, 0.0033].
  - Pooled DFR − PR = +0.0058, CI [−0.0058, 0.0176].
  - Both readouts: "within the 0.02 margin (descriptive, 9 units)".
  - Sign agreement with the controlled result: 1/3 for uniform and 0/3 for DFR.
  - On GÉANT, no adaptation − PR = +0.0109 (3/3 seeds).
  - Write-up: `docs/research/EXTENSION_NATURAL_PR_RESULTS.md`.
- **Unchanged:** the controlled decision stays INCONCLUSIVE, and no earlier result was modified.

## 2026-12-21: final report and slides include the natural-sequence extension

- **Collector:** `docs/report/build/collect_final.py` has a new `--natural` option. It reads `results/analysis_natural_pr/20261221T035921Z_seed0` and applies the protocol §5 pooled wording by rule, not by hand.
- **Report:** `build_final_docx.js` adds §6.3, with Table 4 and Figure 4. Later tables and figures are renumbered. One sentence each was added to the abstract, setup, discussion, limitations, conclusion and appendices A/B.
- **Slides:** `build_final_pptx.js` adds slide 8, and the setup and limitations slides are updated. Both documents add "compute-matched replay control" as future work.
- **Built outputs:** `docs/report/Project7_final_report.docx` (11 pages) and `Project7_final_slides.pptx` (12 slides). The deck passes the validator; both were rendered and inspected.
- **Unchanged:** the controlled decision, which stays INCONCLUSIVE.

## 2026-12-21: Final research audit (no experiment run, no result changed)

- **Added `docs/audit/`:**
  - FINAL_RESEARCH_AUDIT.md
  - REQUIREMENT_TRACEABILITY_MATRIX.csv
  - EXPERIMENT_INVENTORY.csv
  - CONTRIBUTION_AND_NOVELTY_ASSESSMENT.md
  - 3_HOUR_EXPERIMENT_DECISION.md
  - PAPER_READINESS_CHECKLIST.md
- **Erratum appended to `docs/research/EXTENSION_NATURAL_PR_RESULTS.md`.** The AS-733 stage-4/5 decline is PR-specific, not shared by all methods. The original sentence is kept. The erratum also clarifies the stored-scenario wording and the mixed-machine wall times. No number changed.
- **Audit-computed diagnostics** (scripts outside the repo; nothing written to `results/`):
  - Cluster bootstrap of the controlled PR contrasts (12 sequence–family clusters): uniform − PR [−0.0284, +0.0008]; DFR − PR [−0.0267, −0.0002].
  - The pre-registered decision (INCONCLUSIVE) is unaffected.
- **Recommendation:** one exploratory compute-matched uniform-replay control (variant `replay_matched`, 36 runs, about 2 h). **Not implemented and not run; it awaits approval.**

## 2026-12-21: Compute-matched replay control: approved, protocol and analysis committed before the run

- **Approval:** the researcher approved option A of `docs/audit/3_HOUR_EXPERIMENT_DECISION.md`.
- **Protocol:** `docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md`. It is EXPLORATORY; the pre-registered PR decision stays INCONCLUSIVE.
- **New variant `replay_matched`:** uniform replay, `stage_steps` 118,784 (5 × 118,784 = 593,920 vs PR 598,016), `eval_every_updates` 10, 12 controlled sequences × seeds 0–2.
- **Analysis script:** `scripts/analyze_replay_matched.py`, with unit and cluster bootstraps and fixed wording.
  - Code-path test: run with Phase 3 uniform standing in for the matched run. It reproduced analysis_final's uniform − PR exactly (−0.0127, [−0.0272, −0.0011]).
  - The test output was deleted; it is not a result.
- **`scripts/analyze_phase3.py`:** its default input now also skips `*_replay_matched` runs. No effect on existing inputs.
- **Dry run:** 36 jobs, every one from the same stage-0 policy as Phase 3.

## 2026-12-21: Container run stopped; Kaggle package for the compute-matched replay control

- **Run stopped.** On the researcher's instruction, the container run started at 04:49 UTC was stopped at about 04:53 UTC. All of its processes are gone. 0 of 36 jobs had finished.
  - The folder was moved, not deleted, to `results/aborted_local/20261221T044946Z_seed0_replay_matched`, with `ABORTED.md` and the stdout log.
  - It is not a result. It will not be resumed or analysed.
- **Researcher's workflow from now on:** the assistant prepares packages; the researcher runs every experiment on Kaggle. No further runs or training here.
- **Protocol amendment A1 (dated, original text kept).** Execution moves to Kaggle. The platform difference (Kaggle torch vs container) must be stated with the results. The 2.75 h container stop rule is replaced by checkpoint/resume. No design, readout or wording change.
- **New files:**
  - `configs/extension/replay_matched_inputs.json`: 643 bundled inputs with SHA-256, written by `scripts/make_replay_matched_manifest.py`;
  - `scripts/verify_replay_matched_inputs.py`;
  - `tests/test_replay_matched.py`: 5 tests, no training;
  - `scripts/make_kaggle_replay_matched_notebook.py`, which generates `notebooks/replay_matched_kaggle.ipynb`:
    - code runs from `/tmp`;
    - a checkpoint ZIP is written every 30 min;
    - resume is automatic;
  - `scripts/make_kaggle_replay_matched_zip.sh`;
  - `KAGGLE_REPLAY_MATCHED.md`.
- **Runtime estimate on Kaggle: about 5–6 h.** Basis: about 2.0 h in the container for this compute, times the Kaggle/container ratio of about 2.6× measured in D1 P4/P5.

- **Package built** from commit `1aac1df5`: `release/FEW_replay_matched_kaggle.zip`, 816 files, 5.9 MB, SHA-256 `f595e039685470924b52e4b894420a0eb0467cb94f6e533a4616530cc33039a4`.
- **Checked in a clean extraction, with no training or simulation:**
  - manifest 643/643 identical;
  - `tests/test_replay_matched.py` 5 passed;
  - dry run: 36 jobs, all from the Phase 3 stage-0 policies;
  - notebook valid nbformat 4, and its code parses;
  - find-project, checkpoint and resume (ZIP and folder forms, `RESUME=None`) exercised on a mock `/kaggle` layout with fake job files.
- **Not run:** the experiment itself. It is for the researcher to run on Kaggle.

## 2026-12-21: Runtime profile and batched Kaggle package for the replay-matched control (nothing run)

- **Profile, from existing logs only:**
  - Time split per job: rollout 56%, PPO update 33%, evaluation and loading 11%.
  - Kaggle/container wall ratio 3.84–3.96× (PR runs with the same families and step counts); rollout speed 4.3–4.5×.
  - One Kaggle session for all 36 jobs: about 6.2–8.0 h. The earlier 5–6 h estimate (from the D1 ratio of 2.6×) was too low.
- **Protocol amendment A2 (dated): 5 fixed batches**, one Kaggle session each, which may run in parallel. Estimated 1.3–1.8 h of training per batch, plus about 10 min of setup.
  - Every job seeds itself, so the split changes no result.
  - Runs, seeds, budgets and analysis criteria are unchanged.
- **Code changes:**
  - `run_continual.py --batch-file/--batch` selects jobs only, and is recorded in config.yaml so `--resume` keeps the batch.
  - `analyze_replay_matched.py --matched` pools several folders and stops on a duplicate unit.
  - New `scripts/make_replay_matched_batches.py` and `configs/extension/replay_matched_batches.json`.
  - 5 batch notebooks plus 1 analysis notebook replace the single notebook.
  - 4 new tests (9 in total); the natural-PR tests still pass.
- **No code-level speed-up of the simulator or PPO,** because none can be shown to leave results unchanged without running it. GPU sessions are not useful: the code runs on the CPU, and those sessions have fewer CPUs.
- **Package built** from commit `ce29c4ee`: `release/FEW_replay_matched_kaggle.zip`, 822 files, SHA-256 `0fe8c6534077e20779afdb17801d9dd4257080d0a84751fc336ca85620e22660`. The single-notebook package was moved to `release/superseded/`.
- **Checked in a clean extraction** (no training):
  - manifest 643/643;
  - 9 tests passed;
  - dry runs of all 5 batches OK;
  - 6 notebooks valid;
  - batch checkpoint/resume (own batch only) and analysis gathering (5 batches = 36 jobs; stops on an incomplete batch) exercised on a mock `/kaggle` layout.

## 2026-12-21: Compute-matched replay results from Kaggle, verified and integrated

- **Run by the researcher on Kaggle:** 5 batch sessions in parallel (59–69 min each), then the analysis session. Upload SHA-256 `64b571b6…a998`; inner results ZIP `860382fc…94fc` matches its `.sha256`.
- **Provenance verified:**
  - code hash `337d5c9d537ea650` equals release commit `ce29c4ee`;
  - each batch holds exactly its jobs (36 in total);
  - `stage_steps` 118,784 everywhere;
  - stage-0 pairing difference 0.0;
  - reference contrast reproduces analysis_final.
  - The container re-analysis was byte-identical on all 6 tables; the duplicate was deleted. An independent recomputation from the A matrices agrees.
- **Results:**
  - C-a matched − PR +0.0022, unit [−0.0089, 0.0120], cluster [−0.0073, 0.0131] → fixed wording "consistent with a compute effect";
  - C-b matched − uniform-40k +0.0149, unit [0.0065, 0.0239], cluster [0.0019, 0.0280].
- **Unchanged:** the pre-registered decision (INCONCLUSIVE).
- **Caveat:** platform (Kaggle vs container) per amendment A1.
- **New files:**
  - `results/continual/20261221T05*_replay_matched` (5 folders);
  - `results/analysis_replay_matched/20261221T074702Z_seed0` (with `kaggle_logs/`);
  - `docs/research/EXTENSION_REPLAY_MATCHED_RESULTS.md`.
- **Audit:** dated update appended to `docs/audit/FINAL_RESEARCH_AUDIT.md`; verdict READY TO WRITE.
- **Runtime:** actual Kaggle speed for this workload was about 2.75× slower than the container. The per-batch estimate of 1.3–1.8 h was conservative; each batch took about 1.0–1.15 h.
- **Not changed:** Phase 3, controlled PR, natural PR and analysis_final results.

## 2026-12-23: Revision (Phase 5): six review items implemented; protocol committed before any run

- **Trigger:** the manuscript review, with six requests: reward/evaluation alignment, ns-3 validation, cumulative drift, cluster-level statistics, controlled PR/replay comparisons, and architecture/DFR ablations.
- **Protocol:** `docs/research/REVISION_PROTOCOL.md`. Every item is exploratory; earlier decisions are unchanged.
- **Code**

  | Item | Change |
  |---|---|
  | R1 | `EnvConfig.reward_mode` "latency" (`routing_env.py`; default unchanged) |
  | R5 | `ContinualConfig.pr_reinit` / `pr_memory` (`runner.py`; defaults equal the original PR) |
  | R3 | `chain_sequence` (`sequences.py`) |
  | Runner | Named arms, batch entries with an arm, pre-training restricted to a batch, `pretrain_in_run` and `chain_base_run` (`run_continual.py`) |
  | R2 | `few/external/ns3_export.py`, `scripts/ns3_run_scenario.py` and `scripts/rev_ns3_validate.py` |
  | R4 | `scripts/analyze_cluster_level.py` |
  | Pooled analysis | `scripts/analyze_revision.py` |

  - New variants `rev_*` were appended to `configs/experiments/continual.yaml`; existing variants are untouched.
- **Run here** (no experiments):
  - R4 analysis on committed results → `results/analysis_cluster/20261222T230143Z_seed0` (post-hoc; numbers are in the protocol);
  - a `rev_smoke` code-path check at tiny budgets (not kept, not a result);
  - an ns-3 smoke scenario (not kept);
  - a 4,096-step GAT/SAGE/MLP timing micro-benchmark (GAT/SAGE 1.11–1.12), used only for the runtime estimate;
  - 132 existing tests and 21 new tests passed.
- **Package:**
  - batch plans in `configs/extension/revision/` (38 batches, about 75 estimated session-hours, in 3 tiers);
  - input manifest of 661 files;
  - notebooks in `notebooks/revision/`;
  - guide `KAGGLE_REVISION.md`;
  - ZIP via `scripts/make_kaggle_revision_zip.sh`.
- **Not changed:** any frozen result, Phase 2 policy, or pre-registered decision.

## 2026-12-26: fix in `scripts/analyze_revision.py` (analysis only)

- Symptom: the first Kaggle run of `rev_analyze` stopped with `TypeError: Index(...) must be called with a collection
  of some kind, 'd' was passed` (in `analyze_cluster_level.cluster_diffs`).
- Cause: for the secondary metrics of R1 and R6a (`stage0`, `stage0_lat`), the metric column was renamed to
  `acc_final` while the real `acc_final` column was still present, so the frame had two columns of that name.
- Fix: select the metric column first, then rename it. No readout, metric, contrast, threshold, seed or training
  setting changed; batch outputs are unaffected and need no rerun.
- Test: `test_analyze_revision_secondary_metrics` (synthetic runs) fails on the old code and passes on the new one;
  it checks that every R1/R6a contrast equals the mean paired difference of the named metric.

## 2026-12-26: second fix in `scripts/analyze_revision.py` (R3 manipulation check)

- Symptom: the second Kaggle run of `rev_analyze` (without the `rev_chain` runs) stopped with
  `TypeError: cannot convert the series to <class 'int'>` in the R3 manipulation check.
- Cause: the bundled Phase 3 run and the non-chain revision runs also hold `sequence_magnitudes.csv` files with no
  `Q-CUM` rows; their empty frames were still passed to `groupby().apply()`, which then returns a DataFrame, not a
  Series, under the pandas version on Kaggle (2.3.3).
- Fix: compute the check only when there are `Q-CUM` rows, and build the per-sequence Spearman values explicitly.
  The check itself (stage vs `M_from_base`, >= 8 of 12 positive, last stage above stage 1) is unchanged.
- Tests: the regression test now also writes such files; reproduced with pandas 2.3.3 (fails on the old code) and
  checked with pandas 2.3.3 and 3.0.5 on synthetic pools with all variants, without `rev_chain` and
  `rev_reward_latency`, and without `rev_chain`.

## 2026-12-26: revision results imported and verified

- Imported the Kaggle outputs (38 batch runs, pooled analysis, ns-3 validation) with SHA-256 checks; the duplicated
  Phase 3 sequence copies of the non-chain runs were omitted after a byte-identity check (see
  `results/analysis_revision/20261226T064714Z_seed0/IMPORT_MANIFEST.json`).
- Verified code hashes, batch contents, configs and job completeness; reproduced the pooled analysis exactly.
- Added `scripts/analyze_revision_posthoc.py` (POST-HOC, labelled as such): R1 Holm across metrics as the protocol
  states, stage-0 contrasts at the level of the 9 distinct policies, R3 drift profile, R2 queueing share.
- Results: `docs/research/REVISION_RESULTS.md`.

## 2026-12-26: R1 Holm family corrected; R1 final-ACC factors (post hoc)

- `scripts/analyze_revision.py` now applies Holm across the three R1 readouts, as REVISION_PROTOCOL.md states
  (`HOLM_ACROSS_METRICS`; regression test). Rerun on the 38 imported runs:
  `results/analysis_revision/20261226T072251Z_seed0`. Means, CIs and raw p identical to the Kaggle output; only
  R1's stage-0 Holm p changes (0.0005 -> 0.0015); no reading changes. The Kaggle output is kept unchanged.
- `scripts/analyze_revision_posthoc.py` adds the split of R1's final ACC into delivery and paired-latency factors:
  `results/analysis_revision_posthoc/20261226T072314Z_seed0` (supersedes 20261226T065955Z_seed0; shared sections identical).

## 2026-12-26: protocol amendment A1 (R2-H, heavy-load ns-3 check), implemented, not run

- `docs/research/REVISION_PROTOCOL.md`, amendment A1: readouts, thresholds and verdict rules fixed before any run.
- `scripts/rev_ns3_heavy.py` (loads 1.3/1.6/2.0; fast-model probes with the environment's drop rule; R2 code
  unchanged); `notebooks/revision/rev_ns3_heavy.ipynb` (generator updated; the other 40 notebooks byte-identical).
- Checked only with a stub in place of ns-3 (`test_ns3_heavy_code_path_with_stub`) and unit tests of the verdict
  rules; ns-3 was not run in the container.

## 2026-12-26: R2-H (amendment A1) results imported and verified

- Kaggle run of `rev_ns3_heavy` (release `2786efdf`, code hash `290107dd8b9ef678`), SHA-256 checked, imported to
  `results/rev_ns3_heavy/20261226T103618Z_seed0_full` with `IMPORT_MANIFEST.json`; readouts recomputed exactly
  (CSV read with `float_precision="round_trip"`). Delay and loss verdicts: CONSISTENT.
- Post-hoc (labelled): loss on the 128 lossy paths and queueing shares, in
  `results/analysis_revision_posthoc/20261226T105509Z_seed0` (supersedes 20261226T072314Z_seed0).
