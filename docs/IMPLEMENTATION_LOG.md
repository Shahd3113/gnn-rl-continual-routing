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
