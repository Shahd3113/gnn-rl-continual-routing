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
