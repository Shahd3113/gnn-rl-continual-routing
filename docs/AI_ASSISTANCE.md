# Disclosure of AI assistance

This project uses an AI coding assistant (Claude, by Anthropic, running as Claude Code).
This file records which parts were produced with its assistance. It is updated every phase.

| Phase | Artefact | AI role | Human role |
|---|---|---|---|
| — | `docs/proposal_v3.md` | Not produced in this repository. It was supplied by the student as the specification | Author / owner of the proposal |
| 0 | `docs/phase0_novelty_search.md` | Ran the web searches, downloaded and read the arXiv papers, checked reference metadata, drafted the search log, per-paper records, novelty table and suggested claim wording | To review; must verify the claims against the papers and repeat the database searches (Scholar, IEEE Xplore, ACM DL, Scopus) by hand |
| 0 | `notebooks/phase0_reproduce.ipynb` | Written and executed by the assistant | To review and re-run |
| 0 | `docs/IMPLEMENTATION_LOG.md`, `docs/AI_ASSISTANCE.md`, `README.md`, `.gitignore` | Drafted | To review |

Rules followed: no experimental result is generated, estimated or filled in by the assistant; every number in results files must come from code that actually ran, with the run's config, seed and commit logged.
