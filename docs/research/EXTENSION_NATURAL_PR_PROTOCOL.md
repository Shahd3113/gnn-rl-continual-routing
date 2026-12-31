# Exploratory extension: periodic retraining on the natural sequences

**Status:** protocol written 2026-12-20, **before any run of this extension exists**. It is exploratory and descriptive. It adds no hypothesis to, and changes nothing in:
- the Phase 3 pre-registration;
- the controlled-sequence PR decision (`results/analysis_final/20261220T210115Z_seed0`, INCONCLUSIVE);
- D1 (`docs/proposal_v4_addendum_D1.md`, frozen thresholds, test results);
- Phase 4 / Gate B.

## 1. Research question

On the sequences driven by **observed** data, is the accuracy–compute–memory trade-off between periodic from-scratch retraining (PR) and replay continual learning the same as on the controlled synthetic shifts?

The sequences are Q-NAT-D (real Abilene/GÉANT traffic-matrix windows, one week apart) and Q-NAT-T (real AS-733 topology snapshots, 30 days apart).

## 2. Limitation of the completed work that this addresses

| Completed work | What it covers | Gap |
|---|---|---|
| Phase 3 (225 runs) | FT, uniform, DFR on 12 controlled and 3 natural sequences | No PR anywhere |
| Final phase PR (36 runs) | PR vs FT/replay on the **12 controlled** sequences only | PR never tested on data-driven change |
| D1 P4/P5 | Keep-or-adapt decisions on unseen Zoo topologies | Not about retraining vs CL |

The assignment asks for a comparison with periodic retraining and for "performance after topology changes". The only sequence whose topology changes come from real observations (Q-NAT-T) has no PR result.

## 3. What is new, stated without exaggeration

- **New:** the first PR results on the natural sequences, so the full method set (no adaptation, FT, uniform, DFR, PR) is compared on real topology evolution and real traffic drift.
- **Not new:** no new method, no new data, no new environment. The extension checks whether a finding from synthetic shifts holds on the data-driven sequences (external validity); it is not a methodological contribution.

Two features of the existing Phase 3 natural results make it informative, rather than a repeat:

1. **Q-NAT-T (AS-733).** This sequence has the largest stale-routing magnitude among all sequences: mean M from the base regime is 0.51, against 0.17–0.42 for the controlled ones. Replay beat FT there (seeds 0–2: uniform 0.777, DFR 0.786, FT 0.756). Whether PR's controlled advantage persists under real topology growth is open.
2. **Q-NAT-D/GÉANT.** No adaptation (0.920) scored **above** every adaptive method (FT 0.905, uniform 0.908, DFR 0.913; seeds 0–2). PR shows whether that loss comes from sequential updating, which PR avoids by restarting from scratch, or from training on the drifted traffic at all.

**Q-NAT-D/Abilene is at the ceiling:** every method scores 0.980–0.982. It is run for completeness (cheap) and reported, but **not interpreted**.

## 4. Design (paired, reusing everything)

| Item | Value | Source (reused unchanged) |
|---|---|---|
| Sequences, regimes, Dijkstra references, M | Q-NAT-D/abilene, Q-NAT-D/geant, Q-NAT-T/as733s577 | `results/continual/20261214T144744Z_seed0/sequences/` (copied with `--reuse-sequences`) |
| Stage-0 policy, SNDlib | Phase 2 single-regime GraphSAGE-PPO, seeds 0–2 | `results/single_regime/20261213T232208Z_seed0/<family>/sage_ppo_fdist/seed<k>/model.pt` |
| Stage-0 policy, AS-733 | Phase 3's own AS-733 pre-training, seeds 0–2 | `results/continual/20261214T144744Z_seed0/pretrained/as733s577/seed<k>/model.pt` (`--reuse-pretrained`) |
| PR method and settings | Retrain from scratch at stages 2 and 4, 300,000 steps, balanced mixture of all seen regimes, unbounded memory | Identical to the controlled PR run (`continual.yaml`: `pr_period`, `pr_steps`, `pr_eval_every_updates`) |
| Seeds | 0, 1, 2 (the controlled PR run used the same) | — |
| Test set | The same seeded test episodes and references as Phase 3 | Reused sequence folders |
| Baselines | Phase 3 FT, uniform, DFR (seeds 0–2), and no adaptation (the stage-0 column) | `results/continual/20261214T144744Z_seed0/runs/...` (not re-run) |

- **Units:** 9, from 3 sequences × 3 seeds.
- **Pairing guards:**
  - `pr_natural` sets `require_pretrained: true`, so the run stops rather than silently pre-training a new AS-733 policy.
  - `--dry-run` prints which checkpoint each job starts from and checks it against Phase 3's own record.
  - The analysis stops unless every PR unit's stage-0 column equals the Phase 3 FT column exactly.
- **Leakage:** none is possible from this extension. PR trains only on regimes 0..j at stage j (the same sampler as the controlled run). The test seeds come from the disjoint evaluation block and are never used in training.

## 5. Pre-specified descriptive readouts (no hypothesis test)

These are written by `scripts/analyze_natural_pr.py` to `summary.json` and `contrasts.csv`:

1. For each natural sequence, the paired mean of uniform − PR and DFR − PR in final ACC, the per-seed values, and the number of seeds below 0.
2. **Sign agreement with the controlled result.** On controlled sequences both replay − PR means were negative. For each natural sequence, does the mean have the same sign?
3. **Pooled over the 9 units:** the mean difference and a bootstrap 95% CI (2,000 resamples, seed 0; descriptive). Also whether |mean| < 0.02, the controlled margin, used here only as a yardstick.
4. The overhead ratios PR / replay: environment steps and stored scenarios. Wall time is reported but depends on the machine.
5. **Q-NAT-D/GÉANT:** frozen − PR, which tells whether PR also scores below no adaptation.
6. The same metrics as the controlled analysis: final ACC, ACC over time, forgetting, zero-shot, learned.

**Wording fixed in advance for the pooled readout 3:**

| Pooled 95% CI | Wording |
|---|---|
| Inside [−0.02, +0.02] | "On the natural sequences, replay and PR were within the 0.02 margin (descriptive, 9 units)." |
| Entirely below −0.02 | "PR was clearly better on the natural sequences (descriptive)." |
| Entirely above +0.02 | "Replay was clearly better on the natural sequences (descriptive)." |
| Otherwise | "Not resolved with 9 units." |

Per-sequence results with 3 seeds are described, never called significant.

## 6. What this extension cannot establish

- **Generalisation to real networks.** The dynamics are simulated (see `REAL_WORLD_DATA_FEASIBILITY.md` §0). The data drive the regimes; they do not measure routing outcomes.
- **Any confirmatory claim.** There are 3 sequences × 3 seeds, a single topology for Q-NAT-T, and no correction across readouts.
- **Why PR is better or worse.** PR differs from replay in two ways at once: it restarts from scratch, and it uses 2.9× the environment steps. Neither this extension nor the controlled run separates the two. A compute-matched replay control (replay given about 598k steps) would be needed, and is **not** part of this extension.
- **Any change to earlier conclusions.** The controlled decision stays INCONCLUSIVE whatever this shows.

## 7. Outputs

- **Run:** `results/continual/<UTC>_seed0_pr_natural/`. It contains `runs/<seq>/<family>/pr/seed<k>/{A.csv, summary.json, model.pt, train_log.csv, curves.csv, replay_counts.csv, dfr_log.csv}`, plus `summary.csv`, `config.yaml` and `meta.json`.
- **Analysis:** `results/analysis_natural_pr/<UTC>_seed0/`, with `per_run.csv`, `by_sequence.csv`, `contrasts.csv`, `overhead.csv`, `comparison_with_controlled.csv`, `summary.json` and `fig_natural_pr.png`.

## 8. Amendment A1 (2026-12-20, before any run of this extension): running on Kaggle

The runs will be executed on Kaggle, while the Phase 3 baselines were computed in the development container. Kaggle has a different PyTorch build. The original text is kept above; this amendment changes only how pairing is checked.

- **Input identity is checked before the run, by SHA256.** This replaces the path-based check. Before anything runs, `scripts/locate_natural_pr_inputs.py` checks 138 Phase 3 files and 12 Phase 2 files against `configs/extension/natural_pr_inputs.json`, which was generated from the committed runs. The files are the regimes, references, stage-0 checkpoints and baseline `A.csv`/`summary.json`. A missing file stops the run; a different file stops it too. The dry run checks each job's stage-0 checkpoint by SHA256.
- **Stage-0 column after the run.** §4 said the PR stage-0 column must equal FT's "exactly". That holds on the same software. Across software, the same checkpoint can be evaluated with floating-point differences that occasionally flip a greedy action. Therefore:
  - the largest |PR − FT| over all stage-0 entries is **measured and reported** (`summary.json` → `pairing`);
  - the analysis **stops above 0.02** in any entry.
  - This tolerance is fixed now, before any run.
  - Interpretation: drift below the tolerance is cross-platform numerical noise. It also sets a floor under which PR − baseline differences on these sequences should not be interpreted, and it is reported next to them.
- **Bundled Phase 2 copy.** The Kaggle project ZIP bundles the 6 Abilene/GÉANT stage-0 checkpoints (Phase 2, about 1 MB), byte-identical to the originals under the same SHA256. They are used only if the attached inputs do not contain them. No Phase 3 output is bundled.
