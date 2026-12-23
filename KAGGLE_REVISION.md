# Running the revision experiments on Kaggle

- **Package:** `FEW_revision_kaggle.zip`. Its SHA-256 is in `SHA256SUMS_revision`.
- **Protocol:** `docs/research/REVISION_PROTOCOL.md`, committed before any revision run.
- **Notebooks:** `notebooks/revision/` (inside the ZIP):
  - one preset notebook per batch, named `<variant>_b<k>.ipynb` (38 in all);
  - `rev_ns3.ipynb`;
  - `rev_analyze.ipynb`.
- **Status:** prepared and checked. **No revision experiment has been run.**
- **Exception:** R4 (cluster-level statistics) needed no new runs. It is already computed from the committed results, in `results/analysis_cluster/20261222T230143Z_seed0`.

## What each review point became

| Review point | Item | What runs | Notebooks |
|---|---|---|---|
| Align reward with latency-based evaluation | R1 | `rev_reward_latency` vs control `rev_arch_sage`: new stage-0 policies trained with a per-hop latency reward, then uniform replay | `rev_reward_latency_b1..2`, `rev_arch_sage_b1..2` |
| Validate with ns-3 / external simulator | R2 | Fast model vs ns-3 3.44 (official PyPI bindings), on the base regime of 3 topologies × 3 loads, for shortest-path and learned-policy paths | `rev_ns3` |
| Cumulative drift sequences | R3 | `rev_chain`: 4 new chained sequences (R_j = g(R_{j−1})) × 3 topologies; FT, uniform, DFR, PR | `rev_chain_b1..12` |
| Cluster-level statistics | R4 | **Done already** (no runs) | — |
| Controlled PR/replay comparisons | R5 | `rev_pr_factorial`: PR without re-initialisation, PR with the 160-scenario reservoir, both, and uniform replay with unbounded memory | `rev_pr_factorial_b1..13` |
| Architecture and DFR ablations | R6 | `rev_arch_gat`, `rev_arch_mlp` (vs `rev_arch_sage`); `rev_dfr_ablation`: drift-only, forgetting-only, flat | `rev_arch_gat_b1..2`, `rev_arch_mlp_b1..2`, `rev_dfr_ablation_b1..5` |

## Runtime and order

Each batch fits one CPU session of about 2 h, estimated with the Kaggle/container ratio 3.9. The last replay-matched runs were faster than that estimate (ratio about 2.75; batches took 1.0–1.15 h instead of the estimated 1.3–1.8 h), so expect most batches to take about 1.2–1.6 h. Two inputs to the estimate were not measured: the GAT cost factor and the build time of the new chained sequences.

| Tier | Run | Sessions | Total session-hours (est.) |
|---|---|---|---|
| **1** (answers R1, R2, R6) | `rev_ns3`, `rev_arch_sage` ×2, `rev_reward_latency` ×2, `rev_arch_gat` ×2, `rev_arch_mlp` ×2, `rev_dfr_ablation` ×5 | 14 | about 25 |
| **2** (answers R5) | `rev_pr_factorial` ×13 | 13 | about 27 |
| **3** (answers R3) | `rev_chain` ×12 | 12 | about 25 |

- Sessions are independent: run as many at once as Kaggle allows.
- A variant is analysed only once **all** of its batches are present. Missing variants are listed as not run, never treated as results.

## Steps

1. **Upload the package.** Datasets → New Dataset → `FEW_revision_kaggle.zip`.
2. **Run the batch notebooks.** For each notebook you choose:
   - File → Import Notebook;
   - Add Input → the dataset;
   - Accelerator **None (CPU)**, Internet **On**;
   - **Save & Run All (Commit)**.
   - Do not edit `VARIANT` or `BATCH`.
   - Each notebook:
     - checks the 661 bundled inputs by SHA-256;
     - runs `tests/test_revision.py`;
     - checks its job plan;
     - trains its batch;
     - saves a checkpoint every 30 min.
   - **Resume:** attach the notebook's own earlier output and run it again; finished jobs are skipped.
3. **Run `rev_ns3`** (same settings). It installs `ns3==3.44.post0` with pip. ns-3 runs on the CPU, with no GPU.
4. **Run the analysis.** `rev_analyze`: Add Input → the dataset, plus the Notebook Output of every finished batch notebook. It pools complete variants and runs `scripts/analyze_revision.py`.
5. **Send me:**
   - `rev_analysis_results.zip` and its `.sha256`;
   - `rev_ns3_results.zip` and its `.sha256`.

## Requirements per session

| Resource | Requirement |
|---|---|
| Accelerator | **None (CPU)**, 4 CPUs. A GPU session is slower here (2 CPUs) and spends GPU quota. |
| Internet | **On** (`torch_geometric`, and `ns3` for R2) |
| Output | A few MB per batch |
