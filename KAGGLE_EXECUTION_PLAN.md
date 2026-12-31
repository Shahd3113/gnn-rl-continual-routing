# Kaggle execution plan: revision experiments on 6 accounts

**Package:** `FEW_revision_kaggle.zip`
- SHA-256: `73024d1c7e9761eb01f841d398c541ca115e225606a79c315d327117f469b0e0`
- Built from commit `8cd1fe0a`, 904 files.

This plan was written by inspecting the package itself:
- the 40 notebooks in `notebooks/revision/`;
- the 7 batch files in `configs/extension/revision/`;
- the notebook code (inputs, outputs, resume logic, device use);
- the run scripts.

Nothing in the implementation, notebooks, configurations, seeds, thresholds or protocol was changed. Labels used below:
- **[verified]**: checked in the package or in earlier Kaggle logs;
- **[estimate]**: a number derived from measurements, not a guarantee;
- **[not verified]**: a Kaggle platform behaviour I could not check from here.

Review points used throughout:

| Code | Review point | Protocol item |
|---|---|---|
| P1 | Align reward with latency-based evaluation | R1 |
| P2 | Validate with ns-3 / external simulator | R2 |
| P3 | Cumulative drift sequences | R3 |
| P4 | Cluster-level statistics | R4 |
| P5 | Controlled PR/replay comparisons | R5 |
| P6 | Architecture and DFR ablations | R6 |

**P4 needs no Kaggle notebook [verified].** It is already computed from committed results, in `results/analysis_cluster/20261222T230143Z_seed0`, which is inside the ZIP. `rev_analyze` also applies the same cluster-level statistics to every new contrast.

---

## 1. Every notebook you need to run

There are **40 notebooks** in all [verified]:
- 38 batch notebooks;
- `rev_ns3`;
- `rev_analyze`.

Every notebook is preset: **edit nothing** (`VARIANT`, `BATCH` and all settings are fixed in the notebook).

**Inputs**
- **D1** = the dataset made from `FEW_revision_kaggle.zip`.
- **D2** = the dataset of all batch result ZIPs (section 6).

**Runtime**
- Est. training h = the per-batch estimate stored in the batch file. It assumes a Kaggle/container speed ratio of 3.9; the range uses 3.5–4.4.
- Add about **10 min of setup** per notebook (pip install, SHA-256 check of 661 inputs, 21 unit tests, dry run) [estimate].
- The last comparable Kaggle run finished faster than its estimate: replay-matched batches estimated at 1.3–1.8 h took 59–69 min [verified, from `EXTENSION_REPLAY_MATCHED_RESULTS.md`]. Expect most sessions to take about 0.7–1.0 × the estimate [estimate; based on one earlier workload].

**Requirements.** "Required for Px" means that review point gets no result unless **every** batch of that variant finishes. The analysis skips a variant with any batch missing [verified in `rev_analyze.ipynb`, cell 3]. Nothing is optional unless you decide to drop a whole review point:
- Tier 1 answers P1, P2 and P6;
- Tier 2 answers P5;
- Tier 3 answers P3.

**Dependencies [verified].** No batch notebook depends on any other notebook:
- each one reads only D1;
- it builds anything it needs itself: stage-0 policies for `rev_arch_*` and `rev_reward_latency`, and the new sequences for `rev_chain`;
- each such item is built in exactly one batch, which `tests/test_revision.py` checks;
- `rev_ns3` is independent too.

Only `rev_analyze` depends on others: on all 38 batch outputs.

| # | Notebook file | Review point | Variant / batch | Tier | Jobs | Est. training h (range) | Required? | Inputs | Output to keep | Depends on | Account |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `notebooks/revision/rev_arch_sage_b1.ipynb` | P1 + P6 | `rev_arch_sage` batch 1 of 2 | 1 | 20 | 2.00 (1.79–2.26) | Required for P1 + P6 | D1 | `rev_arch_sage_b1_results.zip` (+ `.sha256`) | none | A3 |
| 2 | `notebooks/revision/rev_arch_sage_b2.ipynb` | P1 + P6 | `rev_arch_sage` batch 2 of 2 | 1 | 16 | 1.64 (1.48–1.86) | Required for P1 + P6 | D1 | `rev_arch_sage_b2_results.zip` (+ `.sha256`) | none | A2 |
| 3 | `notebooks/revision/rev_reward_latency_b1.ipynb` | P1 | `rev_reward_latency` batch 1 of 2 | 1 | 20 | 2.00 (1.79–2.26) | Required for P1 | D1 | `rev_reward_latency_b1_results.zip` (+ `.sha256`) | none | A4 |
| 4 | `notebooks/revision/rev_reward_latency_b2.ipynb` | P1 | `rev_reward_latency` batch 2 of 2 | 1 | 16 | 1.64 (1.48–1.86) | Required for P1 | D1 | `rev_reward_latency_b2_results.zip` (+ `.sha256`) | none | A1 |
| 5 | `notebooks/revision/rev_arch_gat_b1.ipynb` | P6 | `rev_arch_gat` batch 1 of 2 | 1 | 20 | 2.30 (2.06–2.59) | Required for P6 | D1 | `rev_arch_gat_b1_results.zip` (+ `.sha256`) | none | A2 |
| 6 | `notebooks/revision/rev_arch_gat_b2.ipynb` | P6 | `rev_arch_gat` batch 2 of 2 | 1 | 16 | 1.89 (1.70–2.13) | Required for P6 | D1 | `rev_arch_gat_b2_results.zip` (+ `.sha256`) | none | A6 |
| 7 | `notebooks/revision/rev_arch_mlp_b1.ipynb` | P6 | `rev_arch_mlp` batch 1 of 2 | 1 | 20 | 2.00 (1.79–2.26) | Required for P6 | D1 | `rev_arch_mlp_b1_results.zip` (+ `.sha256`) | none | A5 |
| 8 | `notebooks/revision/rev_arch_mlp_b2.ipynb` | P6 | `rev_arch_mlp` batch 2 of 2 | 1 | 16 | 1.64 (1.48–1.86) | Required for P6 | D1 | `rev_arch_mlp_b2_results.zip` (+ `.sha256`) | none | A6 |
| 9 | `notebooks/revision/rev_dfr_ablation_b1.ipynb` | P6 | `rev_dfr_ablation` batch 1 of 5 | 1 | 22 | 1.74 (1.56–1.96) | Required for P6 | D1 | `rev_dfr_ablation_b1_results.zip` (+ `.sha256`) | none | A1 |
| 10 | `notebooks/revision/rev_dfr_ablation_b2.ipynb` | P6 | `rev_dfr_ablation` batch 2 of 5 | 1 | 21 | 1.74 (1.56–1.96) | Required for P6 | D1 | `rev_dfr_ablation_b2_results.zip` (+ `.sha256`) | none | A6 |
| 11 | `notebooks/revision/rev_dfr_ablation_b3.ipynb` | P6 | `rev_dfr_ablation` batch 3 of 5 | 1 | 22 | 1.74 (1.56–1.96) | Required for P6 | D1 | `rev_dfr_ablation_b3_results.zip` (+ `.sha256`) | none | A3 |
| 12 | `notebooks/revision/rev_dfr_ablation_b4.ipynb` | P6 | `rev_dfr_ablation` batch 4 of 5 | 1 | 21 | 1.73 (1.55–1.95) | Required for P6 | D1 | `rev_dfr_ablation_b4_results.zip` (+ `.sha256`) | none | A5 |
| 13 | `notebooks/revision/rev_dfr_ablation_b5.ipynb` | P6 | `rev_dfr_ablation` batch 5 of 5 | 1 | 22 | 1.74 (1.56–1.97) | Required for P6 | D1 | `rev_dfr_ablation_b5_results.zip` (+ `.sha256`) | none | A4 |
| 14 | `notebooks/revision/rev_pr_factorial_b1.ipynb` | P5 | `rev_pr_factorial` batch 1 of 13 | 2 | 12 | 2.08 (1.87–2.35) | Required for P5 | D1 | `rev_pr_factorial_b1_results.zip` (+ `.sha256`) | none | A1 |
| 15 | `notebooks/revision/rev_pr_factorial_b2.ipynb` | P5 | `rev_pr_factorial` batch 2 of 13 | 2 | 11 | 2.00 (1.79–2.26) | Required for P5 | D1 | `rev_pr_factorial_b2_results.zip` (+ `.sha256`) | none | A2 |
| 16 | `notebooks/revision/rev_pr_factorial_b3.ipynb` | P5 | `rev_pr_factorial` batch 3 of 13 | 2 | 11 | 1.99 (1.79–2.25) | Required for P5 | D1 | `rev_pr_factorial_b3_results.zip` (+ `.sha256`) | none | A1 |
| 17 | `notebooks/revision/rev_pr_factorial_b4.ipynb` | P5 | `rev_pr_factorial` batch 4 of 13 | 2 | 11 | 2.23 (2.00–2.51) | Required for P5 | D1 | `rev_pr_factorial_b4_results.zip` (+ `.sha256`) | none | A2 |
| 18 | `notebooks/revision/rev_pr_factorial_b5.ipynb` | P5 | `rev_pr_factorial` batch 5 of 13 | 2 | 11 | 1.99 (1.78–2.24) | Required for P5 | D1 | `rev_pr_factorial_b5_results.zip` (+ `.sha256`) | none | A6 |
| 19 | `notebooks/revision/rev_pr_factorial_b6.ipynb` | P5 | `rev_pr_factorial` batch 6 of 13 | 2 | 11 | 1.99 (1.79–2.25) | Required for P5 | D1 | `rev_pr_factorial_b6_results.zip` (+ `.sha256`) | none | A4 |
| 20 | `notebooks/revision/rev_pr_factorial_b7.ipynb` | P5 | `rev_pr_factorial` batch 7 of 13 | 2 | 11 | 2.02 (1.81–2.28) | Required for P5 | D1 | `rev_pr_factorial_b7_results.zip` (+ `.sha256`) | none | A4 |
| 21 | `notebooks/revision/rev_pr_factorial_b8.ipynb` | P5 | `rev_pr_factorial` batch 8 of 13 | 2 | 11 | 2.02 (1.81–2.28) | Required for P5 | D1 | `rev_pr_factorial_b8_results.zip` (+ `.sha256`) | none | A3 |
| 22 | `notebooks/revision/rev_pr_factorial_b9.ipynb` | P5 | `rev_pr_factorial` batch 9 of 13 | 2 | 11 | 2.02 (1.81–2.28) | Required for P5 | D1 | `rev_pr_factorial_b9_results.zip` (+ `.sha256`) | none | A5 |
| 23 | `notebooks/revision/rev_pr_factorial_b10.ipynb` | P5 | `rev_pr_factorial` batch 10 of 13 | 2 | 11 | 2.26 (2.03–2.55) | Required for P5 | D1 | `rev_pr_factorial_b10_results.zip` (+ `.sha256`) | none | A3 |
| 24 | `notebooks/revision/rev_pr_factorial_b11.ipynb` | P5 | `rev_pr_factorial` batch 11 of 13 | 2 | 11 | 2.04 (1.83–2.31) | Required for P5 | D1 | `rev_pr_factorial_b11_results.zip` (+ `.sha256`) | none | A6 |
| 25 | `notebooks/revision/rev_pr_factorial_b12.ipynb` | P5 | `rev_pr_factorial` batch 12 of 13 | 2 | 11 | 2.29 (2.06–2.59) | Required for P5 | D1 | `rev_pr_factorial_b12_results.zip` (+ `.sha256`) | none | A5 |
| 26 | `notebooks/revision/rev_pr_factorial_b13.ipynb` | P5 | `rev_pr_factorial` batch 13 of 13 | 2 | 11 | 2.25 (2.02–2.54) | Required for P5 | D1 | `rev_pr_factorial_b13_results.zip` (+ `.sha256`) | none | A4 |
| 27 | `notebooks/revision/rev_chain_b1.ipynb` | P3 | `rev_chain` batch 1 of 12 | 3 | 12 | 2.20 (1.97–2.48) | Required for P3 | D1 | `rev_chain_b1_results.zip` (+ `.sha256`) | none | A3 |
| 28 | `notebooks/revision/rev_chain_b2.ipynb` | P3 | `rev_chain` batch 2 of 12 | 3 | 12 | 2.20 (1.97–2.48) | Required for P3 | D1 | `rev_chain_b2_results.zip` (+ `.sha256`) | none | A5 |
| 29 | `notebooks/revision/rev_chain_b3.ipynb` | P3 | `rev_chain` batch 3 of 12 | 3 | 12 | 2.20 (1.97–2.48) | Required for P3 | D1 | `rev_chain_b3_results.zip` (+ `.sha256`) | none | A2 |
| 30 | `notebooks/revision/rev_chain_b4.ipynb` | P3 | `rev_chain` batch 4 of 12 | 3 | 12 | 2.20 (1.97–2.48) | Required for P3 | D1 | `rev_chain_b4_results.zip` (+ `.sha256`) | none | A1 |
| 31 | `notebooks/revision/rev_chain_b5.ipynb` | P3 | `rev_chain` batch 5 of 12 | 3 | 12 | 2.18 (1.95–2.46) | Required for P3 | D1 | `rev_chain_b5_results.zip` (+ `.sha256`) | none | A6 |
| 32 | `notebooks/revision/rev_chain_b6.ipynb` | P3 | `rev_chain` batch 6 of 12 | 3 | 12 | 2.18 (1.95–2.46) | Required for P3 | D1 | `rev_chain_b6_results.zip` (+ `.sha256`) | none | A4 |
| 33 | `notebooks/revision/rev_chain_b7.ipynb` | P3 | `rev_chain` batch 7 of 12 | 3 | 12 | 2.18 (1.95–2.46) | Required for P3 | D1 | `rev_chain_b7_results.zip` (+ `.sha256`) | none | A3 |
| 34 | `notebooks/revision/rev_chain_b8.ipynb` | P3 | `rev_chain` batch 8 of 12 | 3 | 12 | 2.18 (1.95–2.46) | Required for P3 | D1 | `rev_chain_b8_results.zip` (+ `.sha256`) | none | A5 |
| 35 | `notebooks/revision/rev_chain_b9.ipynb` | P3 | `rev_chain` batch 9 of 12 | 3 | 12 | 1.75 (1.57–1.97) | Required for P3 | D1 | `rev_chain_b9_results.zip` (+ `.sha256`) | none | A2 |
| 36 | `notebooks/revision/rev_chain_b10.ipynb` | P3 | `rev_chain` batch 10 of 12 | 3 | 12 | 1.75 (1.57–1.97) | Required for P3 | D1 | `rev_chain_b10_results.zip` (+ `.sha256`) | none | A6 |
| 37 | `notebooks/revision/rev_chain_b11.ipynb` | P3 | `rev_chain` batch 11 of 12 | 3 | 12 | 1.75 (1.57–1.97) | Required for P3 | D1 | `rev_chain_b11_results.zip` (+ `.sha256`) | none | A1 |
| 38 | `notebooks/revision/rev_chain_b12.ipynb` | P3 | `rev_chain` batch 12 of 12 | 3 | 12 | 1.75 (1.57–1.97) | Required for P3 | D1 | `rev_chain_b12_results.zip` (+ `.sha256`) | none | A2 |
| 39 | `notebooks/revision/rev_ns3.ipynb` | P2 | R2, ns-3 validation (1 notebook, no batches) | 1 | — | **not measured** (planning placeholder 2.0) | Required for P2 | D1 + Internet (pip `ns3==3.44.post0`) | `rev_ns3_results.zip` (+ `rev_ns3_results.sha256`) | none | A1 |
| 40 | `notebooks/revision/rev_analyze.ipynb` | P1, P3, P5, P6 (and P4-style cluster statistics on them) | pooled analysis | last | — | minutes (not measured at full size) | Required | D1 + D2 (all batch results) | `rev_analysis_results.zip` (+ `rev_analysis_results.sha256`) | **all 38 batch notebooks** (a variant is analysed only if all its batches are present) | A1 |

---

## 2. Input datasets and files

### 2.1 Original project datasets (SNDlib, TopologyZoo, AS-733, raw traffic matrices)

**Not needed. Do not upload them [verified].**
- The ZIP contains no `data/processed/`.
- The base regime R_0 of each family is read from the bundled Phase 3 sequences.
- `rev_chain` builds its new sequences from that saved R_0 (`chain_base_run`). The test `test_chain_sequence_is_cumulative_without_raw_data` passed in a clean extraction with no raw data present.

### 2.2 Revision package files

| File | Where it comes from | Upload as a Kaggle Dataset? | Used by | Shareable across the 6 accounts? |
|---|---|---|---|---|
| `FEW_revision_kaggle.zip` (6.4 MB) | Delivered to you; `release/FEW_revision_kaggle.zip` in the project | **Yes**. This is D1, and it is the only file you must upload before running. | All 40 notebooks | Yes: the same file in every account. Simplest: **each account uploads its own copy** as a private dataset (identical file), so no sharing permissions are needed. |
| `SHA256SUMS_revision` | Delivered with the ZIP | No (checking only) | You, before uploading | — |
| The 40 `.ipynb` files | **Inside** the ZIP, at `few-continual-graph-rl/notebooks/revision/` | No: you *import* them as notebooks (step 5.3) | — | Each account imports only its own notebooks (section 3) |

**Contents of the ZIP [verified].**
- Code, configs and tests.
- The 661 frozen inputs listed in `configs/extension/revision_inputs.json`:
  - Phase 3 sequences and runs;
  - PR runs;
  - Phase 2 stage-0 policies;
  - the calibration run;
  - analysis_final;
  - replay-matched;
  - analysis_cluster.
- Every notebook checks the 661 inputs by SHA-256 before it runs.

**Directory structure: none required [verified].**
- A notebook searches all of `/kaggle/input` for the project, both as a ZIP and as an unpacked folder (`find_project()`, cell 3).
- The dataset name does not matter. Suggested name: `few-revision-kaggle`.
- It does not matter whether Kaggle unpacks the ZIP on upload [not verified which Kaggle does; both forms are handled].

**Packages installed from the Internet at run time** (so Internet must be **ON**):

| Package | Notebooks | Notes |
|---|---|---|
| The project itself (`pip install -e .`), `pytest`, `matplotlib`, `torch_geometric` | All notebooks | — |
| `ns3==3.44.post0` (official ns-3 Python bindings, about 69 MB wheel, brings `cppyy`) | `rev_ns3` only | Wheels exist for CPython 3.8–3.13 on Linux x86-64 [verified on PyPI]. The last Kaggle session ran Python 3.13.18 [verified, `kaggle_logs/versions.json`]. No system packages or apt installs are needed; the ns-3 code path was checked here with this wheel. |
| `torch` | All | Preinstalled on Kaggle; it was `2.11.0+cpu` last time [verified]. |

### 2.3 Generated intermediate files

**Nothing to upload [verified].** They are created inside the session that needs them and saved in that batch's results ZIP:
- stage-0 policies pre-trained in the run (`rev_arch_*`, `rev_reward_latency`);
- the `Q-CUM-*` sequences (`rev_chain`);
- the checkpoint ZIPs.

### 2.4 Outputs from earlier batches

These are needed in only two cases:

| When | What to attach | To which notebook |
|---|---|---|
| Final analysis | All 38 `*_results.zip` files, as one dataset D2 | `rev_analyze` |
| Resuming an interrupted batch | That batch's own `<variant>_b<k>_checkpoint.zip`, or its earlier notebook output | The **same** batch notebook (section 5, step 10) |

---

## 3. Six-account parallel plan

**Assignment method.** Tier 1 notebooks first, then Tier 2, then Tier 3. Within each tier the longest go first, each to the account with the least load so far. Resulting per-account load: 13.2–15.1 h of session time [estimate, including setup]. `rev_ns3` (runtime unknown) is placed first on A1, so it has the most time to finish.

**How many sessions can run at the same time on one account? [not verified]**
- Kaggle does not publish this in a form I could check.
- Earlier, 5 CPU sessions of the replay-matched extension ran in parallel and started within 5 minutes of each other [verified]. The logs do not say whether they were on one account.
- So: in each account, **start the notebooks in the listed order, all at once**. If Kaggle queues some, they start when a slot frees up. The order puts Tier 1 first, so Tier 1 always finishes first.

| Account | Batch IDs (start in this order) | Notebook filenames | Tier | Review points | Expected runtime (sum of sessions) [estimate] | Required inputs | Outputs |
|---|---|---|---|---|---|---|---|
| **A1** | ns3; dfr_ablation 1; reward_latency 2; pr_factorial 1, 3; chain 4, 11 | `rev_ns3`, `rev_dfr_ablation_b1`, `rev_reward_latency_b2`, `rev_pr_factorial_b1`, `rev_pr_factorial_b3`, `rev_chain_b4`, `rev_chain_b11` (+ `rev_analyze` at the very end) | 1,1,1,2,2,3,3 | P2, P6, P1, P5, P5, P3, P3 | 14.4 h (ns-3 counted as 2.0 h, not measured) | D1 (D1 + D2 for `rev_analyze`) | `rev_ns3_results.zip`, `rev_dfr_ablation_b1_results.zip`, `rev_reward_latency_b2_results.zip`, `rev_pr_factorial_b1_results.zip`, `rev_pr_factorial_b3_results.zip`, `rev_chain_b4_results.zip`, `rev_chain_b11_results.zip`, later `rev_analysis_results.zip` |
| **A2** | arch_gat 1; arch_sage 2; pr_factorial 4, 2; chain 3, 9, 12 | `rev_arch_gat_b1`, `rev_arch_sage_b2`, `rev_pr_factorial_b4`, `rev_pr_factorial_b2`, `rev_chain_b3`, `rev_chain_b9`, `rev_chain_b12` | 1,1,2,2,3,3,3 | P6, P1+P6, P5, P5, P3, P3, P3 | 15.1 h | D1 | `<notebook name>_results.zip` for each |
| **A3** | arch_sage 1; dfr_ablation 3; pr_factorial 10, 8; chain 1, 7 | `rev_arch_sage_b1`, `rev_dfr_ablation_b3`, `rev_pr_factorial_b10`, `rev_pr_factorial_b8`, `rev_chain_b1`, `rev_chain_b7` | 1,1,2,2,3,3 | P1+P6, P6, P5, P5, P3, P3 | 13.4 h | D1 | `<notebook name>_results.zip` for each |
| **A4** | reward_latency 1; dfr_ablation 5; pr_factorial 13, 7, 6; chain 6 | `rev_reward_latency_b1`, `rev_dfr_ablation_b5`, `rev_pr_factorial_b13`, `rev_pr_factorial_b7`, `rev_pr_factorial_b6`, `rev_chain_b6` | 1,1,2,2,2,3 | P1, P6, P5, P5, P5, P3 | 13.2 h | D1 | `<notebook name>_results.zip` for each |
| **A5** | arch_mlp 1; dfr_ablation 4; pr_factorial 12, 9; chain 2, 8 | `rev_arch_mlp_b1`, `rev_dfr_ablation_b4`, `rev_pr_factorial_b12`, `rev_pr_factorial_b9`, `rev_chain_b2`, `rev_chain_b8` | 1,1,2,2,3,3 | P6, P6, P5, P5, P3, P3 | 13.4 h | D1 | `<notebook name>_results.zip` for each |
| **A6** | arch_gat 2; dfr_ablation 2; arch_mlp 2; pr_factorial 11, 5; chain 5, 10 | `rev_arch_gat_b2`, `rev_dfr_ablation_b2`, `rev_arch_mlp_b2`, `rev_pr_factorial_b11`, `rev_pr_factorial_b5`, `rev_chain_b5`, `rev_chain_b10` | 1,1,1,2,2,3,3 | P6, P6, P6, P5, P5, P3, P3 | 14.4 h | D1 | `<notebook name>_results.zip` for each |

Totals: 38 batch notebooks + `rev_ns3` on the 6 accounts, then `rev_analyze` once on A1.

**Overall wall-clock time** [estimate: list scheduling with the estimates above]

| Sessions Kaggle runs at once per account | All 39 runs done | Tier 1 done | Tier 1 + 2 done |
|---|---|---|---|
| 1 | about 15 h | about 6 h | about 11 h |
| 2 | about 8.5 h | about 3.7 h | about 6.5 h |
| 3 | about 6 h | about 2.5 h | about 4.3 h |
| 4–5 | about 4.5 h | about 2.5 h | — |
| 7 (everything at once) | about 2.5 h | about 2.5 h | about 2.5 h |

`rev_analyze` then takes minutes [estimate; not run at full size].

**Rules this schedule respects**
- No batch waits for another [verified: no dependencies].
- No preprocessing is repeated across accounts. Each in-run stage-0 policy and each new sequence belongs to exactly one batch [verified by `tests/test_revision.py`].
- Every session is far below the 12-hour session limit that the project's earlier Kaggle guides worked with. The largest estimate is 2.59 h + setup. [The 12 h limit was not re-checked; Kaggle may change it.]

**Kaggle rules.** Kaggle allows one account per person. Each team member should start the sessions on their own account. You coordinate with this plan and collect the outputs.

### Fallback schedule (interrupted, failed or queued sessions)

1. **A session stopped** (error, timeout, platform restart): resume it **in the same account** (section 5, step 10). Finished jobs are skipped; only the job that was running restarts [verified: `RESUME = 'auto'`, `--resume`].
2. **An account becomes unavailable:**
   - Its owner, or anyone with the downloaded files, downloads the batch's last `<variant>_b<k>_checkpoint.zip` from the Output tab of that version.
   - Another account uploads it as a dataset.
   - That account imports **the same notebook file** and attaches D1 plus that dataset.
   - `RESUME='auto'` finds the checkpoint of exactly this variant and batch in any ZIP under `/kaggle/input` [verified in cell 6, `input_runs()`].
   - If no checkpoint exists, start the same notebook fresh on the other account. The result is the same, because every job seeds itself [verified].
3. **Uneven progress:** move unstarted notebooks from the busiest account to the first account that becomes idle. Order of moving: Tier 3 first, then Tier 2. Never move a notebook that is already running.
4. **Never run the same batch twice at the same time** on two accounts. It is harmless for the results (identical seeds, and the analysis keeps one copy per job) but wastes a slot.
5. **A batch ends with the message `not all jobs of this batch finished`:** resume it, as in step 1. Do not put an incomplete batch into D2. `rev_analyze` would leave out the whole variant.
6. **A failure before training** (SHA-256 mismatch, a failed test, or a failed dry run): do not try to work around it. The package or the upload is damaged. Re-upload D1, check its SHA-256 against `SHA256SUMS_revision`, and send me the error text.

---

## 4. Hardware: CPU for every notebook

| Notebook | Accelerator | Internet | Extra packages | ns-3 / system dependencies | Why |
|---|---|---|---|---|---|
| All 38 batch notebooks | **None (CPU)** | **ON** | `torch_geometric` (installed by the notebook) | None | The training code runs on the CPU only: `run_sequence`, `train_ppo` and pre-training use `device="cpu"` and nothing calls `.cuda()` [verified in `runner.py`, `ppo.py`, `run_continual.py`]. Each job uses 1 thread, and a session runs 4 jobs in parallel on 4 CPUs (`workers: 4`, `torch_threads: 1`) [verified]. |
| `rev_ns3` | **None (CPU)** | **ON** | `ns3==3.44.post0` (installed by the notebook) | ns-3 comes from the pip wheel; no apt or system packages [verified here] | ns-3 is a CPU simulator; the policies only run greedy rollouts on the CPU. |
| `rev_analyze` | **None (CPU)** | **ON** | as the batch notebooks | None | Statistics only |

**GPU T4 / P100: do not use.**
- The GPU would sit idle, because the code never moves anything to it [verified], so there is no speed-up (difference about 0).
- It would also spend GPU quota.
- Earlier project notes report that GPU sessions have fewer CPUs (2 instead of 4), which would make a batch about twice as slow [reported in `KAGGLE_REPLAY_MATCHED.md`, not verified by me].
- The last run confirmed `cuda_available: false` and 4 CPUs on CPU sessions [verified].

**Internet** must be ON for all 40 notebooks (pip installs). Kaggle usually requires a phone-verified account before Internet can be turned on [not verified]. **Check this on all 6 accounts before the start day.**

---

## 5. Step-by-step instructions

1. **Check the ZIP (do not extract it for uploading).** Keep `FEW_revision_kaggle.zip` as it is and check it against `SHA256SUMS_revision`:
   - Linux/macOS: `sha256sum -c SHA256SUMS_revision` (macOS: `shasum -a 256 -c SHA256SUMS_revision`). It must print `FEW_revision_kaggle.zip: OK`.
   - Windows: `certutil -hashfile FEW_revision_kaggle.zip SHA256`, then compare with `73024d1c7e9761eb01f841d398c541ca115e225606a79c315d327117f469b0e0`.

   Then extract a **separate copy**, only to get the notebooks: they are in `few-continual-graph-rl/notebooks/revision/*.ipynb`.
2. **Upload D1 on each of the 6 accounts.** Kaggle → Datasets → New Dataset → upload `FEW_revision_kaggle.zip` → title `few-revision-kaggle` → Private → Create. It is fine if Kaggle unpacks it.
3. **Create the notebooks.** In each account, for each notebook assigned to it in section 3: Kaggle → Code → New Notebook → File → Import Notebook → choose the file, for example `rev_chain_b4.ipynb`. Keep the file name as the notebook title, so outputs are easy to match.
4. **Attach D1.** In the notebook: right panel → Add Input → Your Datasets → `few-revision-kaggle`.
5. **Accelerator:** Settings → Accelerator → **None**. This is a CPU session, the same for every notebook.
6. **Internet:** Settings → Internet → **On**.
7. **Run without changes:** Save Version → **Save & Run All (Commit)** → Save.
   - Do not edit any cell; `VARIANT` and `BATCH` are preset.
   - You can close the browser.
   - Start A1's `rev_ns3` first, then the rest in the section 3 order.
8. **Verify each finished session.** The version's log must show all of these:
   - `OK: all 661 input files present, SHA256 identical to the manifest`;
   - `21 passed`;
   - for all variants except `rev_chain`: `OK: plan checked …` or `OK: every job starts from the same stage-0 policy…`;
   - `checks passed`;
   - at the end: `run: … | N of N jobs finished`, then the line with `sha256`.

   The Output tab must contain:
   - `<variant>_b<k>_results.zip`;
   - `<variant>_b<k>_results.zip.sha256`;
   - the folder `<variant>_b<k>_logs/`.

   The checkpoint ZIP is deleted on success. **That is expected.**
9. **Download and preserve each output.** From the Output tab, download `<variant>_b<k>_results.zip` and its `.sha256`. Store them as described in section 6.
10. **Resume an interrupted session.**
    - Open the same notebook and its failed or stopped version → Output tab → download `<variant>_b<k>_checkpoint.zip` (saved every 30 min).
    - Create a dataset from it, for example `resume-rev-chain-b4`, and attach it next to D1. Alternatively, attach the earlier version's output directly through Add Input → Notebook Output, if Kaggle offers it [not verified].
    - Save & Run All again. The log shows `RESUMING <variant> batch <k> … jobs already finished (skipped)`.
    - **Not verified:** whether Kaggle keeps the Output of a version that crashed or timed out. If it is missing, run the batch fresh. The result is the same; only time is lost.

---

## 6. Collecting the outputs and the final analysis

1. **Local folders, one per account,** so nothing is overwritten:
   ```
   revision_outputs/
     A1/  rev_ns3_results.zip  rev_ns3_results.sha256  rev_dfr_ablation_b1_results.zip  rev_dfr_ablation_b1_results.zip.sha256 ...
     A2/  rev_arch_gat_b1_results.zip  rev_arch_gat_b1_results.zip.sha256 ...
     ...
     A6/
   ```
   Every file name is unique: it carries the variant and batch [verified]. Run folders inside the ZIPs carry a start timestamp, so they do not collide either.
2. **Check each file** in its folder: `sha256sum -c *.sha256` (macOS: `shasum -a 256 -c *.sha256`). Every line must read `OK`. You should have 38 batch result ZIPs, and the per-variant counts must match:

   | Variant | Result ZIPs |
   |---|---|
   | `rev_arch_sage` | 2 |
   | `rev_reward_latency` | 2 |
   | `rev_arch_gat` | 2 |
   | `rev_arch_mlp` | 2 |
   | `rev_dfr_ablation` | 5 |
   | `rev_pr_factorial` | 13 |
   | `rev_chain` | 12 |

3. **When `rev_analyze` is safe to run:** when all batches of the variants you want analysed have a results ZIP that passed step 2. Normally that is all 38. Running earlier is allowed: it analyses complete variants only and lists the rest as missing. **The final run must include all 38.**
4. **Build D2 on A1.** New Dataset → upload **only** the 38 `*_results.zip` files, not checkpoints. `.sha256` files are optional. Title: `few-revision-outputs`.
5. **Run `rev_analyze` on A1.**
   - Import `rev_analyze.ipynb`.
   - Add Input → D1 (`few-revision-kaggle`) **and** D2 (`few-revision-outputs`).
   - Accelerator None, Internet On.
   - Save & Run All.
   - The log must show `complete variants: [...all 7...] | missing: []`.
   - `summary.json` → `checks` must show, verified against the batch files:
     - `per_variant_arm`: 36 per arm, that is `rev_arch_sage:uniform`, `rev_reward_latency:uniform`, `rev_arch_gat:uniform`, `rev_arch_mlp:uniform`, the 3 `rev_dfr_ablation` arms, the 4 `rev_pr_factorial` arms and the 4 `rev_chain` methods;
     - `"sequence_hash_conflicts": 0`.
   - Output: `rev_analysis_results.zip` + `rev_analysis_results.sha256`.
6. **Run `rev_ns3`** (already started on A1 in section 3, independent of everything else). Its output is `rev_ns3_results.zip` + `rev_ns3_results.sha256`. Inside, `results/rev_ns3/<id>/summary.json` holds R2-a/b/c and the verdict, which is set by rule. A one-scenario smoke check runs first in the same notebook.
7. **Verify the two final files:** `sha256sum -c rev_analysis_results.sha256` and `sha256sum -c rev_ns3_results.sha256`. Both must read `OK`.
8. **Send me** the following, and keep `revision_outputs/` as the raw archive:
   - `rev_analysis_results.zip` + `rev_analysis_results.sha256`;
   - `rev_ns3_results.zip` + `rev_ns3_results.sha256`.

---

## 7. Checklist

- [ ] **Notebooks to run: 40** (38 batch notebooks + `rev_ns3` + `rev_analyze`).
- [ ] **Accounts: 6.**
- [ ] **Sessions per account:**
  - A1: 7 + `rev_analyze` = 8;
  - A2: 7;
  - A3: 6;
  - A4: 6;
  - A5: 6;
  - A6: 7.
- [ ] **Before the start:**
  - every account is phone-verified, so Internet can be turned on;
  - the ZIP SHA-256 is `73024d1c…b0e0`;
  - D1 `few-revision-kaggle` is uploaded on all 6 accounts.
- [ ] **Run at the same time:** all 39 notebooks of section 3 (A1–A6), in the listed order per account. Tier 1 is listed first everywhere.
- [ ] **Run last:** `rev_analyze` on A1, once all 38 batch results have passed their SHA-256 check.
- [ ] **Hardware:** **CPU (Accelerator None) for all 40.** GPU for none. Internet ON for all 40.
- [ ] **Datasets to upload:**
  - D1 = `FEW_revision_kaggle.zip`, on each account;
  - D2 = the 38 `*_results.zip`, on A1 only;
  - resume datasets only if a session breaks.
- [ ] **Files to send back:**
  - `rev_analysis_results.zip`;
  - `rev_analysis_results.sha256`;
  - `rev_ns3_results.zip`;
  - `rev_ns3_results.sha256`.

## Open points I could not verify (check them, do not assume)

1. How many CPU sessions Kaggle runs at once per account. This changes the wall-clock time (section 3 table) but not the plan.
2. Whether Kaggle keeps a crashed or timed-out version's Output, which the checkpoint resume needs.
3. Whether "Add Input → Notebook Output" can attach a notebook's own earlier version. Uploading the checkpoint as a dataset works in either case.
4. Whether Internet requires phone verification on each account.
5. The runtime of `rev_ns3` at full size: only a 1-scenario smoke check was run, taking 22 s for 1 of 9 scenarios, at 1/20 of the simulated time and 1/20 of the probes. The 2.0 h used for planning is a placeholder, not an estimate.
6. Two inputs of the batch estimates are assumptions, not measurements: the GAT cost factor of 1.15, and the build time of the new chain sequences (600 s each).
