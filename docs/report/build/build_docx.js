// Build the Phase 3 (Part A) Word report from report_data.json and the analysis figures.
// Usage: node docs/report/build/build_docx.js   (needs the `docx` npm package)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, WidthType, ShadingType, PageNumber, TableOfContents, PageBreak,
} = require("docx");
const C = require("./common");
const { D, METHOD, SEQ_DESC, FAMILY, num, signed, pval, pEq, ci } = C;

const FONT = "Arial";
const INK = "1F2933";
const MUTED = "5B6670";
const HEAD_FILL = "E8F0FB";
const RULE = "BFC8D2";
const CONTENT_W = 9026; // A4 width 11906 − 2 × 1440 margins

// ---------------------------------------------------------------- helpers
const runs = (t, o = {}) => (Array.isArray(t) ? t : [t]).map((x) =>
  typeof x === "string" ? new TextRun({ text: x, ...o }) : new TextRun({ ...o, ...x }));
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 276 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(t),
  spacing: { after: 60, line: 276 } });
const caption = (t) => new Paragraph({ children: runs(t, { italics: true, size: 18, color: MUTED }),
  spacing: { before: 60, after: 200 } });
const B = (text) => ({ text, bold: true });

const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, w, head, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: align, children: runs(String(t), { bold: head, size: 18, color: INK }) })],
  });
  const al = (i) => (i === 0 || (opts.leftCols || []).includes(i) ? AlignmentType.LEFT : AlignmentType.RIGHT);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true, al(i))) }),
      ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v, widths[i], false, al(i))) }))],
  });
}
function image(name, widthIn = 6.2) {
  const file = C.fig(name);
  const { w, h } = C.pngSize(file);
  const wpx = widthIn * 96;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, children: [new ImageRun({
    type: "png", data: fs.readFileSync(file), transformation: { width: wpx, height: (wpx * h) / w },
    altText: { title: name, description: name.replace(/_/g, " ").replace(".png", ""), name } })] });
}
const spacer = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ---------------------------------------------------------------- derived numbers
const S = D.setup;
const ftO = C.e4overall("ft"), unO = C.e4overall("uniform"), dfO = C.e4overall("dfr");
const pUF = C.paired("forgetting_mean", "uniform", "ft"), pDF = C.paired("forgetting_mean", "dfr", "ft");
const pDU = C.paired("forgetting_mean", "dfr", "uniform");
const aUF = C.paired("acc_final", "uniform", "ft"), aDF = C.paired("acc_final", "dfr", "ft");
const aDU = C.paired("acc_final", "dfr", "uniform");
const h1off = C.h1Row("p_norm_combined", "S1", "off"), h1on = C.h1Row("p_norm_combined", "S1", "on");
const r1off = C.h1Row("retained", "S1", "off"), r1on = C.h1Row("retained", "S1", "on");
const G = D.gate_A;
const sigWord = (r) => (r && r.excl0 && Number(r.holm) < 0.05 ? "significant after Holm correction"
  : r && r.excl0 ? "bootstrap CI excludes zero, but not significant after Holm correction"
    : "not significant (CI includes zero)");
const seqList = Object.entries(S.sequences);

// ---------------------------------------------------------------- content
const kids = [];
kids.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(
  "Which Network Changes Make GNN Routing Policies Forget?")] }));
kids.push(P(runs("Part A report: absorption, forgetting and continual-learning baselines (Phase 3: E0, E1, E2, E4)",
  { size: 26, color: MUTED })));
kids.push(P([{ text: "Results from analysis run ", color: MUTED }, { text: D.analysis_run, color: MUTED },
  { text: ` (code commit ${String(D.git_commit || "n/a").slice(0, 7)}). Every number below was read from the result files of that run by docs/report/build/collect.py.`, color: MUTED }],
{ spacing: { after: 240 } }));

// Summary
kids.push(H1("Summary"));
kids.push(P("A GNN routing policy trained with reinforcement learning meets a changed network. This report measures, on real topologies, " +
  "how much such a policy keeps without any update (absorption), how much it forgets of earlier conditions after it adapts (forgetting), " +
  "and whether two replay methods reduce that forgetting. Shifts are of three kinds: topology (S1), link attributes (S2) and traffic demand (S3), " +
  "and every shift is placed in a magnitude bin by a common yardstick, the stale-routing magnitude M."));
kids.push(bullet([B("Simulator (E0). "), `The single-link queue matches the M/D/1 formula within ${C.pct(D.E0.single_link_max_rel_err, 1)} at every tested load, network path delays correlate with a reference simulation at r ≥ ${num(D.E0.min_delay_pearson, 4)}, and replays are bit-identical.`]));
kids.push(bullet([B("Absorption (E1, H1). "), `Without the distance feature, GraphSAGE-PPO keeps more zero-shot performance than the neighbour-MLP under S1 (gap ${signed(h1off.gap)}, 95% CI ${ci(h1off.lo, h1off.hi)}). With the distance feature the gap is ${signed(h1on.gap)} ${ci(h1on.lo, h1on.hi)}. `,
  `H1 is ${D.E1.verdict && D.E1.verdict.startsWith("not rejected") ? "not rejected" : "rejected"} by the pre-registered rule. As a fraction of each policy's own in-regime score, however, the GNN retains ${r1off.gap < 0 ? "less" : "more"} than the MLP (${signed(r1off.gap)} ${ci(r1off.lo, r1off.hi)}).`]));
kids.push(bullet([B("Forgetting under fine-tuning (E2, H2). "), `Mean forgetting is ${num(G.ft_forgetting_mean)} P_norm (95% CI ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}) over all sequences. ` + C.h2Sentence()]));
kids.push(bullet([B("Continual methods (E4). "), `Mean forgetting: fine-tuning ${num(ftO.forgetting_mean)}, uniform replay ${num(unO.forgetting_mean)}, DFR ${num(dfO.forgetting_mean)}. Final average P_norm: ${num(ftO.acc_final)}, ${num(unO.acc_final)}, ${num(dfO.acc_final)}. DFR vs uniform replay on forgetting: ${signed(pDU.diff, 3)} ${ci(pDU.lo, pDU.hi)}, ${sigWord(pDU)}.`]));
kids.push(bullet([B("Gate A. "), `Forgetting measurable: ${G.forgetting_measurable ? "yes" : "no"}; clear difference between shift types: ${G.type_difference ? "yes" : "no"}. The pre-set criteria indicate: ${G.criteria_indicate}.`]));

// 1 Questions
kids.push(H1("1. Research questions and hypotheses"));
kids.push(P("This report covers the course scope of the proposal (Part A, §14.1 Phase 3): a pilot, then E0, E1, E2 and E4 with three methods. The questions and hypotheses were fixed in the proposal before any experiment was run."));
kids.push(bullet([B("RQ1 (absorption). "), "How much normalised performance does a GNN–PPO routing policy keep, with no update, under S1, S2 and S3 at matched magnitude? How much of that comes from message passing, and how much from the distance feature?"]));
kids.push(bullet([B("RQ2 (forgetting). "), "After the policy adapts to a new regime, how much does it forget of earlier regimes under each shift type?"]));
kids.push(bullet([B("H1. "), "Under S1, GNN–PPO absorbs more than the neighbour-MLP–PPO, and the gap shrinks when the distance feature is given to both. Rejected if the paired 95% CI of the gap includes zero both with and without the feature."]));
kids.push(bullet([B("H2. "), "At matched magnitude, forgetting differs between shift types (no direction predicted). Tested with a paired Friedman test across S1/S2/S3 and Holm-corrected post-hoc comparisons."]));
kids.push(bullet([B("E4. "), "Fine-tuning, uniform replay and DFR (drift-weighted forgetting-aware replay) compared on all sequences by final average performance and forgetting."]));

// 2 Setup
kids.push(H1("2. Experimental setup"));
kids.push(H2("2.1 Environment, topologies and the performance score"));
kids.push(P("Routing is a Gymnasium MDP over a packet-level queueing simulator. One packet is routed per episode through background traffic. The agent chooses the next hop from a k-hop observation; it is rewarded on delivery, penalised per hop and for queueing, and dropped packets cost −1. Topologies are Abilene, GÉANT and Germany50 (real topologies, with real traffic matrices for Abilene and GÉANT) and a subgraph of the AS-733 autonomous-system snapshots. The base setting sets the busiest link to load 0.85 with link capacities up to 8."));
kids.push(P("Performance is P_norm: delivery ratio times the paired latency ratio against queue-aware Dijkstra re-planned on the regime being tested, so 1.0 means as good as the re-planned shortest-path reference. Every method is scored on the same seeded test scenarios (common random numbers); test seeds are disjoint from training, calibration and validation seeds."));
kids.push(H2("2.2 Shift types and the magnitude yardstick"));
kids.push(P("S1 changes the topology (link removal, shared-risk link groups, node addition), S2 changes link attributes (capacity and delay) and S3 changes demand (load level and traffic-matrix structure). To compare types at matched size, every shift gets a stale-routing magnitude M = 1 − P_norm of a frozen queue-aware table computed on the old regime and run on the new one. M is binned into tertiles (small, medium, large) per setting; the calibration was done in Phase 2 and is reused unchanged."));
kids.push(H2("2.3 Policies"));
kids.push(P("Encoders are GraphSAGE (message passing) and a neighbour-MLP (same inputs, no message passing), each with and without F-dist, a hop-distance-to-destination feature. Policies are trained with a hand-written CleanRL-style PPO on the base regime of each topology (5 seeds). An imitation-trained GraphSAGE policy is included as a reference in E1. The continual experiments (E2, E4) start from the GraphSAGE-PPO + F-dist policy."));
kids.push(H2("2.4 Continual sequences and methods"));
kids.push(P(`Each sequence starts from the single-regime policy on R_0 and then adapts through ${S.n_shifts} shifted regimes. Every stage gives every method the same budget of ${S.stage_steps.toLocaleString("en-US")} environment steps (${S.num_envs} parallel environments × ${S.num_steps} steps per PPO update), with a fresh optimiser per stage. After each stage the policy is tested on all regimes seen so far and on the ones still to come, giving an accuracy matrix A[i, j] = P_norm on regime i after stage j (${S.test_episodes} greedy test episodes per cell).`));
kids.push(table(["Sequence", "Topologies", "What changes between stages"],
  seqList.map(([s, fams]) => [s, fams.map((f) => FAMILY[f] || f).join(", "), SEQ_DESC[s] || ""]),
  [1300, 3000, 4726], { leftCols: [1, 2] }));
kids.push(caption("Table 1. Continual sequences. Controlled sequences draw their stages from the large magnitude bin of the Phase 2 calibration."));
kids.push(bullet([B("Fine-tuning (FT): "), "PPO on the current regime only."]));
kids.push(bullet([B("Uniform replay: "), `${C.pct(S.replay_share)} of the parallel environments replay stored scenarios from earlier regimes, drawn uniformly from one reservoir of ${S.memory_budget} scenarios.`]));
kids.push(bullet([B("DFR: "), `the same replay share and budget, split into one reservoir per regime. Regime k is replayed with probability ∝ exp((λ_d·d_k + λ_f·f_k)/τ) with λ_d = ${S.dfr_lambda_d}, λ_f = ${S.dfr_lambda_f}, τ = ${S.dfr_tau} and a floor of ${S.dfr_floor}, where d_k is the stale-routing drift from regime k to the current one and f_k is the forgetting measured on short validation probes during the stage.`]));
kids.push(H2("2.5 Metrics and statistics"));
kids.push(P("Forgetting of regime i is F_i = max over stages i ≤ j < K of A[i, j] minus A[i, K] (the best score it ever had minus its final score), averaged over regimes. ACC is the mean of the final column of A. Zero-shot is A[j, j−1] (the score before adapting to regime j). Confidence intervals are 10,000-sample percentile bootstraps; paired comparisons use the paired bootstrap and the Wilcoxon signed-rank test, with Holm correction across each family of tests. The unit of analysis is a (topology, seed) pair for E1 and a (sequence, topology, seed) triple for E4."));

// 3 E0 + pilot
kids.push(H1("3. Simulator validation (E0) and pilot"));
kids.push(P(`E0 was run in Phase 1 (${D.E0.run}). The single-link queue matches the M/D/1 mean queue length within ${C.pct(D.E0.single_link_max_rel_err, 1)} at loads ${D.E0.loads.join(", ")} (all within the 5% tolerance). On the real topologies, per-path mean delays correlate with a slower reference simulation at r ≥ ${num(D.E0.min_delay_pearson, 4)}, with mean absolute relative error ≤ ${C.pct(D.E0.max_mean_abs_rel_err, 2)}. Seeded replays are bit-identical and all policies see the same scenarios. A comparison against an external simulator (ns-3 or RouteNet data) was ${D.E0.external.startsWith("not run") ? "not run because those datasets were not obtained" : D.E0.external}.`));
if (D.pilot) {
  kids.push(P(`The pilot (${D.pilot.run}) trained on the base regime of Germany50 and fine-tuned through Q-S1, Q-S2 and Q-S3 with one seed. It showed that forgetting is measurable before the full sweep was launched:`));
  kids.push(table(["Sequence", "Final ACC", "Forgetting", "Zero-shot", "Learned A[j, j]"],
    D.pilot.rows.map((r) => [r.sequence, num(r.acc), num(r.forgetting), num(r.zero_shot), num(r.learned)]),
    [1800, 1800, 1800, 1800, 1826]));
  kids.push(caption("Table 2. Pilot, Germany50, fine-tuning, seed 0."));
}

// 4 E1
kids.push(H1("4. E1: zero-shot absorption (RQ1, H1)"));
kids.push(P(`Each single-regime policy (5 seeds × 3 topologies) was tested without any update on up to 6 distinct regimes per shift type and magnitude bin (${D.E1.n_regimes} policy–regime evaluations in total, ${D.E1.run}).`));
kids.push(image("fig_e1_absorption.png", 6.3));
kids.push(caption("Figure 1. Zero-shot P_norm by magnitude bin, pooled over topologies and seeds. Hollow markers: without the distance feature; filled: with it."));
const e1rows = [];
for (const m of ["sage_ppo", "mlp_ppo", "sage_ppo_fdist", "mlp_ppo_fdist", "sage_imitation_fdist"]) {
  for (const s of ["S1", "S2", "S3"]) {
    const r = C.e1Cell(m, s);
    if (r) e1rows.push([s === "S1" ? METHOD[m] : "", s, num(r.small), num(r.medium), num(r.large), num(r.large_ret)]);
  }
}
kids.push(table(["Policy", "Shift", "Small", "Medium", "Large", "Large (retained)"], e1rows,
  [2826, 900, 1300, 1300, 1300, 1400], { leftCols: [1] }));
kids.push(caption("Table 3. Mean zero-shot P_norm per magnitude bin. “Retained” divides by the same policy's P_norm on its own training regime."));
const h1rows = D.E1.h1.map((r) => [r.measure === "retained" ? "Retained fraction" : "Zero-shot P_norm", r.shift,
  r.fdist === "on" ? "with" : "without", signed(r.gap), ci(r.lo, r.hi), pval(r.holm)]);
kids.push(table(["Measure", "Shift", "F-dist", "GNN − MLP", "95% CI", "Holm p"], h1rows,
  [2300, 900, 1100, 1400, 2100, 1226], { leftCols: [1, 2] }));
kids.push(caption(`Table 4. Paired GNN − MLP gaps; unit = (topology, seed), n = ${h1off.n}.`));
kids.push(P([B("H1. "), `Under S1 without the distance feature, the GNN's zero-shot P_norm exceeds the MLP's by ${num(h1off.gap)} ${ci(h1off.lo, h1off.hi)} (Holm ${pEq(h1off.holm)}); with the feature on both, the gap is ${signed(h1on.gap)} ${ci(h1on.lo, h1on.hi)}. By the pre-registered rule H1 is ${D.E1.verdict && D.E1.verdict.startsWith("not rejected") ? "not rejected" : "rejected"}, and the gap ${D.E1.shrinks ? "shrinks" : "does not shrink"} when F-dist is added.`]));
kids.push(P([B("A caveat on what the gap means. "), `The MLP without F-dist is much weaker on its own training regime (identity P_norm on Germany50: GNN ${num(D.E1.identity.sage_ppo && D.E1.identity.sage_ppo.germany50)}, MLP ${num(D.E1.identity.mlp_ppo && D.E1.identity.mlp_ppo.germany50)}). Measured as the fraction of in-regime performance kept, the S1 gap without F-dist is ${signed(r1off.gap)} ${ci(r1off.lo, r1off.hi)} (Holm ${pEq(r1off.holm)}): the GNN's zero-shot lead comes from being better in-regime, not from losing less under the shift. With F-dist the retained-fraction gap is ${signed(r1on.gap)} ${ci(r1on.lo, r1on.hi)}. The distance feature, not message passing, carries most of the absorption.`]));

// 5 E2
kids.push(H1("5. E2: forgetting under fine-tuning (RQ2, H2)"));
const ftRows = D.E2.ft.map((r) => [r.sequence, num((D.E2.M[r.sequence] || {}).from_base), num(r.zero_shot_mean),
  num(r.learned_mean), num(r.acc_final), num(r.forgetting_mean), num(r.forgetting_sd)]);
kids.push(table(["Sequence", "Mean M", "Zero-shot", "Learned", "Final ACC", "Forgetting", "SD"], ftRows,
  [1300, 1200, 1300, 1300, 1300, 1400, 1226]));
kids.push(caption("Table 5. Fine-tuning, mean over topologies and seeds. Mean M is the stale-routing magnitude of each stage relative to R_0."));
kids.push(image("fig_e2_A_heatmaps.png", 6.0));
kids.push(caption("Figure 2. Accuracy matrices A[i, j] under fine-tuning (mean over topologies and seeds). Row i is regime i, column j is the policy after stage j; values below the diagonal show retention, values above show zero-shot transfer."));
kids.push(image("fig_e2_forgetting_by_type.png", 5.4));
kids.push(caption("Figure 3. Mean forgetting per controlled sequence and topology (fine-tuning); dots are seeds."));
kids.push(P([B("H2. "), C.h2Sentence()]));
if (D.E2.posthoc.length) {
  kids.push(table(["Comparison", "Mean difference", "95% CI", "Wilcoxon p", "Holm p"],
    D.E2.posthoc.map((r) => [`${r.a} − ${r.b}`, signed(r.diff), ci(r.lo, r.hi), pval(r.p), pval(r.holm)]),
    [2200, 1700, 2100, 1500, 1526]));
  kids.push(caption("Table 6. Post-hoc paired comparisons of forgetting between controlled sequences (blocks = topology × seed)."));
}
const famRows = D.E2.ft_family.map((r) => [r.sequence, FAMILY[r.family] || r.family, num(r.zero_shot), num(r.acc),
  num(r.forgetting), num(r.forgetting_sd)]);
kids.push(table(["Sequence", "Topology", "Zero-shot", "Final ACC", "Forgetting", "SD"], famRows,
  [1400, 2400, 1300, 1300, 1400, 1226], { leftCols: [1] }));
kids.push(caption("Table 7. Fine-tuning per topology (mean and SD over 5 seeds)."));

// 6 E4
kids.push(H1("6. E4: continual-learning methods"));
kids.push(image("fig_e4_methods.png", 6.3));
kids.push(caption("Figure 4. Mean forgetting (left) and final average P_norm (right) per sequence and method, with 95% bootstrap CIs over topologies and seeds."));
const e4rows = [];
for (const [s] of seqList) for (const m of ["ft", "uniform", "dfr"]) {
  const r = C.e4(s, m);
  if (r) e4rows.push([m === "ft" ? s : "", METHOD[m], num(r.acc_final), num(r.forgetting_mean), num(r.bwt), num(r.learned_mean)]);
}
for (const m of ["ft", "uniform", "dfr"]) {
  const r = C.e4overall(m);
  if (r) e4rows.push([m === "ft" ? "All" : "", METHOD[m], num(r.acc_final), num(r.forgetting_mean), num(r.bwt), num(r.learned_mean)]);
}
kids.push(table(["Sequence", "Method", "Final ACC", "Forgetting", "BWT", "Learned"], e4rows,
  [1400, 2200, 1350, 1350, 1350, 1376], { leftCols: [1] }));
kids.push(caption("Table 8. Methods by sequence (mean over topologies and seeds). BWT: backward transfer (negative = forgetting). Learned: mean A[j, j]."));
kids.push(table(["Metric", "Comparison", "n", "Mean difference", "95% CI", "Holm p"],
  D.E4.paired.map((r) => [r.metric === "acc_final" ? "Final ACC" : "Forgetting", `${METHOD[r.a]} − ${METHOD[r.b]}`, r.n,
    signed(r.diff), ci(r.lo, r.hi), pval(r.holm)]), [1300, 2900, 600, 1500, 1700, 1026], { leftCols: [1] }));
kids.push(caption("Table 9. Paired method comparisons; unit = (sequence, topology, seed), Holm correction over all six tests."));
kids.push(P(`Uniform replay vs fine-tuning on forgetting: ${signed(pUF.diff)} ${ci(pUF.lo, pUF.hi)}, ${sigWord(pUF)}. DFR vs fine-tuning: ${signed(pDF.diff)} ${ci(pDF.lo, pDF.hi)}, ${sigWord(pDF)}. DFR vs uniform replay: ${signed(pDU.diff)} ${ci(pDU.lo, pDU.hi)}, ${sigWord(pDU)}. On final ACC: uniform − FT ${signed(aUF.diff)} ${ci(aUF.lo, aUF.hi)} (${sigWord(aUF)}), DFR − FT ${signed(aDF.diff)} ${ci(aDF.lo, aDF.hi)} (${sigWord(aDF)}), DFR − uniform ${signed(aDU.diff)} ${ci(aDU.lo, aDU.hi)} (${sigWord(aDU)}).`));

// 7 Gate A
kids.push(H1("7. Gate A"));
kids.push(P("The proposal asks two questions before Part B: is there a clear difference between shift types, and is forgetting measurable?"));
kids.push(table(["Criterion", "Evidence", "Met"], [
  ["Forgetting measurable", `FT mean forgetting ${num(G.ft_forgetting_mean)}, 95% CI ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}`, G.forgetting_measurable ? "Yes" : "No"],
  ["Clear difference between shift types", G.friedman_p === null || G.friedman_p === undefined ? "Friedman test not computable" : `Friedman ${pEq(G.friedman_p)}`, G.type_difference ? "Yes" : "No"],
], [2600, 5226, 1200], { leftCols: [1] }));
kids.push(caption("Table 10. Gate A criteria."));
kids.push(P([B("What the criteria indicate: "), G.criteria_indicate + ". The go/pivot decision is the researcher's; this report gives the evidence."]));

// 8 Deviations
kids.push(H1("8. Deviations from the proposal"));
const dev = [
  ["Sequence design", "Each stage R_j is a calibrated shift of R_0 (a “star”), not of R_{j−1}, so every stage's magnitude is known from the calibration."],
  ["Out-of-bin stages", "Where the large bin had too few distinct regimes (Abilene S2/S3), stages were filled from the medium bin; the actual bin is recorded per stage."],
  ["Forgetting definition", "max over i ≤ j < K (the proposal writes j < K); scores before regime i was trained on are not counted as knowledge to lose."],
  ["Replay", "Replay re-runs stored seeded scenarios through the environment instead of storing transitions, so replayed data stays on-policy for PPO."],
  ["DFR details", "Drift and forgetting are max-normalised; τ = 5, floor 0.05, probes every 5 updates on 30 validation episodes."],
  ["Encoder for E2/E4", "Only GraphSAGE-PPO + F-dist (the F-dist on/off contrast is studied in E1)."],
  ["Optimiser and budget", "Fresh Adam optimiser per stage; 40,960 steps per stage for every method."],
  ["Greedy evaluation", "A is measured with the greedy (argmax) policy."],
  ["Q-MIX, Q-NAT-D", "Q-MIX stage j composes the j-th selected S1, S2 and S3 shifts; Q-NAT-D's R_0 is the mean-traffic-matrix base."],
  ["H1 measure", "The retained fraction is reported next to the pre-registered zero-shot P_norm."],
];
kids.push(table(["Item", "Deviation and reason"], dev, [2200, 6826], { leftCols: [1] }));
kids.push(caption("Table 11. Deviations (each is also marked # DEVIATION in the code)."));

// 9 Limitations
kids.push(H1("9. Limitations"));
kids.push(bullet("40,960 steps per stage do not adapt the policy fully: learned A[j, j] stays below 1, so forgetting is measured on partly learned regimes."));
kids.push(bullet("Adaptation speed (steps to 90% of the best validation score) is often reached at the first evaluation, so it separates methods poorly at this budget."));
kids.push(bullet("Greedy evaluation of a low-entropy policy makes several seeds behave alike; the 5 training seeds are the main source of variance."));
kids.push(bullet("Pooling across topologies mixes very different difficulty levels; per-topology tables are given for that reason."));
kids.push(bullet("No external simulator check (ns-3/RouteNet) was possible; E0 validates against queueing theory and an internal reference simulation."));

// 10 Reproducibility
kids.push(H1("10. Reproducibility"));
kids.push(P("All runs record their config, seed, git commit, package versions and hardware in meta.json next to their results. The notebook notebooks/phase3_continual.ipynb reruns everything (SMOKE = True for a quick check). Commands:"));
for (const c of ["python scripts/eval_absorption.py", "python scripts/run_continual.py",
  `python scripts/analyze_phase3.py --absorption ${D.inputs.absorption_run.replace(/^.*?(results\/)/, "$1")} --continual ${D.inputs.continual_runs.map((x) => x.replace(/^.*?(results\/)/, "$1")).join(" ")}`,
  `python docs/report/build/collect.py --analysis ${D.analysis_run}`, "node docs/report/build/build_docx.js && node docs/report/build/build_pptx.js"]) {
  kids.push(new Paragraph({ children: [new TextRun({ text: c, font: "Courier New", size: 17 })], spacing: { after: 60 } }));
}
kids.push(P(`The continual sweep has ${S.n_runs} runs (${S.sequences ? Object.keys(S.sequences).length : ""} sequences × topologies × 3 methods × ${S.seeds.length} seeds), about ${S.wall_hours} CPU-hours in total. AI assistance is documented in docs/AI_ASSISTANCE.md.`, { spacing: { before: 120 } }));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "FEW project", title: "Phase 3 report: absorption, forgetting and continual baselines",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1B5FAE" }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: INK }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "FEW project · Part A · Phase 3", size: 16, color: MUTED })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED })] })] }) },
    children: kids,
  }],
});
const out = path.join(C.REPORT, "FEW_PartA_Phase3_report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
