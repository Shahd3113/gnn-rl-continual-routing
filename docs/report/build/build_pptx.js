// Build the Phase 3 (Part A) slide deck from report_data.json.
// Usage: node docs/report/build/build_pptx.js   (needs pptxgenjs; apply_theme.js from the pptx skill is optional)
const path = require("path");
const pptxgen = require("pptxgenjs");
const C = require("./common");
const { D, METHOD, FAMILY, num, signed, ci, pEq } = C;

const THEME = {
  name: "FEW routing",
  headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2933", lt1: "FFFFFF", dk2: "14324F", lt2: "EEF3F8", accent1: "257DE0", accent2: "F47230",
    accent3: "00B894", accent4: "7A8794", accent5: "1B5FAE", accent6: "C9D6E3", hlink: "257DE0", folHlink: "1B5FAE" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 × 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Which network changes make GNN routing policies forget? (Part A, Phase 3)";
const SC = pres.SchemeColor;

pres.defineSlideMaster({
  title: "FEW title", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.5, fontSize: 36, bold: true,
      color: SC.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.15, w: 8.8, h: 1.2, fontSize: 16,
      color: SC.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "FEW content", background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true,
      color: SC.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "FEW project · Part A · Phase 3", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 9, color: SC.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 9, color: SC.accent4, align: "right" },
});

const section = (t) => pres.addSection({ title: t });
function content(title, sec) {
  const s = pres.addSlide({ masterName: "FEW content", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  return s;
}
function text(s, t, o) {
  s.addText(t, { isTextBox: true, fontSize: 14, color: SC.text1, valign: "top", margin: 0, ...o });
}
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    { isTextBox: true, fontSize: 14, color: SC.text1, valign: "top", margin: 0, ...o });
}
function card(s, x, y, w, h, big, label, color, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: SC.background2 },
    line: { color: SC.background2 }, objectName: name + " card" });
  s.addText(big, { isTextBox: true, x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h * 0.5, fontSize: 30, bold: true,
    color, margin: 0, valign: "bottom", objectName: name + " value" });
  s.addText(label, { isTextBox: true, x: x + 0.2, y: y + 0.2 + h * 0.5, w: w - 0.4, h: h * 0.5 - 0.35, fontSize: 12,
    color: SC.text1, margin: 0, valign: "top", objectName: name + " label" });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelColor: "5B6670", valAxisLabelColor: "5B6670",
  catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, legendFontSize: 10, legendColor: "1F2933",
  valGridLine: { color: "E3E8EE", size: 0.75 }, catGridLine: { style: "none" }, titleColor: "1F2933", titleFontSize: 12 };

const G = D.gate_A, S = D.setup;
const h1off = C.h1Row("p_norm_combined", "S1", "off"), h1on = C.h1Row("p_norm_combined", "S1", "on");
const r1off = C.h1Row("retained", "S1", "off");
const ftO = C.e4overall("ft"), unO = C.e4overall("uniform"), dfO = C.e4overall("dfr");
const pDU = C.paired("forgetting_mean", "dfr", "uniform"), pUF = C.paired("forgetting_mean", "uniform", "ft");
const pDF = C.paired("forgetting_mean", "dfr", "ft");
const holmWord = (r) => (r.excl0 && Number(r.holm) < 0.05 ? "significant (Holm)" : "not significant after Holm");

// 1 Title
section("Opening");
let s = pres.addSlide({ masterName: "FEW title", sectionTitle: "Opening" });
s.addText("Which network changes make GNN routing policies forget?", { placeholder: "title" });
s.addText("Part A course deliverable: absorption, forgetting and replay baselines (E0, E1, E2, E4)", { placeholder: "body" });
s.addNotes(`All numbers in this deck come from ${D.analysis_run}. Every method saw identical seeded test scenarios.`);

// 2 Question
s = content("Three kinds of network change, one yardstick", "Opening");
const types = [["S1", "Topology", "links fail or are removed, shared-risk groups, new nodes", SC.accent1],
  ["S2", "Link attributes", "capacity and delay change", SC.accent2], ["S3", "Demand", "load level and traffic-matrix structure", SC.accent3]];
types.forEach(([k, t, d, col], i) => {
  const x = 0.5 + i * 3.07;
  s.addShape(pres.shapes.OVAL, { x, y: 1.35, w: 0.7, h: 0.7, fill: { color: col }, line: { color: col }, objectName: k + " badge" });
  s.addText(k, { isTextBox: true, x, y: 1.35, w: 0.7, h: 0.7, align: "center", valign: "middle", fontSize: 16, bold: true, color: SC.background1, margin: 0 });
  text(s, [{ text: t, options: { bold: true, breakLine: true } }, { text: d, options: { fontSize: 13 } }], { x: x + 0.85, y: 1.35, w: 2.0, h: 1.2 });
});
text(s, [{ text: "Stale-routing magnitude M ", options: { bold: true } },
  { text: "= 1 − P_norm of a routing table frozen on the old network and run on the new one. Shifts are binned into small, medium and large by M, so the three types are compared at matched size." }],
{ x: 0.5, y: 2.9, w: 9.0, h: 0.9 });
text(s, [{ text: "Absorption: ", options: { bold: true } }, { text: "performance kept with no update. " },
  { text: "Forgetting: ", options: { bold: true } }, { text: "performance lost on earlier networks after adapting to later ones." }],
{ x: 0.5, y: 3.9, w: 9.0, h: 0.8 });
s.addNotes("P_norm = delivery ratio × latency ratio against queue-aware Dijkstra re-planned on each network; 1.0 = as good as re-planning.");

// 3 Setup
section("Setup");
s = content("Continual sequences and methods", "Setup");
const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } });
const rows = [[hdr("Sequence"), hdr("Topologies"), hdr("Stages")]].concat(Object.entries(S.sequences).map(([q, f]) =>
  [q, f.map((x) => FAMILY[x] || x).join(", "), q.startsWith("Q-NAT") ? "natural drift" : "large-M shifts of R_0"]));
s.addTable(rows, { x: 0.5, y: 1.2, w: 5.2, colW: [1.1, 2.4, 1.7], fontSize: 11, color: HEX.dk1, fontFace: "Calibri",
  border: { type: "solid", pt: 0.5, color: "C9D6E3" }, rowH: 0.3 });
bullets(s, [`R_0 + ${S.n_shifts} stages, ${S.stage_steps.toLocaleString("en-US")} PPO steps each, ${S.seeds.length} seeds`,
  "Fine-tuning: current regime only",
  `Uniform replay: ${C.pct(S.replay_share)} of envs replay stored scenarios (budget ${S.memory_budget})`,
  "DFR: per-regime reservoirs, weighted by drift and measured forgetting"],
{ x: 6.0, y: 1.2, w: 3.5, h: 3.4, fontSize: 13 });
s.addNotes("Encoder: GraphSAGE-PPO with the hop-distance feature, pre-trained on R_0. A[i, j] = P_norm on regime i after stage j, 200 greedy test episodes per cell.");

// 4 E0
s = content("E0: the simulator is trustworthy", "Setup");
card(s, 0.5, 1.4, 2.8, 2.0, C.pct(D.E0.single_link_max_rel_err, 1), "max error vs the M/D/1 queue formula, loads 0.1–0.9", SC.accent1, "E0 queue");
card(s, 3.6, 1.4, 2.8, 2.0, "r ≥ " + num(D.E0.min_delay_pearson, 4), "path delays vs a reference simulation", SC.accent1, "E0 delay");
card(s, 6.7, 1.4, 2.8, 2.0, D.E0.determinism ? "Identical" : "Differs", "seeded replays, and the same scenarios for every policy", SC.accent1, "E0 replay");
text(s, "Not done: a comparison with an external simulator (ns-3 / RouteNet data were not obtained).", { x: 0.5, y: 3.8, w: 9, h: 0.5, fontSize: 12, color: SC.accent4 });

// 5 E1 chart
section("E1 absorption");
s = content("E1: large shifts cost most, and S2 hurts most", "E1 absorption");
const bins = ["small", "medium", "large"];
const ser = ["sage_ppo", "mlp_ppo", "sage_ppo_fdist", "mlp_ppo_fdist"];
["S1", "S2", "S3"].forEach((sh, i) => {
  const data = ser.map((m) => ({ name: METHOD[m], labels: bins, values: bins.map((b) => C.e1Cell(m, sh)[b]) }));
  s.addChart(pres.charts.LINE, data, { x: 0.4 + i * 3.1, y: 1.15, w: 3.0, h: 3.05, ...chartText, showTitle: true, title: sh,
    chartColors: [HEX.accent1, HEX.accent2, HEX.accent5, "B5541F"], lineSize: 2, lineDataSymbolSize: 7,
    valAxisMinVal: 0.3, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0.0",
    showLegend: i === 0, legendPos: "b", legendFontSize: 8 });
});
text(s, "Zero-shot P_norm by magnitude bin, mean over 3 topologies × 5 seeds. Dark blue / dark orange: with the distance feature (F-dist).",
  { x: 0.5, y: 4.4, w: 9, h: 0.5, fontSize: 12, color: SC.accent4 });

// 6 H1
s = content("H1: the lead comes from the distance feature", "E1 absorption");
card(s, 0.5, 1.3, 2.8, 2.2, signed(h1off.gap), `S1 zero-shot gap GNN − MLP, no F-dist ${ci(h1off.lo, h1off.hi)}`, SC.accent1, "H1 off");
card(s, 3.6, 1.3, 2.8, 2.2, signed(h1on.gap), `same gap with F-dist on both ${ci(h1on.lo, h1on.hi)}`, SC.accent1, "H1 on");
card(s, 6.7, 1.3, 2.8, 2.2, signed(r1off.gap), `retained-fraction gap, no F-dist ${ci(r1off.lo, r1off.hi)}`, SC.accent2, "H1 retained");
text(s, `Pre-registered rule: H1 ${D.E1.verdict && D.E1.verdict.startsWith("not rejected") ? "is not rejected" : "is rejected"}, and the gap ${D.E1.shrinks ? "shrinks" : "does not shrink"} with F-dist. But relative to its own in-regime score the GNN keeps ${r1off.gap < 0 ? "less" : "more"}, so the raw gap reflects in-regime skill.`,
  { x: 0.5, y: 3.8, w: 9, h: 0.9, fontSize: 13 });
s.addNotes(`Unit = (topology, seed), n = ${h1off.n}; paired bootstrap 95% CI; Holm-corrected Wilcoxon: ${pEq(h1off.holm)} (no F-dist).`);

// 7 E2 heatmap
section("E2 forgetting");
s = content("E2: what fine-tuning keeps and loses", "E2 forgetting");
const im = C.pngSize(C.fig("fig_e2_A_heatmaps.png"));
const ih = 3.75, iw = Math.min(6.0, (ih * im.w) / im.h);
s.addImage({ path: C.fig("fig_e2_A_heatmaps.png"), x: 0.4, y: 1.15, w: iw, h: (iw * im.h) / im.w,
  altText: "Accuracy matrices A[i, j] under fine-tuning per sequence" });
bullets(s, [`Mean forgetting ${num(G.ft_forgetting_mean)} P_norm, 95% CI ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}`,
  ...D.E2.ft.slice(0, 6).map((r) => `${r.sequence}: forgetting ${num(r.forgetting_mean)}, final ACC ${num(r.acc_final)}`)],
{ x: 6.6, y: 1.2, w: 3.0, h: 3.7, fontSize: 12 });
s.addNotes("Row i = regime, column j = after stage j. Below the diagonal: retention; above: zero-shot transfer to later regimes.");

// 8 H2
s = content("H2: does forgetting differ by shift type?", "E2 forgetting");
const ctrl = ["Q-S1", "Q-S2", "Q-S3"].filter((q) => C.ftSeq(q));
s.addChart(pres.charts.BAR, [{ name: "Fine-tuning", labels: ctrl, values: ctrl.map((q) => C.ftSeq(q).forgetting_mean) }],
  { x: 0.4, y: 1.15, w: 5.2, h: 3.6, barDir: "col", ...chartText, chartColors: [HEX.accent1], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: "1F2933", dataLabelFontSize: 10,
    showLegend: false, valAxisLabelFormatCode: "0.00", showTitle: true, title: "Mean forgetting (FT, large-M stages)" });
text(s, C.h2Sentence(), { x: 5.9, y: 1.3, w: 3.6, h: 3.2, fontSize: 13 });

// 9 E4
section("E4 methods");
const sigF = (r) => r.excl0 && Number(r.holm) < 0.05;
const e4Title = sigF(pUF) || sigF(pDF)
  ? `E4: replay ${pUF.diff < 0 ? "reduces" : "changes"} forgetting${sigF(pDU) ? "" : "; DFR ≈ uniform"}`
  : "E4: no method difference survives Holm correction";
s = content(e4Title, "E4 methods");
const seqs = Object.keys(S.sequences).filter((q) => C.e4(q, "ft"));
s.addChart(pres.charts.BAR, ["ft", "uniform", "dfr"].map((m) => ({ name: METHOD[m], labels: seqs,
  values: seqs.map((q) => (C.e4(q, m) ? C.e4(q, m).forgetting_mean : 0)) })),
{ x: 0.4, y: 1.15, w: 5.9, h: 3.6, barDir: "col", ...chartText, chartColors: [HEX.accent1, HEX.accent2, HEX.accent3],
  showLegend: true, legendPos: "b", valAxisLabelFormatCode: "0.00", showTitle: true, title: "Mean forgetting by sequence", barGapWidthPct: 60 });
bullets(s, [`Forgetting: FT ${num(ftO.forgetting_mean)}, uniform ${num(unO.forgetting_mean)}, DFR ${num(dfO.forgetting_mean)}`,
  `Final ACC: ${num(ftO.acc_final)}, ${num(unO.acc_final)}, ${num(dfO.acc_final)}`,
  `Uniform − FT: ${signed(pUF.diff)} ${ci(pUF.lo, pUF.hi)}, ${holmWord(pUF)}`,
  `DFR − FT: ${signed(pDF.diff)} ${ci(pDF.lo, pDF.hi)}, ${holmWord(pDF)}`,
  `DFR − uniform: ${signed(pDU.diff)} ${ci(pDU.lo, pDU.hi)}, ${holmWord(pDU)}`],
{ x: 6.5, y: 1.25, w: 3.1, h: 3.6, fontSize: 12 });
s.addNotes("Paired over (sequence, topology, seed); Holm over the six method comparisons.");

// 10 Gate A
section("Decision");
s = content("Gate A: go or pivot?", "Decision");
card(s, 0.5, 1.3, 4.3, 2.0, G.forgetting_measurable ? "Yes" : "No", `Forgetting measurable: FT mean ${num(G.ft_forgetting_mean)}, CI ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}`, G.forgetting_measurable ? SC.accent3 : SC.accent2, "Gate forgetting");
card(s, 5.2, 1.3, 4.3, 2.0, G.type_difference ? "Yes" : "No", `Clear difference between shift types: Friedman ${G.friedman_p === null || G.friedman_p === undefined ? "not computable" : pEq(G.friedman_p)}`, G.type_difference ? SC.accent3 : SC.accent2, "Gate types");
text(s, [{ text: "The criteria indicate: ", options: { bold: true } }, { text: G.criteria_indicate + ". The decision is the researcher's." }],
  { x: 0.5, y: 3.65, w: 9, h: 1.0, fontSize: 14 });

// 11 Limits
s = content("Deviations and limitations", "Decision");
bullets(s, ["Stages are calibrated shifts of R_0 (“star” sequences), so each stage's size is known",
  "Replay re-runs stored seeded scenarios (on-policy for PPO)", "E2/E4 use GraphSAGE-PPO + F-dist only",
  "Forgetting counts only after a regime was trained on (j ≥ i)"], { x: 0.5, y: 1.25, w: 4.3, h: 3.5, fontSize: 13 });
bullets(s, [`${S.stage_steps.toLocaleString("en-US")} steps per stage do not finish adaptation`,
  "Adaptation-speed metric saturates at this budget", "Greedy evaluation; the 5 seeds carry the variance",
  "No external simulator check (ns-3 / RouteNet)"], { x: 5.2, y: 1.25, w: 4.3, h: 3.5, fontSize: 13 });

// 12 Next
s = pres.addSlide({ masterName: "FEW title", sectionTitle: "Decision" });
s.addText(G.type_difference && G.forgetting_measurable ? "Next: Part B, the Forgetting Early Warning" : "Next: the Gate A decision", { placeholder: "title" });
s.addText(G.type_difference && G.forgetting_measurable
  ? "Phase 4 builds the label-reliability pilot and the event dataset, then predicts gain and forgetting before any update (E5)."
  : "The pre-set criteria point to a pivot (§14.2). Part B (forgetting early warning) starts only after the researcher decides how to reframe.", { placeholder: "body" });

const out = path.join(C.REPORT, "FEW_PartA_Phase3_slides.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  try {
    const { applyTheme } = require(process.env.PPTX_SKILL ? path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js") : "./apply_theme.js");
    await applyTheme(out, THEME);
  } catch (e) { console.log("theme not applied:", e.message); }
  require("child_process").execSync(`zip -dq "${out}" '*/' || true`);
  console.log("wrote", out);
});
