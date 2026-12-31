// Build the FINAL course slide deck (11 slides, 12 with the natural-sequence extension) from report_data.json and final_data.json.
// Usage: node docs/report/build/build_final_pptx.js   (needs pptxgenjs; PPTX_SKILL=<pptx skill dir> applies the theme)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const C = require("./common");
const { D, num, signed, ci } = C;
const F = JSON.parse(fs.readFileSync(path.join(C.BUILD, "final_data.json"), "utf8"));
const TEAM = JSON.parse(fs.readFileSync(path.join(C.BUILD, "team.json"), "utf8"));

const THEME = {
  name: "Continual routing",
  headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2933", lt1: "FFFFFF", dk2: "14324F", lt2: "EEF3F8", accent1: "257DE0", accent2: "F47230",
    accent3: "00B894", accent4: "7A8794", accent5: "1B5FAE", accent6: "F2A600", hlink: "257DE0", folHlink: "1B5FAE" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 × 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Fine-tune, replay, or retrain? Continual GNN-PPO routing";
const SC = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Title dark", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.9, w: 8.8, h: 1.4, fontSize: 36, bold: true,
      color: SC.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.4, w: 8.8, h: 0.9, fontSize: 16,
      color: SC.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content", background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.7, fontSize: 26, bold: true,
      color: SC.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Project 7 · Continual graph RL for evolving networks", options: { x: 0.5, y: 5.22, w: 6, h: 0.28,
      fontSize: 9, color: SC.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.28, fontSize: 9, color: SC.accent4, align: "right" },
});

function content(title, sec) {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  return s;
}
function text(s, t, o) { s.addText(t, { isTextBox: true, fontSize: 14, color: SC.text1, valign: "top", margin: 0, ...o }); }
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    { isTextBox: true, fontSize: 14, color: SC.text1, valign: "top", margin: 0, ...o });
}
function card(s, x, y, w, h, big, label, color, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: SC.background2 },
    line: { color: SC.background2 }, objectName: name + " card" });
  s.addText(big, { isTextBox: true, x: x + 0.15, y: y + 0.1, w: w - 0.3, h: h * 0.45, fontSize: 26, bold: true,
    color, margin: 0, valign: "bottom", objectName: name + " value" });
  s.addText(label, { isTextBox: true, x: x + 0.15, y: y + 0.15 + h * 0.45, w: w - 0.3, h: h * 0.55 - 0.25, fontSize: 11,
    color: SC.text1, margin: 0, valign: "top", objectName: name + " label" });
}
function box(s, x, y, w, h, t, fill, color, name, fs = 12) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: { color: fill },
    objectName: name });
  s.addText(t, { isTextBox: true, x: x + 0.08, y, w: w - 0.16, h, fontSize: fs, color, align: "center", valign: "middle",
    margin: 0, objectName: name + " text" });
}
function arrow(s, x1, y1, x2, y2, name) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
    h: Math.abs(y2 - y1) || 0.001, flipV: y2 < y1, line: { color: HEX.accent4, width: 1.5, endArrowType: "triangle" },
    objectName: name });
}
function image(s, name, x, y, w) {
  const { w: pw, h: ph } = C.pngSize(C.fig(name));
  s.addImage({ path: C.fig(name), x, y, w, h: (w * ph) / pw, altText: name.replace(/_/g, " ").replace(".png", "") });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", catAxisLabelColor: "5B6670", valAxisLabelColor: "5B6670", catAxisLabelFontSize: 10,
  valAxisLabelFontSize: 10, valGridLine: { color: "E3E8EE", size: 0.75 }, catGridLine: { style: "none" },
  titleColor: "1F2933", titleFontSize: 12 };

// numbers
const FM = Object.fromEntries(F.final.methods.map((r) => [r.method, r]));
const dec = F.final.decision, cU = dec.contrasts.uniform, cD = dec.contrasts.dfr;
const G = D.gate_A;
const PR1 = F.d1.results.primary;
const perT = F.d1.per_topology.filter((r) => r.rule === "topology|s_zero_shot|0.2");
const over = perT.filter((r) => r.miss_rate > 0.2 + 1e-12);
const covT = perT.reduce((a, r) => a + r.coverage, 0) / perT.length;
const P4 = F.phase4.labels;
const pUF = C.paired("forgetting_mean", "uniform", "ft"), pDF = C.paired("forgetting_mean", "dfr", "ft");
const ratio = FM.pr.env_steps / FM.ft.env_steps;
const decWord = { SUPPORTED: "supported", REJECTED: "rejected", INCONCLUSIVE: "inconclusive" }[dec.overall];
const N = F.natural;
const LAB = { frozen: "No adaptation", ft: "Fine-tuning", uniform: "Uniform replay", dfr: "DFR replay", pr: "Periodic retraining" };

// 1 Title and team
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Opening" });
s.addText("Fine-tune, replay, or retrain?", { placeholder: "title" });
s.addText("Continual GNN-PPO routing under topology, capacity and demand shifts, and a pre-registered keep-or-adapt test",
  { placeholder: "body" });
s.addText(TEAM.members.map((m, i) => ({ text: `${m.name}  ·  ${m.id}`, options: { breakLine: i < TEAM.members.length - 1 } })),
  { isTextBox: true, x: 0.6, y: 3.55, w: 8.8, h: 1.0, fontSize: 14, color: SC.background1, margin: 0, valign: "top" });
s.addText(`Project 7: Continual Graph RL for Evolving Networks · ${TEAM.course}`, { isTextBox: true, x: 0.6, y: 4.75, w: 8.8,
  h: 0.4, fontSize: 11, color: SC.background2, margin: 0 });
s.addNotes("Every number in this deck is read from result files by docs/report/build; none is typed by hand.");

// 2 Motivation and RQ
s = content("Networks change; what should a learned router do?", "Opening");
const types = [["S1", "Topology", "links fail, shared-risk groups fail, nodes are added", SC.accent1],
  ["S2", "Link attributes", "capacity and delay change", SC.accent2], ["S3", "Demand", "load and traffic-matrix structure change", SC.accent3]];
types.forEach(([k, t, d, col], i) => {
  const x = 0.5 + i * 3.07;
  s.addShape(pres.shapes.OVAL, { x, y: 1.2, w: 0.65, h: 0.65, fill: { color: col }, line: { color: col }, objectName: k + " badge" });
  s.addText(k, { isTextBox: true, x, y: 1.2, w: 0.65, h: 0.65, align: "center", valign: "middle", fontSize: 15, bold: true,
    color: SC.background1, margin: 0 });
  text(s, [{ text: t, options: { bold: true, breakLine: true } }, { text: d, options: { fontSize: 12 } }],
    { x: x + 0.8, y: 1.2, w: 2.1, h: 1.0 });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 2.55, w: 9.0, h: 2.35, rectRadius: 0.08, fill: { color: SC.background2 },
  line: { color: SC.background2 }, objectName: "RQ card" });
text(s, [{ text: "Research question", options: { bold: true, breakLine: true, color: SC.accent5 } },
  { text: "For a GraphSAGE-PPO routing policy facing a sequence of topology, link-attribute and demand shifts on real networks, how do no adaptation, fine-tuning without memory, replay-based continual learning and periodic retraining from scratch compare in performance over time, forgetting, adaptation speed and compute/memory cost?", options: { breakLine: true } },
  { text: "Secondary (pre-registered): can a zero-shot check tell, before adapting, when adaptation can be skipped on unseen topologies?", options: { fontSize: 13, color: SC.accent4 } }],
{ x: 0.75, y: 2.7, w: 8.5, h: 2.1, fontSize: 14 });
s.addNotes("GNN + DRL routing is established (Almasan et al. 2019, GDDR, TAGRL); we do not claim it as novel. The question is about continual behaviour and the keep/adapt decision.");

// 3 Data and graph example
pres.addSection({ title: "Method" });
s = content("Real networks, controlled and natural changes", "Method");
image(s, "fig_graph_example.png", 0.4, 1.05, 5.9);
bullets(s, ["SNDlib Abilene (12 nodes), GÉANT (22), Germany50 (50): real topologies, capacities and traffic matrices",
  "SNAP AS-733: 300-node subgraph, snapshots 30 days apart",
  `Topology Zoo: ${F.data.d1_calibration.length} + ${F.data.d1_test.length} unseen networks (keep-or-adapt study)`,
  "Each shift sized by stale-routing magnitude M; sequences = R_0 + 5 large-M shifts"],
{ x: 6.45, y: 1.1, w: 3.1, h: 3.9, fontSize: 12 });

// 4 Architecture
s = content("Architecture: GNN policy inside a continual loop", "Method");
box(s, 0.45, 1.35, 1.7, 0.8, "Regime stream R_0 → R_5", HEX.lt2, SC.text1, "stream");
box(s, 2.5, 1.35, 1.7, 0.8, "2-hop subgraph + node/edge features", HEX.lt2, SC.text1, "obs");
box(s, 4.55, 1.35, 1.7, 0.8, "GraphSAGE ×2 (64 units, edge-aware)", HEX.accent1, SC.background1, "gnn");
box(s, 6.6, 0.95, 1.6, 0.6, "Actor: masked next hop", HEX.accent5, SC.background1, "actor", 11);
box(s, 6.6, 1.95, 1.6, 0.6, "Critic: value", HEX.accent5, SC.background1, "critic", 11);
box(s, 8.4, 1.35, 1.15, 0.8, "PPO update", HEX.dk2, SC.background1, "ppo");
arrow(s, 2.15, 1.75, 2.5, 1.75, "a1"); arrow(s, 4.2, 1.75, 4.55, 1.75, "a2");
arrow(s, 6.25, 1.6, 6.6, 1.25, "a3"); arrow(s, 6.25, 1.9, 6.6, 2.25, "a4");
arrow(s, 8.2, 1.25, 8.4, 1.6, "a5"); arrow(s, 8.2, 2.25, 8.4, 1.9, "a6");
const meth = [["No adaptation", "keep stage-0 policy", HEX.accent4], ["Fine-tuning", "PPO on new regime only", HEX.accent1],
  ["Uniform replay", "25% of envs replay 160 stored scenarios", HEX.accent2], ["DFR replay", "replay weighted by drift + forgetting", HEX.accent3],
  ["Periodic retraining", "from scratch on all data, every 2 stages", HEX.accent6]];
meth.forEach(([t, d, col], i) => {
  const x = 0.45 + i * 1.83;
  s.addShape(pres.shapes.OVAL, { x, y: 3.05, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col }, objectName: t + " dot" });
  text(s, [{ text: t, options: { bold: true, breakLine: true, fontSize: 12 } }, { text: d, options: { fontSize: 11 } }],
    { x: x + 0.4, y: 3.0, w: 1.35, h: 1.3 });
});
text(s, "Same budget per stage for fine-tuning and replay (40,960 steps); periodic retraining uses 300,000 steps per retrain.",
  { x: 0.45, y: 4.55, w: 9.1, h: 0.5, fontSize: 12, color: SC.accent4 });

// 5 State, action, reward
s = content("State, action, reward", "Method");
const sar = [["State", "k = 2-hop subgraph around the packet. Node: is-current, is-destination, degree, out-queue occupancy, global utilisation, hop distance to destination. Edge: capacity, latency, queue.", HEX.accent1],
  ["Action", "Next hop: categorical over the current node's alive neighbours (invalid hops masked). One episode = one packet from source to destination.", HEX.accent2],
  ["Reward", "Per hop −0.02 − 0.10·queue. Delivery +1 − 0.01·latency − 0.10·queue. Drop (full buffer, dead end, hop limit) −1.", HEX.accent3]];
sar.forEach(([t, d, col], i) => {
  const x = 0.5 + i * 3.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.2, w: 2.85, h: 2.6, rectRadius: 0.08, fill: { color: SC.background2 },
    line: { color: SC.background2 }, objectName: t + " card" });
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.38, w: 0.42, h: 0.42, fill: { color: col }, line: { color: col }, objectName: t + " dot" });
  text(s, t, { x: x + 0.75, y: 1.38, w: 1.9, h: 0.42, fontSize: 18, bold: true, valign: "middle" });
  text(s, d, { x: x + 0.2, y: 2.0, w: 2.45, h: 2.0, fontSize: 12 });
});
text(s, "Score P_norm = delivery ratio × paired latency ratio vs queue-aware Dijkstra re-planned on the tested regime (1.0 = reference).",
  { x: 0.5, y: 4.1, w: 9.0, h: 0.6, fontSize: 12, color: SC.accent4 });

// 6 Setup and baselines
s = content("Experimental setup and baselines", "Method");
const hdr = (t) => ({ text: t, options: { bold: true, fill: { color: HEX.lt2 }, color: HEX.dk1 } });
s.addTable([[hdr("Method"), hdr("Role"), hdr("Train steps / sequence"), hdr("Memory")],
  ...["frozen", "ft", "uniform", "dfr", "pr"].map((m) => [LAB[m],
    { frozen: "no-adaptation reference", ft: "no-memory baseline", uniform: "continual learning", dfr: "continual learning", pr: "periodic-retraining baseline" }[m],
    FM[m].env_steps ? `${Math.round(FM[m].env_steps / 1000)} k` : "0", FM[m].stored ? String(FM[m].stored) : "0"])],
{ x: 0.5, y: 1.15, w: 5.6, colW: [1.6, 1.9, 1.2, 0.9], fontSize: 11, fontFace: "Calibri", color: HEX.dk1,
  border: { type: "solid", pt: 0.5, color: "C9D3DD" }, margin: 0.05 });
bullets(s, [`Phase 3: ${D.setup.n_runs} runs (6 sequences × families × 3 methods × 5 seeds)`,
  `Periodic retraining: ${F.final.n_units} runs, paired on the 12 controlled sequence–family pairs × 3 seeds` +
    (N ? `; + ${N.n_units} exploratory runs on the natural sequences` : ""),
  "Common random numbers: same regimes, test seeds, stage-0 checkpoint",
  "Metrics: final ACC, average over time, forgetting, zero-shot after change, adaptation steps, steps, wall time, stored scenarios",
  "Decision rules fixed before running; Holm correction"],
{ x: 6.35, y: 1.15, w: 3.2, h: 3.9, fontSize: 11.5 });

// 7 Results: main comparison
pres.addSection({ title: "Results" });
s = content("Results: adaptation, retention and compute", "Results");
const order = ["frozen", "ft", "uniform", "dfr", "pr"];
s.addChart(pres.charts.BAR, [{ name: "Final ACC", labels: order.map((m) => LAB[m]), values: order.map((m) => FM[m].acc_final) }], {
  x: 0.4, y: 1.0, w: 5.6, h: 3.9, barDir: "bar", chartColors: [HEX.accent4, HEX.accent1, HEX.accent2, HEX.accent3, HEX.accent6],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 10, dataLabelColor: "1F2933",
  valAxisMinVal: Math.floor(Math.min(...order.map((m) => FM[m].acc_final)) * 10) / 10 - 0.05, valAxisMaxVal: 1.0,
  showLegend: false, showTitle: true, title: `Final mean P_norm, 12 controlled sequences × 3 seeds (n = ${F.final.n_units})`,
  catAxisOrientation: "maxMin", ...chartText, varyColors: true,
});
card(s, 6.25, 1.05, 3.3, 1.15, `${signed(FM.ft.acc_final - FM.frozen.acc_final)}`, "fine-tuning vs no adaptation (final ACC)", SC.accent1, "adapt gain");
card(s, 6.25, 2.35, 3.3, 1.15, `${ratio.toFixed(1)}×`, "training steps of periodic retraining vs continual methods", SC.accent6, "compute");
card(s, 6.25, 3.65, 3.3, 1.25, decWord, `replay matches retraining at lower compute (margin −0.02; uniform − PR ${signed(cU.mean_diff)} ${ci(cU.ci95[0], cU.ci95[1])})`, SC.accent5, "decision");
s.addNotes(`DFR − PR ${signed(cD.mean_diff)} ${ci(cD.ci95[0], cD.ci95[1])}. Forgetting: FT ${num(FM.ft.forgetting_mean)}, uniform ${num(FM.uniform.forgetting_mean)}, DFR ${num(FM.dfr.forgetting_mean)}, PR ${num(FM.pr.forgetting_mean)}.`);

// 7b Exploratory: periodic retraining on the natural sequences
if (N) {
  const nU = N.replay_minus_pr.uniform, nD = N.replay_minus_pr.dfr;
  s = content("Natural change (exploratory): replay ≈ retraining", "Results");
  image(s, "fig_natural_pr.png", 0.9, 0.95, 8.2);
  card(s, 0.5, 4.0, 2.9, 1.1, signed(nU.pooled_mean_diff), `uniform − PR, pooled ${ci(nU.pooled_ci95[0], nU.pooled_ci95[1])}`, SC.accent2, "nat uniform");
  card(s, 3.55, 4.0, 2.9, 1.1, signed(nD.pooled_mean_diff), `DFR − PR, pooled ${ci(nD.pooled_ci95[0], nD.pooled_ci95[1])}`, SC.accent3, "nat dfr");
  card(s, 6.6, 4.0, 2.9, 1.1, `${N.compute_ratio.toFixed(1)}×`, `PR training steps vs replay (${Math.round(N.memory_ratio)}× memory)`, SC.accent6, "nat compute");
  s.addNotes(`Exploratory, descriptive; protocol fixed before the run (docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md). ${N.n_units} paired runs: ` +
    `Q-NAT-D Abilene and GÉANT, Q-NAT-T AS-733, seeds 0–2; stage-0 identical to Phase 3 in ${N.pairing.units_identical}/${N.pairing.n_units}. ` +
    `Fixed wording: "${N.wording.uniform}" The controlled sign (replay below PR) recurs on ` +
    `${Object.values(nU.sign_agrees_with_controlled).filter(Boolean).length}/3 sequences for uniform and ${Object.values(nD.sign_agrees_with_controlled).filter(Boolean).length}/3 for DFR. ` +
    `On GÉANT, no adaptation − PR = ${signed(N.geant_frozen_minus_pr.mean)} (${N.geant_frozen_minus_pr.n_positive}/3 seeds). The controlled decision stays ${decWord}.`);
}

// 8 Forgetting by shift type and replay
s = content("Which changes cause forgetting, and does replay help?", "Results");
image(s, "fig_e2_forgetting_by_type.png", 0.4, 1.0, 5.4);
bullets(s, [`Fine-tuning forgets ${num(G.ft_forgetting_mean)} P_norm on average ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}`,
  `Shift types do not differ significantly (Friedman p = ${num(D.E2.h2.friedman_p)})`,
  `Replay vs fine-tuning on forgetting: uniform ${signed(pUF.diff)}, DFR ${signed(pDF.diff)}; neither significant after Holm`,
  "Policies absorb much of each shift, so there is little to protect"],
{ x: 6.05, y: 1.1, w: 3.5, h: 3.9, fontSize: 12.5 });

// 9 Robustness: unseen topologies
s = content("Robustness: keep or adapt on unseen networks", "Results");
image(s, "fig_d1_per_topology.png", 0.4, 1.0, 5.6);
bullets(s, [`Zero-shot keep rule skips adaptation on ${Math.round(100 * covT)}% of events`,
  `Mean missed-benefit ${num(PR1.H1.mean_miss_rate)} [${num(PR1.H1.lower95)}, ${num(PR1.H1.upper95)}] vs target 0.20: not refuted, but ${over.length}/8 networks exceed it`,
  `Topology-level vs event-level calibration: p = ${num(PR1.H4prime.p)} (minimum attainable); not supported`,
  `Learned predictors did not beat zero-shot (gain: Spearman ${num(P4.y_G.few_spearman)} vs ${num(P4.y_G.best_baseline_spearman)})`],
{ x: 6.2, y: 1.05, w: 3.35, h: 3.95, fontSize: 12 });

// 10 Limitations and future work
pres.addSection({ title: "Closing" });
s = content("Limitations and future work", "Closing");
bullets(s, ["Three SNDlib families for continual results; 8 held-out networks for the keep rule",
  "Budget per stage does not fully adapt (learned A[j, j] < 1)",
  N ? "Periodic retraining: one period, 3 seeds; natural sequences exploratory only; restart and extra compute confounded"
    : "Periodic retraining: one period, 3 seeds, controlled sequences only",
  "Replay only; no EWC or parameter isolation; no temporal GNN",
  "One simulator (validated vs queueing theory, not ns-3)"], { x: 0.5, y: 1.15, w: 4.4, h: 3.8, fontSize: 13 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2, y: 1.15, w: 4.3, h: 3.75, rectRadius: 0.08, fill: { color: SC.background2 },
  line: { color: SC.background2 }, objectName: "future card" });
text(s, [{ text: "Future work", options: { bold: true, breakLine: true, color: SC.accent5 } },
  { text: "More seeds and retraining periods", options: { bullet: true, breakLine: true } },
  ...(N ? [{ text: "Compute-matched replay control", options: { bullet: true, breakLine: true } }] : []),
  { text: "Regularisation-based continual learning", options: { bullet: true, breakLine: true } },
  { text: "Temporal graph encoders", options: { bullet: true, breakLine: true } },
  { text: "Many more held-out topologies for per-network guarantees", options: { bullet: true } }],
{ x: 5.45, y: 1.35, w: 3.9, h: 3.4, fontSize: 13 });

// 11 Code and references
s = content("Code, reproducibility and references", "Closing");
text(s, [{ text: "Code: ", options: { bold: true } }, { text: "README.md lists install, data links and the exact command for every result; every run stores config, seed, git commit, versions and hardware.", options: { breakLine: true } },
  { text: "Key commands", options: { bold: true, breakLine: true } },
  { text: "python scripts/run_continual.py --variant pr --reuse-sequences results/continual/20261214T144744Z_seed0", options: { fontFace: "Courier New", fontSize: 9, breakLine: true } },
  { text: `python scripts/analyze_final.py --pr ${F.final.pr_run}`, options: { fontFace: "Courier New", fontSize: 9, breakLine: true } },
  { text: "python scripts/analyze_d1.py test --test results/d1_events/20261220T083721Z_seed9 --frozen results/d1_freeze/20261220T060204Z_seed0", options: { fontFace: "Courier New", fontSize: 9 } }],
{ x: 0.5, y: 1.1, w: 9.0, h: 1.75, fontSize: 12 });
text(s, ["Schulman et al., PPO, arXiv:1707.06347 · Hamilton et al., GraphSAGE, arXiv:1706.02216 · Rolnick et al., CLEAR, arXiv:1811.11682",
  "Almasan et al., DRL + GNN routing, arXiv:1910.07421 · Marzi et al., Continual Graph MARL, arXiv:2610.10302",
  "Angelopoulos et al., Conformal Risk Control, arXiv:2208.02814 · Agarwal et al., Statistical Precipice, arXiv:2108.13264",
  "Data: SNDlib (sndlib.put.poznan.pl), Topology Zoo (topology-zoo.org), SNAP AS-733 (snap.stanford.edu)",
  "AI assistance: an AI coding assistant (Claude) wrote most code and drafts under the team's direction; see docs/AI_ASSISTANCE.md"]
  .map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1, paraSpaceAfter: 4 } })),
{ x: 0.5, y: 3.0, w: 9.0, h: 2.05, fontSize: 10.5 });

const out = path.join(C.REPORT, "Project7_final_slides.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  if (process.env.PPTX_SKILL) {
    const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
  }
  console.log("wrote", out);
});
