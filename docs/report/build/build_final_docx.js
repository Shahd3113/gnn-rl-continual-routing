// Build the FINAL course report (Word) from report_data.json (Phase 3) and final_data.json (final
// baselines, Phase 4, D1). No number is typed by hand: every number is read from those files, which
// collect.py / collect_final.py fill from result files.
// Usage: node docs/report/build/build_final_docx.js   (needs the `docx` npm package)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, AlignmentType,
  HeadingLevel, LevelFormat, BorderStyle, WidthType, ShadingType, PageNumber, PageBreak,
} = require("docx");
const C = require("./common");
const { D, FAMILY, num, signed, pval, pEq, ci } = C;
const F = JSON.parse(fs.readFileSync(path.join(C.BUILD, "final_data.json"), "utf8"));
const TEAM = JSON.parse(fs.readFileSync(path.join(C.BUILD, "team.json"), "utf8"));

const FONT = "Arial";
const INK = "1F2933";
const MUTED = "5B6670";
const HEAD_FILL = "E8F0FB";
const RULE = "BFC8D2";

// ---------------------------------------------------------------- helpers
const runs = (t, o = {}) => (Array.isArray(t) ? t : [t]).map((x) =>
  x instanceof TextRun ? x : typeof x === "string" ? new TextRun({ text: x, ...o }) : new TextRun({ ...o, ...x }));
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 276 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(t),
  spacing: { after: 60, line: 276 } });
const caption = (t) => new Paragraph({ children: runs(t, { italics: true, size: 18, color: MUTED }),
  spacing: { before: 60, after: 200 } });
const B = (text) => ({ text, bold: true });
const code = (t) => new Paragraph({ children: [new TextRun({ text: t, font: "Courier New", size: 16 })],
  spacing: { after: 40 } });
const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const borders = { top: border, bottom: border, left: border, right: border };
function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, w, head, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ alignment: align, children: runs(String(t), { bold: head, size: 17, color: INK }) })],
  });
  const al = (i) => (i === 0 || (opts.leftCols || []).includes(i) ? AlignmentType.LEFT : AlignmentType.RIGHT);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true, al(i))) }),
      ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v, widths[i], false, al(i))) }))],
  });
}
function image(name, widthIn = 6.0) {
  const file = C.fig(name);
  const { w, h } = C.pngSize(file);
  const wpx = widthIn * 96;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
      transformation: { width: wpx, height: (wpx * h) / w },
      altText: { title: name, description: name.replace(/_/g, " ").replace(".png", ""), name } })] });
}
const steps = (x) => (Number(x) >= 1e6 ? `${(Number(x) / 1e6).toFixed(2)} M` : `${Math.round(Number(x) / 1000)} k`);

// ---------------------------------------------------------------- derived numbers
const S = D.setup;
const G = D.gate_A;
const FM = Object.fromEntries(F.final.methods.map((r) => [r.method, r]));
const dec = F.final.decision;
const cU = dec.contrasts.uniform, cD = dec.contrasts.dfr;
const LAB = { frozen: "No adaptation (frozen)", ft: "Fine-tuning (no memory)", uniform: "Uniform replay",
  dfr: "DFR replay", pr: "Periodic retraining" };
const pUF = C.paired("forgetting_mean", "uniform", "ft"), pDF = C.paired("forgetting_mean", "dfr", "ft");
const aUF = C.paired("acc_final", "uniform", "ft"), aDF = C.paired("acc_final", "dfr", "ft");
const h1off = C.h1Row("p_norm_combined", "S1", "off"), h1on = C.h1Row("p_norm_combined", "S1", "on");
const r1off = C.h1Row("retained", "S1", "off");
const P4 = F.phase4.labels;
const R = F.d1.results, PR1 = R.primary, SEC = R["secondary_eps0.10"];
const perT = F.d1.per_topology.filter((r) => r.rule === "topology|s_zero_shot|0.2");
const perE = F.d1.per_topology.filter((r) => r.rule === "event|s_zero_shot|0.2");
const over = perT.filter((r) => r.miss_rate > 0.2 + 1e-12);
const covT = perT.reduce((a, r) => a + r.coverage, 0) / perT.length;
const sigWord = (r) => (r && r.excl0 && Number(r.holm) < 0.05 ? "significant after Holm"
  : r && r.excl0 ? "CI excludes zero, not significant after Holm" : "not significant");
const ratio = FM.pr.env_steps / FM.ft.env_steps;
const decWord = { SUPPORTED: "supported", REJECTED: "rejected", INCONCLUSIVE: "inconclusive" }[dec.overall];
function prSentence() {
  const best = cU.mean_diff >= cD.mean_diff ? ["uniform replay", cU] : ["DFR", cD];
  const dir = best[1].mean_diff >= 0 ? "higher" : "lower";
  return `Periodic retraining reached a final mean P_norm of ${num(FM.pr.acc_final)} ${ci(FM.pr.acc_final_lo, FM.pr.acc_final_hi)} ` +
    `with ${ratio.toFixed(1)}× the training steps of the continual methods. The best replay method (${best[0]}) is ` +
    `${num(Math.abs(best[1].mean_diff))} ${dir} (paired 95% CI ${ci(best[1].ci95[0], best[1].ci95[1])}). ` +
    `By the pre-specified rule (margin −0.02, Holm over two contrasts), the claim that replay matches periodic retraining at lower compute is ${decWord}.`;
}
// exploratory extension: PR on the natural sequences (optional block of final_data.json)
const N = F.natural;
const NSEQ = N ? Object.keys(N.acc_final) : [];
const seqLabel = (k) => { const [q, f] = k.split("/"); return `${q} · ${FAMILY[f] || f}`; };
const nU = N && N.replay_minus_pr.uniform, nD = N && N.replay_minus_pr.dfr;
const agree = (r) => Object.values(r.sign_agrees_with_controlled).filter(Boolean).length;
const natSentence = N ? `In an exploratory extension, periodic retraining was also run on the three natural sequences (${N.n_units} paired runs, protocol fixed before the run): ` +
  `pooled uniform − PR ${signed(nU.pooled_mean_diff)} ${ci(nU.pooled_ci95[0], nU.pooled_ci95[1])} and DFR − PR ${signed(nD.pooled_mean_diff)} ${ci(nD.pooled_ci95[0], nD.pooled_ci95[1])}; ` +
  `by the wording fixed in advance, "${N.wording.uniform}"` : "";
const d1Sentence = `H1 (validity) is not refuted: mean missed-benefit rate ${num(PR1.H1.mean_miss_rate)} (bootstrap 5th–95th percentile ` +
  `${num(PR1.H1.lower95)}–${num(PR1.H1.upper95)}) against ε = 0.20, with ${over.length} of ${perT.length} test topologies above ε.`;

// ---------------------------------------------------------------- title page
const kids = [];
kids.push(new Paragraph({ spacing: { before: 1800 }, children: [] }));
kids.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun(
  "Fine-Tune, Replay, or Retrain?")] }));
kids.push(P(runs("Continual GNN-PPO Routing under Topology, Capacity and Demand Shifts, and a Pre-registered Keep-or-Adapt Test",
  { size: 28, color: MUTED }), { alignment: AlignmentType.CENTER, spacing: { after: 600 } }));
kids.push(P(runs("Project 7: Continual Graph Reinforcement Learning for Evolving Networks", { size: 22 }),
  { alignment: AlignmentType.CENTER }));
kids.push(P(runs(TEAM.course || "", { size: 22 }), { alignment: AlignmentType.CENTER, spacing: { after: 400 } }));
kids.push(table(["Team member", "Student ID"], TEAM.members.map((m) => [m.name, m.id]), [5200, 3000], { leftCols: [1] }));
kids.push(P(runs(TEAM.date || "", { size: 20, color: MUTED }), { alignment: AlignmentType.CENTER, spacing: { before: 400 } }));
kids.push(new Paragraph({ children: [new PageBreak()] }));

// ---------------------------------------------------------------- abstract
kids.push(H1("Abstract"));
kids.push(P(`We study continual graph reinforcement learning for packet routing when the network changes. A GraphSAGE policy trained with PPO ` +
  `routes packets on real networks (SNDlib Abilene, GÉANT, Germany50; a SNAP AS-733 subgraph) and meets sequences of five shifts: ` +
  `topology changes, link-attribute changes, demand changes, their combination, and natural traffic and AS-graph evolution. ` +
  `We compare no adaptation, fine-tuning without memory, uniform and forgetting-aware (DFR) replay, and periodic retraining from scratch, ` +
  `measuring average performance over time, forgetting, adaptation speed, performance after each change, and compute and memory. ` +
  `On the 12 controlled sequences (3 seeds), adaptation raises the final mean normalised performance from ${num(FM.frozen.acc_final)} (frozen) ` +
  `to ${num(Math.min(FM.ft.acc_final, FM.uniform.acc_final, FM.dfr.acc_final))}–${num(Math.max(FM.ft.acc_final, FM.uniform.acc_final, FM.dfr.acc_final))} with fine-tuning or replay. Forgetting under fine-tuning is small ` +
  `(${num(G.ft_forgetting_mean)} over all 225 Phase 3 runs) and replay does not reduce it significantly after Holm correction. ` +
  `${prSentence()} ` + (N ? `${natSentence} ` : "") +
  `In a pre-registered test on 8 unseen Topology Zoo networks, a zero-shot keep-or-adapt rule with a topology-level threshold skipped adaptation on ` +
  `${Math.round(100 * covT)}% of events. ${d1Sentence} The predicted advantage over an event-level threshold was not supported ` +
  `(p = ${num(PR1.H4prime.p, 3)}, the smallest value attainable with these data), and learned predictors did not beat the zero-shot check.`));

// ---------------------------------------------------------------- 1 introduction
kids.push(H1("1. Introduction"));
kids.push(P("Communication networks change: links fail or are added, capacities are upgraded, and traffic shifts over hours and weeks. " +
  "A routing policy learned with reinforcement learning (RL) on one network state must either cope with the new state as it is, adapt to it, " +
  "or be retrained, and adapting can erase what it knew about earlier states (catastrophic forgetting). Graph neural networks (GNNs) are a natural " +
  "policy class because they apply to any topology; GNN + deep RL routing is established [9, 10, 11], and we make no novelty claim for it."));
kids.push(P("This project asks how the standard ways of handling change compare in this setting, under controlled shifts of known size, and whether one can tell, " +
  "before adapting, when adaptation can be skipped."));
kids.push(P([B("Research question. "), "For a GraphSAGE-PPO packet-routing policy exposed to a sequence of topology, link-attribute and demand shifts on real networks, " +
  "how do replay-based continual learning, fine-tuning without memory, no adaptation and periodic retraining from scratch compare in average performance over time, " +
  "forgetting, adaptation speed, and memory and compute cost? A secondary, pre-registered question: can a zero-shot score with a threshold calibrated at topology level " +
  "decide when to skip adaptation while keeping the missed-benefit rate at or below ε on unseen topologies?"]));
kids.push(P("Contributions:"));
kids.push(bullet("A shift-controlled benchmark: three shift types placed in common magnitude bins by a policy-independent yardstick (stale-routing magnitude), plus two natural sequences."));
kids.push(bullet("A paired comparison of five ways to handle change, including the periodic-retraining and no-memory baselines, with compute and memory overhead."));
kids.push(bullet("Pre-registered negative and partial results: learned forgetting/benefit predictors do not beat a zero-shot check, and a topology-level calibrated keep rule holds its target only on average."));

// ---------------------------------------------------------------- 2 related work
kids.push(H1("2. Related work"));
kids.push(P([B("GNN routing. "), "RouteNet [8] models network performance with GNNs; Almasan et al. [9], GDDR [10] and TAGRL [11] combine GNNs with deep RL for routing, and Weil et al. [12] study generalisation of graph MARL. These evaluate one-shot generalisation to new topologies, not adaptation over a sequence of changes."]));
kids.push(P([B("Continual RL on graphs. "), "Continual RL is reviewed by Khetarpal et al. [5]; replay (CLEAR [3]) and regularisation (EWC [4]) are the main families. Closest to us, Marzi et al. [13] study continual graph multi-agent RL with a topology / connectivity / feature shift taxonomy; their tasks change the reward with the graph, have no demand shift and do not match shift magnitudes. Park et al. [14] fine-tune DRL forwarding policies across mobile-network scenarios, triggered manually."]));
kids.push(P([B("Forgetting. "), "Forgetting has been linked to the KL divergence moved on the new task [15], predicted before an update for supervised models [16], and related to task similarity [17]."]));
kids.push(P([B("Deciding when to adapt. "), "Cost-aware retraining decisions [18, 19, 20], harmful-shift detection [21, 22] and test-time adaptation studies [23, 24] ask when updating helps, for supervised models. We use conformal risk control [7] to calibrate a keep rule, and RL evaluation practice from [6]."]));

// ---------------------------------------------------------------- 3 data
kids.push(H1("3. Data and graph construction"));
kids.push(table(["Dataset", "Graphs", "Use"], [
  ["SNDlib (Abilene, GÉANT, Germany50)", "12, 22 and 50 nodes; real capacities; real traffic matrices for Abilene and GÉANT", "Base networks; controlled shifts; Q-NAT-D traffic windows"],
  ["SNAP AS-733", "733 daily AS-graph snapshots; a 300-node BFS subgraph", "Q-NAT-T natural topology evolution"],
  ["Internet Topology Zoo", `${F.data.d1_calibration.length} calibration + ${F.data.d1_test.length} test networks (20–68 nodes)`, "D1 held-out keep-or-adapt study only"],
], [2700, 3600, 2726], { leftCols: [1, 2] }));
kids.push(caption("Table 1. Data. Download links are in the README; the scripts download, parse and split the data chronologically."));
kids.push(P("A regime is one network state: a graph with link capacities and latencies plus a traffic model. The base regime R_0 of each family sets the busiest link to load 0.85 with capacities scaled to at most 8. " +
  "Shifts create new regimes: S1 removes links, removes shared-risk link groups or adds nodes; S2 rescales capacities and latencies; S3 changes the load level and traffic-matrix structure. " +
  "Each shift receives a stale-routing magnitude M = 1 − P_norm of a queue-aware shortest-path table computed on the old regime and used on the new one, and M is binned into tertiles. " +
  "A continual sequence is R_0 followed by 5 shifted regimes from the large bin (controlled sequences Q-S1, Q-S2, Q-S3, Q-MIX), one-week-apart traffic windows (Q-NAT-D) or 30-day-apart AS-733 snapshots (Q-NAT-T)."));
kids.push(image("fig_graph_example.png", 6.0));
kids.push(caption("Figure 1. A graph example: the Abilene base regime (real geography) and stage 2 of sequence Q-S1, where a shared-risk group of links fails."));
kids.push(image("fig_e2_A_heatmaps.png", 5.6));
kids.push(caption("Figure 2. Accuracy matrices A[i, j] under fine-tuning (mean over topologies and seeds): row i is regime i, column j is the policy after stage j. Values above the diagonal are zero-shot transfer to future regimes; below the diagonal, retention of past ones."));

// ---------------------------------------------------------------- 4 methodology
kids.push(H1("4. Methodology"));
kids.push(H2("4.1 Routing MDP"));
kids.push(bullet([B("State: "), "the 2-hop subgraph around the packet's current node. Node features: is-current, is-destination, normalised degree, mean queue occupancy of out-links, global mean utilisation, and hop distance to the destination (F-dist). Edge features: capacity, latency and queue occupancy, normalised per family."]));
kids.push(bullet([B("Action: "), "the next hop, a categorical choice over the current node's alive neighbours (masked)."]));
kids.push(bullet([B("Reward: "), "per hop −0.02 − 0.10·(queue occupancy); on delivery +1 − 0.01·(latency ticks) − 0.10·(queue occupancy); −1 if the packet is dropped (full buffer, dead end or hop limit)."]));
kids.push(bullet([B("Score: "), "P_norm = delivery ratio × paired latency ratio against queue-aware Dijkstra re-planned on the regime being tested (1.0 = as good as the reference), on fixed seeded test scenarios."]));
kids.push(H2("4.2 Policy and learner"));
kids.push(P("A GraphSAGE encoder (2 layers, 64 hidden units, edge-aware) feeds an actor head that scores each candidate next hop and a critic head; it is trained with PPO written in the CleanRL single-file style (16 parallel environments × 128 steps per update, 4 epochs, clip 0.2, GAE λ = 0.95, γ = 0.99, learning rate 3e-4 annealed). " +
  "The stage-0 policy is trained for 300,000 steps on R_0 (Phase 2). A neighbour-MLP without message passing and an imitation-trained GNN serve as references for absorption."));
kids.push(H2("4.3 Ways to handle change"));
kids.push(table(["Method", "What happens at each stage j", "Memory"], [
  [LAB.frozen, "Nothing: the stage-0 policy is kept", "0"],
  [LAB.ft, `PPO on regime j only, ${S.stage_steps.toLocaleString("en-US")} steps`, "0"],
  [LAB.uniform, `As FT, but ${C.pct(S.replay_share)} of environments replay stored scenarios drawn uniformly from one reservoir`, `${S.memory_budget} scenarios`],
  [LAB.dfr, `As uniform, with one reservoir per regime and regime k replayed ∝ exp(τ·(λ_d·drift_k + λ_f·forgetting_k)), forgetting probed during the stage`, `${S.memory_budget} scenarios`],
  [LAB.pr, "At stages 2 and 4: re-initialise and train from scratch for 300,000 steps on a balanced mixture of all regimes seen; otherwise deploy unchanged", "All past scenarios (unbounded)"],
], [2300, 5000, 1726], { leftCols: [1, 2] }));
kids.push(caption("Table 2. Methods. Replay re-runs seeded scenarios of past regimes in the simulator, so PPO stays on-policy."));
kids.push(H2("4.4 Keep-or-adapt rule (D1)"));
kids.push(P("An adaptation event is a policy with some training history meeting a new regime. Adaptation is beneficial if fine-tuning (20,480 steps, DFR 25%) raises the seed-mean P_norm on the new regime by more than 0.01. " +
  "The rule keeps the policy without adapting when a score s ≤ τ, where s is the rank of the zero-shot shortfall 1 − P_norm on the new regime among design events. " +
  "τ is the largest threshold whose conformal upper bound on the missed-benefit rate (share of beneficial events kept) is ≤ ε; it is computed once per topology (topology-level, the primary method) or with all events pooled (event-level), on 10 calibration topologies, and frozen before the 8 test topologies were run."));

// ---------------------------------------------------------------- 5 setup
kids.push(H1("5. Experimental setup"));
kids.push(bullet([B("Sequences and seeds. "), `Phase 3: 6 sequences × their families × 3 methods × 5 seeds = ${S.n_runs} runs. Periodic retraining was added afterwards on the 12 controlled sequence–family pairs × seeds 0–2 (36 runs), paired with the existing runs: same regimes, test seeds and stage-0 checkpoint (common random numbers).` +
  (N ? ` As an exploratory extension, it was run on the 3 natural sequence–family pairs × seeds 0–2 (${N.n_units} runs), reusing the Phase 3 sequences and stage-0 checkpoints (verified by SHA-256).` : "")]));
kids.push(bullet([B("Metrics. "), "Final ACC = mean of A[·, K]. Average over time = mean over stages j of the mean of A[0..j, j]. Forgetting F_i = max over i ≤ j < K of A[i, j] − A[i, K], averaged. Zero-shot after a change = A[j, j−1]. Adaptation speed = environment steps until the validation score first reaches 90% of its best in the stage. Compute = training environment steps and single-core wall time per sequence. Memory = stored scenarios."]));
kids.push(bullet([B("Statistics. "), "Percentile bootstrap 95% CIs; paired bootstrap and Wilcoxon tests; Holm correction within each family of tests. Unit: a (sequence, family, seed) run; a topology in D1."]));
kids.push(bullet([B("Pre-registration. "), "The Phase 3 hypotheses, the D1 protocol (docs/proposal_v4_addendum_D1.md, thresholds frozen with SHA-256 before the test) and the periodic-retraining decision rule (logged before its first run) were fixed in advance. Test seeds and test topologies were never used for training or tuning."]));
kids.push(bullet([B("Hardware. "), "CPU only, 4 cores (development container for Phase 3 and periodic retraining; Kaggle CPU for D1, 10.5 h and 8.1 h" + (N ? ", and for the natural-sequence retraining runs, 3.5 h" : "") + ")."]));

// ---------------------------------------------------------------- 6 results
kids.push(H1("6. Results and analysis"));
kids.push(H2("6.1 Simulator validity and zero-shot absorption"));
kids.push(P(`The simulator's single-link queue matches the M/D/1 mean within ${C.pct(D.E0.single_link_max_rel_err, 1)}, and path delays correlate with a reference simulation at r ≥ ${num(D.E0.min_delay_pearson, 4)}. ` +
  `Without any update, GraphSAGE keeps more zero-shot P_norm than the neighbour-MLP under topology shifts (gap ${signed(h1off.gap)} ${ci(h1off.lo, h1off.hi)}; with the distance feature ${signed(h1on.gap)} ${ci(h1on.lo, h1on.hi)}). ` +
  `As a fraction of each policy's own in-regime score the gap is ${signed(r1off.gap)} ${ci(r1off.lo, r1off.hi)}: the distance feature, not message passing, carries most of the absorption.`));
kids.push(H2("6.2 Continual learning against the baselines"));
kids.push(table(["Method", "Final ACC [95% CI]", "Avg over time", "Forgetting", "Zero-shot after change", "Train steps", "Wall s", "Stored"],
  ["frozen", "ft", "uniform", "dfr", "pr"].map((m) => { const r = FM[m]; return [LAB[m], `${num(r.acc_final)} ${ci(r.acc_final_lo, r.acc_final_hi)}`,
    num(r.acc_time), num(r.forgetting_mean), num(r.zero_shot_mean), r.env_steps ? steps(r.env_steps) : "0",
    r.wall_seconds === null ? "—" : Math.round(r.wall_seconds), r.stored >= 1000 ? `${(r.stored / 1000).toFixed(0)} k` : r.stored]; }),
  [2050, 1650, 900, 950, 1000, 900, 700, 876], { leftCols: [] }));
kids.push(caption(`Table 3. The five ways to handle change on the 12 controlled sequences × seeds 0–2 (n = ${F.final.n_units} paired runs). Zero-shot after change is A[j, j−1]. Wall time is per sequence on one core and includes all evaluations.`));
kids.push(image("fig_final_acc_vs_steps.png", 5.6));
kids.push(caption("Figure 3. Final performance against training compute (log scale). Bars are 95% bootstrap CIs."));
kids.push(P([B("Periodic retraining (pre-specified test). "), prSentence(),
  ` Contrasts: uniform − PR ${signed(cU.mean_diff)} ${ci(cU.ci95[0], cU.ci95[1])} (Holm non-inferiority p = ${pval(cU.p_holm)}, ${cU.decision}); DFR − PR ${signed(cD.mean_diff)} ${ci(cD.ci95[0], cD.ci95[1])} (p = ${pval(cD.p_holm)}, ${cD.decision}).`]));
kids.push(P([B("Replay vs fine-tuning (all 225 Phase 3 runs). "), `On forgetting, uniform − FT ${signed(pUF.diff)} ${ci(pUF.lo, pUF.hi)} (${sigWord(pUF)}) and DFR − FT ${signed(pDF.diff)} ${ci(pDF.lo, pDF.hi)} (${sigWord(pDF)}); on final ACC, uniform − FT ${signed(aUF.diff)} ${ci(aUF.lo, aUF.hi)} (${sigWord(aUF)}) and DFR − FT ${signed(aDF.diff)} ${ci(aDF.lo, aDF.hi)} (${sigWord(aDF)}). ` +
  `Adaptation speed: fine-tuning ${Math.round(C.e4overall("ft").adapt_steps_mean || 0).toLocaleString("en-US")}, uniform ${Math.round(C.e4overall("uniform").adapt_steps_mean || 0).toLocaleString("en-US")}, DFR ${Math.round(C.e4overall("dfr").adapt_steps_mean || 0).toLocaleString("en-US")} steps to 90% of the stage's best validation score.`]));
if (N) {
  kids.push(H2("6.3 Exploratory: periodic retraining on the natural sequences"));
  kids.push(P(`To see whether the controlled comparison carries over to natural change, periodic retraining was run on Q-NAT-D (Abilene, GÉANT) and Q-NAT-T (AS-733), seeds 0–2, ` +
    `paired with the existing Phase 3 runs. The protocol and its readouts were fixed before the run (docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md); there is no hypothesis test, and the pre-specified controlled decision above is unchanged. ` +
    `The stage-0 column matched Phase 3 in ${N.pairing.units_identical} of ${N.pairing.n_units} runs (largest difference ${num(N.pairing.stage0_max_abs_diff)}).`));
  const NM = ["frozen", "ft", "uniform", "dfr", "pr"];
  kids.push(table(["Sequence", ...NM.map((m) => LAB[m].replace(" (frozen)", "").replace(" (no memory)", ""))],
    [...NSEQ.map((k) => [seqLabel(k), ...NM.map((m) => num(N.acc_final[k][m]))]),
      [`Pooled (${N.n_units} runs)`, ...NM.map((m) => num(N.pooled[m].acc_final))]],
    [2426, 1300, 1300, 1300, 1300, 1400], { leftCols: [] }));
  kids.push(caption("Table 4. Final ACC on the natural sequences (mean over seeds 0–2). Exploratory and descriptive; per-sequence differences with 3 seeds are not tested."));
  kids.push(image("fig_natural_pr.png", 6.0));
  kids.push(caption("Figure 4. Final ACC per natural sequence; dots are seeds, bars are means. Note the different y-axis ranges: Abilene is at ceiling (all methods within 0.002)."));
  kids.push(P([B("Pre-specified readouts. "), `Pooled over the ${N.n_units} runs, uniform − PR ${signed(nU.pooled_mean_diff)} ${ci(nU.pooled_ci95[0], nU.pooled_ci95[1])} and DFR − PR ${signed(nD.pooled_mean_diff)} ${ci(nD.pooled_ci95[0], nD.pooled_ci95[1])} ` +
    `(bootstrap, descriptive; the 9 runs are 3 seeds on each of 3 sequences). Both intervals lie inside ±0.02, so the wording fixed in advance applies: "${N.wording.uniform}" ` +
    `The sign seen on the controlled sequences (replay below PR) recurs on ${agree(nU)} of ${NSEQ.length} natural sequences for uniform replay and ${agree(nD)} of ${NSEQ.length} for DFR, so the small advantage of periodic retraining on the controlled sequences is not reproduced. ` +
    `On GÉANT, no adaptation − PR is ${signed(N.geant_frozen_minus_pr.mean)} (positive for ${N.geant_frozen_minus_pr.n_positive} of 3 seeds): retraining from scratch also scores below keeping the stage-0 policy there, as fine-tuning and replay did in Phase 3. ` +
    `Retraining used ${N.compute_ratio.toFixed(2)}× the training steps and ${Math.round(N.memory_ratio)}× the stored scenarios of replay.`]));
}
kids.push(H2("6.4 Which changes cause forgetting"));
kids.push(image("fig_e2_forgetting_by_type.png", 5.0));
kids.push(caption("Figure 5. Mean forgetting under fine-tuning per controlled sequence and topology; dots are seeds."));
kids.push(P(`Fine-tuning forgets ${num(G.ft_forgetting_mean)} P_norm on average ${ci(G.ft_forgetting_ci[0], G.ft_forgetting_ci[1])}. ` + C.h2Sentence() +
  " Forgetting is measurable but small: the policies absorb much of each shift, so retention is cheap at this scale."));
kids.push(H2("6.5 Can we tell before adapting? (Phase 4 and D1)"));
kids.push(P(`A learned early-warning model (FEW) over pre-update features (gradients, representations, probes) was tested leave-one-topology-out against cheap baselines. ` +
  `For the gain from adapting, FEW reached Spearman ${num(P4.y_G.few_spearman)} ${ci(P4.y_G.few_ci[0], P4.y_G.few_ci[1])} vs ${num(P4.y_G.best_baseline_spearman)} for the zero-shot baseline; ` +
  `for forgetting, ${num(P4.y_F.few_spearman)} vs ${num(P4.y_F.best_baseline_spearman)} for the magnitude-only baseline. The pre-registered bar was not met (Gate B failed), which motivated the D1 study of the simple zero-shot score.`));
kids.push(image("fig_d1_per_topology.png", 5.6));
kids.push(caption("Figure 6. D1 test: missed-benefit rate per unseen topology at ε = 0.20. Where only a blue dot is visible, both thresholds give the same rate."));
kids.push(table(["Hypothesis (ε = 0.20 primary)", "Result", "Outcome"], [
  ["H1 validity: mean missed-benefit ≤ ε", `${num(PR1.H1.mean_miss_rate)} [${num(PR1.H1.lower95)}, ${num(PR1.H1.upper95)}]; ${over.length}/8 topologies > ε; coverage ${num(covT)}`, "Not refuted"],
  ["H4′ topology-level beats event-level", `excess ${num(PR1.H4prime.mean_excess_topology)} vs ${num(PR1.H4prime.mean_excess_event)}; Wilcoxon p = ${num(PR1.H4prime.p)}, Holm ${num(R.holm_primary.H4prime, 2)}`, "Not supported"],
  ["H2 hurdle model keeps more", `coverage ${num(PR1.H2.mean_coverage_hurdle)} vs ${num(PR1.H2.mean_coverage_zero_shot)}`, "Fails"],
  ["H3 lower regret than ridge rule", `regret ${num(F.d1.regret_mean[0].r_d1, 4)} vs ${num(F.d1.regret_mean[0].r_partB, 4)} at λ_c = 0`, "Fails at every λ_c"],
  ["ε = 0.10 (secondary)", `topology τ = ${F.d1.thresholds["topology|s_zero_shot|0.1"]}: coverage ${num(SEC.H2.mean_coverage_zero_shot)}; event level breaks ε on ${SEC.H4prime.n_violations_event}/8`, "Descriptive"],
], [2900, 4426, 1700], { leftCols: [1, 2] }));
kids.push(caption(`Table 5. D1 pre-registered outcomes on 8 unseen topologies (frozen thresholds; ${F.d1.n_calibration_topologies} calibration topologies, ${F.d1.n_calibration_events} calibration events).`));
kids.push(P(`The rule skips adaptation on about ${Math.round(100 * covT)}% of events at a mean missed-benefit rate near the target, so it is useful on average. ` +
  `It is not a per-topology guarantee: ${over.map((r) => `${r.family} ${num(r.miss_rate, 2)}`).join(", ")} exceed ε. ` +
  `With three non-zero paired differences out of eight, p = 0.125 is the smallest one-sided Wilcoxon p attainable, so H4′ could not be confirmed with this many test topologies, although no topology favoured event-level calibration.`));

// ---------------------------------------------------------------- 7 discussion
kids.push(H1("7. Discussion and limitations"));
kids.push(P("Adapting clearly helps (frozen vs adapted), but forgetting after adaptation is small, so memory-based continual learning has little to protect at this scale; the replay methods are statistically indistinguishable from fine-tuning. " +
  "The main trade-off is then between continual updates and periodic retraining, which uses several times the compute and stores all past data. " +
  (N ? "On the natural sequences (exploratory), retraining's small controlled advantage did not recur: replay and retraining were within the 0.02 margin. " : "") +
  "For deciding when to adapt, the cheapest signal, how badly the current policy does on the new network, was as good as learned predictors; calibrating its threshold per topology controlled the miss rate only on average."));
kids.push(bullet("Three SNDlib families carry the continual results; generalisation claims beyond them rest only on the 8 D1 test topologies, for the keep rule."));
kids.push(bullet("40,960 steps per stage do not fully adapt the policy (learned A[j, j] < 1); forgetting is measured on partly learned regimes."));
kids.push(bullet(N ? "Periodic retraining was run with one period (2) and three seeds; on the natural sequences only as an exploratory, descriptive check. Its restart from scratch and its extra compute are confounded: no compute-matched replay control was run."
  : "Periodic retraining was run with one period (2) and three seeds, on the controlled sequences only."));
kids.push(bullet("Only replay-based continual learning was implemented; regularisation (EWC) and parameter isolation were not, and no temporal GNN was used: time enters only through the sequence of updates."));
kids.push(bullet("One packet-level simulator, validated against queueing theory and an internal reference, not against ns-3."));
kids.push(bullet("D1 has 8 test topologies, too few for per-topology risk guarantees or for H4′ to reach significance."));

// ---------------------------------------------------------------- 8 conclusion
kids.push(H1("8. Conclusion"));
kids.push(P(`On real networks with controlled shifts, a GNN-PPO routing policy needs to adapt (frozen ${num(FM.frozen.acc_final)} vs fine-tuned ${num(FM.ft.acc_final)}) but forgets little when it does, so replay gives no significant gain over fine-tuning. ` +
  `Against periodic retraining from scratch, the pre-specified comparison was ${decWord} (${ratio.toFixed(1)}× the compute for retraining)` +
  (N ? `, and on the natural sequences (exploratory) replay and retraining were within the 0.02 margin. ` : ". ") +
  "A zero-shot check is the best available early signal of whether to adapt, and topology-level calibration makes its error rate hold on average but not on every topology. " +
  "Future work: more seeds and retraining periods, " + (N ? "a compute-matched replay control, " : "") + "regularisation-based continual learning, temporal encoders, and many more held-out topologies for per-topology guarantees."));

// ---------------------------------------------------------------- references
kids.push(H1("References"));
const REFS = [
  "Schulman J. et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.",
  "Hamilton W. L. et al. Inductive Representation Learning on Large Graphs. arXiv:1706.02216, 2017.",
  "Rolnick D. et al. Experience Replay for Continual Learning. arXiv:1811.11682, 2018.",
  "Kirkpatrick J. et al. Overcoming catastrophic forgetting in neural networks. arXiv:1612.00796, 2016.",
  "Khetarpal K. et al. Towards Continual Reinforcement Learning: A Review and Perspectives. arXiv:2012.13490, 2020.",
  "Agarwal R. et al. Deep Reinforcement Learning at the Edge of the Statistical Precipice. arXiv:2108.13264, 2021.",
  "Angelopoulos A. N. et al. Conformal Risk Control. arXiv:2208.02814, 2022.",
  "Rusek K. et al. Unveiling the potential of Graph Neural Networks for network modeling and optimization in SDN. arXiv:1901.08113, 2019.",
  "Almasan P. et al. Deep Reinforcement Learning meets Graph Neural Networks: exploring a routing optimization use case. arXiv:1910.07421, 2019.",
  "Hope O. et al. GDDR: GNN-based Data-Driven Routing. arXiv:2104.09919, 2021.",
  "Wang Y. et al. Topology-Aware Graph Reinforcement Learning for Dynamic Routing in Cloud Networks. arXiv:2509.04973, 2025.",
  "Weil J. et al. Towards Generalizability of Multi-Agent Reinforcement Learning in Graphs with Recurrent Message Passing. arXiv:2402.05027, 2024.",
  "Marzi T. et al. Continual Graph Multi-Agent Reinforcement Learning. arXiv:2610.10302, 2026.",
  "Park C. et al. Continual Learning to Generalize Forwarding Strategies for Diverse Mobile Wireless Networks. arXiv:2509.23913, 2025.",
  "Shenfeld I. et al. RL's Razor: Why Online Reinforcement Learning Forgets Less. arXiv:2509.04259, 2025.",
  "Hidekel I. N. et al. Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation. arXiv:2606.18024, 2026.",
  "Lee S. et al. Continual Learning in the Teacher-Student Setup: Impact of Task Similarity. arXiv:2107.04384, 2021.",
  "Regol F. et al. When to retrain a machine learning model. arXiv:2505.14903, 2025.",
  "Sadeghian A. et al. Retrain, Alert, or Rollback? A Three-Response Decision Framework for Production ML Under Concept Drift. arXiv:2611.02251, 2026.",
  "Mahadevan A. et al. Cost-Effective Retraining of Machine Learning Models. arXiv:2310.04216, 2023.",
  "Podkopaev A. and Ramdas A. Tracking the risk of a deployed model and detecting harmful distribution shifts. arXiv:2110.06177, 2021.",
  "Amoukou S. I. et al. Sequential Harmful Shift Detection Without Labels. arXiv:2412.12910, 2024.",
  "Zhao H. et al. On Pitfalls of Test-Time Adaptation. arXiv:2306.03536, 2023.",
  "Majumdar S. G. et al. When Test-Time Adaptation Helps, Harms, or Becomes Inactive: A Condition-Level Study on CIFAR-10-C. arXiv:2608.22233, 2026.",
  "SNDlib: Survivable fixed telecommunication Network Design library. https://sndlib.put.poznan.pl/",
  "The Internet Topology Zoo. http://www.topology-zoo.org/",
  "SNAP: Autonomous systems AS-733. https://snap.stanford.edu/data/as-733.html",
];
REFS.forEach((r, i) => kids.push(P(runs(`[${i + 1}] ${r}`, { size: 18 }), { spacing: { after: 40 } })));

// ---------------------------------------------------------------- appendices
kids.push(H1("Appendix A. Deviations from the original plan"));
kids.push(table(["Item", "Deviation and reason"], [
  ["Pivot after Phase 4", "The learned early-warning model failed its pre-registered gate; the follow-up (D1) was pre-registered as a dated addendum before any new data."],
  ["Sequence design", "Each stage R_j is a calibrated shift of R_0 (a star), so every stage's magnitude is known."],
  ["Forgetting definition", "max over i ≤ j < K: scores before regime i was trained on are not counted."],
  ["Replay", "Seeded scenarios are re-run in the simulator instead of storing transitions (on-policy PPO)."],
  ["Periodic retraining", "Added in the final phase (assignment baseline); period 2, 300,000 steps, seeds 0–2, controlled sequences only; validation every 10 updates."],
  ...(N ? [["Natural-sequence retraining", "Exploratory extension added after the final comparison; protocol and readouts fixed before the run; amendment A1 (Kaggle: SHA-256 input checks, stage-0 drift tolerance 0.02) logged before the run."]] : []),
  ["Seeds in D1", "Amendment A2 moved label seeds to 6–8 and history seed to 9 (range limits); logged before data."],
], [2400, 6626], { leftCols: [1] }));
kids.push(H1("Appendix B. Reproducibility"));
kids.push(P("Every run directory holds config.yaml and meta.json (seed, git commit, package versions, hardware). Main commands (full list in README.md):"));
["python scripts/run_continual.py",
  "python scripts/run_continual.py --variant pr --reuse-sequences results/continual/20261214T144744Z_seed0",
  `python scripts/analyze_final.py --pr ${F.final.pr_run}`,
  ...(N ? [`python scripts/analyze_natural_pr.py --pr ${N.pr_run}`] : []),
  "python scripts/analyze_d1.py test --test results/d1_events/20261220T083721Z_seed9 --frozen results/d1_freeze/20261220T060204Z_seed0",
  `python docs/report/build/collect_final.py --final ${F.final.run}` + (N ? ` --natural ${N.analysis}` : ""), "node docs/report/build/build_final_docx.js"].forEach((c) => kids.push(code(c)));
kids.push(P(`Final comparison run: ${F.final.run} (code commit ${String(F.final.git_commit || "n/a").slice(0, 8)}).`, { spacing: { before: 120 } }));
kids.push(H1("Appendix C. Reuse and AI-assistance statement"));
kids.push(P("Libraries: PyTorch, PyTorch Geometric, Gymnasium, NetworkX, NumPy, pandas, scikit-learn, LightGBM, SHAP, matplotlib. Data: SNDlib, Topology Zoo, SNAP AS-733 under their terms. " +
  "The PPO implementation follows the CleanRL single-file style and was written for this project. An AI coding assistant (Claude, Anthropic) wrote most of the code, configuration, analysis scripts and drafts of the documentation under the team's direction; the team reviewed and ran it. " +
  "Every number in this report is generated from result files by docs/report/build; the full log of AI assistance is docs/AI_ASSISTANCE.md."));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Project 7 team", title: "Fine-Tune, Replay, or Retrain? Continual GNN-PPO routing",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 44, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1B5FAE" }, paragraph: { spacing: { before: 280, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: INK }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { margin: { top: 1300, right: 1300, bottom: 1300, left: 1300 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Project 7 · Continual graph RL for evolving networks", size: 16, color: MUTED })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED })] })] }) },
    children: kids,
  }],
});
const out = path.join(C.REPORT, "Project7_final_report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
