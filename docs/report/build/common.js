// Shared helpers for the Phase 3 report and slides: data loading, number formatting, labels.
// Every number shown in the documents is read from report_data.json (written by collect.py).
const fs = require("fs");
const path = require("path");

const BUILD = __dirname;
const REPORT = path.resolve(BUILD, "..");
const D = JSON.parse(fs.readFileSync(path.join(BUILD, "report_data.json"), "utf8"));

const METHOD = {
  sage_ppo: "GraphSAGE-PPO", mlp_ppo: "Neighbour-MLP-PPO", sage_ppo_fdist: "GraphSAGE-PPO + F-dist",
  mlp_ppo_fdist: "Neighbour-MLP-PPO + F-dist", sage_imitation: "GraphSAGE imitation",
  sage_imitation_fdist: "GraphSAGE imitation + F-dist",
  ft: "Fine-tuning", uniform: "Uniform replay", dfr: "DFR",
};
const SEQ_DESC = {
  "Q-S1": "topology shifts (S1) only", "Q-S2": "link-attribute shifts (S2) only",
  "Q-S3": "demand shifts (S3) only", "Q-MIX": "S1, S2 and S3 applied together at each stage",
  "Q-NAT-D": "real traffic-matrix windows one week apart", "Q-NAT-T": "AS-733 snapshots 30 days apart",
};
const FAMILY = { abilene: "Abilene", geant: "GÉANT", germany50: "Germany50", as733s577: "AS-733 (subgraph 577)" };

function num(x, nd = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  const v = Number(x);
  const s = v.toFixed(nd);
  return s.startsWith("-") ? "−" + s.slice(1) : s; // proper minus sign
}
function signed(x, nd = 3) {
  if (x === null || x === undefined) return "n/a";
  return (Number(x) > 0 ? "+" : "") + num(x, nd);
}
function pval(p) {
  if (p === null || p === undefined || Number.isNaN(Number(p))) return "n/a";
  const v = Number(p);
  if (v < 0.001) return "< 0.001";
  return v.toFixed(3);
}
function pEq(p) { const s = pval(p); return s.startsWith("<") ? `p ${s}` : `p = ${s}`; }
function ci(lo, hi, nd = 3) { return `[${num(lo, nd)}, ${num(hi, nd)}]`; }
function pct(x, nd = 0) { return `${(100 * Number(x)).toFixed(nd)}%`; }

function h1Row(measure, shift, fdist) {
  return D.E1.h1.find((r) => r.measure === measure && r.shift === shift && r.fdist === fdist);
}
function e4(seq, method) { return D.E4.by_seq.find((r) => r.sequence === seq && r.method === method); }
function e4overall(method) { return D.E4.overall.find((r) => r.method === method); }
function paired(metric, a, b) { return D.E4.paired.find((r) => r.metric === metric && r.a === a && r.b === b); }
function ftSeq(seq) { return D.E2.ft.find((r) => r.sequence === seq); }
function e1Cell(method, shift) { return D.E1.cells.find((r) => r.method === method && r.shift === shift); }

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function fig(name) { return path.join(REPORT, "figures", name); }

// Statistical conclusions in words (no hand-written direction: derived from the numbers).
function h2Sentence() {
  const h = D.E2.h2;
  if (h.friedman_p === undefined || h.friedman_p === null)
    return `The Friedman test could not be computed (${h.note || "insufficient blocks"}).`;
  const sig = Number(h.friedman_p) < 0.05;
  return `Friedman test across S1/S2/S3 with ${h.n_blocks} blocks (topology × seed): χ² = ${num(h.friedman_stat, 2)}, ${pEq(h.friedman_p)}. ` +
    (sig ? "Forgetting differs between shift types at the 5% level, so H2 is supported."
      : "No difference between shift types at the 5% level, so H2 is not supported by this experiment.");
}

module.exports = { D, METHOD, SEQ_DESC, FAMILY, num, signed, pval, pEq, ci, pct, h1Row, e4, e4overall, paired, ftSeq,
  e1Cell, pngSize, fig, h2Sentence, REPORT, BUILD };
