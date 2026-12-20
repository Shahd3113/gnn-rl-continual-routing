# Feasibility: evaluating on real-world network data

- **Date:** 2026-12-20.
- **Scope:** an assessment only. Nothing in the experimental pipeline was changed, and no new experiment was started.
- **How facts were checked:** each one was verified in this session, either from the files already downloaded (`data/manifests/*.json`, `docs/IMPLEMENTATION_LOG.md` Phase 1) or by fetching the source page. Anything not verified is marked **[unverified]**.

## 0. The key constraint

An RL routing agent needs **counterfactual feedback**: what would have happened to a packet had it taken another next hop. **No public dataset records this.** Traces only show what the deployed routing actually did.

So every RL evaluation on "real data", here and in the literature, is one of these:

| Class | What is real | What is simulated |
|---|---|---|
| **A. Real topology + real traffic, simulated dynamics** | Graph, capacities where published, traffic matrices | Queueing, delays, packet forwarding |
| **B. Real topology, simulated traffic and dynamics** | Graph only | Traffic model and dynamics |
| **C. Fully synthetic** | Nothing | Everything |

Our project is already class A for Abilene and GÉANT, and class B for Germany50, AS-733 and Topology Zoo. The simulator (fast per-arc queue model) was validated against M/D/1 theory and a packet-level reference (E0). It was **not** validated against ns-3 or real delay measurements.

**What "real-world evaluation" can honestly mean here:** real observed topology changes and real observed traffic drive the environment's regimes. Performance is still measured in simulation. Any claim stronger than that would be unverified.

## 1. Candidates

| # | Dataset | Real observed topology? | Temporal snapshots? | Traffic / weights / latency? | Valid RL env? | Reuse S/A/R/T? | Extra assumptions | Access / licence | Effort | Affects existing results? |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **SNDlib Abilene** (Zhang TMs) — *already used* | Yes (12 nodes, 15 links, real capacities, coordinates) | **Traffic only**: 48,096 five-minute TMs, 2004-03-01 to 2004-09-10. Topology is static | Real traffic matrices. Capacities real. Latency **derived from geography** (propagation), not measured. No routing weights used | Yes (class A) | Fully | Queueing model; one packet per episode; TM → background arrival rates | SNDlib download page, free for research [licence terms not re-read this session] | **0 h**: already in Q-NAT-D | No |
| 2 | **SNDlib GÉANT** (Uhlig TMs) — *already used* | Yes (22 nodes, 36 links, coordinates; **no capacities** in the file) | Traffic only: 11,460 fifteen-minute TMs, 2005-05-04 to 2005-08-31 (687 all-zero, masked) | Real TMs; capacities synthetic; latency geographic | Yes (class A, with synthetic capacities) | Fully | As above, plus capacity draws | As above | 0 h: already in Q-NAT-D | No |
| 3 | **SNAP AS-733** — *already used* | Yes, **AS-level** graphs from BGP (Oregon route views), 733 daily snapshots 1997-11-08 to 2000-01-02 | **Yes**: daily topology evolution | **None**: no traffic, capacities or latency | Class B only. AS-level routing is an abstraction (BGP policy ignored) | Fully (already done with a 300-node BFS subgraph) | Gravity traffic, synthetic capacities and latencies, node identity tracking | SNAP, free with citation | 0 h: already in Q-NAT-T | No |
| 4 | **SNAP as-caida** (verified on snap.stanford.edu) | Yes: 122 CAIDA AS-relationship graphs, Jan 2004 to Nov 2007, from RouteViews BGP tables | **Yes**, monthly | Relationship types (customer/peer); no traffic or latency | Class B | Yes, via the same AS-733 subgraph path | Same as AS-733; subgraph extraction (graphs have up to 26,475 nodes) | SNAP / CAIDA terms [CAIDA AUP not re-read] | ~3–4 h code + ~1–2 h runs | No (new sequence family) |
| 5 | **Topology Zoo dated versions** (verified on the GitHub mirror) | Yes: GÉANT 2001/2009/2010/2012, Renater 2004–2010, Arpanet 1969–1972, GARR 1999–2012 | **Yes, but few and years apart** (2–6 versions per network) | **None in the mirror files**: no link speeds, no coordinates (checked: GÉANT and Renater files have 0 speed-labelled edges, 0 geo nodes) | Class B | Yes. Node labels match well across versions (GÉANT 2009→2010: 34/34 kept; 2010→2012: 37/37; Renater 2008→2010: 30/33) | Synthetic capacities, latencies and traffic | Topology Zoo terms [not re-read]; www.topology-zoo.org returned 503 in Phase 1 | ~4–6 h code + ~1–2 h runs | Must not reuse the D1 test networks (Arpanet19728 is a D1 test topology; Garr201201 and Renater2010 are D1 calibration). D1 is frozen and finished, so this is a labelling issue, not leakage |
| 6 | **Internet2 / current Abilene measurements** | [unverified] | [unverified] | Internet2 has published SNMP/flow data in the past [unverified] | — | — | — | **Not reachable from this environment**; access terms unverified | Unknown | — |
| 7 | **RouteNet / KDN datasets** (BNN-UPC) | Real topologies (e.g. NSFNet, GÉANT2) | No | Delay/jitter labels **from OMNeT++ simulation**, not observation [unverified for this session] | Not RL: supervised performance labels for fixed routings | No | — | Host not reachable here | — | — |
| 8 | **RIPE Atlas, CAIDA Ark** (real latency measurements) | Probe paths, not an operator graph | Yes | Real RTTs | No: no controllable routing, so no counterfactual | No | — | API / agreements; hosts not reachable | Large | — |

## 2. Classification of what we already have

| Sequence | Topology | Traffic | Dynamics | Class |
|---|---|---|---|---|
| Q-NAT-D (Abilene, GÉANT) | Real, static | **Real observed TMs**, windows one week apart | Simulated queues | **A** |
| Q-NAT-T (AS-733) | **Real observed evolution**, snapshots 30 days apart | Gravity model (synthetic) | Simulated | **B** |
| Q-S1/S2/S3/MIX | Real base graph, **synthetic shifts** | Real TM base (Abilene/GÉANT) or synthetic | Simulated | A/B base, synthetic changes |
| D1 (Topology Zoo) | Real, static | Synthetic | Simulated | B |

## 3. Assessment

- **The project already evaluates on real observed data where such data exist**: Q-NAT-D (real traffic evolution) and Q-NAT-T (real topology evolution). This was not made prominent in the deliverables.
- **The gap is in the final comparison.** Periodic retraining currently covers only the 12 controlled sequences. The natural sequences are where "real-world" claims would rest, and they have FT, uniform and DFR (Phase 3, 5 seeds) but **no PR runs**.
- **No candidate gives real performance feedback.** Datasets 6–8 either cannot be reached from here, are simulated, or are measurements without controllable routing. None would turn this into a "real network" evaluation without new simulation assumptions.

## 4. Recommendation

1. **Finish the current implementation first.** Under way, as Priority 1.
2. **Smallest scientifically valid extension:** run PR on the 3 natural sequences (Q-NAT-D Abilene and GÉANT, Q-NAT-T AS-733), seeds 0–2, paired with the Phase 3 runs.
   - **What it does:** it extends the baseline comparison to the two sequences driven by real observed traffic and real observed topology evolution. No new data, no new environment.
   - **Cost:** 9 runs, about 1 h on 4 cores. Report it as a separate, descriptive table: the pre-specified decision rule was written for the 12 controlled sequences, and is not re-used as a confirmatory test here.
   - **Code needed (small):** the AS-733 stage-0 policy lives in the Phase 3 run folder, not in a Phase 2 run. `run_continual.py --reuse-sequences` must also reuse that `pretrained/` folder, or the run would train a new, unpaired stage-0 policy. The config variant `pr_natural` already exists.
   - **Needs your approval** before it starts.
3. **Best new dataset candidate, if one is wanted later: SNAP as-caida (#4).**
   - Real, verified, monthly topology evolution over 4 years, from the same host and pipeline type as AS-733.
   - Limitations: class B only (no traffic), AS-level abstraction.
   - Topology Zoo dated versions (#5) are a close second: real operator topologies with good node matching, but only 2–6 snapshots years apart, and no attributes in the reachable mirror.
4. **Postpone to future work:**
   - any claim of evaluation on live or measured network performance;
   - Internet2 measurement data (inaccessible here, terms unverified);
   - RouteNet-style simulated datasets;
   - a calibrated simulator against ns-3 or real delay data;
   - the Zoo multi-version sequence.

**What not to claim:** "evaluated on real networks" without the qualifier "with real topologies and traffic matrices driving a validated queueing simulator".
