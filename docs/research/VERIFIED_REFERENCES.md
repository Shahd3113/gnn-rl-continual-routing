# Verified references for the final report

- **Checked:** 2026-12-20, on the arxiv.org abstract pages (`citation_title`, first author and date meta tags).
- **Rule:** only references in this list go into the final report and slides.
- **DOIs were not checked:** doi.org is not reachable from this container. The arXiv versions are cited instead.

| # | arXiv | Title (as on arXiv) | First author | Year | Used for |
|---|---|---|---|---|---|
| 1 | 1707.06347 | Proximal Policy Optimization Algorithms | Schulman | 2017 | Method |
| 2 | 1706.02216 | Inductive Representation Learning on Large Graphs | Hamilton | 2017 | GraphSAGE encoder |
| 3 | 1811.11682 | Experience Replay for Continual Learning | Rolnick | 2018 | Replay CL baseline |
| 4 | 1612.00796 | Overcoming catastrophic forgetting in neural networks | Kirkpatrick | 2016 | EWC (related work, not implemented) |
| 5 | 2012.13490 | Towards Continual Reinforcement Learning: A Review and Perspectives | Khetarpal | 2020 | Continual RL background |
| 6 | 2108.13264 | Deep Reinforcement Learning at the Edge of the Statistical Precipice | Agarwal | 2021 | Bootstrap CIs, RL evaluation |
| 7 | 2208.02814 | Conformal Risk Control | Angelopoulos | 2022 | D1 threshold |
| 8 | 1901.08113 | Unveiling the potential of Graph Neural Networks for network modeling and optimization in SDN | Rusek | 2019 | RouteNet, GNN networking |
| 9 | 1910.07421 | Deep Reinforcement Learning meets Graph Neural Networks: exploring a routing optimization use case | Almasan | 2019 | GNN + DRL routing is not new |
| 10 | 2104.09919 | GDDR: GNN-based Data-Driven Routing | Hope | 2021 | Same |
| 11 | 2509.04973 | Topology-Aware Graph Reinforcement Learning for Dynamic Routing in Cloud Networks | Wang | 2025 | Same |
| 12 | 2402.05027 | Towards Generalizability of Multi-Agent Reinforcement Learning in Graphs with Recurrent Message Passing | Weil | 2024 | Routing generalisation |
| 13 | 2610.10302 | Continual Graph Multi-Agent Reinforcement Learning | Marzi | 2026 | Closest competitor |
| 14 | 2509.23913 | Continual Learning to Generalize Forwarding Strategies for Diverse Mobile Wireless Networks | Park | 2025 | Continual DRL forwarding |
| 15 | 2509.04259 | RL's Razor: Why Online Reinforcement Learning Forgets Less | Shenfeld | 2025 | Forgetting background |
| 16 | 2606.18024 | Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation | Hidekel | 2026 | Pre-update forgetting prediction |
| 17 | 2107.04384 | Continual Learning in the Teacher-Student Setup: Impact of Task Similarity | Lee | 2021 | Similarity vs forgetting |
| 18 | 2505.14903 | When to retrain a machine learning model | Regol | 2025 | Retrain decisions |
| 19 | 2611.02251 | Retrain, Alert, or Rollback? A Three-Response Decision Framework for Production ML Under Concept Drift | Sadeghian | 2026 | Retrain decisions |
| 20 | 2310.04216 | Cost-Effective Retraining of Machine Learning Models | Mahadevan | 2023 | Retrain decisions |
| 21 | 2110.06177 | Tracking the risk of a deployed model and detecting harmful distribution shifts | Podkopaev | 2021 | Harmful-shift detection |
| 22 | 2412.12910 | Sequential Harmful Shift Detection Without Labels | Amoukou | 2024 | Same, label-free |
| 23 | 2306.03536 | On Pitfalls of Test-Time Adaptation | Zhao | 2023 | Adaptation can harm |
| 24 | 2608.22233 | When Test-Time Adaptation Helps, Harms, or Becomes Inactive: A Condition-Level Study on CIFAR-10-C | Majumdar | 2026 | "When does adaptation help" |

**Correction found during the check: arXiv 2603.21172.** Earlier notes (`RESEARCH_PIVOT_REPORT.md` §2.4, and the first version of `FINAL_15H_AUDIT_PLAN.md` §4) described it as showing that "calibrated thresholds lose validity under shift". That description is **wrong**.
- Its real title is "Entropy Alone is Insufficient for Safe Selective Prediction in LLMs" (Phillips, 2026).
- It is about selective prediction for LLMs at low target error rates.
- It is **not cited** in the final report.

**Data sources** (cited as web resources): SNDlib, Internet Topology Zoo, SNAP AS-733. The links are in `README.md`.
