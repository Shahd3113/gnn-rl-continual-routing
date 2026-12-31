"""Revision package (REVISION_PROTOCOL.md): reward mode, PR factor arms, DFR ablation arms, cumulative sequences,
batch plans, ns-3 export, cluster-level statistics, bundled inputs. No test trains a policy or runs a sequence.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_cluster_level as acl  # noqa: E402
import run_continual as rc  # noqa: E402
from few.continual.memory import dfr_probabilities  # noqa: E402
from few.continual.runner import ContinualConfig, env_config_for, run_sequence  # noqa: E402
from few.continual.sequences import StageSequence, chain_sequence  # noqa: E402
from few.env.routing_env import EnvConfig, RoutingEnv  # noqa: E402
from few.external.ns3_export import arcs_to_nodes, nodes_to_arcs, scenario  # noqa: E402
from few.utils.runlog import load_config  # noqa: E402

CFG = ROOT / "configs/experiments/continual.yaml"
P3 = ROOT / "results/continual/20261214T144744Z_seed0"
CAL = ROOT / "results/shift_calibration/20261213T230140Z_seed0"
REV = ["rev_arch_sage", "rev_reward_latency", "rev_arch_gat", "rev_arch_mlp", "rev_dfr_ablation",
       "rev_pr_factorial", "rev_chain"]


def seq0(fam="abilene"):
    return StageSequence.load(P3 / "sequences" / "Q-S1" / fam)


# ---------------------------------------------------------------- R1 reward
@pytest.mark.parametrize("mode", ["default", "latency"])
def test_reward_modes(mode):
    s = seq0()
    cfg = env_config_for(s, 2, True, reward_mode=mode)
    env = RoutingEnv(s.regimes[0].to_instance(), cfg)
    obs, info = env.reset(seed=123, options={"eval": True})
    total, done, prev_lat = 0.0, False, 0
    while not done:
        a = int(np.flatnonzero(info["action_mask"])[0])
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        t = env.latency_ticks - prev_lat
        prev_lat = env.latency_ticks
        if mode == "latency" and not done:
            assert r == pytest.approx(-cfg.w_hop_latency * t / env.hop_norm)
        total += r
    if mode == "latency" and info["outcome"] == "delivered":
        assert total == pytest.approx(cfg.r_deliver - cfg.w_hop_latency * env.latency_ticks / env.hop_norm)


def test_reward_default_unchanged_and_mode_checked():
    assert EnvConfig().reward_mode == "default"
    s = seq0()
    with pytest.raises(ValueError):
        RoutingEnv(s.regimes[0].to_instance(), EnvConfig(reward_mode="nope"))


# ---------------------------------------------------------------- R5 / R6b arms
def test_arms_resolve_to_valid_configs():
    for v in REV + ["rev_smoke"]:
        cfg = load_config(CFG, v)
        for m in cfg["methods"]:
            base, over = rc.arm_spec(cfg, m)
            assert base in ("ft", "uniform", "dfr", "pr"), (v, m)
            c = ContinualConfig(**{**cfg["continual"], **over, "method": base, "ppo": cfg["ppo"]})
            assert c.method == base
    f = load_config(CFG, "rev_pr_factorial")
    assert rc.arm_spec(f, "pr_keep") == ("pr", {"pr_reinit": False})
    assert rc.arm_spec(f, "pr_keep_reservoir") == ("pr", {"pr_reinit": False, "pr_memory": "reservoir"})
    assert rc.arm_spec(f, "uniform_unbounded")[1]["budget"] >= 6 * f["continual"]["scenarios_per_stage"]
    assert rc.arm_spec(f, "uniform") == ("uniform", {})


def test_factor_settings_rejected_outside_pr():
    with pytest.raises(ValueError):
        run_sequence(None, None, ContinualConfig(method="uniform", pr_reinit=False), 0, None, None, None)
    with pytest.raises(ValueError):
        run_sequence(None, None, ContinualConfig(method="pr", pr_memory="bogus"), 0, None, None, None,
                     model_factory=lambda: None)


def test_dfr_ablation_weights():
    drift, forget = {0: 0.1, 1: 0.4, 2: 0.2}, {0: 0.3, 1: 0.0, 2: 0.1}
    flat = dfr_probabilities(drift, forget, 0.5, 0.5, 0.0, 0.05)
    assert np.allclose(list(flat.values()), 1 / 3)
    d_only = dfr_probabilities(drift, forget, 0.5, 0.0, 5.0, 0.05)
    assert max(d_only, key=d_only.get) == 1
    f_only = dfr_probabilities(drift, forget, 0.0, 0.5, 5.0, 0.05)
    assert max(f_only, key=f_only.get) == 0


def test_other_settings_equal_phase3():
    base = load_config(CFG, None)
    for v in REV:
        c = load_config(CFG, v)
        assert c["seeds"] == [0, 1, 2]
        assert c["continual"] == base["continual"] and c["ppo"] == base["ppo"], v
        assert c["pretrain_ppo"] == base["pretrain_ppo"], v
    assert load_config(CFG, "rev_reward_latency")["env"]["reward_mode"] == "latency"
    assert load_config(CFG, "rev_arch_gat")["encoder"]["kind"] == "gat"
    assert load_config(CFG, "rev_arch_mlp")["encoder"]["kind"] == "mlp"


# ---------------------------------------------------------------- R3 cumulative sequences
def test_chain_sequence_is_cumulative_without_raw_data(monkeypatch):
    import few.shifts.bases as bases
    monkeypatch.setattr(bases, "PROCESSED", Path("/nonexistent"))     # Kaggle has no data/processed
    cal_cfg = yaml.safe_load((CAL / "config.yaml").read_text())
    mags = pd.read_csv(CAL / "magnitudes.csv")
    st = load_config(CFG, "rev_chain")["setting"]
    base = seq0().regimes[0]
    a = chain_sequence("Q-CUM-MIX", "MIX", "abilene", st, cal_cfg, mags, 3, "medium", 0, base)
    b = chain_sequence("Q-CUM-MIX", "MIX", "abilene", st, cal_cfg, mags, 3, "medium", 0, base)
    assert [x["regime"] for x in a.stages] == [x["regime"] for x in b.stages]
    assert [x["shift"] for x in a.stages[1:]] == ["S1", "S2", "S3"]
    for j in range(1, 4):
        assert a.stages[j]["parent"] == a.stages[j - 1]["regime"] and a.stages[j]["cumulative"]
    assert np.array_equal(a.regimes[2].capacity, b.regimes[2].capacity)


# ---------------------------------------------------------------- batches
@pytest.mark.parametrize("v", REV)
def test_batches_cover_every_job_once(v):
    cfg = load_config(CFG, v)
    bf = ROOT / f"configs/extension/revision/{v}_batches.json"
    b = json.loads(bf.read_text())
    got = [tuple(e) for k in b["batches"] for e in rc.load_batch(str(bf), k)]
    want = [(s["name"], f, int(sd), m) for s in cfg["sequences"] for f in s["families"] for sd in cfg["seeds"]
            for m in cfg["methods"]]
    assert sorted(got) == sorted(want) and len(got) == len(set(got))
    if cfg.get("pretrain_in_run"):          # each (family, seed) policy is pre-trained in one batch only
        owner = {}
        for k in b["batches"]:
            for e in b["batches"][k]:
                assert owner.setdefault((e[1], e[2]), k) == k
    if v == "rev_chain":                    # each sequence is built in one batch only
        owner = {}
        for k in b["batches"]:
            for e in b["batches"][k]:
                assert owner.setdefault((e[0], e[1]), k) == k


@pytest.mark.parametrize("v", ["rev_dfr_ablation", "rev_pr_factorial", "rev_arch_sage"])
def test_dry_run_plans_batch(v):
    bf = f"configs/extension/revision/{v}_batches.json"
    r = subprocess.run([sys.executable, "scripts/run_continual.py", "--variant", v, "--reuse-sequences", str(P3),
                        "--dry-run", "--batch-file", bf, "--batch", "1"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "nothing was trained or written" in r.stdout


# ---------------------------------------------------------------- R2 ns-3 export
def test_ns3_scenario_export():
    s = seq0()
    inst = s.regimes[0].to_instance()
    from few.env.reference_sim import static_paths
    sp = static_paths(inst, np.ones(inst.num_arcs, dtype=bool))
    (k, arcs), = list(sp.items())[:1]
    nodes = arcs_to_nodes(inst, arcs)
    assert nodes_to_arcs(inst, nodes) == arcs and nodes[0] == k[0] and nodes[-1] == k[1]
    scn = scenario(inst, float(inst.demand_scale), [{"id": "sp|x", "nodes": nodes}], "t", 0, 1.0, 2.0, 20.0)
    assert len(scn["arcs"]) == inst.num_arcs and scn["n"] == inst.n
    bg = [f for f in scn["flows"] if f["kind"] == "bg"]
    assert bg and all(f["rate_pps"] > 0 for f in bg)
    for f in scn["flows"]:
        nodes_to_arcs(inst, f["path"])        # every path uses existing arcs
    assert scn["flows"][-1]["kind"] == "probe"


# ---------------------------------------------------------------- R4 cluster statistics
def test_cluster_level_reproduces_unit_means():
    f1 = acl.load_f1()
    r = acl.contrast(f1, "uniform", "pr")
    assert r["mean_diff"] == pytest.approx(-0.012701185730547583, abs=1e-12)
    assert r["n_clusters"] == 12 and r["n_units"] == 36
    assert r["cluster_ci_hi"] - r["cluster_ci_lo"] > r["unit_ci_hi"] - r["unit_ci_lo"]
    assert acl.sign_flip_p(np.array([1.0, -1.0, 1.0, -1.0])) == pytest.approx(1.0)
    assert acl.sign_flip_p(np.ones(6)) == pytest.approx(2 / 64)
    f2 = acl.load_f2()
    assert f2.groupby("method").size().to_dict() == {"dfr": 75, "ft": 75, "uniform": 75}


def test_bundled_inputs_verify():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/verify_revision_inputs.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_analyze_revision_secondary_metrics(tmp_path):
    """Regressions seen on Kaggle: (1) R1/R6a also read stage0 and stage0_lat, and each contrast must use the named
    metric (a duplicate "acc_final" column made the analysis fail); (2) without rev_chain runs, the R3 check met only
    empty Q-CUM frames and failed. Synthetic numbers, not results."""
    rng = np.random.default_rng(0)
    for i, v in enumerate(["rev_arch_sage", "rev_reward_latency", "rev_arch_gat"]):
        d = tmp_path / "pool" / f"20260101T00000{i}Z_seed0_{v}"
        (d / "runs").mkdir(parents=True)
        (d / "config.yaml").write_text(f"variant: {v}\n")
        # non-chain runs also write sequence_magnitudes.csv (no Q-CUM rows): the R3 check must then be empty
        pd.DataFrame([{"sequence": "Q-S1", "family": "abilene", "stage": k, "M_from_base": 0.1 * k} for k in (1, 2)]
                     ).to_csv(d / "sequence_magnitudes.csv", index=False)
        for s in ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"]:
            for f in ["abilene", "geant", "germany50"]:
                for seed in range(3):
                    p = d / "runs" / s / f / "uniform" / f"seed{seed}"
                    p.mkdir(parents=True)
                    pd.DataFrame([{"regime": r, "stage": k, "p_norm_combined": rng.uniform(0.8, 1),
                                   "p_norm_latency_paired": rng.uniform(0.8, 1)} for r in range(3) for k in range(3)]
                                 ).to_csv(p / "A.csv", index=False)
                    (p / "summary.json").write_text(json.dumps({"row": {
                        "sequence": s, "family": f, "method": "uniform", "seed": seed, "forgetting_mean": 0.0,
                        "wall_seconds": 1.0}}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_revision.py"), "--runs", str(tmp_path / "pool"),
                    "--out", str(out)], check=True, cwd=ROOT, capture_output=True,
                   env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}"})
    t = pd.read_csv(out / "contrasts.csv")
    r = pd.read_csv(out / "per_run.csv")
    assert set(t[t.item == "R1"].metric) == {"acc_final", "stage0", "stage0_lat"}
    assert set(t[t.item == "R6a"].metric) == {"acc_final", "stage0"}
    assert json.loads((out / "summary.json").read_text())["r3_manipulation_check"] == {}
    # R1 is one Holm family across its three readouts (protocol); R6a is adjusted per metric
    from few.utils.stats import holm
    r1 = t[t.item == "R1"].set_index("metric")
    want = dict(zip(r1.index, holm(r1.p_signflip_exact.tolist())))
    assert all(abs(r1.loc[m, "p_signflip_holm"] - want[m]) < 1e-12 for m in r1.index)
    for m, g in t[t.item == "R6a"].groupby("metric"):
        assert np.allclose(g.p_signflip_holm.to_numpy(), holm(g.p_signflip_exact.tolist()))
    for m in ["acc_final", "stage0", "stage0_lat"]:
        w = r.pivot_table(index=["sequence", "family", "seed"], columns="variant", values=m)
        got = t[(t.item == "R1") & (t.metric == m)].mean_diff.iloc[0]
        assert abs(got - (w.rev_reward_latency - w.rev_arch_sage).mean()) < 1e-12


def test_ns3_heavy_readouts_and_verdicts():
    """R2-H (amendment A1): verdict rules as pre-registered, and the readouts on a synthetic table."""
    import rev_ns3_heavy as h
    cfg = h.CFG
    assert cfg["loads"] == [1.3, 1.6, 2.0] and cfg["min_delivered"] == 30
    assert h.verdict_delay(0.8, 0.25, 0.8) == "CONSISTENT"
    assert h.verdict_delay(0.79, 0.1, 1.0) == "PARTIAL" and h.verdict_delay(0.9, 0.26, 1.0) == "PARTIAL"
    assert h.verdict_delay(0.49, 0.1, 1.0) == "INCONSISTENT"
    assert h.verdict_loss(19, 1.0, 0.0, cfg) == "NOT ASSESSABLE"
    assert h.verdict_loss(20, 0.8, 0.05, cfg) == "CONSISTENT"
    assert h.verdict_loss(20, 0.9, 0.06, cfg) == "PARTIAL" and h.verdict_loss(20, 0.49, 0.0, cfg) == "INCONSISTENT"
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        st = 10 + i % 7
        q = rng.uniform(0, 20)
        for ps in ("sp", "pol0"):
            rows.append({"family": "a", "load_mult": 1.6, "path_set": ps, "src": i, "dst": 99, "nodes": f"{i}-{ps}",
                         "static_delay": st, "fast_mean_delay": st + q + (ps == "pol0"),
                         "ns3_mean_delay": st + 1.1 * q + 2 * (ps == "pol0"), "fast_delivered": 300, "ns3_rx": 400,
                         "fast_sent": 300, "ns3_tx": 400, "fast_loss": q / 100, "ns3_loss": q / 90})
    summ, dl = h.readouts(pd.DataFrame(rows), cfg)
    assert summ["Ha_spearman_queueing"] > 0.99 and summ["Hc_spearman_loss"] > 0.99
    assert summ["Hd_pairs_policy_differs"] == 40 and summ["Hd_sign_agreement"] == 1.0
    assert summ["verdict_delay"] == "CONSISTENT" and summ["verdict_loss"] == "CONSISTENT"


def test_ns3_heavy_code_path_with_stub(tmp_path):
    """Code path of scripts/rev_ns3_heavy.py at smoke size with a STUB in place of ns-3 (no ns-3 run, no result)."""
    stub = tmp_path / "stub.py"
    stub.write_text("import json, sys\n"
                    "s = json.load(open(sys.argv[1]))\n"
                    "fl = [{'flow': i, 'kind': f['kind'], 'probe': f.get('probe'), 'tx': 10, 'rx': 9, 'lost': 1,\n"
                    "       'mean_delay_ms': 5.0} for i, f in enumerate(s['flows'])]\n"
                    "json.dump({'flows': fl}, open(sys.argv[2], 'w'))\n")
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/rev_ns3_heavy.py"), "--variant", "smoke", "--ns3-runner",
                    str(stub), "--out", str(out)], check=True, cwd=ROOT, capture_output=True,
                   env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}"})
    df = pd.read_csv(out / "paths.csv")
    assert {"fast_loss", "ns3_loss", "fast_delivered", "fast_arc_overflow"} <= set(df.columns)
    assert (df.load_mult == 1.6).all() and (df.fast_sent == 20).all()
    assert json.loads((out / "summary.json").read_text())["verdict_delay"].startswith("SMOKE")
