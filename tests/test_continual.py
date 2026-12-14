"""Phase 3: scenario memory, DFR sampler, metrics, batched evaluation, sequences, statistics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import needs_data
from few.continual.memory import ReplayEnv, ScenarioMemory, dfr_probabilities, scenario_seed
from few.continual.metrics import adaptation_speed, forgetting, summary_metrics
from few.env.routing_env import EnvConfig, RoutingEnv
from few.eval.batched import run_episodes_batched
from few.eval.harness import EVAL_SEED_OFFSET, eval_seeds, run_episodes
from few.policies.encoders import build_model
from few.policies.ppo import ModelPolicy
from few.shifts.regime import family_norms
from few.utils.stats import bootstrap_ci, friedman, holm, paired_bootstrap_ci
from test_shifts import grid_regime


# ----------------------------------------------------------------- memory
def test_uniform_reservoir_keeps_budget_and_is_roughly_uniform():
    counts = np.zeros(3)
    for rep in range(200):
        m = ScenarioMemory(30, "uniform", np.random.default_rng(rep))
        for k in range(3):
            for i in range(100):
                m.add(k, i)
        assert m.size() == 30
        counts += np.bincount([r for r, _ in m.items], minlength=3)
    share = counts / counts.sum()
    assert np.all(np.abs(share - 1 / 3) < 0.03)


def test_per_regime_reservoir_rebalances():
    m = ScenarioMemory(30, "per_regime", np.random.default_rng(0))
    for i in range(100):
        m.add(0, i)
    assert m.size() == 30
    for i in range(100):
        m.add(1, 1000 + i)
    assert len(m.by_regime[0]) == 15 and len(m.by_regime[1]) == 15
    k, sd = m.sample_from(1)
    assert k == 1 and sd >= 1000


def test_scenario_seeds_are_reserved_and_distinct():
    seeds = {scenario_seed(s, k, i) for s in range(5) for k in range(6) for i in range(0, 20_000, 997)}
    assert len(seeds) == 5 * 6 * len(range(0, 20_000, 997))
    assert min(seeds) >= 5_000_000 and max(seeds) < EVAL_SEED_OFFSET
    with pytest.raises(ValueError):
        scenario_seed(0, 0, 20_000)


def test_dfr_probabilities_prioritise_drift_and_forgetting_with_floor():
    p = dfr_probabilities({0: 0.1, 1: 0.5, 2: 0.0}, {0: 0.0, 1: 0.0, 2: 0.3}, tau=5.0, floor=0.05)
    assert abs(sum(p.values()) - 1) < 1e-9
    assert p[1] > p[0] and p[2] > p[0]
    assert min(p.values()) >= 0.04
    q = dfr_probabilities({0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0})
    assert abs(q[0] - 0.5) < 1e-9          # no signal: uniform


def test_replay_env_plays_seeded_episodes_of_past_regimes():
    r = grid_regime()
    cfg = EnvConfig(norms=family_norms(r))
    envs = {0: RoutingEnv(r.to_instance(), cfg)}
    slot = ReplayEnv(envs, lambda: (0, scenario_seed(0, 0, 3)))
    obs1, info1 = slot.reset()
    sd1 = (envs[0].src, envs[0].dst)
    obs2, info2 = slot.reset()
    assert (envs[0].src, envs[0].dst) == sd1 and slot.counts == {0: 2}
    assert np.array_equal(np.asarray(obs1.nodes), np.asarray(obs2.nodes))


# ----------------------------------------------------------------- metrics
def test_forgetting_and_summary_metrics():
    A = np.array([[0.9, 0.95, 0.7],
                  [0.5, 0.80, 0.6],
                  [0.4, 0.60, 0.9]])
    F = forgetting(A)
    assert np.allclose(F, [0.95 - 0.7, 0.8 - 0.6])
    s = summary_metrics(A)
    assert np.isclose(s["acc_final"], np.mean([0.7, 0.6, 0.9]))
    assert np.isclose(s["zero_shot_mean"], np.mean([0.5, 0.6]))
    assert np.isclose(s["bwt"], np.mean([0.7 - 0.9, 0.6 - 0.8]))
    assert np.isclose(s["one_step_forgetting_mean"], np.mean([0.9 - 0.95, 0.8 - 0.6]))


def test_adaptation_speed():
    c = pd.DataFrame({"step": [0, 100, 200, 300], "p_norm_delivery": [0.5, 0.85, 0.95, 1.0]})
    assert adaptation_speed(c) == 200.0
    c2 = pd.DataFrame({"step": [0, 100], "p_norm_delivery": [1.0, 1.0]})
    assert adaptation_speed(c2) == 0.0


# ----------------------------------------------------------------- batched evaluation
@pytest.mark.parametrize("kind", ["sage", "mlp"])
def test_batched_evaluation_matches_sequential(kind):
    torch.manual_seed(0)
    r = grid_regime(util=0.7)
    cfg = EnvConfig(use_distance_feature=True, norms=family_norms(r))
    inst = r.to_instance()
    model = build_model(kind, 6, hidden=16, layers=2).eval()
    seeds = eval_seeds(25, block=3)
    a = run_episodes(RoutingEnv(inst, cfg), ModelPolicy(model), seeds)
    b = run_episodes_batched(lambda: RoutingEnv(inst, cfg), model, seeds, width=7)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


# ----------------------------------------------------------------- statistics
def test_bootstrap_and_paired_ci_cover_the_truth():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.0, 400)
    lo, hi = bootstrap_ci(x, n_boot=2000, seed=0)
    assert lo < 1.0 < hi
    lo, hi = paired_bootstrap_ci(x + 0.5, x, n_boot=2000, seed=0)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)


def test_holm_and_friedman():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    rng = np.random.default_rng(1)
    base = rng.normal(size=20)
    res = friedman(np.c_[base, base + 1.0, base + 2.0])
    assert res["p"] < 1e-6


# ----------------------------------------------------------------- sequences (real data)
@needs_data
def test_controlled_sequence_stages_are_distinct_and_reproduce_calibration_M():
    import yaml
    from few.continual.sequences import controlled_sequence, measure_sequence
    cal = Path(__file__).resolve().parents[1] / "results" / "shift_calibration" / "20261213T230140Z_seed0"
    if not (cal / "magnitudes.csv").exists():
        pytest.skip("Phase 2 calibration run not present")
    cal_cfg = yaml.safe_load((cal / "config.yaml").read_text())
    mags = pd.read_csv(cal / "magnitudes.csv")
    st = {"name": "c8_u85", "capacity_max": 8, "target_max_util": 0.85}
    seq = controlled_sequence("Q-S3", "S3", "abilene", st, cal_cfg, mags, 5, "large", 0)
    names = [s["regime"] for s in seq.stages]
    assert len(set(names)) == 6
    m = measure_sequence(seq, 300, table_seed=0)
    assert np.allclose(m["M_from_base"], [s["M_calibration"] for s in seq.stages[1:]], atol=1e-12)
