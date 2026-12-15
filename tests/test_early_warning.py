"""Phase 4 (FEW) unit tests on synthetic inputs: events, labels, reliability, features, predictor."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from few.early_warning import predictor as P
from few.early_warning.actions import labels_from_scores
from few.early_warning.events import select_events
from few.early_warning.features import representation_features
from few.early_warning.reliability import h4_threshold, spearman_brown, split_reliability


# ------------------------------------------------------------------ events
def _mags() -> pd.DataFrame:
    rows = []
    for t in ("S1", "S2", "S3"):
        for b in ("small", "medium", "large"):
            for g in ("genA", "genB"):
                for r in range(3):
                    rows.append({"kind": "controlled", "family": "fam", "setting": "c8", "shift": t, "bin": b,
                                 "generator": g, "new": f"{t}_{b}_{g}_{r}", "M": 0.1, "params": "{}",
                                 "magnitude_param": r})
    for w in range(10):
        rows.append({"kind": "natural_tm", "family": "fam", "setting": "c8", "shift": "S3", "bin": "small",
                     "generator": "tm", "new": f"nat{w}", "M": 0.01, "window_new": w, "magnitude_param": w,
                     "params": None if w == 3 else "{}"})
    return pd.DataFrame(rows)


def test_select_events_deterministic_distinct_and_balanced():
    a = select_events(_mags(), "fam", "c8", per_type_bin=2, natural=2, target_events=None, seed=0)
    b = select_events(_mags(), "fam", "c8", per_type_bin=2, natural=2, target_events=None, seed=0)
    assert [e.regime for e in a] == [e.regime for e in b]
    ctrl = [e for e in a if e.kind == "controlled"]
    assert len(ctrl) == 18 and len({e.regime for e in ctrl}) == 18
    for t in ("S1", "S2", "S3"):        # one per generator when per_type_bin = 2
        for bn in ("small", "medium", "large"):
            gens = [e.row["generator"] for e in ctrl if e.shift == t and e.bin == bn]
            assert sorted(gens) == ["genA", "genB"]
    nat = [e for e in a if e.kind == "natural_tm"]
    assert len(nat) == 2 and "nat3" not in {e.regime for e in nat}
    assert len({e.event_id for e in a}) == len(a)


def test_select_events_target_fills_with_natural():
    ev = select_events(_mags(), "fam", "c8", per_type_bin=1, natural=0, target_events=15, seed=1)
    assert sum(e.kind == "natural_tm" for e in ev) == 15 - 9


# ------------------------------------------------------------------ labels
def test_labels_from_scores():
    before = {0: 0.9, 1: 0.8, 2: 0.5}
    after = {0: 0.85, 1: 0.8, 2: 0.7}
    lab = labels_from_scores(before, after, h=2)
    assert lab["y_G"] == pytest.approx(0.2)
    assert lab["y_F"] == pytest.approx(0.025)
    assert lab["p_old1_after"] == 0.8


# ------------------------------------------------------------------ reliability
def test_spearman_brown_and_threshold():
    assert spearman_brown(0.5) == pytest.approx(2 / 3)
    assert h4_threshold(1.0) == pytest.approx(0.6)
    assert h4_threshold(0.25) == pytest.approx(0.375)
    assert h4_threshold(-0.2) == 0.0
    assert np.isnan(h4_threshold(float("nan")))


def test_split_reliability_recovers_signal():
    rng = np.random.default_rng(0)
    rows = []
    for e in range(40):
        mu = rng.normal()
        for s in range(6):
            rows.append({"family": "f", "event_id": f"e{e}", "h": 1, "seed": s, "y": mu + 0.1 * rng.normal()})
    r = split_reliability(pd.DataFrame(rows), [0, 1, 2], [3, 4, 5], "y", n_boot=200)
    assert r["rho_rel"] > 0.9 and not r["stop_rule_triggered"]
    rows = [dict(x, y=rng.normal()) for x in rows]   # pure noise
    r = split_reliability(pd.DataFrame(rows), [0, 1, 2], [3, 4, 5], "y", n_boot=200)
    assert r["stop_rule_triggered"]


# ------------------------------------------------------------------ representation features
def test_representation_features_identity_vs_shift():
    rng = np.random.default_rng(0)
    old = rng.normal(size=(400, 8))
    same = representation_features(old, rng.normal(size=(400, 8)))
    shifted = representation_features(old, rng.normal(size=(400, 8)) * 3 + 2)
    assert same["r_cov_alignment"] > 0.9
    assert same["r_mahalanobis_ratio"] == pytest.approx(1.0, abs=0.15)
    assert shifted["r_mahalanobis_ratio"] > 2 and shifted["r_mean_shift"] > same["r_mean_shift"]


# ------------------------------------------------------------------ predictor
def _synthetic(n_per_fam: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    ev, feat, lab = [], [], []
    for f in ("a", "b", "c"):
        for i in range(n_per_fam):
            eid = f"{f}_e{i:02d}"
            nat = i >= n_per_fam - 6
            ev.append({"event_id": eid, "family": f, "kind": "natural_tm" if nat else "controlled",
                       "shift": "S3" if nat else ("S1", "S2", "S3")[i % 3], "bin": "small",
                       "order": i - (n_per_fam - 6) if nat else -1})
            for h in (1, 3):
                x = rng.normal(size=4)
                feat.append({"family": f, "event_id": eid, "h": h, "d_M_cur": x[0], "d_x": x[1],
                             "b_zs_p_norm": x[2], "g_pg_cos": x[3], "r_cov_alignment": rng.normal(),
                             "v_td_new": rng.normal(), "p_kl": rng.normal(), "drift_r0": 0.1})
                for a, cost in (("adapt", 100), ("retrain", 500)):
                    for s in range(3):
                        lab.append({"family": f, "event_id": eid, "h": h, "action": a, "seed": s,
                                    "y_G": x[0] + 0.5 * x[3] + 0.05 * rng.normal(),
                                    "y_F": 0.3 * x[1] + 0.05 * rng.normal(), "c": cost})
    return pd.DataFrame(ev), pd.DataFrame(feat), pd.DataFrame(lab)


def test_build_dataset_and_feature_sets():
    ev, feat, lab = _synthetic()
    df = P.build_dataset(ev, feat, lab, "adapt")
    assert len(df) == 3 * 24 * 2 and (df["n_seeds"] == 3).all()
    assert set(df["shift_type"]) == {"S1", "S2", "S3", "natural"}
    sets = P.feature_sets(df)
    assert "p_kl" in sets["few_probe"] and "p_kl" not in sets["few_zero_update"]
    assert not any(c.startswith("drift_") for c in sets["few_probe"])
    assert sets["M_only"] == ["d_M_cur", "h"]


def test_protocol_folds_disjoint_and_leakage_free():
    ev, feat, lab = _synthetic()
    df = P.build_dataset(ev, feat, lab, "adapt")
    for proto in ("loto", "lotype", "temporal", "history"):
        folds = P.protocol_folds(df, proto)
        assert folds
        for fo in folds:
            assert not set(fo.train) & set(fo.test)
    loto = P.protocol_folds(df, "loto")
    assert len(loto) == 3
    for fo in loto:
        assert df.loc[fo.test, "family"].nunique() == 1
        assert fo.name not in set(df.loc[fo.train, "family"])
    (tmp,) = P.protocol_folds(df, "temporal")
    test = df.loc[tmp.test]
    assert P.is_natural(test).all() and (test["order"] >= 3).all()
    (hist,) = P.protocol_folds(df, "history")
    assert (df.loc[hist.train, "h"] == 1).all() and (df.loc[hist.test, "h"] > 1).all()


@pytest.mark.parametrize("model", ["ridge", "lgbm"])
def test_predictor_finds_signal_and_beats_mean(model):
    ev, feat, lab = _synthetic()
    df = P.build_dataset(ev, feat, lab, "adapt")
    sets = P.feature_sets(df)
    sets["mean"] = ["h"]
    sc, oofs = P.run_e5(df, "y_G", ["loto"], [model], sets, n_boot=50, log=lambda *_: None)
    few = sc[(sc.feature_set == "few_zero_update")].iloc[0]
    assert few["spearman"] > 0.7
    mean = sc[sc.feature_set == "mean"].iloc[0]
    assert not np.isfinite(mean["spearman"]) or mean["spearman"] < few["spearman"]
    assert 0 <= few["coverage_90"] <= 1
    cmp = P.paired_bootstrap(oofs[("loto", "few_zero_update", model)], oofs[("loto", "descriptors", model)],
                             n_boot=50)
    assert cmp["diff"] > 0


def test_oof_is_deterministic():
    ev, feat, lab = _synthetic()
    df = P.build_dataset(ev, feat, lab, "adapt")
    cols = P.feature_sets(df)["few_zero_update"]
    folds = P.protocol_folds(df, "loto")
    a = P.oof_predict(df, cols, "y_G", "lgbm", folds, seed=0)
    b = P.oof_predict(df, cols, "y_G", "lgbm", folds, seed=0)
    pd.testing.assert_frame_equal(a, b)


def test_action_choice_oracle_and_keep():
    t = pd.DataFrame([
        {"family": "a", "event_id": "e0", "h": 1, "action": "adapt", "y_G": 0.2, "y_F": 0.0, "c": 1,
         "pred_G": 0.2, "pred_F": 0.0},
        {"family": "a", "event_id": "e0", "h": 1, "action": "retrain", "y_G": 0.3, "y_F": 0.0, "c": 5,
         "pred_G": 0.1, "pred_F": 0.0},
        {"family": "a", "event_id": "e1", "h": 1, "action": "adapt", "y_G": -0.1, "y_F": 0.1, "c": 1,
         "pred_G": 0.1, "pred_F": 0.0},
        {"family": "a", "event_id": "e1", "h": 1, "action": "retrain", "y_G": -0.1, "y_F": 0.1, "c": 5,
         "pred_G": -0.1, "pred_F": 0.0}])
    r = P.action_choice(t, lam_F=1.0, lam_c=0.0, c_ref=5)       # e0: retrain best, adapt picked; e1: keep best
    assert r["accuracy"] == 0.0 and r["regret"] == pytest.approx((0.1 + 0.2) / 2)
    perfect = t.assign(pred_G=t.y_G, pred_F=t.y_F)
    assert P.action_choice(perfect, 1.0, 0.0, 5)["accuracy"] == 1.0
    # a large cost weight makes keep the oracle choice everywhere
    assert P.action_choice(perfect, 1.0, 10.0, 5)["accuracy"] == 1.0
