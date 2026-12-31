"""End-to-end check of scripts/analyze_d1.py (freeze -> test) on synthetic event runs.

The numbers are synthetic and only exercise the code paths; nothing here is a result.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _module():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("analyze_d1", ROOT / "scripts" / "analyze_d1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _fake_run(d: Path, fams: list[str], seeds: list[int], rng: np.random.Generator, n_ev: int = 12) -> None:
    d.mkdir(parents=True)
    ev, fe, la = [], [], []
    for f in fams:
        for k in range(n_ev):
            eid = f"{f}_e{k:02d}"
            ev.append({"event_id": eid, "family": f, "kind": "controlled", "shift": "S1", "bin": "small", "order": -1})
            for h in (1, 3):
                pzs = float(np.clip(rng.normal(0.9, 0.1), 0.3, 1.02))
                g = max(0.0, 0.9 - pzs) * 0.5 + rng.normal(0, 0.003)
                fe.append({"family": f, "event_id": eid, "h": h, "b_zs_p_norm": pzs, "b_zs_delivery": pzs,
                           "d_M_cur": rng.random(), "r_cka": rng.random(), "g_cos": rng.normal(), "v_td": rng.random()})
                for s in seeds:
                    la.append({"family": f, "event_id": eid, "h": h, "action": "adapt", "seed": s,
                               "y_G": g + rng.normal(0, 0.002), "y_F": 0.0, "c": 20480})
    pd.DataFrame(ev).to_csv(d / "events.csv", index=False)
    pd.DataFrame(fe).to_csv(d / "features.csv", index=False)
    pd.DataFrame(la).to_csv(d / "labels.csv", index=False)


def test_freeze_then_test(tmp_path):
    m = _module()
    m.RESULTS_ROOT = tmp_path / "results"
    rng = np.random.default_rng(0)
    _fake_run(tmp_path / "design", ["a", "b", "c"], [0, 1, 2], rng, n_ev=30)
    _fake_run(tmp_path / "cal", [f"c{i}" for i in range(10)], [6, 7, 8], rng)
    _fake_run(tmp_path / "test", [f"t{i}" for i in range(8)], [6, 7, 8], rng)
    m.cmd_freeze(argparse.Namespace(cal=tmp_path / "cal", design=tmp_path / "design"))
    fz = next((tmp_path / "results" / "d1_freeze").iterdir())
    frozen = json.loads((fz / "frozen.json").read_text())
    assert np.isfinite(frozen["thresholds"]["topology|s_zero_shot|0.2"])
    assert (fz / "loto_h4_supporting.csv").exists()
    m.cmd_test(argparse.Namespace(test=tmp_path / "test", frozen=fz))
    out = next((tmp_path / "results" / "d1_test").iterdir())
    res = json.loads((out / "results.json").read_text())
    assert set(res["decisions"]) == {"H1_holds", "H4prime_holds", "H2_holds", "H3_holds_by_lam_c"}
    assert set(res["holm_primary"]) == {"H1_fail", "H4prime"}
    assert len(pd.read_csv(out / "per_topology.csv")["family"].unique()) == 8
