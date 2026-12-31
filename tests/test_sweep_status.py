"""``scripts/sweep_status.py`` marks exactly the jobs without a summary.json as pending."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("sweep_status", ROOT / "scripts" / "sweep_status.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_status_counts_finished_and_pending(tmp_path: Path) -> None:
    cfg = {"seeds": [0, 1], "methods": ["ft", "dfr"],
           "sequences": [{"name": "Q-S1", "families": ["abilene", "geant"]}]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    done = [("abilene", "ft", 0), ("geant", "dfr", 1)]
    for fam, m, s in done:
        d = tmp_path / "runs" / "Q-S1" / fam / m / f"seed{s}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"row": {"acc_final": 0.9, "forgetting_mean": 0.01}}))
    df = _load().sweep_status(tmp_path)
    assert len(df) == 8
    assert int(df["done"].sum()) == 2
    got = {(r.family, r.method, r.seed) for r in df[df["done"]].itertuples()}
    assert got == set(done)
