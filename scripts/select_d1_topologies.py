"""D1 step P3: select the calibration and test topologies (proposal v4 addendum §3.1).

Rule, fixed before any data on these networks exists:
* source: Internet Topology Zoo GraphML (all files of the archive's ``sources/`` folder);
* cleaning: the existing Zoo loader (largest connected component, multi-edges collapsed,
  self-loops removed);
* eligibility: 20 <= nodes <= 80 and edges >= 1.1 x nodes after cleaning;
* exclusions: Abilene and GÉANT (every Zoo version), Cogentco, GtsCe, Interoute, UsCarrier;
* draw: sort eligible names alphabetically, permute with ``numpy.random.default_rng(20261219)``,
  take the first 18 (first 10 drawn -> calibration, last 8 -> test). With fewer than 18
  eligible, use all, split 55/45; with fewer than 13, stop.

# DEVIATION (clarification of §3.1): the Zoo holds several dated versions of some networks
# (e.g. ``Garr199901`` ... ``Garr201201``). Versions of one network are not independent
# topologies, so only the latest version of each network is eligible. A version is a name whose
# trailing digits (4 or more) are a date; the network name is the part before them.

Usage::

    python scripts/select_d1_topologies.py --zoo-dir <folder with *.graphml>

Writes ``configs/d1/topologies.json`` (the selection with per-network statistics and the full
eligibility table) and copies nothing: the raw files are fetched by ``scripts/prepare_d1_data.py``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from few.data.topology import load_zoo_topology  # noqa: E402

SEED = 20261219
N_DRAW, N_CAL = 18, 10
MIN_N, MAX_N, MIN_EDGE_RATIO = 20, 80, 1.1
EXCLUDE_NETWORKS = {"abilene", "geant", "cogentco", "gtsce", "interoute", "uscarrier"}
_VERSION = re.compile(r"^(.*?)(\d{4,})$")


def network_and_version(name: str) -> tuple[str, tuple[int, int]]:
    """``Garr201201`` -> (``garr``, (2012, 1)); ``Arpanet19706`` -> (``arpanet``, (1970, 6));
    ``Cogentco`` -> (``cogentco``, (-1, -1)). The version is (year, month-or-rest)."""
    m = _VERSION.match(name)
    if m and m.group(1):
        d = m.group(2)
        return m.group(1).lower(), (int(d[:4]), int(d[4:] or 0))
    return name.lower(), (-1, -1)


def eligibility_table(zoo_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(zoo_dir.glob("*.graphml")):
        net, ver = network_and_version(p.stem)
        try:
            t = load_zoo_topology(p, p.stem.lower())
            n, m = t.n, t.m
            err = None
        except Exception as e:  # unreadable file: recorded, never eligible
            n = m = 0
            err = f"{type(e).__name__}: {e}"
        rows.append({"file": p.name, "name": p.stem, "network": net, "version": ver, "nodes": n, "edges": m,
                     "error": err})
    latest = {}
    for r in rows:
        if r["error"] is None and (r["network"] not in latest or tuple(r["version"]) > tuple(latest[r["network"]]["version"])):
            latest[r["network"]] = r
    for r in rows:
        reasons = []
        if r["error"] is not None:
            reasons.append("unreadable")
        if r["network"] in EXCLUDE_NETWORKS:
            reasons.append("excluded network")
        if latest.get(r["network"]) is not r:
            reasons.append("older version")
        if not MIN_N <= r["nodes"] <= MAX_N:
            reasons.append("node count")
        if r["edges"] < MIN_EDGE_RATIO * r["nodes"]:
            reasons.append("edge ratio")
        r["eligible"] = not reasons
        r["reasons"] = ";".join(reasons)
    return rows


def draw(eligible: list[str]) -> dict:
    names = sorted(eligible)
    if len(names) < 13:
        raise SystemExit(f"only {len(names)} eligible topologies (< 13): stop and report (addendum §3.1)")
    order = [names[i] for i in np.random.default_rng(SEED).permutation(len(names))]
    if len(names) >= N_DRAW:
        picked = order[:N_DRAW]
        cal, test = picked[:N_CAL], picked[N_CAL:]
    else:
        k = int(round(0.55 * len(names)))
        cal, test = order[:k], order[k:]
    return {"calibration": cal, "test": test, "draw_order": order}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zoo-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "d1" / "topologies.json")
    args = ap.parse_args()
    rows = eligibility_table(args.zoo_dir)
    elig = [r["name"] for r in rows if r["eligible"]]
    sel = draw(elig)
    stats = {r["name"]: {"nodes": r["nodes"], "edges": r["edges"]} for r in rows}
    out = {"rule": "proposal v4 addendum §3.1 (+ latest-version clarification)", "seed": SEED,
           "n_files": len(rows), "n_eligible": len(elig),
           "calibration": [{"name": n, **stats[n]} for n in sel["calibration"]],
           "test": [{"name": n, **stats[n]} for n in sel["test"]],
           "draw_order": sel["draw_order"], "table": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"{len(rows)} files, {len(elig)} eligible")
    for k in ("calibration", "test"):
        print(k, [(d["name"], d["nodes"], d["edges"]) for d in out[k]])
    print("written:", args.out)


if __name__ == "__main__":
    main()
