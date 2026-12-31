"""D1 step P3: download and process the selected Topology Zoo networks (addendum §3.1).

Reads ``configs/d1/topologies.json`` (from ``scripts/select_d1_topologies.py``), downloads each
GraphML file to ``data/raw/topologyzoo/`` (Topology Zoo site first, the Zoo author's GitHub archive
as mirror; failures print manual instructions), writes ``data/manifests/d1_topologyzoo.json`` with
SHA-256 checksums, and processes each file with the existing Zoo loader into
``data/processed/topologies/<name>.json`` (lower-case name). Nothing is invented: a missing file
stops the script.

Usage::

    python scripts/prepare_d1_data.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from few.data.download import ZOO_MIRROR, ZOO_PRIMARY, _fetch, sha256  # noqa: E402
from few.data.topology import load_zoo_topology  # noqa: E402


N_SPARES = 2


def spare_names(sel: dict, k: int = N_SPARES) -> list[str]:
    """Eligible networks drawn after the 18 (draw order 19, 20, ...): used only for the smoke and
    timing runs, so the pipeline is tested without producing data on calibration or test networks."""
    used = {d["name"] for d in sel["calibration"] + sel["test"]}
    return [n for n in sel["draw_order"] if n not in used][:k]


def selected_names(sel_path: Path) -> list[str]:
    sel = json.loads(sel_path.read_text())
    return [d["name"] for d in sel["calibration"] + sel["test"]] + spare_names(sel)


def main() -> None:
    sel_path = ROOT / "configs" / "d1" / "topologies.json"
    raw = ROOT / "data" / "raw" / "topologyzoo"
    proc = ROOT / "data" / "processed" / "topologies"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    sel = json.loads(sel_path.read_text())
    stats = {r["name"]: r for r in sel["table"]}
    records, missing = [], []
    for name in selected_names(sel_path):
        dest = raw / f"{name}.graphml"
        used, err = ("cached" if dest.exists() else None), ""
        if used is None:
            for url in (ZOO_PRIMARY + dest.name, ZOO_MIRROR + dest.name):
                try:
                    _fetch(url, dest)
                    used = url
                    break
                except Exception as e:  # noqa: BLE001 - report every failure
                    err += f"{url}: {e!r}; "
                    time.sleep(1.0)
        if not dest.exists():
            missing.append(name)
            print(f"[FAIL] {dest.name}\n  Manual download: {ZOO_PRIMARY + dest.name} (or {ZOO_MIRROR + dest.name})"
                  f"\n  save as {dest}\n  Errors: {err}")
            continue
        t = load_zoo_topology(dest, name.lower())
        if (t.n, t.m) != (stats[name]["nodes"], stats[name]["edges"]):
            raise RuntimeError(f"{name}: processed size {(t.n, t.m)} differs from the selection table "
                               f"{(stats[name]['nodes'], stats[name]['edges'])}")
        t.save(proc / f"{name.lower()}.json")
        records.append({"name": name, "file": str(dest.relative_to(ROOT)), "downloaded_from": used,
                        "sha256": sha256(dest), "bytes": dest.stat().st_size, "nodes": t.n, "edges": t.m,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"[ok]   {name}: {t.n} nodes, {t.m} edges ({used})")
    man = ROOT / "data" / "manifests" / "d1_topologyzoo.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(records, indent=1))
    if missing:
        raise SystemExit(f"missing files: {missing} (see manual instructions above)")
    print(f"{len(records)} topologies processed; manifest {man.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
