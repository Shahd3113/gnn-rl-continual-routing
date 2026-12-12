"""Download raw datasets and record a manifest with checksums.

Every source is listed in ``SOURCES``. Downloads go to ``data/raw/<source>/``.
If a download fails (network blocked, host down), the function prints the exact
manual instructions instead of inventing data.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

USER_AGENT = "few-continual-graph-rl/0.1 (academic research; data download)"


@dataclass(frozen=True)
class Source:
    """One downloadable file."""

    name: str              # folder name under data/raw/
    url: str
    filename: str
    mirrors: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""


SNDLIB = "https://sndlib.put.poznan.pl/download/"  # SNDlib moved here from sndlib.zib.de
ZOO_PRIMARY = "http://www.topology-zoo.org/files/"
ZOO_MIRROR = "https://raw.githubusercontent.com/sk2/topologyzoo/master/sources/"  # repo of the Zoo author

# Topology Zoo networks named in proposal §5.1 (held-out topologies).
# DEVIATION: proposal §5.1 says "Cogent"; the Topology Zoo file is named "Cogentco".
ZOO_NETWORKS = ("Cogentco", "GtsCe", "Interoute", "UsCarrier")

SOURCES: tuple[Source, ...] = (
    Source("sndlib", SNDLIB + "sndlib-networks-native.tgz", "sndlib-networks-native.tgz",
           note="SNDlib network topologies (native ASCII format)."),
    Source("sndlib", SNDLIB + "directed-abilene-zhang-5min-over-6months-ALL-native.tgz",
           "directed-abilene-zhang-5min-over-6months-ALL-native.tgz",
           note="Abilene real traffic matrices, 5-min, 6 months (Zhang)."),
    Source("sndlib", SNDLIB + "directed-geant-uhlig-15min-over-4months-ALL-native.tgz",
           "directed-geant-uhlig-15min-over-4months-ALL-native.tgz",
           note="GEANT real traffic matrices, 15-min, 4 months (Uhlig)."),
    Source("sndlib", SNDLIB + "directed-germany50-DFN-aggregated-5min-over-1day-native.tgz",
           "directed-germany50-DFN-aggregated-5min-over-1day-native.tgz",
           note="Germany50 DFN traffic matrices, 5-min, 1 day."),
    Source("snap", "https://snap.stanford.edu/data/as-733.tar.gz", "as-733.tar.gz",
           note="AS-733: 733 daily AS-graph snapshots (Leskovec et al.)."),
) + tuple(
    Source("topologyzoo", ZOO_PRIMARY + f"{n}.graphml", f"{n}.graphml",
           mirrors=(ZOO_MIRROR + f"{n}.graphml",),
           note="Internet Topology Zoo GraphML.")
    for n in ZOO_NETWORKS
)


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, timeout: float = 120.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def download_all(raw_dir: Path, manifest_path: Path, only: set[str] | None = None,
                 force: bool = False) -> list[dict]:
    """Download every source (or only those in ``only``) and write a JSON manifest.

    Returns the manifest records. Failed downloads are recorded with ``ok=False``
    and manual instructions are printed.
    """
    records = []
    for src in SOURCES:
        if only and src.name not in only:
            continue
        dest_dir = raw_dir / src.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.filename
        used_url, err = None, ""
        if dest.exists() and not force:
            used_url = "cached"
        else:
            for url in (src.url, *src.mirrors):
                try:
                    _fetch(url, dest)
                    used_url = url
                    break
                except Exception as e:  # noqa: BLE001 - report every failure
                    err += f"{url}: {e!r}; "
                    time.sleep(1.0)
        ok = dest.exists()
        rec = {"source": src.name, "file": str(dest.relative_to(raw_dir.parent.parent)) if ok else str(dest),
               "url": src.url, "mirrors": list(src.mirrors), "downloaded_from": used_url,
               "bytes": dest.stat().st_size if ok else None, "sha256": sha256(dest) if ok else None,
               "ok": ok, "error": err if not ok else "", "note": src.note,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        records.append(rec)
        if ok:
            print(f"[ok]   {src.filename} ({rec['bytes']} bytes) from {used_url}")
        else:
            print(f"[FAIL] {src.filename}\n  Manual download: open {src.url}"
                  + (f" (or {', '.join(src.mirrors)})" if src.mirrors else "")
                  + f"\n  and save it as {dest}\n  Errors: {err}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2))
    return records
