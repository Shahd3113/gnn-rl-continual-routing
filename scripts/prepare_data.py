"""Download, extract and process all datasets (proposal §5.1).

Usage:
    python scripts/prepare_data.py            # download + extract + process
    python scripts/prepare_data.py --no-download
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from few.data.download import SOURCES, ZOO_NETWORKS, download_all
from few.data.process import process_all

ROOT = Path(__file__).resolve().parents[1]


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a tar archive, refusing members that would escape ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest.resolve())) or m.issym() or m.islnk():
                raise RuntimeError(f"unsafe member {m.name} in {archive}")
        tf.extractall(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()
    raw, extracted = ROOT / "data/raw", ROOT / "data/extracted"
    if not args.no_download:
        recs = download_all(raw, ROOT / "data/manifests/raw_downloads.json", force=args.force)
        missing = [r for r in recs if not r["ok"]]
        if missing:
            print(f"{len(missing)} downloads failed; processing continues with what is available.")
    for src in SOURCES:
        p = raw / src.name / src.filename
        if p.suffix in (".tgz", ".gz") and p.exists():
            d = extracted / p.name.replace(".tar.gz", "").replace(".tgz", "")
            if not d.exists():
                print("extracting", p.name)
                safe_extract(p, d)
    summary = process_all(ROOT, ZOO_NETWORKS)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
