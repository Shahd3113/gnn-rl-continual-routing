"""Check the bundled inputs of the compute-matched replay extension against
configs/extension/replay_matched_inputs.json (reads files only).

Exit codes: 0 all present and identical; 2 a file is missing; 3 a SHA256 differs.

    python scripts/verify_replay_matched_inputs.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/extension/replay_matched_inputs.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    man = json.loads(MANIFEST.read_text())
    missing, bad = [], []
    for rel, want in man["files"].items():
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel)
        elif sha256(p) != want:
            bad.append(rel)
    n = len(man["files"])
    if missing:
        print(f"MISSING {len(missing)} of {n} input files, e.g.:\n  " + "\n  ".join(missing[:10]))
        return 2
    if bad:
        print(f"SHA256 MISMATCH in {len(bad)} of {n} input files, e.g.:\n  " + "\n  ".join(bad[:10]))
        return 3
    print(f"OK: all {n} input files present, SHA256 identical to the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
