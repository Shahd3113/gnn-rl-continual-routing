"""Write configs/extension/revision_inputs.json: every existing input file the revision package needs, with its
SHA256 (reads files only). The Kaggle ZIP bundles exactly these (scripts/make_kaggle_revision_zip.sh) and
scripts/verify_revision_inputs.py checks them before anything runs.

    python scripts/make_revision_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from make_replay_matched_manifest import needed as replay_matched_needed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/extension/revision_inputs.json"
CAL = "results/shift_calibration/20261213T230140Z_seed0"
RM = "results/analysis_replay_matched/20261221T074702Z_seed0"
CL = "results/analysis_cluster/20261222T230143Z_seed0"


def needed() -> list[str]:
    files = replay_matched_needed()          # Phase 3 sequences + runs, PR runs, Phase 2 policies, analysis_final
    files += [f"{CAL}/{f}" for f in ("config.yaml", "magnitudes.csv", "meta.json")]
    files += [str(p.relative_to(ROOT)) for d in (RM, CL) for p in sorted((ROOT / d).iterdir()) if p.is_file()]
    return sorted(set(files))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    files = needed()
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing[:5]} ... ({len(missing)})")
    man = {"about": "Existing inputs of the revision package (REVISION_PROTOCOL.md), bundled read-only. "
                    "Paths are relative to the project root.", "files": {f: sha256(ROOT / f) for f in files}}
    OUT.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(files)} files, "
          f"{sum((ROOT / f).stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
