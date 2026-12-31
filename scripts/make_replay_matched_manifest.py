"""Write configs/extension/replay_matched_inputs.json: every existing input file that the compute-matched replay
extension (protocol docs/research/EXTENSION_REPLAY_MATCHED_PROTOCOL.md) needs, with its SHA256.

The Kaggle package bundles exactly these files (scripts/make_kaggle_replay_matched_zip.sh), and
scripts/verify_replay_matched_inputs.py checks them before anything runs. Reads files only.

    python scripts/make_replay_matched_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/extension/replay_matched_inputs.json"
P3 = "results/continual/20261214T144744Z_seed0"          # Phase 3: sequences, FT/uniform/DFR runs
PR = "results/continual/20261220T185718Z_seed0_pr"       # controlled PR runs (36)
P2 = "results/single_regime/20261213T232208Z_seed0"      # Phase 2 stage-0 policies, seeds 0-2
AF = "results/analysis_final/20261220T210115Z_seed0"     # pre-registered analysis (reference check only)
SEQS = ["Q-S1", "Q-S2", "Q-S3", "Q-MIX"]
FAMS = ["abilene", "geant", "germany50"]
SEEDS = [0, 1, 2]


def needed() -> list[str]:
    files = [f"{P3}/{f}" for f in ("config.yaml", "meta.json", "summary.csv")]
    files += [f"{PR}/{f}" for f in ("config.yaml", "meta.json", "summary.csv")]
    for s in SEQS:
        for fam in FAMS:
            d = ROOT / P3 / "sequences" / s / fam
            files += [str(p.relative_to(ROOT)) for p in sorted(d.iterdir()) if p.is_file()]
            for seed in SEEDS:
                for m in ("ft", "uniform", "dfr"):
                    files += [f"{P3}/runs/{s}/{fam}/{m}/seed{seed}/{f}" for f in ("summary.json", "A.csv")]
                files += [f"{PR}/runs/{s}/{fam}/pr/seed{seed}/{f}" for f in ("summary.json", "A.csv")]
    for fam in FAMS:
        for seed in SEEDS:
            files += [f"{P2}/{fam}/sage_ppo_fdist/seed{seed}/{f}" for f in ("model.pt", "summary.json")]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / AF).iterdir()) if p.is_file()]
    return files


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
    man = {"about": "Existing inputs of the compute-matched replay extension, bundled read-only in the Kaggle package. "
                    "Paths are relative to the project root.",
           "phase3_run": P3, "pr_run": PR, "phase2_run": P2, "analysis_final": AF,
           "files": {f: sha256(ROOT / f) for f in files}}
    OUT.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(files)} files, "
          f"{sum((ROOT / f).stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
