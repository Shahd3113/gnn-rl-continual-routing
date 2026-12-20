"""Write configs/extension/natural_pr_inputs.json: the existing files the natural-sequence PR extension
reads, with their SHA256, taken from the committed Phase 3 and Phase 2 runs.

The Kaggle notebook (and scripts/locate_natural_pr_inputs.py) checks the user's attached copies against
this list, so the 9 runs provably start from the same stage-0 policies, regimes and references as the
Phase 3 runs they are compared with. Run once from the repository root (reads files only):
    python scripts/make_natural_pr_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3_ID = "20261214T144744Z_seed0"
P2_ID = "20261213T232208Z_seed0"
P3 = ROOT / "results/continual" / P3_ID
P2 = ROOT / "results/single_regime" / P2_ID
NATURAL = {"Q-NAT-D": ["abilene", "geant"], "Q-NAT-T": ["as733s577"]}
SEEDS = [0, 1, 2]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    p3, p2, stage0 = {}, {}, {}
    for seq, fams in NATURAL.items():
        for fam in fams:
            for f in sorted((P3 / "sequences" / seq / fam).iterdir()):
                p3[f.relative_to(P3).as_posix()] = sha(f)
            for m in ("ft", "uniform", "dfr"):
                for s in SEEDS:
                    for f in ("A.csv", "summary.json"):
                        q = P3 / "runs" / seq / fam / m / f"seed{s}" / f
                        p3[q.relative_to(P3).as_posix()] = sha(q)
    for s in SEEDS:
        q = P3 / "pretrained/as733s577" / f"seed{s}" / "model.pt"
        p3[q.relative_to(P3).as_posix()] = stage0[f"as733s577/seed{s}"] = sha(q)
        for fam in ("abilene", "geant"):
            for f in ("model.pt", "summary.json"):
                q = P2 / fam / "sage_ppo_fdist" / f"seed{s}" / f
                p2[q.relative_to(P2).as_posix()] = sha(q)
            stage0[f"{fam}/seed{s}"] = p2[f"{fam}/sage_ppo_fdist/seed{s}/model.pt"]
    out = {
        "about": "Existing inputs of the natural-sequence PR extension (read-only). Paths are relative to the "
                 "Phase 3 run folder (phase3) and to the Phase 2 single-regime run folder (phase2).",
        "phase3_run_id": P3_ID, "phase2_run_id": P2_ID,
        "phase3": p3, "phase2": p2, "stage0_sha256": stage0,
        "phase3_informational": {"summary.csv": sha(P3 / "summary.csv")},
    }
    d = ROOT / "configs/extension"
    d.mkdir(parents=True, exist_ok=True)
    (d / "natural_pr_inputs.json").write_text(json.dumps(out, indent=1))
    print(f"{len(p3)} Phase 3 files, {len(p2)} Phase 2 files, {len(stage0)} stage-0 checkpoints -> "
          f"{d / 'natural_pr_inputs.json'}")


if __name__ == "__main__":
    main()
