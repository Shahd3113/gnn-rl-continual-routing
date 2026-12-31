"""Find and verify the existing inputs of the natural-sequence PR extension (reads them, never changes them).

Needed:
* the Phase 3 run folder (results/continual/20261214T144744Z_seed0): saved natural sequences, the AS-733
  stage-0 checkpoints, and the FT/uniform/DFR baseline runs;
* the Phase 2 single-regime run folder (results/single_regime/20261213T232208Z_seed0): Abilene/GEANT
  stage-0 checkpoints. If it is not found among the inputs, the byte-identical copy bundled in this
  project is used (checked against the same SHA256).

Search: every folder under --search (following links) and every .zip file there. A folder is used in place
(read-only). From a .zip only the needed members are extracted, into --stage-dir (outside the output folder).
Each needed file is checked against configs/extension/natural_pr_inputs.json:
* a missing file stops with exit code 2;
* a different SHA256 stops with exit code 3 (unless --allow-hash-mismatch, which is not recommended: the
  new runs would then not be provably paired with the Phase 3 runs they are compared with).

Usage:
    python scripts/locate_natural_pr_inputs.py --search /kaggle/input --out inputs_located.json
    python scripts/locate_natural_pr_inputs.py --phase3 <folder> [--phase2 <folder>] --out inputs_located.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/extension/natural_pr_inputs.json"
P3_MARK = "sequences/Q-NAT-T/as733s577/sequence.json"
P2_MARK = "abilene/sage_ppo_fdist/seed0/model.pt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def walk(root: Path):
    for d, dirs, files in os.walk(root, followlinks=True):
        dirs.sort()
        yield Path(d), files


def folder_candidates(search: Path, mark: str) -> list[Path]:
    """Folders F such that F/<mark> exists."""
    parts = mark.split("/")
    out = []
    for d, files in walk(search):
        if parts[-1] in files and d.parts[-(len(parts) - 1):] == tuple(parts[:-1]):
            out.append(d.parents[len(parts) - 2])
    return out


def zip_candidates(search: Path, mark: str) -> list[tuple[Path, str]]:
    out = []
    for d, files in walk(search):
        for f in files:
            if f.lower().endswith(".zip"):
                try:
                    names = zipfile.ZipFile(d / f).namelist()
                except zipfile.BadZipFile:
                    continue
                out += [(d / f, n[: -len(mark)]) for n in names if n.endswith(mark)]
    return out


def extract(zpath: Path, prefix: str, rels: list[str], dest: Path) -> Path:
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for r in rels:
            if prefix + r in names:
                t = dest / r
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(z.read(prefix + r))
    return dest


def check(folder: Path, expected: dict) -> tuple[list[str], list[str]]:
    missing, mismatch = [], []
    for rel, want in expected.items():
        p = folder / rel
        if not p.is_file():
            missing.append(rel)
        elif sha(p) != want:
            mismatch.append(rel)
    return missing, mismatch


def pick(kind: str, explicit: str | None, search: Path, mark: str, expected: dict, stage: Path, required_extra) -> \
        tuple[Path | None, str, list[str], list[str]]:
    """Best candidate: explicit folder, else folders, else zips; the first one with no missing/mismatched file
    wins, else the one with the fewest problems (reported)."""
    cands: list[tuple[Path, str]] = []
    if explicit:
        cands.append((Path(explicit), "explicit"))
    else:
        cands += [(c, "folder") for c in folder_candidates(search, mark) if required_extra(c)]
        for i, (z, pre) in enumerate(zip_candidates(search, mark)):
            cands.append((extract(z, pre, list(expected), stage / f"{kind}_{i}"), f"zip:{z}"))
    best = None
    for c, src in cands:
        miss, mism = check(c, expected)
        if not miss and not mism:
            return c, src, [], []
        if best is None or len(miss) + len(mism) < len(best[2]) + len(best[3]):
            best = (c, src, miss, mism)
    return best if best else (None, "not found", list(expected), [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", default="/kaggle/input")
    ap.add_argument("--phase3", default=None, help="Phase 3 run folder (skips the search)")
    ap.add_argument("--phase2", default=None, help="Phase 2 single-regime run folder (skips the search)")
    ap.add_argument("--stage-dir", default="/tmp/few_natural_pr_inputs", help="where zip members are extracted")
    ap.add_argument("--allow-hash-mismatch", action="store_true")
    ap.add_argument("--out", default=None, help="write the located paths and checks as JSON")
    args = ap.parse_args()
    man = json.loads(MANIFEST.read_text())
    search, stage = Path(args.search), Path(args.stage_dir)

    p3, p3_src, p3_miss, p3_mism = pick(
        "phase3", args.phase3, search, P3_MARK, man["phase3"], stage,
        lambda c: (c / "pretrained/as733s577").is_dir() and (c / "runs/Q-NAT-T").is_dir())
    p2, p2_src, p2_miss, p2_mism = pick(
        "phase2", args.phase2, search, P2_MARK, man["phase2"], stage, lambda c: (c / "geant").is_dir())
    bundled = ROOT / "results/single_regime" / man["phase2_run_id"]
    if p2 is None or p2_miss or p2_mism:
        if args.phase2:
            pass                                # an explicit folder is never silently replaced
        else:
            bm, bx = check(bundled, man["phase2"])
            if not bm and not bx:
                note = f" (inputs: {p2_src}, {len(p2_miss)} missing, {len(p2_mism)} different)" if p2 else ""
                p2, p2_src, p2_miss, p2_mism = bundled, "bundled copy in this project" + note, [], []

    rep = {"phase3_dir": str(p3) if p3 else None, "phase3_source": p3_src,
           "phase3_missing": p3_miss, "phase3_sha256_mismatch": p3_mism, "phase3_files_checked": len(man["phase3"]),
           "phase2_dir": str(p2) if p2 else None, "phase2_source": p2_src,
           "phase2_missing": p2_miss, "phase2_sha256_mismatch": p2_mism, "phase2_files_checked": len(man["phase2"])}
    if p3 and (p3 / "summary.csv").is_file():
        rep["phase3_summary_csv_identical"] = sha(p3 / "summary.csv") == man["phase3_informational"]["summary.csv"]
    print(json.dumps(rep, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1))
    if p3 is None or p3_miss or p2 is None or p2_miss:
        print("\nSTOP: required existing files are missing (listed above). Attach the Phase 3 output that contains "
              f"results/continual/{man['phase3_run_id']} (sequences/, pretrained/, runs/).", file=sys.stderr)
        sys.exit(2)
    if (p3_mism or p2_mism) and not args.allow_hash_mismatch:
        print("\nSTOP: some existing files differ from the Phase 3 / Phase 2 files these results were "
              "computed from (SHA256 listed above). The new runs would not be provably paired.", file=sys.stderr)
        sys.exit(3)
    print(f"\nOK: {len(man['phase3'])} Phase 3 files and {len(man['phase2'])} Phase 2 files present, SHA256 "
          f"{'identical' if not (p3_mism or p2_mism) else 'NOT identical (allowed by flag)'}.")


if __name__ == "__main__":
    main()
