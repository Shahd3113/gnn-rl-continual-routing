#!/usr/bin/env bash
# Build the self-contained Kaggle ZIP for the compute-matched replay extension from the committed state (HEAD):
#   bash scripts/make_kaggle_replay_matched_zip.sh
# -> release/FEW_replay_matched_kaggle.zip and release/SHA256SUMS_replay_matched
#
# Contents:
#   * the whole project (src, scripts, configs, tests, notebooks, docs, pyproject/requirements/lock, README,
#     protocol), from git;
#   * of results/, ONLY the files listed in configs/extension/replay_matched_inputs.json:
#     Phase 3 sequences + FT/uniform/DFR per-run files, PR per-run files, Phase 2 stage-0 policies, analysis_final.
# The bundled inputs are SHA256-checked against the manifest before the ZIP is written.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: tracked files are modified"; exit 1; }
name=few-continual-graph-rl
out=release; stage=$(mktemp -d); mkdir -p "$out"
git archive --format=tar --prefix="$name/" HEAD | tar -x -C "$stage"
mkdir -p "$stage/keep"
python3 - "$stage/$name" "$stage/keep" <<'PY'
import json, shutil, sys
from pathlib import Path
src, keep = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((src / "configs/extension/replay_matched_inputs.json").read_text())
for rel in man["files"]:
    t = keep / rel
    t.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / rel, t)          # fails if a listed file is not committed
print(f"kept {len(man['files'])} input files")
PY
rm -rf "$stage/$name/results"; mv "$stage/keep/results" "$stage/$name/results"
git rev-parse HEAD > "$stage/$name/RELEASE_COMMIT"
(cd "$stage/$name" && python3 scripts/verify_replay_matched_inputs.py)
[ ! -e "$stage/$name/data/processed" ] || { echo "unexpected data/processed in stage"; exit 1; }
rm -f "$out/FEW_replay_matched_kaggle.zip"
(cd "$stage" && zip -qrX "$OLDPWD/$out/FEW_replay_matched_kaggle.zip" "$name")
rm -rf "$stage"
(cd "$out" && sha256sum FEW_replay_matched_kaggle.zip > SHA256SUMS_replay_matched && ls -l FEW_replay_matched_kaggle.zip \
  && cat SHA256SUMS_replay_matched)
echo "files: $(unzip -Z1 "$out/FEW_replay_matched_kaggle.zip" | grep -vc '/$')  built from commit $(git rev-parse HEAD)"
