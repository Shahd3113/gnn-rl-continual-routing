#!/usr/bin/env bash
# Build the single Kaggle project ZIP for the natural-sequence PR extension from the committed state (HEAD):
#   bash scripts/make_kaggle_natural_pr_zip.sh
# -> release/FEW_natural_pr_kaggle.zip and release/SHA256SUMS_kaggle
#
# Contents: the whole project (src, scripts, configs, tests, notebooks, docs, pyproject/requirements/lock, README,
# pre-registration and protocol documents) with the extension integrated, plus only these committed results:
#   results/analysis_final/20261220T210115Z_seed0      controlled 36-run PR analysis (frozen; read for comparison)
#   results/d1_freeze/20261220T060204Z_seed0           frozen D1 thresholds (kept unchanged, for completeness)
#   results/single_regime/20261213T232208Z_seed0/{abilene,geant}/sage_ppo_fdist/seed{0,1,2}/{model.pt,summary.json}
#                                                      Phase 2 stage-0 policies for Abilene/GEANT (12 small files,
#                                                      SHA256-checked; used only if they are not among the inputs)
# NOT included: the Phase 3 run results/continual/20261214T144744Z_seed0 (sequences, AS-733 stage-0 checkpoints,
# FT/replay/DFR runs). It is read from your existing Kaggle input. Other bulky results (Phase 4 event datasets,
# the 36 controlled PR runs, smoke outputs) are not needed for this extension and stay in FEW_project7_main.zip.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: tracked files are modified"; exit 1; }
name=few-continual-graph-rl
out=release; stage=$(mktemp -d); mkdir -p "$out"
git archive --format=tar --prefix="$name/" HEAD | tar -x -C "$stage"
keep=(results/analysis_final/20261220T210115Z_seed0 results/d1_freeze/20261220T060204Z_seed0)
p2=results/single_regime/20261213T232208Z_seed0
mkdir -p "$stage/keep"
for k in "${keep[@]}"; do mkdir -p "$stage/keep/$(dirname "$k")"; mv "$stage/$name/$k" "$stage/keep/$k"; done
for fam in abilene geant; do for s in 0 1 2; do for f in model.pt summary.json; do
  rel=$p2/$fam/sage_ppo_fdist/seed$s/$f; mkdir -p "$stage/keep/$(dirname "$rel")"; cp "$stage/$name/$rel" "$stage/keep/$rel"
done; done; done
rm -rf "$stage/$name/results"; mv "$stage/keep/results" "$stage/$name/results"
git rev-parse HEAD > "$stage/$name/RELEASE_COMMIT"
# guard: the Phase 3 run must not be in the ZIP
[ ! -e "$stage/$name/results/continual" ] || { echo "Phase 3 outputs found in stage"; exit 1; }
rm -f "$out/FEW_natural_pr_kaggle.zip"
(cd "$stage" && zip -qrX "$OLDPWD/$out/FEW_natural_pr_kaggle.zip" "$name")
rm -rf "$stage"
(cd "$out" && sha256sum FEW_natural_pr_kaggle.zip > SHA256SUMS_kaggle && ls -l FEW_natural_pr_kaggle.zip && cat SHA256SUMS_kaggle)
echo "files: $(unzip -Z1 "$out/FEW_natural_pr_kaggle.zip" | grep -vc '/$')  built from commit $(git rev-parse HEAD)"
