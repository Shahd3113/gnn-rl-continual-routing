#!/usr/bin/env bash
# Build the submission packages from the committed state (HEAD) into ./release/.
#   bash scripts/make_release.sh
# Packages:
#   FEW_project7_main.zip            code, configs, tests, notebooks, docs, experimental results + checkpoints
#                                    (smoke / timing outputs removed: they are not experimental results)
#   FEW_project7_processed_data.zip  optional: data/processed + manifests, for running without internet
#   FEW_project7_smoke_reference.zip optional: committed smoke outputs, only for the bit-identity check
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: tracked files are modified"; exit 1; }
out=release; rm -rf "$out"; mkdir -p "$out/stage"
name=few-continual-graph-rl
git archive --format=tar --prefix="$name/" HEAD | tar -x -C "$out/stage"
commit=$(git rev-parse HEAD)
echo "$commit" > "$out/stage/$name/RELEASE_COMMIT"

# split off smoke/timing outputs
mkdir -p "$out/smoke/$name/results"
find "$out/stage/$name/results" -mindepth 2 -maxdepth 2 -type d \( -name '*_smoke' -o -name '*_timing' \) | while read -r d; do
  rel=${d#"$out/stage/$name/results/"}; mkdir -p "$out/smoke/$name/results/$(dirname "$rel")"; mv "$d" "$out/smoke/$name/results/$rel"
done

(cd "$out/stage" && zip -qrX "../FEW_project7_main.zip" "$name")
(cd "$out/smoke" && zip -qrX "../FEW_project7_smoke_reference.zip" "$name")
if [ -d data/processed ]; then
  mkdir -p "$out/data/$name/data"; cp -r data/processed "$out/data/$name/data/"; cp -r data/manifests "$out/data/$name/data/"
  (cd "$out/data" && zip -qrX "../FEW_project7_processed_data.zip" "$name")
fi
rm -rf "$out/stage" "$out/smoke" "$out/data"
(cd "$out" && sha256sum *.zip > SHA256SUMS && ls -l *.zip && cat SHA256SUMS)
echo "built from commit $commit"
