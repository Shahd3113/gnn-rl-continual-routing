#!/usr/bin/env bash
# Exploratory extension: periodic retraining (PR) on the 3 natural sequences (9 runs), paired with Phase 3.
# Protocol: docs/research/EXTENSION_NATURAL_PR_PROTOCOL.md   Instructions: README_EXTENSION.md
# Run from the repository root:
#   bash scripts/run_extension_natural_pr.sh check            # ~1 min: tests + plan check; trains nothing
#   bash scripts/run_extension_natural_pr.sh smoke            # ~5-20 min (estimate): tiny-budget code-path run, NOT a result
#   bash scripts/run_extension_natural_pr.sh run              # ~1-2 h on 4 CPU cores (estimate): the 9 runs
#   bash scripts/run_extension_natural_pr.sh analyze <run>    # ~10 s: tables + figure from a finished run
#   bash scripts/run_extension_natural_pr.sh resume <run>     # continue an interrupted run (finished jobs are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
# Phase 3 inputs: $FEW_PHASE3_DIR if set, else the run inside this repository if present, else they are located
# (and SHA256-checked) under ${FEW_INPUT_SEARCH:-/kaggle/input} by scripts/locate_natural_pr_inputs.py.
if [ -n "${FEW_PHASE3_DIR:-}" ] || [ ! -d results/continual/20261214T144744Z_seed0 ]; then
  loc=(python scripts/locate_natural_pr_inputs.py --search "${FEW_INPUT_SEARCH:-/kaggle/input}" --out /tmp/few_inputs_located.json)
  [ -n "${FEW_PHASE3_DIR:-}" ] && loc+=(--phase3 "$FEW_PHASE3_DIR")
  [ -n "${FEW_PHASE2_DIR:-}" ] && loc+=(--phase2 "$FEW_PHASE2_DIR")
  "${loc[@]}" >&2
  P3=$(python -c "import json;print(json.load(open('/tmp/few_inputs_located.json'))['phase3_dir'])")
  P2=$(python -c "import json;print(json.load(open('/tmp/few_inputs_located.json'))['phase2_dir'])")
else
  P3=results/continual/20261214T144744Z_seed0; P2=results/single_regime/20261213T232208Z_seed0
fi
export FEW_PHASE3_DIR="$P3"
REUSE=(--reuse-sequences "$P3" --reuse-pretrained "$P3" --pretrained-runs "$P2")
DRY=(--dry-run --expect-manifest configs/extension/natural_pr_inputs.json)
step="${1:-check}"

case "$step" in
  check)
    python -m pytest -q tests/test_natural_pr.py
    python scripts/run_continual.py --variant pr_natural "${DRY[@]}" "${REUSE[@]}"
    ;;
  smoke)
    python scripts/run_continual.py --variant pr_natural "${DRY[@]}" "${REUSE[@]}"
    python scripts/run_continual.py --variant pr_natural_smoke "${REUSE[@]}"
    run=$(ls -d results/continual/*_pr_natural_smoke | sort | tail -1)
    python scripts/analyze_natural_pr.py --pr "$run" --phase3 "$P3" --allow-incomplete
    echo "smoke run: $run  (tiny budgets; NOT an experimental result)"
    ;;
  run)
    python scripts/run_continual.py --variant pr_natural "${DRY[@]}" "${REUSE[@]}"
    python scripts/run_continual.py --variant pr_natural "${REUSE[@]}"
    run=$(ls -d results/continual/*_pr_natural | sort | tail -1)
    python scripts/analyze_natural_pr.py --pr "$run" --phase3 "$P3"
    ;;
  resume)
    python scripts/run_continual.py --resume "${2:?give the run directory}" "${REUSE[@]}"
    ;;
  analyze)
    python scripts/analyze_natural_pr.py --pr "${2:?give the run directory}" --phase3 "$P3"
    ;;
  *) echo "unknown step: $step (check|smoke|run|resume|analyze)"; exit 2 ;;
esac
