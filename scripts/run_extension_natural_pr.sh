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
P3=results/continual/20261214T144744Z_seed0
REUSE=(--reuse-sequences "$P3" --reuse-pretrained "$P3")
step="${1:-check}"

case "$step" in
  check)
    python -m pytest -q tests/test_natural_pr.py
    python scripts/run_continual.py --variant pr_natural --dry-run "${REUSE[@]}"
    ;;
  smoke)
    python scripts/run_continual.py --variant pr_natural --dry-run "${REUSE[@]}"
    python scripts/run_continual.py --variant pr_natural_smoke "${REUSE[@]}"
    run=$(ls -d results/continual/*_pr_natural_smoke | sort | tail -1)
    python scripts/analyze_natural_pr.py --pr "$run" --allow-incomplete
    echo "smoke run: $run  (tiny budgets; NOT an experimental result)"
    ;;
  run)
    python scripts/run_continual.py --variant pr_natural --dry-run "${REUSE[@]}"
    python scripts/run_continual.py --variant pr_natural "${REUSE[@]}"
    run=$(ls -d results/continual/*_pr_natural | sort | tail -1)
    python scripts/analyze_natural_pr.py --pr "$run"
    ;;
  resume)
    python scripts/run_continual.py --resume "${2:?give the run directory}" "${REUSE[@]}"
    ;;
  analyze)
    python scripts/analyze_natural_pr.py --pr "${2:?give the run directory}"
    ;;
  *) echo "unknown step: $step (check|smoke|run|resume|analyze)"; exit 2 ;;
esac
