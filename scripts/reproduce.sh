#!/usr/bin/env bash
# Reproduction entry point. Run from the repository root with the environment installed:
#   pip install -e ".[fews]" -r requirements.txt
#
#   bash scripts/reproduce.sh tests     # unit tests (~2 min CPU)
#   bash scripts/reproduce.sh data      # download + process datasets (~3-5 min, needs internet)
#   bash scripts/reproduce.sh check     # recompute the reported analyses from the included results (~5 min)
#   bash scripts/reproduce.sh smoke     # tiny end-to-end run of every pipeline (needs `data`; ~15-25 min CPU)
#   bash scripts/reproduce.sh full      # prints the full-experiment commands (hours; not run automatically)
#
# Every script writes to results/<experiment>/<UTC>_seed<k>[_variant]/ with config, git hash and environment.
# Smoke outputs carry the suffix _smoke and are NOT experimental results.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
level="${1:-tests}"

PR_RUN=results/continual/20261220T185718Z_seed0_pr
D1_CAL=results/d1_events/20261219T194456Z_seed9
D1_TEST=results/d1_events/20261220T083721Z_seed9
D1_FROZEN=results/d1_freeze/20261220T060204Z_seed0
DESIGN=results/fews_events/20261217T230931Z_seed0

run() { echo; echo ">>> $*"; local t0=$SECONDS; "$@"; echo "<<< done in $((SECONDS - t0)) s"; }

case "$level" in
  tests)
    run python -m pytest -q
    ;;
  data)
    run python scripts/prepare_data.py
    run python scripts/prepare_d1_data.py
    ;;
  check)
    # Re-derive every reported number from committed raw outputs (no training).
    run python scripts/analyze_phase3.py --absorption results/absorption/20261214T143509Z_seed0 --continual results/continual/20261214T144744Z_seed0
    run python scripts/analyze_final.py --pr "$PR_RUN"
    run python scripts/verify_final_independent.py "$PR_RUN" results/analysis_final/20261220T210115Z_seed0
    run python scripts/analyze_d1.py freeze --cal "$D1_CAL" --design "$DESIGN"   # re-derives thresholds; writes a NEW folder, the committed one stays authoritative
    run python scripts/analyze_d1.py test --test "$D1_TEST" --frozen "$D1_FROZEN"
    echo; echo "Compare with: results/analysis_phase3/20261214T205318Z_seed0, results/analysis_final/20261220T210115Z_seed0,"
    echo "              results/d1_freeze/20261220T060204Z_seed0/frozen.json, results/d1_test/20261220T155614Z_seed0/results.json"
    ;;
  smoke)
    run python scripts/validate_sim.py --variant smoke
    run python scripts/benchmark_throughput.py --variant smoke
    run python scripts/calibrate_shifts.py --variant smoke
    run python scripts/train_single_regime.py --variant smoke
    run python scripts/eval_absorption.py --variant smoke
    run python scripts/run_continual.py --variant smoke
    run python scripts/run_continual.py --variant pr_smoke
    run python scripts/run_fews_events.py --variant smoke
    run python scripts/run_d1_events.py --variant smoke
    ;;
  full)
    cat <<EOF
Full experiments (CPU hours on 4 cores; see README "Compute"):
  python scripts/validate_sim.py
  python scripts/calibrate_shifts.py
  python scripts/train_single_regime.py && python scripts/train_single_regime.py --variant seeds34
  python scripts/eval_absorption.py
  python scripts/run_continual.py                       # 225 runs, ~6 h
  python scripts/run_continual.py --variant pr --reuse-sequences results/continual/20261214T144744Z_seed0   # 36 runs, ~3 h
  python scripts/analyze_phase3.py --absorption <absorption run> --continual <continual run>
  python scripts/analyze_final.py --pr <new pr run>
  python scripts/run_fews_events.py                     # ~16 h (Kaggle notebook in notebooks/)
  python scripts/run_d1_events.py --splits calibration   # Kaggle
  python scripts/analyze_d1.py freeze --cal $D1_CAL --design $DESIGN
  python scripts/run_d1_events.py --splits test          # Kaggle
  python scripts/analyze_d1.py test --test <test run> --frozen <freeze run>
EOF
    ;;
  *) echo "unknown level: $level (tests|data|check|smoke|full)"; exit 2 ;;
esac
