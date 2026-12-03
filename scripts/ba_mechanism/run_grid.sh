#!/usr/bin/env bash
# Train the peak grid (analysis/ba_turnover_theory.md, "Reset"). Resumable: finished cells are skipped.
# Usage: scripts/ba_mechanism/run_grid.sh   (JOBS parallel single-threaded runs, default 8)
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS="${JOBS:-8}"
CELLS="80,5 40,5 20,10 10,20 20,5 10,5"   # longest first
for s in 0 1 2 3 4; do for c in $CELLS; do echo "${c%,*} ${c#*,} $s"; done; done |
  caffeinate -i xargs -P "$JOBS" -L 1 sh -c '.venv/bin/python -I scripts/ba_mechanism/train_cell.py $0 $1 $2'
echo "grid complete"
