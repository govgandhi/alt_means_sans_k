#!/usr/bin/env bash
# Step 1 end to end (see scripts/sampled_target/step1.py). Usage: run_step1.sh [N]
set -euo pipefail
cd "$(dirname "$0")/../.."
N=${1:-10000}
S=scripts/sampled_target/step1.py
time .venv/bin/python -I $S vocab $N
for s in 0 1; do time .venv-toy/bin/python -I $S optimum $s $N; done
for mode in ordinary fresh; do for s in 0 1 2 3 4; do time .venv/bin/python -I $S train $mode $s $N; done; done
time .venv-toy/bin/python -I $S eval $N
