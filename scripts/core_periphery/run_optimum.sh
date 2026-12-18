#!/usr/bin/env bash
# Optimum solves for one variant on a multi-GPU server: one start per GPU in parallel, then the summary.
# Run from the repo root:  CP_VARIANT=disjoint nohup scripts/core_periphery/run_optimum.sh > results/core_periphery/$CP_VARIANT/run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
O=results/core_periphery/$CP_VARIANT
for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$s CP_STARTS=$s .venv-toy/bin/python scripts/core_periphery/optimum.py > $O/optimum_s$s.log 2>&1 &
done
wait
CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python scripts/core_periphery/optimum.py > $O/optimum.log 2>&1
echo "done $(date)"
