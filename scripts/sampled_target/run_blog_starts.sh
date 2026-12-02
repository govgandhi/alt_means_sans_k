#!/usr/bin/env bash
# Extra solver starts 2-4 for murray and sw (run_blog.sh only had time for starts 0-1 there), then
# redraws eval + summary. Four lanes, two per GPU. Run from the repo root:
#   setsid nohup scripts/sampled_target/run_blog_starts.sh > results/sampled_target/blog/run_starts.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
P=scripts/sampled_target/blog.py
O=results/sampled_target/blog
log() { echo "[$(date '+%H:%M:%S')] $*"; }
opt() {  # opt DEV SETTING START
  [ -f $O/$2/opt_s$3.npz ] || CUDA_VISIBLE_DEVICES=$1 .venv-toy/bin/python -I $P optimum $2 $3 > $O/$2/optimum_$2_$3.log 2>&1
  log "optimum $2 s$3 done"
}
log "start"
( opt 0 murray 2; opt 0 sw 4 ) &
( opt 0 sw 2 ) &
( opt 1 murray 3 ) &
( opt 1 sw 3; opt 1 murray 4 ) &
wait
for s in murray sw; do CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python -I $P eval $s > $O/$s/eval.log 2>&1; done
CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python -I $P summary > $O/summary.log 2>&1
log "ALL DONE"
