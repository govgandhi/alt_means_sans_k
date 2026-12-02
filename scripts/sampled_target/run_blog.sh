#!/usr/bin/env bash
# BlogCatalog at the three Fig. 1 settings on a 2-GPU server (see blog.py). Run from the repo root:
#   nohup scripts/sampled_target/run_blog.sh > results/sampled_target/blog/run.log 2>&1 < /dev/null &
# Assumes `blog.py setup SETTING` has run for all three.
# Solver jobs run in four lanes (two per GPU), ordered by start: start 0 of every setting first,
# then start 1, then the remaining defaults starts, then the unclamped window-1 diagnostic.
# All 30 Gensim runs and 30 loss-check workers run on the CPUs from the start.
# Every 20 minutes, and at the end, eval + summary are redrawn from whatever has finished (CPU),
# so figures exist and refine while the run continues.
set -uo pipefail
cd "$(dirname "$0")/../.."
P=scripts/sampled_target/blog.py
O=results/sampled_target/blog
log() { echo "[$(date '+%H:%M:%S')] $*"; }
need() { until [ -f "$1" ]; do sleep 20; done; }
gpu() {  # gpu DEV STAGE ARGS... ; log file named after the job
  local dev=$1; shift
  local name; name=$(echo "$*" | tr ' ' '_')
  CUDA_VISIBLE_DEVICES=$dev .venv-toy/bin/python -I $P "$@" > $O/$2/$name.log 2>&1
}
opt() {  # opt DEV SETTING START [free]
  local f=$O/$2/opt_s$3.npz; [ "${4:-}" = free ] && f=$O/$2/freediag_s$3.npz
  [ -f $f ] || { need $O/$2/target.npy; gpu $1 optimum $2 $3 ${4:-}; }
  log "optimum $2 s$3 ${4:-} done"
}
refresh() {
  for s in defaults murray sw; do
    ls $O/$s/opt_s*.npz > /dev/null 2>&1 && CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python -I $P eval $s > $O/$s/eval.log 2>&1
  done
  CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python -I $P summary > $O/summary.log 2>&1
  log "figures refreshed"
}

for s in defaults murray sw; do [ -f $O/$s/setup.npz ] || { log "missing setup for $s"; exit 1; }; done
log "start"
( [ -f $O/sw/target.npy ] || gpu 1 target sw; log "target sw done"; opt 1 defaults 1; opt 1 defaults 4 ) &
L3=$!
( opt 1 sw 0; opt 1 murray 1 ) &
L2=$!
( opt 0 defaults 0; opt 0 sw 1; opt 0 defaults 3 ) &
L0=$!
( opt 0 murray 0; opt 0 defaults 2; opt 0 murray 0 free ) &
L1=$!
for k in 0 1 2 3 4; do for s in defaults murray sw; do for mode in normal fresh; do
  [ -f $O/$s/${mode}_s$k.npz ] || .venv/bin/python -I $P train $s $mode $k > $O/$s/train_${mode}_s$k.log 2>&1 &
done; done; done
for s in defaults murray sw; do
  ( need $O/$s/check_vectors.npz
    for w in $(seq 0 9); do .venv/bin/python -I $P losscheck $s $w 10 > $O/$s/losscheck_w$w.log 2>&1 & done; wait
    log "loss check $s done" ) &
done
( while kill -0 $L0 2>/dev/null || kill -0 $L1 2>/dev/null || kill -0 $L2 2>/dev/null || kill -0 $L3 2>/dev/null; do
    sleep 1200; refresh; done ) &
wait
refresh
log "ALL DONE"
