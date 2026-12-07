#!/bin/bash
# One GPU lane of the overnight optima (analysis/overnight_spec.md). Usage: gpu_lane.sh GPU UNIT [UNIT ...]
# UNIT = GRAPH:SETTING:KIND, GRAPH = blog | rrg | block | neutral | assort | disassort, KIND = freeze kind (none|rrg|block|curve).
# Per unit: target -> specificity -> D -> freeze (models) -> 3 solver starts -> acceptance. Skips stages already done.
# Window-3 fallback: unit "blog:w3:none" followed by "blog:w4:none:ifrejected=w3" runs w4 only if w3 was rejected.
cd /nobackup/gogandhi/alt_smooth
PY=.venv/bin/python
GPU=$1; shift
for unit in "$@"; do
  IFS=: read -r g st kind cond <<< "$unit"
  if [ "$g" = blog ]; then export BLOG_OUT=results/sampled_target/blog; unset BLOG_GRAPH
  else export BLOG_OUT=results/sampled_target/models/$g BLOG_GRAPH=results/sampled_target/models/$g/graph.npz; fi
  o=$BLOG_OUT/$st
  if [ -n "$cond" ]; then dep=${cond#ifrejected=}; [ -f $BLOG_OUT/$dep/rejected.flag ] || { echo "[$(date +%T)] skip $unit"; continue; }; fi
  echo "[$(date +%T)] start $unit on GPU $GPU"
  [ -f $o/target.npy ] || CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/sampled_target/blog.py target $st
  [ -f $o/spec.npz ] || CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/sampled_target/spec_check.py compute $st
  CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/overnight/stage.py dstats $st
  [ "$kind" != none ] && [ ! -f $o/frozen.json ] && $PY -I scripts/overnight/stage.py freeze $st $kind
  for s in 0 1 2; do [ -f $o/opt_s$s.npz ] || CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/sampled_target/blog.py optimum $st $s > $o/optimum_$s.log 2>&1; done
  $PY -I scripts/overnight/stage.py accept $st
  echo "[$(date +%T)] done $unit"
done
