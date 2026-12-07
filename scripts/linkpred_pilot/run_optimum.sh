#!/usr/bin/env bash
# Exact optimum of Gensim's expected loss (defaults) for one pilot graph (PLAN 5.3, graph screening).
# Reuses scripts/sampled_target/blog.py stages on results/linkpred_pilot/NAME/graph.npz (written by
# gensim_pilot.py): setup (.venv, Gensim tables) -> target (.venv-toy, GPU) -> optimum starts 0 and 1
# on GPUs G0 and G1 in parallel. Outputs: results/linkpred_pilot/NAME/defaults/{setup.npz,target.npy,opt_s0.npz,opt_s1.npz}.
# Usage (from the work-dir root on a GPU server): scripts/linkpred_pilot/run_optimum.sh NAME G0 G1
set -euo pipefail
NAME=$1 G0=$2 G1=$3
B=results/linkpred_pilot/$NAME
export BLOG_GRAPH=$B/graph.npz BLOG_OUT=$B
P=scripts/sampled_target/blog.py
VENV=${VENV:-/nobackup/gogandhi/linkpred_run/.venv} TOY=${TOY:-/nobackup/gogandhi/linkpred_run/.venv-toy}
# STAGES (default "counts optimum") picks what runs; TARGET_CPU=1 computes the counts on the CPU (same
# float64 code), for graphs whose dense count matrices do not fit in GPU memory (n ~ 23k on a 32 GB V100).
STAGES=${STAGES:-counts optimum}
if [[ $STAGES == *counts* ]]; then
  "$VENV/bin/python" -I $P setup defaults > $B/setup.log 2>&1
  TG=$G0; [[ -n ${TARGET_CPU:-} ]] && TG=""
  CUDA_VISIBLE_DEVICES=$TG "$TOY/bin/python" -I $P target defaults > $B/target.log 2>&1
fi
if [[ $STAGES == *optimum* ]]; then
  CUDA_VISIBLE_DEVICES=$G0 "$TOY/bin/python" -I $P optimum defaults 0 > $B/opt_s0.log 2>&1 & p0=$!
  CUDA_VISIBLE_DEVICES=$G1 "$TOY/bin/python" -I $P optimum defaults 1 > $B/opt_s1.log 2>&1 & p1=$!
  st=done; wait $p0 || st=FAILED; wait $p1 || st=FAILED
  # KEEP_COUNTS unset: drop target.npy once both starts succeed (0.8-8.6 GB per graph; recomputed exactly in minutes
  # by the counts stage). The /nobackup quota (191 GB) ran out on 2026-12-07 with every count file kept.
  if [[ $st == done && -z ${KEEP_COUNTS:-} ]]; then rm -f $B/defaults/target.npy; fi
  echo "[$NAME] $st $(date +%T)" >> results/linkpred_pilot/optimum_done.log
fi
