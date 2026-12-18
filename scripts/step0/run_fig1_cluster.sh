#!/bin/bash
# Every Fig. 1 Gensim run on the cluster (owner, 2026-12-17: all Gensim runs on one machine and one BLAS rule).
# Corpora: data/derived/step0 built on the cluster by corpora.py, blogcatalog_corpus.py, ba_corpus.py (byte-identical to
# the laptop's, checked 2026-12-17). Runs: train.py blog A, B, SW; real A, B; text A, B, SW; ba A, B, SW; and
# train_fresh.py A, B, SW (expected BA, fresh walks); seeds 0-4; skips finished outputs.
# Usage (from /nobackup/gogandhi/alt_smooth): setsid nohup scripts/step0/run_fig1_cluster.sh > results/part3_logs/fig1.log 2>&1 &
set -u
cd /nobackup/gogandhi/alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
JOBS=${JOBS:-12}
mkdir -p results/step0/runs results/step0/runs_fresh results/part3_logs/fig1
{
  for s in 0 1 2 3 4; do
    for c in A B SW; do echo "train blog $c $s"; echo "train text $c $s"; echo "train ba $c $s"; echo "fresh ba $c $s"; done
    for c in A B; do echo "train real $c $s"; done
  done
} | OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GPY=$GPY xargs -P $JOBS -L 1 bash -c '
  kind=$0 corpus=$1 col=$2 seed=$3; log=results/part3_logs/fig1/${kind}_${corpus}_${col}_s$seed.log
  if [ $kind = train ]; then
    [ -f results/step0/runs/${corpus}_${col}_s$seed.npz ] || $GPY -I scripts/step0/train.py $corpus $col $seed --data data/derived/step0 --out results/step0/runs > $log 2>&1 || echo "FAILED $kind $corpus $col $seed"
  else
    [ -f results/step0/runs_fresh/ba_${col}_s$seed.npz ] || $GPY -I scripts/step0/train_fresh.py $col $seed > $log 2>&1 || echo "FAILED $kind $corpus $col $seed"
  fi
  echo "[$(date +%T)] done $kind $corpus $col $seed"'
echo "all Fig. 1 runs done $(date)"
