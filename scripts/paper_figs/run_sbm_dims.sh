#!/bin/bash
# Block-model dimension check: Gensim defaults with vector_size 3, 10, 30 (blog.py SETTINGS d3/d10/d30), fresh walks,
# 5 epochs, seeds 0-4. The exact target does not depend on d, so each dD/seedS links setup.npz, target.npy and corpus.npy
# of defaults/seedS; the optimum is re-solved at d (3 starts, GPUs 0-3). Compare with summary_defaults_fresh.npz (d = 100).
# Usage (from the work dir): setsid nohup scripts/paper_figs/run_sbm_dims.sh > results/illustration/sbm/dims.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
W=$(pwd)  # workers cd here: ash shell startup can change the cwd of bash -c
PY=/nobackup/gogandhi/alt_means_sans_k/.venv-toy/bin/python
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=results/illustration/sbm
mkdir -p $B/logs
for d in 3 10 30; do for s in 0 1 2 3 4; do
  mkdir -p $B/d$d/seed$s
  for f in setup.npz target.npy corpus.npy; do ln -sf ../../defaults/seed$s/$f $B/d$d/seed$s/$f; done
done; done
{ i=0; for d in 3 10 30; do for s in 0 1 2 3 4; do echo "train d$d $s"; for k in 0 1 2; do echo "opt d$d $s $k $((i % 4))"; i=$((i + 1)); done; done; done; } |
  W=$W PY=$PY GPY=$GPY B=$B xargs -P 24 -L 1 bash -c 'cd $W
  if [ $0 = train ]; then
    [ -f $B/$1/seed$2/fresh_s$2.npz ] || $GPY -I scripts/paper_figs/fig1c_sbm.py train $2 $1 fresh > $B/logs/train_$1_s$2_fresh.log 2>&1 || echo "FAILED train $1 $2"
  else
    [ -f $B/$1/seed$2/opt_s$3.npz ] || CUDA_VISIBLE_DEVICES=$4 BLOG_OUT=$B BLOG_SEED=$2 $PY -I scripts/sampled_target/blog.py optimum $1 $3 > $B/logs/opt_$1_s$2_start$3.log 2>&1 || echo "FAILED opt $1 $2 $3"
  fi
  echo "[$(date +%T)] done $0 $1 $2 $3"'
for d in 3 10 30; do $GPY -I scripts/paper_figs/fig1c_sbm.py summary d$d fresh; done
echo "[$(date +%T)] all done"
