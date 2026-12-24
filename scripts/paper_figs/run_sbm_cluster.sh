#!/bin/bash
# Block-model runs for Fig. 1(c) (defaults, reused corpus) and Fig. 2(a) (defaults, murray, sw; fresh walks), 5 seeds,
# on ash: targets and Gensim on CPU, optima on GPUs 0-3 (3 starts each). Every step skips finished outputs.
# Code is a copy of the repo's scripts in its own work dir (no other run reads it); provenance.json records hashes.
# Usage (from the work dir): setsid nohup scripts/paper_figs/run_sbm_cluster.sh > results/illustration/sbm/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
PY=/nobackup/gogandhi/alt_means_sans_k/.venv-toy/bin/python   # torch (solver)
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python      # patched Gensim 4.4.0
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=results/illustration/sbm
mkdir -p $B/logs
$GPY -I scripts/paper_figs/fig1c_sbm.py graph
units() { for st in defaults murray sw; do for s in 0 1 2 3 4; do echo "$st $s"; done; done; }

echo "[$(date +%T)] setup"
units | GPY=$GPY B=$B xargs -P 15 -L 1 bash -c '
  [ -f $B/$0/seed$1/target.npy ] || $GPY -I scripts/paper_figs/fig1c_sbm.py setup $1 $0 > $B/logs/setup_$0_s$1.log 2>&1 || echo "FAILED setup $0 $1"'

echo "[$(date +%T)] train + optima"
{ for s in 0 1 2 3 4; do echo "train defaults $s normal"; for st in defaults murray sw; do echo "train $st $s fresh"; done; done
  i=0; units | while read st s; do for k in 0 1 2; do echo "opt $st $s $k $((i % 4))"; i=$((i + 1)); done; done
} | PY=$PY GPY=$GPY B=$B xargs -P 24 -L 1 bash -c '
  if [ $0 = train ]; then
    [ -f $B/$1/seed$2/$3_s$2.npz ] || $GPY -I scripts/paper_figs/fig1c_sbm.py train $2 $1 $3 > $B/logs/train_$1_s$2_$3.log 2>&1 || echo "FAILED train $1 $2 $3"
  else
    [ -f $B/$1/seed$2/opt_s$3.npz ] || CUDA_VISIBLE_DEVICES=$4 BLOG_OUT=$B BLOG_SEED=$2 $PY -I scripts/sampled_target/blog.py optimum $1 $3 > $B/logs/opt_$1_s$2_start$3.log 2>&1 || echo "FAILED opt $1 $2 $3"
  fi
  echo "[$(date +%T)] done $0 $1 $2 $3"'

echo "[$(date +%T)] summaries"
$GPY -I scripts/paper_figs/fig1c_sbm.py summary defaults normal
for st in defaults murray sw; do $GPY -I scripts/paper_figs/fig1c_sbm.py summary $st fresh; done
echo "[$(date +%T)] all done"
