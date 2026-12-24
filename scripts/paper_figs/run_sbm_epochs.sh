#!/bin/bash
# Block-model epoch series (scripts/paper_figs/fig1c_sbm.py docstring: spec and rule): Gensim defaults, E = 5, 10, 15, 20,
# reused corpus and fresh walks, seeds 0-4, on ash CPUs; reuses the accepted optima of run_sbm_cluster.sh.
# Usage (from the work dir): setsid nohup scripts/paper_figs/run_sbm_epochs.sh > results/illustration/sbm/epochs.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=results/illustration/sbm
{ for E in 20 15 10 5; do for m in normal fresh; do for s in 0 1 2 3 4; do echo "$m $s $E"; done; done; done; } |
  GPY=$GPY B=$B xargs -P 40 -L 1 bash -c '
  [ -f $B/defaults/seed$1/$0_e$2_s$1.npz ] || $GPY -I scripts/paper_figs/fig1c_sbm.py train $1 defaults $0 $2 > $B/logs/train_defaults_s$1_$0_e$2.log 2>&1 || echo "FAILED train $0 $1 $2"
  echo "[$(date +%T)] done $0 seed $1 E $2"'
for E in 5 10 15 20; do for m in normal fresh; do $GPY -I scripts/paper_figs/fig1c_sbm.py summary defaults $m $E; done; done
$GPY -I scripts/paper_figs/fig1c_sbm.py epochcheck
echo "[$(date +%T)] all done"
