#!/bin/bash
# Block model at d = 3 with the reused corpus (owner-approved spec, 2026-12-23): Gensim defaults except vector_size 3
# (blog.py SETTINGS d3), one corpus reused for all 5 epochs, seeds 0-4. Reuses the corpora, exact targets and accepted
# d = 3 optima that run_sbm_dims.sh set up and solved; no new optimum. Compare with summary_d3_fresh.npz.
# Usage (from the work dir, after run_sbm_dims.sh): setsid nohup scripts/paper_figs/run_sbm_d3_reused.sh > results/illustration/sbm/d3_reused.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=results/illustration/sbm
mkdir -p $B/logs
for s in 0 1 2 3 4; do
  ( [ -f $B/d3/seed$s/normal_s$s.npz ] || $GPY -I scripts/paper_figs/fig1c_sbm.py train $s d3 normal > $B/logs/train_d3_s${s}_normal.log 2>&1 || echo "FAILED train d3 $s"
    echo "[$(date +%T)] done d3 normal $s" ) &
done
wait
$GPY -I scripts/paper_figs/fig1c_sbm.py summary d3 normal
echo "[$(date +%T)] all done"
