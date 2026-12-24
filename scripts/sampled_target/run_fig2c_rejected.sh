#!/bin/bash
# Fig. 2(c) runs that run_part3_train.sh skipped because their optimum was rejected (owner, 2026-12-22: train them so
# rejected networks are drawn dashed). Same command as run_part3_train.sh's overnight lines plus --train-rejected:
# overnight/train_run.py defaults E 5, fresh walks, single-threaded. Units: every seed 0-2 of the five Fig. 2(c)
# networks whose optimum carries rejected.flag and whose run is not done.
# Usage (from /nobackup/gogandhi/alt_smooth): setsid nohup scripts/sampled_target/run_fig2c_rejected.sh > results/part3_logs/fig2c_rejected.log 2>&1 &
set -u
cd /nobackup/gogandhi/alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
LP=results/linkpred_pilot
for g in wiki-Vote bitcoinotc ca-AstroPh subelj-cora-cora as-22july06; do for s in 0 1 2; do
  [ -f $LP/$g/defaults/seed$s/rejected.flag ] && echo "$g $s"; done; done |
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GPY=$GPY LP=$LP xargs -P ${JOBS:-11} -L 1 bash -c '
  cd /nobackup/gogandhi/alt_smooth  # the inner shell does not keep the outer cd on ember (seen 2026-12-22)
  g=$0 s=$1; export BLOG_OUT=$LP/$g BLOG_GRAPH=$LP/$g/graph.npz BLOG_SEED=$s
  grep -qF -- "\"phase\": \"done\"" $LP/$g/defaults/seed$s/runs/E5_s$s/status.json 2>/dev/null ||
    $GPY -I scripts/overnight/train_run.py defaults 5 $s --train-rejected > results/part3_logs/overnight_rejected_${g}_E5_s$s.log 2>&1 || echo "FAILED $g $s"
  echo "[$(date +%T)] done $g $s"'
echo "all Fig. 2(c) rejected-optimum runs done $(date)"
