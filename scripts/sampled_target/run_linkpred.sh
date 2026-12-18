#!/usr/bin/env bash
# Link prediction on BlogCatalog (archive/analysis_stale_20261211/linkpred_protocol.md), GPUs 0-3 only. Run from the repo root:
#   setsid nohup scripts/sampled_target/run_linkpred.sh > results/sampled_target/linkpred/run.log 2>&1 < /dev/null &
# Per split: split, setup (CPU), exact target (GPU), checks; then 3 solver starts per setting in
# eight lanes (two per GPU) and 5 Gensim runs per setting on at most CPU_JOBS cores; then scores.
# Skips finished outputs, so it can be restarted.
set -uo pipefail
cd "$(dirname "$0")/../.."
GPUS=(0 1 2 3)
CPU_JOBS=24
SPLITS="0 1 2"
SETTINGS="defaults murray sw"
STARTS="0 1 2"
P=scripts/sampled_target/blog.py
LP=scripts/sampled_target/linkpred.py
B=${LP_OUT:-results/sampled_target/linkpred}
log() { echo "[$(date '+%H:%M:%S')] $*"; }
envs() { echo "BLOG_GRAPH=$B/split$1/train_graph.npz BLOG_OUT=$B/split$1"; }
mkdir -p $B

for k in $SPLITS; do
  [ -f $B/split$k/split.npz ] || .venv/bin/python -I $LP split $k || { log "split $k FAILED"; exit 1; }
  for s in $SETTINGS; do
    [ -f $B/split$k/$s/setup.npz ] || env $(envs $k) .venv/bin/python -I $P setup $s > /dev/null 2>&1
  done
done
log "splits and setup done"

# Gensim on the CPUs, throttled
for k in $SPLITS; do for s in $SETTINGS; do for seed in 0 1 2 3 4; do
  [ -f $B/split$k/$s/normal_s$seed.npz ] || echo "$k $s $seed"
done; done; done | xargs -P $CPU_JOBS -n 3 sh -c \
  'env BLOG_GRAPH='$B'/split$0/train_graph.npz BLOG_OUT='$B'/split$0 .venv/bin/python -I '$P' train $1 normal $2 > '$B'/split$0/$1/train_normal_s$2.log 2>&1' &
CPU=$!

# targets: one per GPU at a time
i=0
for k in $SPLITS; do for s in $SETTINGS; do
  if [ ! -f $B/split$k/$s/target.npy ]; then
    dev=${GPUS[$((i % 4))]}
    ( env $(envs $k) CUDA_VISIBLE_DEVICES=$dev .venv-toy/bin/python -I $P target $s > $B/split$k/$s/target.log 2>&1; log "target split$k $s done" ) &
    i=$((i + 1)); [ $((i % 4)) -eq 0 ] && wait -n 2>/dev/null; true
  fi
done; done
while [ $(jobs -rp | grep -v -c "^$CPU$") -gt 0 ]; do wait -n; done
for k in $SPLITS; do .venv/bin/python -I $LP check $k > $B/split$k/check.log 2>&1 || log "check split$k FAILED"; done
log "targets and checks done"

# solver starts in eight lanes (two per GPU)
jobsfile=$(mktemp)
for st in $STARTS; do for k in $SPLITS; do for s in defaults sw murray; do
  [ -f $B/split$k/$s/opt_s$st.npz ] || echo "$k $s $st" >> $jobsfile
done; done; done
for lane in 0 1 2 3 4 5 6 7; do
  ( dev=${GPUS[$((lane % 4))]}
    awk -v l=$lane 'NR % 8 == l' $jobsfile | while read k s st; do
      env $(envs $k) CUDA_VISIBLE_DEVICES=$dev .venv-toy/bin/python -I $P optimum $s $st > $B/split$k/$s/optimum_s$st.log 2>&1
      log "optimum split$k $s s$st done (GPU $dev)"
    done ) &
done
wait
rm -f $jobsfile
for k in $SPLITS; do CUDA_VISIBLE_DEVICES="" .venv/bin/python -I $LP score $k > $B/split$k/score.log 2>&1; done
log "ALL DONE"
