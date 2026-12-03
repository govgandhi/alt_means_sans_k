#!/usr/bin/env bash
# Step 1 on a GPU server, both settings, N = 10^4. Run from the repo root under nohup:
#   nohup scripts/sampled_target/run_server.sh > results/sampled_target/server_run.log 2>&1 &
# stage0: the optimum is already computed (opt_s*.npz); trains 10 Gensim runs, then evaluates.
# defaults (shrinking window, exponent 0.75, sample 1e-3): loss check at N = 500, vocab + exact
# target, both solver starts on GPUs 0 and 1, 10 Gensim runs, then evaluation.
# Watch: scripts/sampled_target/track_server.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
S=scripts/sampled_target/step1.py
B=results/sampled_target/step1
mkdir -p $B/N10000 $B/defaults/N10000
log() { echo "[$(date '+%H:%M:%S')] $*"; }

train_all() {  # $1 = setting, $2 = output dir
  for mode in ordinary fresh; do for s in 0 1 2 3 4; do
    [ -f $2/${mode}_s$s.npz ] || STEP1_SETTING=$1 .venv/bin/python -I $S train $mode $s 10000 > $2/train_${mode}_s$s.log 2>&1 &
  done; done
}

log "defaults: loss check at N = 500"
STEP1_SETTING=defaults .venv/bin/python -I scripts/sampled_target/check_loss_formula.py 200 > results/sampled_target/defaults_loss_check.log 2>&1 &
CHECK=$!
log "stage0: 10 Gensim runs"
train_all stage0 $B/N10000
log "defaults: vocab + exact target"
STEP1_SETTING=defaults .venv/bin/python -I $S vocab 10000 > $B/defaults/N10000/vocab.log 2>&1 || { log "vocab FAILED"; exit 1; }
log "defaults: solver starts on GPUs 0 and 1"
for s in 0 1; do
  [ -f $B/defaults/N10000/opt_s$s.npz ] || CUDA_VISIBLE_DEVICES=$s STEP1_SETTING=defaults .venv-toy/bin/python -I $S optimum $s 10000 > $B/defaults/N10000/opt_s$s.log 2>&1 &
done
log "defaults: 10 Gensim runs"
train_all defaults $B/defaults/N10000
wait
log "loss check: $(tail -n 1 results/sampled_target/defaults_loss_check.log)"
for setting in stage0 defaults; do
  O=$B/N10000; [ $setting = defaults ] && O=$B/defaults/N10000
  log "$setting: evaluation"
  STEP1_SETTING=$setting .venv-toy/bin/python -I $S eval 10000 > $O/eval.log 2>&1
  STEP1_SETTING=$setting .venv-toy/bin/python -I scripts/sampled_target/plot_optimum.py 10000 > $O/plot_optimum.log 2>&1
done
log "ALL DONE"
