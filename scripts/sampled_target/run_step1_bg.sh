#!/usr/bin/env bash
# Step 1 at N (default 10^4) with solver on the GPU and Gensim runs on the CPU in parallel.
# Logs per stage in results/sampled_target/step1/N$N/*.log; watch with track_step1.sh.
# Assumes `step1.py vocab $N` has run and opt_s0 is running or done (start it the same way).
set -euo pipefail
cd "$(dirname "$0")/../.."
N=${1:-10000}; S=scripts/sampled_target/step1.py; O=results/sampled_target/step1/N$N
(
  while pgrep -f "step1.py optimum 0 $N" > /dev/null; do sleep 15; done
  [ -f $O/opt_s1.npz ] || .venv-toy/bin/python -I $S optimum 1 $N > $O/opt_s1.log 2>&1
) &
for mode in ordinary fresh; do for s in 0 1 2 3 4; do echo "$mode $s"; done; done |
  xargs -P 3 -L 1 sh -c '[ -f '"$O"'/$0_s$1.npz ] || { .venv/bin/python -I '"$S"' train $0 $1 '"$N"' > '"$O"'/train_$0_s$1.log 2>&1 && echo "done $0 $1" >> '"$O"'/train_done.log; }'
wait
.venv-toy/bin/python -I $S eval $N > $O/eval.log 2>&1
echo "ALL DONE $(date)" >> $O/eval.log
