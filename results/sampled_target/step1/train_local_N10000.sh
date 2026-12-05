#!/usr/bin/env bash
# Local Gensim half of step 1 at N = 10^4 (the solver runs on ember). 3 runs at a time.
cd "$(dirname "$0")/../../.."
O=results/sampled_target/step1/N10000
for mode in ordinary fresh; do for s in 0 1 2 3 4; do echo "$mode $s"; done; done |
  xargs -P 3 -L 1 sh -c '[ -f '"$O"'/$0_s$1.npz ] || { .venv/bin/python -I scripts/sampled_target/step1.py train $0 $1 10000 > '"$O"'/train_$0_s$1.log 2>&1 && echo "done $0 $1 $(date +%T)" >> '"$O"'/train_done.log; }'
echo "ALL TRAINING DONE $(date)" >> $O/train_done.log
