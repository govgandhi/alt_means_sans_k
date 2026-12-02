#!/usr/bin/env bash
# Live tracker for step 1: refreshes every 10 s. Usage: track_step1.sh [N]
N=${1:-10000}; O="$(dirname "$0")/../../results/sampled_target/step1/N$N"
while true; do
  clear; echo "Step 1, N = $N   $(date '+%H:%M:%S')"; echo
  for s in 0 1; do
    printf "Solver start %s: " $s
    if [ -f $O/opt_s$s.npz ]; then echo "DONE"; elif [ -f $O/opt_s$s.log ]; then echo "running"; grep -v Warn $O/opt_s$s.log | tail -n 2 | cut -c1-170; else echo "waiting"; fi
    echo
  done
  printf "Gensim runs finished: %s / 10\n" "$( [ -f $O/train_done.log ] && wc -l < $O/train_done.log | tr -d ' ' || echo 0)"
  ls $O | grep -E '^(ordinary|fresh)_s[0-9]\.npz$' | tr '\n' ' '; echo; echo
  if [ -f $O/eval.log ]; then echo "Evaluation:"; cat $O/eval.log; fi
  grep -q "ALL DONE" $O/eval.log 2>/dev/null && break
  sleep 10
done
