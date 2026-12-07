#!/usr/bin/env bash
# Tracker for step 1 at N = 10^4 split across machines: solver on ember (two GPUs, read over
# ssh), Gensim runs on this machine. Refreshes every 20 s. Usage: track_step1_split.sh
HOST=ember.luddy.indiana.edu
REMOTE=/nobackup/gogandhi/alt_means_sans_k/results/sampled_target/step1/N10000
O="$(cd "$(dirname "$0")/../.." && pwd)/results/sampled_target/step1/N10000"
while true; do
  remote=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $HOST "tail -n 3 /nobackup/gogandhi/step1_solver.log;
    for s in 0 1; do echo; echo \"Solver start \$s:\"; [ -f $REMOTE/opt_s\$s.npz ] && echo DONE;
    [ -f $REMOTE/opt_s\$s.log ] && grep -v Warn $REMOTE/opt_s\$s.log | tail -n 2 | cut -c1-200; done;
    echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader" < /dev/null 2>&1)
  clear
  echo "Step 1, N = 10,000   $(date '+%H:%M:%S')"
  echo; echo "--- ember (solver) ---"; echo "$remote"
  echo; echo "--- this Mac (Gensim) ---"
  printf "runs finished: %s / 10\n" "$(grep -c '^done' "$O/train_done.log" 2>/dev/null || echo 0)"
  tail -n 3 "$O/train_done.log" 2>/dev/null
  sleep 20
done
