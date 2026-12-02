#!/usr/bin/env bash
# Live view of run_server.sh: refreshes every 15 s; Ctrl-C leaves the run alone.
# Run on the server from the repo root: scripts/sampled_target/track_server.sh
B=results/sampled_target/step1
while true; do
  clear
  echo "Step 1 on $(hostname), N = 10,000   $(date '+%H:%M:%S')"; echo
  tail -n 6 results/sampled_target/server_run.log 2>/dev/null; echo
  for setting in stage0 defaults; do
    O=$B/N10000; [ $setting = defaults ] && O=$B/defaults/N10000
    echo "== $setting"
    for s in 0 1; do
      printf "  solver start %s: " $s
      if [ -f $O/opt_s$s.npz ]; then echo done
      elif [ -f $O/opt_s$s.log ]; then grep -v Warn $O/opt_s$s.log | tail -n 1 | cut -c1-150
      else echo waiting; fi
    done
    printf "  Gensim runs finished: %s / 10\n" "$(ls $O 2>/dev/null | grep -cE '^(ordinary|fresh)_s[0-9]\.npz$')"
    [ -f $O/eval.log ] && sed 's/^/  /' $O/eval.log
  done
  echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
  grep -q "ALL DONE" results/sampled_target/server_run.log 2>/dev/null && break
  sleep 15
done
