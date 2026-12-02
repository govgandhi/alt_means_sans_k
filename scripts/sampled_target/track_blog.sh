#!/usr/bin/env bash
# Live view of run_blog.sh; refreshes every 20 s, Ctrl-C leaves the run alone. Run on the server
# from the repo root: scripts/sampled_target/track_blog.sh
O=results/sampled_target/blog
while true; do
  clear
  echo "BlogCatalog run on $(hostname)   $(date '+%H:%M:%S')"; echo
  tail -n 8 $O/run.log 2>/dev/null; echo
  for s in defaults murray sw; do
    printf "== %-9s solver: " $s
    for f in $O/$s/optimum_${s}_*.log; do [ -f "$f" ] || continue; k=${f#$O/$s/optimum_${s}_}; k=${k%.log}
      if [ -f $O/$s/opt_s$k.npz ] || [ -f $O/$s/freediag_s${k%_free}.npz -a "$k" != "${k%_free}" ]; then printf "s%s done  " $k; else printf "s%s %s  " $k "$(grep -o 'round *[0-9]*\|adam done' $f | tail -n 1)"; fi
    done; echo
    printf "   Gensim runs done: %s / 10   loss-check workers done: %s / 10\n" \
      "$(ls $O/$s 2>/dev/null | grep -cE '^(normal|fresh)_s[0-9]\.npz$')" "$(ls $O/$s 2>/dev/null | grep -c '^losscheck_w.*\.npz$')"
    [ -f $O/$s/eval.log ] && grep -E "PASS|FAIL" $O/$s/eval.log | sed 's/^/   /' | cut -c1-140
  done
  echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
  grep -q "ALL DONE" $O/run.log 2>/dev/null && break
  sleep 20
done
