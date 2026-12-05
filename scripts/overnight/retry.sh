#!/bin/bash
# After the main training queue (training_done.flag), retry every run whose status is "failed" once, then write a
# final summary of done / failed / skipped runs (analysis/overnight_spec.md). Run on ember, detached.
cd /nobackup/gogandhi/alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
L=results/overnight_logs
until [ -f $L/training_done.flag ]; do sleep 120; done
while read -r out gr st E s rest; do
  f=$out/$st/runs/E${E}_s${s}/status.json
  if grep -q '"failed"' $f 2>/dev/null; then
    echo "retry $out $st E$E s$s $(date +%T)" >> $L/retry.log
    ( [ "$gr" = - ] && unset BLOG_GRAPH || export BLOG_GRAPH=$gr
      BLOG_OUT=$out OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $GPY -I scripts/overnight/train_run.py $st $E $s $rest \
        >> $L/train_$(basename $out)_${st}_E${E}_s${s}_retry.log 2>&1 ) &
  fi
done < $L/jobs.txt
wait
.venv/bin/python -I scripts/overnight/status.py > $L/final_summary.txt 2>&1
echo done > $L/retry_done.flag
