#!/usr/bin/env bash
# Which ingredient carries the defaults/S&W loss-check gap? BlogCatalog at defaults with the
# shrinking window off (d_noshrink) and with subsampling off (d_nosample); random frozen vectors,
# Gensim's loss read every walk, 50 corpora. Run from the repo root under nohup.
cd "$(dirname "$0")/../.."
P=scripts/sampled_target/blog.py; O=results/sampled_target/blog
for s in d_noshrink d_nosample; do .venv/bin/python -I $P setup $s > $O/setup_$s.log 2>&1 & done; wait
CUDA_VISIBLE_DEVICES=0 .venv-toy/bin/python -I $P target d_noshrink > $O/target_d_noshrink.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv-toy/bin/python -I $P target d_nosample > $O/target_d_nosample.log 2>&1 &
wait
for s in d_noshrink d_nosample; do for w in $(seq 0 9); do
  BLOG_LC_BATCH=1 .venv/bin/python -I $P losscheck $s $w 10 random > $O/$s/losscheck_b1_random_w$w.log 2>&1 &
done; done; wait
for s in d_noshrink d_nosample; do CUDA_VISIBLE_DEVICES="" .venv-toy/bin/python -I $P lossreport $s 2>/dev/null; done > $O/diag_report.txt
echo DIAG DONE >> $O/diag_report.txt
