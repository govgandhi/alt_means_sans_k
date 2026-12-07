#!/bin/bash
# Launch everything for the overnight runs (analysis/overnight_spec.md). Run on ember from the shared directory.
# 1. Gensim setups (CPU, sequential).  2. Training queue on ember CPUs: 60 parallel single-threaded Gensim runs; each run waits for its optimum.
set -u
cd /nobackup/gogandhi/alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
L=results/overnight_logs; mkdir -p $L
for st in w3 w4 w7 w10; do [ -f results/sampled_target/blog/$st/setup.npz ] || BLOG_OUT=results/sampled_target/blog $GPY -I scripts/sampled_target/blog.py setup $st >> $L/setup.log 2>&1; done
for g in rrg block neutral assort disassort; do
  [ -f results/sampled_target/models/$g/defaults/setup.npz ] || BLOG_OUT=results/sampled_target/models/$g BLOG_GRAPH=results/sampled_target/models/$g/graph.npz $GPY -I scripts/sampled_target/blog.py setup defaults >> $L/setup.log 2>&1
done
echo "setups done $(date +%T)" >> $L/setup.log
# training queue: BlogCatalog window 5 first (optimum exists), then model graphs, then the other windows
J=$L/jobs.txt; : > $J
for E in 5 10 15 20; do for s in 0 1 2 3 4; do echo "results/sampled_target/blog - defaults $E $s" >> $J; done; done
for g in rrg block neutral assort disassort; do for E in 5 10 15 20; do for s in 0 1 2 3 4; do
  echo "results/sampled_target/models/$g results/sampled_target/models/$g/graph.npz defaults $E $s" >> $J; done; done; done
for st in w7 w10 w3; do for E in 5 10 15 20; do for s in 0 1 2 3 4; do echo "results/sampled_target/blog - $st $E $s" >> $J; done; done; done
for E in 5 10 15 20; do for s in 0 1 2 3 4; do echo "results/sampled_target/blog - w4 $E $s --fallback-for w3" >> $J; done; done
export GPY
setsid nohup bash -c "xargs -P 60 -L 1 bash -c 'out=\$0; gr=\$1; shift 1; [ \"\$gr\" = - ] && unset BLOG_GRAPH || export BLOG_GRAPH=\$gr; BLOG_OUT=\$out OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \$GPY -I scripts/overnight/train_run.py \"\$@\" >> $L/train_\$(basename \$out)_\$1_E\$2_s\$3.log 2>&1' < $J; echo all-training-done > $L/training_done.flag" > $L/queue.log 2>&1 < /dev/null &
echo launched $(date +%T)
# GPU lanes are started separately (from the laptop): ash GPUs 0-3 and ember GPUs 0-1, see analysis/overnight_spec.md
