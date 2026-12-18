#!/bin/bash
# Part 3 Gensim runs (analysis/walk_starts_uniform_spec.md), single-threaded, JOBS at a time, on one server's CPUs.
# Each job sets BLOG_SEED to its training seed, so its tables are those of its own corpus (blog.py).
#   BlogCatalog: train defaults normal, seed 0 (t1's trained point).
#   Sampled BA (main.tex Sec. II): train stage0 normal and fresh, seeds 0-4.
#   Not here: Fig. 1(c) and 2(a)'s expected-BA runs (step0/train.py, train_fresh.py) run on the laptop like every
#   other Fig. 1 run; step0/train.py requires exact BLAS equality, which ember's OpenBLAS misses by 7e-7 relative.
#   Fig. 2(c), five networks (spec Part 4): overnight/train_run.py defaults E 5, seeds 0-2, fresh walks; BlogCatalog's
#   E 5 runs below serve Fig. 2(b) and 2(c).
#   Fig. 3: train defaults normal on every split of four networks, seeds 0-4.
#   Fig. 2(b) and S2: overnight/train_run.py, windows 5 (defaults), 3, 7, 10 x E 5, 10, 15, 20 x seeds 0-4; each run
#   waits for its seed's accepted optimum, so these go last.
# Usage (from /nobackup/gogandhi/alt_smooth): setsid nohup scripts/sampled_target/run_part3_train.sh > results/part3_logs/train.log 2>&1 &
set -u
cd /nobackup/gogandhi/alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
JOBS=${JOBS:-40}
LP=results/linkpred_pilot
{
  echo "results/sampled_target/blog - 0 blog train defaults normal 0"
  for s in 0 1 2 3 4; do for m in normal fresh; do
    echo "results/sampled_target/sampled_ba results/sampled_target/sampled_ba/graph.npz $s blog train stage0 $m $s"; done; done
  for g in wiki-Vote ca-AstroPh subelj-cora-cora BlogCatalog; do for k in 0 1 2; do for s in 0 1 2 3 4; do
    echo "$LP/$g/split$k $LP/$g/split$k/graph.npz $s blog train defaults normal $s"; done; done; done
  for st in defaults w3 w7 w10; do for E in 5 10 15 20; do for s in 0 1 2 3 4; do
    echo "results/sampled_target/blog - $s overnight $st $E $s"; done; done; done
  for g in wiki-Vote bitcoinotc ca-AstroPh subelj-cora-cora as-22july06; do for s in 0 1 2; do
    echo "$LP/$g $LP/$g/graph.npz $s overnight defaults 5 $s"; done; done
} | OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GPY=$GPY xargs -P $JOBS -L 1 bash -c '
  root=$0 graph=$1 seed=$2 kind=$3; shift 3
  export BLOG_OUT=$root BLOG_SEED=$seed; [ "$graph" = - ] && unset BLOG_GRAPH || export BLOG_GRAPH=$graph
  tag=$(echo "$root $kind $*" | tr " /" "__")
  if [ $kind = blog ]; then
    o=$root/$2/seed$seed; mkdir -p $o
    [ -f $o/${3}_s$4.npz ] || $GPY -I scripts/sampled_target/blog.py "$@" > $o/train_${3}_s$4.log 2>&1 || echo "FAILED $tag"
  elif [ $kind = step0 ]; then
    unset BLOG_OUT BLOG_SEED
    if [ $1 = train ]; then f=results/step0/runs/ba_$2_s$3.npz; cmd="scripts/step0/train.py ba $2 $3 --data data/derived/step0 --out results/step0/runs"
    else f=results/step0/runs_fresh/ba_$2_s$3.npz; cmd="scripts/step0/train_fresh.py $2 $3"; fi
    mkdir -p results/part3_logs; [ -f $f ] || $GPY -I $cmd > results/part3_logs/step0_$1_$2_s$3.log 2>&1 || echo "FAILED $tag"
  else
    grep -qF -- "\"phase\": \"done\"" $root/$1/seed$seed/runs/E$2_s$3/status.json 2>/dev/null || $GPY -I scripts/overnight/train_run.py "$@" > results/part3_logs/overnight_$(echo $root | tr / _)_$1_E$2_s$3.log 2>&1 || echo "FAILED $tag"
  fi
  echo "[$(date +%T)] done $tag"'
echo "all Part 3 training done $(date)"
