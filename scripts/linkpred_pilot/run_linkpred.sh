#!/usr/bin/env bash
# Link prediction (PLAN 5.3, task 1) on ember: 3 splits of wiki-Vote, ca-AstroPh and subelj-cora-cora.
# 1. split.py for every graph and split (seeds 0-2).
# 2. Gensim defaults, seeds 0-4, on every training graph: 45 single-thread CPU jobs, 15 at a time, in the background.
# 3. Counts and optimum (run_optimum.sh, starts 0 and 1 on GPUs 0 and 1), one split at a time, smallest graph first;
#    Cora's counts on the CPU and its optimum block-wise (as for its full graph).
# Then, locally: python scripts/linkpred_pilot/score.py NAME. Logs: results/linkpred_pilot/linkpred_*.log.
# STEPS (default "split gensim optimum") picks the steps; ONLY="graph/splitS ..." limits the optimum step to those
# splits (2026-12-07 restart after the disk quota ran out: STEPS=optimum ONLY="ca-AstroPh/split1 ca-AstroPh/split2
# subelj-cora-cora/split0 subelj-cora-cora/split1 subelj-cora-cora/split2").
# Usage (from the work-dir root on ember): nohup scripts/linkpred_pilot/run_linkpred.sh > results/linkpred_pilot/linkpred_run.log 2>&1 &
set -euo pipefail
GRAPHS="wiki-Vote ca-AstroPh subelj-cora-cora"
VENV=${VENV:-/nobackup/gogandhi/linkpred_run/.venv}
R=results/linkpred_pilot
STEPS=${STEPS:-split gensim optimum}
[[ $STEPS == *split* ]] && for g in $GRAPHS; do for s in 0 1 2; do "$VENV/bin/python" -I scripts/linkpred_pilot/split.py $g $s; done; done

[[ $STEPS == *gensim* ]] && for g in $GRAPHS; do for s in 0 1 2; do for sd in 0 1 2 3 4; do echo "$g $s $sd"; done; done; done |
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P 15 -L 1 bash -c \
  'BLOG_GRAPH='$R'/$0/split$1/graph.npz BLOG_OUT='$R'/$0/split$1 '"$VENV"'/bin/python -I scripts/sampled_target/blog.py train defaults normal $2 > '$R'/$0/split$1/train_s$2.log 2>&1 || echo "[$0 split$1 seed $2] FAILED"' \
  > $R/linkpred_gensim.log 2>&1 &

[[ $STEPS == *optimum* ]] && for g in $GRAPHS; do for s in 0 1 2; do
  [[ -n ${ONLY:-} && " $ONLY " != *" $g/split$s "* ]] && continue
  if [[ $g == subelj-cora-cora ]]; then
    TARGET_CPU=1 BLOG_CHUNK=2000 scripts/linkpred_pilot/run_optimum.sh $g/split$s 0 1 || echo "[$g/split$s] FAILED"
  else
    scripts/linkpred_pilot/run_optimum.sh $g/split$s 0 1 || echo "[$g/split$s] FAILED"
  fi
done; done
wait
echo "all done $(date +%T)"
