#!/bin/bash
# Expected-graph optima with uniform walk starts (analysis/walk_starts_uniform_spec.md, Part 2).
# Usage (on ash, ember or cinder; shared /nobackup): scripts/sampled_target/run_expected_graph.sh GPU UNIT [UNIT ...]
#   GPU  = allowed per host (owner, 2026-12-10): ash 0-3, ember 0-1, cinder 0-3; anything else is refused.
#   BLOG_CHUNK (env, optional) = rows per block in the solver, for the 11 GB cards on cinder (unclamped settings only).
#   UNIT = ba:SEED:SETTING (SETTING = defaults | murray | sw) or clock:K:defaults (K = 5 | 10)
# Per unit (target.npy removed once acceptance is decided, except BlogCatalog defaults seed 0, which t1 reads): setup (CPU) -> solver starts 0, 1, 2 on the GPU -> acceptance (degree-bin medians within 0.5%).
# Before each solve the lane waits until no process of any user holds its GPU (the servers are shared).
set -u
cd /nobackup/gogandhi/alt_smooth
PY=/nobackup/gogandhi/alt_means_sans_k/.venv-toy/bin/python  # torch 2.14.1+cu126: runs on ash, ember (V100) and cinder; every optimum uses it (spec Part 2)
SCR=/tmp/gogandhi_alt_smooth  # targets on the host's local disk (owner, 2026-12-17: use scratch; /scratch and /data need an admin-made folder)
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python  # pinned Gensim 4.4.0 (setup)
GPU=$1; shift
case "$(hostname -s):$GPU" in ash:[0-3]|ember:[01]|cinder:[0-3]) ;; *) echo "$(hostname -s) GPU $GPU refused"; exit 1 ;; esac
uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$GPU '$1==g {print $2}')
wait_free() {
  while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; do
    echo "[$(date +%T)] GPU $GPU busy, waiting"; sleep 300
  done
}
for unit in "$@"; do
  IFS=: read -r g arg st <<< "$unit"
  [ "$g" = ba ] || { echo "clock units wait for Part 3's per-vocabulary layout"; exit 1; }
  root=results/expected_graph/ba_s$arg; o=$root/$st/seed$arg; mkdir -p $o
  if [ -f $o/accepted.flag ] || [ -f $o/rejected.flag ]; then echo "[$(date +%T)] skip $unit (decided)"; continue; fi
  export BLOG_OUT=$root BLOG_SEED=$arg  # blog.py's layout: ROOT/SETTING/seedS
  echo "[$(date +%T)] start $unit on GPU $GPU"
  # targets live on this host's local disk; $o/target.npy is a symlink to it (another host sees it dangling and recomputes)
  [ -e $o/target.npy ] || { mkdir -p $SCR/$o; ln -sfn $SCR/$o/target.npy $o/target.npy; }
  [ -f $o/target.npy ] || $GPY -I scripts/sampled_target/expected_graph.py setup $g $arg $st > $o/setup.log 2>&1
  for s in 0 1 2; do
    [ -f $o/opt_s$s.npz ] && continue
    wait_free
    CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/sampled_target/blog.py optimum $st $s > $o/optimum_$s.log 2>&1
  done
  $PY -I scripts/overnight/stage.py accept $st >> $o/accept.log 2>&1
  # owner, 2026-12-11: free the quota once a unit is decided; target.npy is regenerated exactly by setup + target
  if [ -f $o/accepted.flag ] || [ -f $o/rejected.flag ]; then
    case "$o" in results/sampled_target/blog/defaults/seed0) ;; *) rm -f "$(readlink -f $o/target.npy)" $o/target.npy && echo "[$(date +%T)] removed $o/target.npy" ;; esac
  fi
  echo "[$(date +%T)] done $unit"
done
