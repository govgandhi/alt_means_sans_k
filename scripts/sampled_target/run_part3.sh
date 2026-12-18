#!/bin/bash
# Part 3 optima (analysis/walk_starts_uniform_spec.md): Gensim's tables from each seed's own corpus, 3 solver starts.
# Usage (on ash, ember or cinder; shared /nobackup): scripts/sampled_target/run_part3.sh GPU UNIT [UNIT ...]
#   GPU  = allowed per host (owner, 2026-12-10): ash 0-3, ember 0-1, cinder 0-3; anything else is refused.
#   UNIT = ROOT:GRAPH:SETTING:SEED, the blog.py stages with BLOG_OUT=ROOT, BLOG_GRAPH=GRAPH ("-" = BlogCatalog from
#          the .mat file), BLOG_SEED=SEED; outputs in ROOT/SETTING/seedSEED/.
#   BLOG_CHUNK (env, optional) = rows per block in the solver (11 GB cards; unclamped settings only).
# Per unit (target.npy removed once acceptance is decided, except BlogCatalog defaults seed 0, which t1 reads): setup (Gensim env, CPU) -> exact target (CPU, float64) -> starts 0, 1, 2 on the GPU -> acceptance.
# Before each solve the lane waits until no process of any user holds its GPU.
set -u
cd /nobackup/gogandhi/alt_smooth
PY=/nobackup/gogandhi/alt_means_sans_k/.venv-toy/bin/python  # torch 2.14.1+cu126, every optimum (spec Part 2)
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
  IFS=: read -r root graph st seed <<< "$unit"
  export BLOG_OUT=$root BLOG_SEED=$seed
  if [ "$graph" = - ]; then unset BLOG_GRAPH; else export BLOG_GRAPH=$graph; fi
  o=$root/$st/seed$seed; mkdir -p $o
  if [ -f $o/accepted.flag ] || [ -f $o/rejected.flag ]; then echo "[$(date +%T)] skip $unit (decided)"; continue; fi
  echo "[$(date +%T)] start $unit on GPU $GPU"
  [ -f $o/setup.npz ] || $GPY -I scripts/sampled_target/blog.py setup $st > $o/setup.log 2>&1
  # targets live on this host's local disk; $o/target.npy is a symlink to it (another host sees it dangling and recomputes)
  [ -e $o/target.npy ] || { mkdir -p $SCR/$o; ln -sfn $SCR/$o/target.npy $o/target.npy; }
  [ -f $o/target.npy ] || CUDA_VISIBLE_DEVICES= $PY -I scripts/sampled_target/blog.py target $st > $o/target.log 2>&1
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
