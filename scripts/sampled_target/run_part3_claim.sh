#!/bin/bash
# Shared-pool version of run_part3.sh (owner, 2026-12-18: move ember's queued optima to cinder once cinder's own lanes
# finish). Same per-unit steps and environments as run_part3.sh; differences:
#   - a lane claims a unit with an atomic `mkdir ROOT/SETTING/seedS/claim.d` and skips units another lane has claimed,
#     so lanes on several hosts can walk one unit list without running a unit twice;
#   - the solution file is checked again after waiting for the GPU (a lane restarted under a still-running start
#     must not repeat it);
#   - if any start exits non-zero (e.g. out of memory on an 11 GB card) the unit is not sent to acceptance: the claim
#     is released, the failure logged, and the lane moves on, so a failed start can never write rejected.flag.
# Usage (shared /nobackup): scripts/sampled_target/run_part3_claim.sh GPU UNIT [UNIT ...]   (UNIT as in run_part3.sh)
set -u
cd /nobackup/gogandhi/alt_smooth
PY=/nobackup/gogandhi/alt_means_sans_k/.venv-toy/bin/python
SCR=/tmp/gogandhi_alt_smooth
GPY=/nobackup/gogandhi/alt_means_sans_k/.venv/bin/python
GPU=$1; shift
me=$(hostname -s):$GPU
case "$me" in ash:[0-3]|ember:[01]|cinder:[0-3]) ;; *) echo "$me refused"; exit 1 ;; esac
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
  mkdir $o/claim.d 2>/dev/null || { echo "[$(date +%T)] skip $unit (claimed by $(cat $o/claim.d/owner 2>/dev/null))"; continue; }
  echo $me > $o/claim.d/owner
  echo "[$(date +%T)] start $unit on GPU $GPU"
  [ -f $o/setup.npz ] || $GPY -I scripts/sampled_target/blog.py setup $st > $o/setup.log 2>&1
  [ -e $o/target.npy ] || { mkdir -p $SCR/$o; ln -sfn $SCR/$o/target.npy $o/target.npy; }
  [ -f $o/target.npy ] || CUDA_VISIBLE_DEVICES= $PY -I scripts/sampled_target/blog.py target $st > $o/target.log 2>&1
  ok=1
  for s in 0 1 2; do
    [ -f $o/opt_s$s.npz ] && continue
    wait_free
    [ -f $o/opt_s$s.npz ] && continue
    CUDA_VISIBLE_DEVICES=$GPU $PY -I scripts/sampled_target/blog.py optimum $st $s > $o/optimum_$s.log 2>&1 || { ok=0; break; }
  done
  if [ $ok = 0 ]; then
    mv $o/optimum_$s.log $o/optimum_${s}_failed_$(hostname -s).log
    rm -rf $o/claim.d; echo "[$(date +%T)] FAILED start $s of $unit on $me; claim released"; continue
  fi
  $PY -I scripts/overnight/stage.py accept $st >> $o/accept.log 2>&1
  if [ -f $o/accepted.flag ] || [ -f $o/rejected.flag ]; then
    case "$o" in results/sampled_target/blog/defaults/seed0) ;; *) rm -f "$(readlink -f $o/target.npy)" $o/target.npy && echo "[$(date +%T)] removed $o/target.npy" ;; esac
  fi
  echo "[$(date +%T)] done $unit"
done
