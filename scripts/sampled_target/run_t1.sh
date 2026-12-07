#!/bin/bash
# T1 (t1_gradient.py): Gensim's measured average update at the objective part and at a trained run,
# 10 CPU workers per setting, then the GPU report. Logs in results/sampled_target/blog/SETTING/t1_*.log
cd "$(dirname "$0")/../.."
for s in defaults murray sw; do
  for w in $(seq 0 9); do
    .venv/bin/python -I scripts/sampled_target/t1_gradient.py mc $s $w 10 > results/sampled_target/blog/$s/t1_mc_w$w.log 2>&1 &
  done
done
wait
for s in defaults murray sw; do
  .venv-toy/bin/python -I scripts/sampled_target/t1_gradient.py report $s > results/sampled_target/blog/$s/t1_report.log 2>&1
done
