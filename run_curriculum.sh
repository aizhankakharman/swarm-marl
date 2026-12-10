#!/bin/bash
# Curriculum stage 2 (proposal: open arena -> corridor): start from each stage-1
# model and train 400 more PPO updates on mixed maps (50% corridor).
cd "$(dirname "$0")"
for s in 0 1 2 3 4; do
  echo "--algo mappo --seed $s --curriculum --updates 400"
  echo "--algo ippo --seed $s --curriculum --updates 400"
done | TORCH_THREADS=1 xargs -P 2 -I{} sh -c 'python3 ppo.py {} > "logs/curr_$(echo {} | tr -d " -").log" 2>&1'
