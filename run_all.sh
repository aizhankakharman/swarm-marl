#!/bin/bash
# Train every learned variant with 3 seeds (2 runs in parallel, 1 CPU thread each).
cd "$(dirname "$0")"
mkdir -p logs runs
for s in 0 1 2; do
  echo "--algo mappo --seed $s"
  echo "--algo ippo --seed $s"
  echo "--algo mappo --blind --seed $s"
done | TORCH_THREADS=1 xargs -P 2 -I{} sh -c 'python3 ppo.py {} > "logs/$(echo {} | tr -d " -").log" 2>&1'
