#!/bin/bash
# Seeds 3 and 4 for MAPPO and IPPO (proposal: 5 seeds per method)
cd "$(dirname "$0")"
for s in 3 4; do echo "--algo mappo --seed $s"; echo "--algo ippo --seed $s"; done | \
  TORCH_THREADS=1 xargs -P 2 -I{} sh -c 'python3 ppo.py {} > "logs/$(echo {} | tr -d " -").log" 2>&1'
