# Multi-Agent Reinforcement Learning for Autonomous Swarm Robot Navigation

KBTU · SIS team project (endterm) · Iyembergen Dana, Kakharman Aizhan

**browser:** [https://aizhankakharman.github.io/swarm-playground/](https://aizhankakharman.github.io/swarm-marl/web/)

![Corridor demo: RVO gets stuck, MAPPO passes one by one](results/video_corridor.gif)

A swarm of robots must reach individual goals in a 2D arena with obstacles,
using **only local sensing**, without colliding with each other or with obstacles.
We train one shared policy with **MAPPO** (centralized critic, decentralized actors)
and compare it with **IPPO**, an ablation without neighbour sensing, **RVO** (ORCA family)
and two **Artificial Potential Field** controllers — on random maps and in a **narrow corridor**.

## Install

```bash
pip install -r requirements.txt        # numpy, torch, matplotlib
```

## Run (in this order)

```bash
./run_all.sh            # stage 1: MAPPO, IPPO, ablation × seeds 0-2 (~25 min)
./run_extra_seeds.sh    # stage 1: MAPPO, IPPO seeds 3-4
./run_curriculum.sh     # stage 2: open arena -> 50% corridor maps, 5 seeds × 2 algos
python evaluate.py      # 500 held-out episodes: random maps, corridor, 2/4/8/16 robots
python make_plots.py    # figures -> results/
python demo.py --corridor --compare --baseline rvo --seed 7   # corridor: RVO vs MAPPO
python demo.py --compare --seed 3                             # random map: APF+escape vs MAPPO
python demo.py --agents 8                                     # trained with 4, run with 8
```

Train one model only: `python ppo.py --algo mappo --seed 0` (≈5 min).

## Files

| File | What it does |
|---|---|
| `swarm_env.py` | Vectorized multi-robot environment (obstacles, 16-ray range sensor, neighbour sensing, rewards, metrics) |
| `baselines.py` | Random, APF (Khatib 1986), APF + local-minimum escape, RVO (van den Berg 2008, ORCA family) |
| `ppo.py` | MAPPO / IPPO with parameter sharing (PyTorch) |
| `evaluate.py` | Fixed-seed evaluation, metrics, scalability test → `results/results.json` |
| `make_plots.py` | Charts for the slides |
| `demo.py` | Animated demo (live window or `--save demo.mp4`) |
| `web/index.html` | Browser playground: the trained MAPPO actor + the simulator ported to JavaScript (checked step-by-step against Python). Open the file in any browser. Rebuild with `python web/export_weights.py` |
| `render_video.py` | Polished 1080p/60 fps demo videos (cairo): `python render_video.py all` → `results/video_*.mp4` (needs `pip install cairocffi`; on a Mac also `brew install cairo`) |

## Environment

* Arena 10 × 10 m, 4 robots (radius 0.25), random layout every episode.
* **Random map**: 4 circular obstacles (radius 0.6–1.1).
* **Corridor**: a 1.2 m thick wall with one 1.1 m passage; 2 robots start on each side and must swap sides.
* Each start–goal pair is at least 5 m apart. Episode limit 150 steps, speed 0.25 m/step.
* **Action**: 9 discrete moves (stay + 8 directions).
* **Observation (local, 41 values)**: goal vector & distance, own position, last move,
  16-ray range sensor (obstacles, walls, other robots), 3 nearest neighbours within 3 m
  (relative position, relative velocity, parked flag).
* **Reward**: +1 × progress to goal, +3 on arrival, −2 robot collision, −1 obstacle collision,
  −0.1 wall, −0.01 per step.

## Metrics

Success rate (all robots arrive), arrived fraction, collisions per episode,
makespan (steps until the last robot arrives), path efficiency (straight distance / travelled distance).

## Main results (500 test episodes, mean ± 95% CI over 5 seeds)

| Method | Random maps | Corridor |
|---|---|---|
| MAPPO + curriculum (ours) | 88.0% | **90.0%** |
| MAPPO (open arena only) | **88.3%** | 5.8% |
| IPPO + curriculum | 89.1% | 90.8% |
| APF + escape | 53.2% | 7.6% |
| RVO (ORCA family) | 20.8% | 0.6% |
| APF (Khatib 1986) | 19.0% | 0.0% |

Full numbers: `results/results.json`.
