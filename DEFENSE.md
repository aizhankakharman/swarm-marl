# Подготовка к защите / Defense cheat sheet

## 1. Перед защитой (на своём Mac, один раз)

```bash
cd swarm_marl
pip3 install -r requirements.txt
python3 demo.py --corridor --compare --baseline rvo --seed 7   # должно открыться окно с анимацией
```

Обученные модели уже лежат в `runs/`, результаты — в `results/`.
Переобучать перед защитой **не нужно** (если захотите: `./run_all.sh`, ~25–30 минут).

## 2. Живое демо во время защиты (1–2 минуты)

| Шаг | Команда | Что сказать (English) |
|---|---|---|
| 1 | `python3 demo.py --corridor --compare --baseline rvo --seed 7` | “Left: RVO from the ORCA family. The robots stop at the wall. Right: our MAPPO — the robots pass one by one, all 4 arrive in 44 steps.” |
| 1b | `python3 demo.py --compare --seed 3` | “Random map. Left: APF — the green robot is trapped. Right: MAPPO — all 4 arrive in 48 steps.” |
| 2 | `python3 demo.py --agents 8` | “The same model, trained with 4 robots, now controls 8 robots. No retraining.” |
| 3 (если просят) | `python3 evaluate.py` | “This runs all tests for every method.” (долго, ~20 минут — лучше показать `results/results.json`) |
| запасной вариант | открыть `results/video_corridor.mp4`, `results/video_random.mp4`, `results/video_swarm8.mp4` | красивые видео 1080p — если Python не запустился, или просто для показа |

## 3. Главные числа (выучить)

* **Коридор** (критерий из мидтерма): MAPPO + curriculum **90.0%** · RVO **0.6%** · APF + escape **7.6%** · MAPPO без curriculum **5.8%**
* Критерий «beat ORCA on success» — **выполнен**; «no more collisions» — **не выполнен** (0.20 против 0.01 столкновения на робота)
* **Случайные карты**: MAPPO **88.3%** · IPPO **86.4%** · без датчиков соседей **74.0%** · APF + escape **53.2%** · RVO **20.8%** · APF **19.0%**
* Столкновения робот–робот: **0.33** (MAPPO) против **8.78** (без датчиков соседей) → в 27 раз больше
* 8 роботов: MAPPO **72.0%**, APF + escape **23.2%** · 16 роботов: MAPPO **24.3%**, IPPO **33.8%**, правила ≤ 2.6%
* 5 seeds × 500 тестовых эпизодов, 95% CI; 23 запуска обучения, 3–5 минут каждый

## 4. Вероятные вопросы и короткие ответы (English)

**Why MAPPO and not DQN / Q-learning?**
DQN for many agents is unstable, because other agents also change (non-stationary). PPO is stable, and MAPPO is a strong standard for cooperative multi-agent tasks (Yu et al., 2022).

**What is the difference between MAPPO and IPPO?**
Both share one actor. In MAPPO the critic sees the global state during training; in IPPO the critic sees only the local view. After training they work the same way, with local information only.

**Your MAPPO is not better than IPPO. Why?**
Yes, they are equal within the 95% confidence interval, and IPPO is even better with 16 robots. This agrees with de Witt et al. (2020): independent PPO with shared parameters is often as strong. Our task is mostly local, so the central critic gives little extra information.

**Why did you not use VMAS / BenchMARL as in the proposal?**
VMAS is built for GPUs; we had only laptop CPUs. Our own NumPy simulator runs 16 worlds in parallel and one training run takes 3–5 minutes, so we could do 23 runs with 5 seeds. The ideas are the same: 2-D robots, LiDAR, local observations.

**Why RVO and not ORCA?**
RVO is the same family of methods (van den Berg). ORCA solves a linear program over continuous velocities; our robots have 9 discrete moves, so the sampling version (RVO) is the natural choice.

**Why do rule-based methods fail in the corridor?**
The goal is behind the wall. APF and RVO move straight to the goal, so the robots stop at the wall and cannot find the passage. MAPPO learned to search for the passage and to take turns.

**Did you meet your success criterion?**
Half. We beat the ORCA family on success (90.0% vs 0.6%), but we have more collisions (0.20 vs 0.01 per robot). RVO robots mostly stand at the wall, so they rarely touch anything.

**Why do learned robots collide more than APF + escape?**
APF pushes robots away very strongly, so it rarely touches anything, but it often gets stuck. RL learned to take small risks to reach the goal. A safety layer could fix this — it is our next step.

**How do you know the model did not just memorize the maps?**
Every episode has a new random map. The test maps use seed 12345, which was never used in training.

**What is the curriculum?**
Stage 1: 800 PPO updates on open random maps. Stage 2: 400 more updates where half of the maps are corridors. Without stage 2, MAPPO solves only 5.8% of corridors.

**Why your own simulator and not a ready library?**
We needed fast parallel simulation on a laptop CPU and full control of sensors and rewards. Our simulator runs 16 worlds at the same time with NumPy.

**What is the reward?**
+1 for each metre closer to the goal, +3 on arrival, −2 for hitting a robot, −1 for hitting an obstacle, −0.1 for hitting a wall, −0.01 each step.

**How does one model work for 8 robots?**
All robots share one network, and each robot sees only its 3 nearest neighbours, so the input size does not depend on the swarm size.

**What is APF?**
Artificial Potential Field (Khatib, 1986): the goal pulls the robot, obstacles and other robots push it away. Its known problem is local minima — the robot gets stuck between obstacles.

**What would you do next?**
Safety layer (control barrier functions), attention over all neighbours, continuous actions and noisy sensors, then a physics simulator and real robots.

## 5. Кто что рассказывает (предложение)

* Дана: слайды 1–7 (задача, изменения относительно мидтерма, среда, метод, план оценки, обучение)
* Айжан: слайды 8–16 (результаты, коридор, абляция, масштабирование, демо, ограничения, выводы)
