"""
SwarmNavEnv — a vectorized multi-agent swarm navigation environment.

N robots move in a 2D square arena with random circular obstacles.
Every robot has its own goal. Robots only see LOCAL information
(their goal direction, the k nearest neighbours inside a sensing radius,
and the k nearest obstacles), which is the classic swarm-robotics setting.

The environment runs E independent copies in parallel (numpy arrays of
shape [E, N, ...]) so that PPO can collect experience quickly on a CPU.
"""
import numpy as np

# 9 discrete actions: stay + 8 compass directions
_DIRS = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
                  [1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float64)
_DIRS[5:] /= np.sqrt(2.0)
N_ACTIONS = len(_DIRS)


class SwarmNavEnv:
    def __init__(self, n_envs=16, n_agents=4, n_obstacles=4, arena=10.0,
                 max_steps=150, agent_radius=0.25, goal_radius=0.4,
                 sense_radius=3.0, k_neighbors=3, speed=0.25,
                 blind=False, seed=0, scenario="random", corridor_prob=0.5):
        # scenario: "random"   – 4 random round obstacles (main benchmark)
        #           "corridor" – a wall with one narrow passage; half of the robots
        #                        start on each side and must swap sides (bottleneck)
        #           "mixed"    – each episode is corridor with prob. corridor_prob
        #                        (used for the open-arena -> corridor curriculum)
        assert scenario in ("random", "corridor", "mixed")
        self.scenario, self.corridor_prob = scenario, corridor_prob
        self.n_obst = n_obstacles
        self.E, self.N = n_envs, n_agents
        self.M = n_obstacles if scenario == "random" else 60   # obstacle slots
        self.L, self.T = arena, max_steps
        self.r, self.gr = agent_radius, goal_radius
        self.sense, self.kn = sense_radius, k_neighbors
        self.speed = speed
        self.blind = blind              # ablation: robot cannot sense neighbours
        self.rng = np.random.default_rng(seed)

        # reward weights
        self.w_progress = 1.0
        self.r_goal = 3.0
        self.r_collide_agent = -2.0
        self.r_collide_obst = -1.0
        self.r_wall = -0.1
        self.r_time = -0.01

        self.n_rays = 16
        ang = np.arange(self.n_rays) * 2 * np.pi / self.n_rays
        self.rays = np.stack([np.cos(ang), np.sin(ang)], -1)          # [R,2]
        self.obs_dim = 5 + 6 * self.kn + self.n_rays + 2
        self.state_dim = self.obs_dim + 5 * self.N   # agent-specific global state

        E, N, M = self.E, self.N, self.M
        self.pos = np.zeros((E, N, 2))
        self.goal = np.zeros((E, N, 2))
        self.start = np.zeros((E, N, 2))
        self.obs_c = np.zeros((E, M, 2))
        self.obs_r = np.zeros((E, M))
        self.done = np.zeros((E, N), dtype=bool)   # agent reached its goal
        self.last_move = np.zeros((E, N, 2))
        self.t = np.zeros(E, dtype=np.int64)
        self.path_len = np.zeros((E, N))
        self.arrive_t = np.full((E, N), -1)
        self.n_coll_agent = np.zeros(E)   # collision events (pairs)
        self.n_coll_obst = np.zeros(E)
        self.kind = np.zeros(E, dtype=np.int64)   # 0 random map, 1 corridor

    # ------------------------------------------------------------------ reset
    def _sample_layout(self, e):
        L, r = self.L, self.r
        corridor = self.scenario == "corridor" or (
            self.scenario == "mixed" and self.rng.random() < self.corridor_prob)
        self.kind[e] = 1 if corridor else 0
        self.obs_c[e] = -100.0          # unused slots: far away, radius 0
        self.obs_r[e] = 0.0
        if corridor:
            self._sample_corridor(e)
            return
        # obstacles in the middle part of the arena
        for m in range(self.n_obst):
            self.obs_r[e, m] = self.rng.uniform(0.6, 1.1)
            self.obs_c[e, m] = self.rng.uniform(2.5, L - 2.5, size=2)

        def free(p, others, min_gap):
            d = np.linalg.norm(self.obs_c[e] - p, axis=1) - self.obs_r[e]
            if np.any(d < r + 0.3):
                return False
            return all(np.linalg.norm(p - q) >= min_gap for q in others)

        starts, goals = [], []
        for _ in range(self.N):
            for _try in range(500):
                s = self.rng.uniform(r + 0.2, L - r - 0.2, size=2)
                g = self.rng.uniform(r + 0.2, L - r - 0.2, size=2)
                if (np.linalg.norm(s - g) >= 5.0 and free(s, starts, 1.0)
                        and free(g, goals, 1.2)):
                    break
            starts.append(s)
            goals.append(g)
        self.pos[e] = np.array(starts)
        self.start[e] = self.pos[e]
        self.goal[e] = np.array(goals)

    def _sample_corridor(self, e):
        """Vertical wall (3 columns of small posts, 1.2 m thick) at the centre with
        ONE passage of 1.1 m clear width: only one robot (0.5 m) fits at a time."""
        L, r = self.L, self.r
        gy = self.rng.uniform(3.5, L - 3.5)
        m = 0
        for x in (4.4, 5.0, 5.6):
            for y in np.arange(0.25, L, 0.5):
                if abs(y - gy) < 0.85:
                    continue
                self.obs_c[e, m] = (x, y)
                self.obs_r[e, m] = 0.3
                m += 1
        starts, goals = [], []
        for i in range(self.N):
            left = i % 2 == 0           # half go left->right, half right->left
            for _try in range(500):
                sx = self.rng.uniform(0.6, 3.4); gx = self.rng.uniform(6.6, 9.4)
                if not left:
                    sx, gx = L - sx, L - gx
                s_ = np.array([sx, self.rng.uniform(0.6, L - 0.6)])
                g_ = np.array([gx, self.rng.uniform(0.6, L - 0.6)])
                if (all(np.linalg.norm(s_ - q) >= 1.0 for q in starts)
                        and all(np.linalg.norm(g_ - q) >= 1.2 for q in goals)):
                    break
            starts.append(s_); goals.append(g_)
        self.pos[e] = np.array(starts)
        self.start[e] = self.pos[e]
        self.goal[e] = np.array(goals)

    def reset_idx(self, idx):
        for e in idx:
            self._sample_layout(e)
        self.done[idx] = False
        self.last_move[idx] = 0.0
        self.t[idx] = 0
        self.path_len[idx] = 0.0
        self.arrive_t[idx] = -1
        self.n_coll_agent[idx] = 0
        self.n_coll_obst[idx] = 0

    def reset(self):
        self.reset_idx(np.arange(self.E))
        return self.observe()

    # ------------------------------------------------------------ observation
    def observe(self):
        E, N, L = self.E, self.N, self.L
        rel_goal = self.goal - self.pos                          # [E,N,2]
        dist_goal = np.linalg.norm(rel_goal, axis=-1, keepdims=True)
        feats = [rel_goal / L, dist_goal / L, self.pos / L]      # 5

        # k nearest neighbours inside sensing radius
        rel = self.pos[:, None, :, :] - self.pos[:, :, None, :]  # [E,N,N,2] j - i
        d = np.linalg.norm(rel, axis=-1)
        d = d + np.eye(N)[None] * 1e9                           # ignore self
        order = np.argsort(d, axis=-1)[:, :, :self.kn]
        kn = min(self.kn, N - 1)
        # per neighbour: relative position, relative velocity, parked flag, seen flag
        nb = np.zeros((E, N, self.kn, 6))
        if kn > 0:
            idx = order[:, :, :kn]
            rel_k = np.take_along_axis(rel, idx[..., None], axis=2)
            d_k = np.take_along_axis(d, idx, axis=2)
            relv = self.last_move[:, None, :, :] - self.last_move[:, :, None, :]
            relv_k = np.take_along_axis(relv, idx[..., None], axis=2)
            parked = np.take_along_axis(np.broadcast_to(self.done[:, None, :], (E, N, N)), idx, axis=2)
            seen = (d_k < self.sense)[..., None]
            nb[:, :, :kn, :2] = np.where(seen, rel_k / self.sense, 0.0)
            nb[:, :, :kn, 2:4] = np.where(seen, relv_k / self.speed, 0.0)
            nb[:, :, :kn, 4] = (seen[..., 0] & parked)
            nb[:, :, :kn, 5] = seen[..., 0]
        if self.blind:
            nb[:] = 0.0
        feats.append(nb.reshape(E, N, -1))

        # 16-ray range sensor (lidar) for obstacles and walls
        feats.append(self.lidar())
        # own last displacement (gives the policy a sense of momentum)
        feats.append(self.last_move / self.speed)
        return np.concatenate(feats, -1).astype(np.float32)

    def lidar(self):
        E, N, R, S = self.E, self.N, self.n_rays, self.sense
        u = self.rays[None, None, :, None, :]                         # [1,1,R,1,2]
        rel = (self.obs_c[:, None, :, :] - self.pos[:, :, None, :])[:, :, None]  # [E,N,1,M,2]
        Rad = (self.obs_r + self.r)[:, None, None, :]                  # [E,1,1,M]
        tc = (rel * u).sum(-1)                                         # [E,N,R,M]
        d2 = (rel ** 2).sum(-1) - tc ** 2
        hit = (d2 <= Rad ** 2) & (tc > 0)
        th = tc - np.sqrt(np.maximum(Rad ** 2 - d2, 0))
        th = np.where(hit, np.maximum(th, 0), np.inf).min(-1)          # [E,N,R]
        if not self.blind:   # other robots are also detected by the range sensor
            relr = (self.pos[:, None, :, :] - self.pos[:, :, None, :])[:, :, None]   # [E,N,1,N,2]
            tcr = (relr * u).sum(-1)
            d2r = (relr ** 2).sum(-1) - tcr ** 2
            Rr = 2 * self.r
            self_mask = np.eye(N, dtype=bool)[None, :, None, :]
            hr = (d2r <= Rr ** 2) & (tcr > 0) & ~self_mask
            thr = np.where(hr, np.maximum(tcr - np.sqrt(np.maximum(Rr ** 2 - d2r, 0)), 0), np.inf).min(-1)
            th = np.minimum(th, thr)
        # walls
        ux, uy = self.rays[:, 0], self.rays[:, 1]
        x, y = self.pos[..., 0:1], self.pos[..., 1:2]
        lo, hi = self.r, self.L - self.r
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(ux > 1e-9, (hi - x) / ux, np.where(ux < -1e-9, (lo - x) / ux, np.inf))
            ty = np.where(uy > 1e-9, (hi - y) / uy, np.where(uy < -1e-9, (lo - y) / uy, np.inf))
        t = np.minimum(th, np.minimum(tx, ty))
        return 1.0 - np.clip(t, 0, S) / S                              # 1 = touching, 0 = free

    def global_state(self, obs):
        """Agent-specific global state for the centralized critic (MAPPO)."""
        E, N, L = self.E, self.N, self.L
        allinfo = np.concatenate([self.pos / L, (self.goal - self.pos) / L,
                                  self.done[..., None]], -1).reshape(E, 1, N * 5)
        return np.concatenate([obs, np.repeat(allinfo, N, 1)], -1).astype(np.float32)

    # ------------------------------------------------------------------- step
    def step(self, actions):
        """actions: int array [E,N]. Returns obs, reward[E,N], agent_done[E,N],
        env_done[E], alive_before[E,N]."""
        alive = ~self.done
        old = self.pos.copy()
        old_d = np.linalg.norm(self.goal - old, axis=-1)
        move = _DIRS[actions] * self.speed * alive[..., None]
        new = old + move
        reward = np.full((self.E, self.N), self.r_time)

        # walls
        clipped = np.clip(new, self.r, self.L - self.r)
        hit_wall = np.any(clipped != new, axis=-1)
        new = clipped
        reward += self.r_wall * hit_wall

        # obstacles: blocked move
        gap = np.linalg.norm(new[:, :, None] - self.obs_c[:, None], axis=-1) - self.obs_r[:, None] - self.r
        hit_obst = np.any(gap < 0, axis=-1) & alive
        new = np.where(hit_obst[..., None], old, new)
        reward += self.r_collide_obst * hit_obst
        self.n_coll_obst += hit_obst.sum(1)

        # agent–agent collisions: both robots blocked
        hit_agent = np.zeros((self.E, self.N), dtype=bool)
        for _ in range(2):
            dd = np.linalg.norm(new[:, :, None] - new[:, None], axis=-1) + np.eye(self.N)[None] * 1e9
            pair = dd < 2 * self.r
            h = np.any(pair, axis=-1)
            if not h.any():
                break
            if _ == 0:
                hit_agent = h
                self.n_coll_agent += np.triu(pair, 1).sum((1, 2))
            new = np.where(h[..., None], old, new)
        reward += self.r_collide_agent * (hit_agent & alive)

        self.last_hit = (hit_agent | hit_obst) & alive      # for rendering only
        self.path_len += np.linalg.norm(new - old, axis=-1)
        self.last_move = new - old
        self.pos = new
        new_d = np.linalg.norm(self.goal - new, axis=-1)
        reward += self.w_progress * (old_d - new_d) * alive

        arrived = (new_d < self.gr) & alive
        reward += self.r_goal * arrived
        self.t += 1
        self.arrive_t = np.where(arrived, self.t[:, None], self.arrive_t)
        self.done |= arrived

        env_done = self.done.all(1) | (self.t >= self.T)
        agent_done = arrived | (alive & env_done[:, None])
        reward = reward * alive
        return self.observe(), reward.astype(np.float32), agent_done, env_done, alive

    def stats(self, idx):
        """Episode metrics for finished envs idx (call before reset_idx)."""
        out = []
        for e in idx:
            straight = np.linalg.norm(self.goal[e] - self.start[e], axis=-1)
            arr = self.done[e]
            eff = (straight[arr] / np.maximum(self.path_len[e][arr], 1e-6)).tolist()
            out.append(dict(success=bool(arr.all()), arrived_frac=float(arr.mean()), kind=int(self.kind[e]),
                            coll_agent=float(self.n_coll_agent[e]),
                            coll_obst=float(self.n_coll_obst[e]),
                            makespan=int(self.arrive_t[e].max()) if arr.all() else None,
                            efficiency=eff))
        return out
