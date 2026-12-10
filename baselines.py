"""Non-learning baselines.

1. RandomPolicy  – uniform random actions (lower bound).
2. APFPolicy     – Artificial Potential Field (Khatib, 1986), the classic
                   hand-designed swarm navigation controller:
                   goal attracts, neighbours and obstacles repel.
"""
import numpy as np
from swarm_env import _DIRS


class RandomPolicy:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env, obs):
        return self.rng.integers(0, len(_DIRS), size=(env.E, env.N))


class APFPolicy:
    name = "APF (Khatib 1986)"

    # gains chosen by a small grid search on held-out layouts (best success rate)
    def __init__(self, k_att=1.0, k_rep_agent=0.6, k_rep_obst=0.1, d0_agent=1.2, d0_obst=1.0):
        self.k_att, self.k_ra, self.k_ro = k_att, k_rep_agent, k_rep_obst
        self.d0a, self.d0o = d0_agent, d0_obst

    def act(self, env, obs):
        to_goal = env.goal - env.pos
        dg = np.linalg.norm(to_goal, axis=-1, keepdims=True) + 1e-8
        F = self.k_att * to_goal / dg                                   # unit attraction

        # repulsion from other robots
        rel = env.pos[:, :, None] - env.pos[:, None]                    # i - j
        d = np.linalg.norm(rel, axis=-1) + np.eye(env.N)[None] * 1e9
        gap = np.maximum(d - 2 * env.r, 1e-3)
        mag = np.where(gap < self.d0a, self.k_ra * (1 / gap - 1 / self.d0a) / gap ** 2, 0.0)
        F += (mag[..., None] * rel / d[..., None]).sum(2)

        # repulsion from obstacles
        relo = env.pos[:, :, None] - env.obs_c[:, None]
        cd = np.linalg.norm(relo, axis=-1) + 1e-8
        gapo = np.maximum(cd - env.obs_r[:, None] - env.r, 1e-3)
        mago = np.where(gapo < self.d0o, self.k_ro * (1 / gapo - 1 / self.d0o) / gapo ** 2, 0.0)
        F += (mago[..., None] * relo / cd[..., None]).sum(2)

        F = self.modify_force(env, F)
        score = F @ _DIRS[1:].T                                           # best of 8 directions
        a = score.argmax(-1) + 1
        return a

    def modify_force(self, env, F):
        return F


class APFEscapePolicy(APFPolicy):
    """APF + local-minimum escape: when a robot has not made progress for a
    few steps it follows the obstacle boundary (force rotated by +-90 deg) for
    a while. This is the usual practical fix for APF oscillations."""
    name = "APF + escape"

    def __init__(self, stuck_window=6, escape_steps=10, seed=0, **kw):
        super().__init__(**kw)
        self.win, self.esc = stuck_window, escape_steps
        self.rng = np.random.default_rng(seed)
        self.hist, self.timer, self.sign = [], None, None

    def modify_force(self, env, F):
        if self.timer is None or self.timer.shape != (env.E, env.N) or env.t.max() == 0:
            self.hist, self.timer = [], np.zeros((env.E, env.N), int)
            self.sign = np.ones((env.E, env.N))
        self.hist.append(env.pos.copy())
        self.hist = self.hist[-self.win - 1:]
        if len(self.hist) > self.win:
            moved = np.linalg.norm(self.hist[-1] - self.hist[0], axis=-1)
            stuck = (moved < 0.3) & (~env.done) & (self.timer == 0)
            self.sign = np.where(stuck, self.rng.choice([-1.0, 1.0], size=stuck.shape), self.sign)
            self.timer = np.where(stuck, self.esc, self.timer)
        rot = np.stack([-F[..., 1], F[..., 0]], -1) * self.sign[..., None]
        esc = self.timer > 0
        self.timer = np.maximum(self.timer - 1, 0)
        return np.where(esc[..., None], rot + 0.3 * F, F)


def _time_to_collision(p, w, R):
    """Earliest t >= 0 with |p - w t| = R (p: relative position, w: relative
    velocity, per step). inf if no collision ahead, 0 if already overlapping."""
    pp = (p * p).sum(-1)
    pw = (p * w).sum(-1)
    ww = (w * w).sum(-1) + 1e-12
    disc = pw ** 2 - ww * (pp - R ** 2)
    t = (pw - np.sqrt(np.maximum(disc, 0))) / ww
    t = np.where((disc < 0) | (pw <= 0), np.inf, t)
    # already inside the safety radius: only moving closer counts as a collision
    return np.where(pp < R ** 2, np.where(pw > 0, 0.0, np.inf), np.maximum(t, 0.0))


class RVOPolicy:
    """Reciprocal Velocity Obstacles, sampling version (van den Berg et al.,
    2008), the predecessor of ORCA (van den Berg et al., 2011).
    Each robot tests every allowed velocity and picks the one that minimises
        weight / time_to_collision + |v_pref - v| / speed
    assuming every neighbour takes half of the avoidance effort (reciprocity)."""
    name = "RVO (ORCA family)"

    def __init__(self, weight=2.0, margin=0.05, horizon=6.0):   # tuned by grid search
        self.w, self.margin, self.h = weight, margin, horizon

    def act(self, env, obs):
        V = _DIRS * env.speed                                   # [K,2] candidates
        to_goal = env.goal - env.pos
        dg = np.linalg.norm(to_goal, axis=-1, keepdims=True) + 1e-8
        v_pref = to_goal / dg * np.minimum(env.speed, dg)       # [E,N,2]
        v_cur = env.last_move                                   # [E,N,2]
        cand = V[None, None]                                    # [1,1,K,2]

        # neighbours (reciprocal): w = 2v - v_i - v_j, relative pos p = p_j - p_i
        p = (env.pos[:, None, :, :] - env.pos[:, :, None, :])[:, :, None]            # [E,N,1,N,2]
        w = 2 * cand[:, :, :, None] - v_cur[:, :, None, None] - v_cur[:, None, None, :]  # [E,N,K,N,2]
        ttc_a = _time_to_collision(p, w, 2 * env.r + self.margin)                   # [E,N,K,N]
        ttc_a = np.where(np.eye(env.N, dtype=bool)[None, :, None, :], np.inf, ttc_a)
        # static obstacles: w = v
        po = (env.obs_c[:, None, :, :] - env.pos[:, :, None, :])[:, :, None]         # [E,N,1,M,2]
        R = (env.obs_r + env.r + self.margin)[:, None, None, :]
        ttc_o = _time_to_collision(po, np.broadcast_to(cand[:, :, :, None], po.shape[:2] + (len(V),) + po.shape[3:]), R)
        ttc_o = np.where((env.obs_r > 0)[:, None, None, :], ttc_o, np.inf)
        ttc = np.minimum(ttc_a.min(-1), ttc_o.min(-1))                               # [E,N,K]
        ttc = np.where(ttc > self.h, np.inf, ttc)
        cost = self.w / np.maximum(ttc, 1e-3) + np.linalg.norm(v_pref[:, :, None] - cand, axis=-1) / env.speed
        return cost.argmin(-1)
