"""Global route guidance for the trained MAPPO actor (no retraining).

A planner computes, for every robot, the shortest *walking* distance to its goal around the
obstacles (a geodesic distance field on a 5 cm grid). At each step the robot is shown a nearby
waypoint instead of the far goal: the visible point within 1.5 m that is closest to the goal by
that walking distance. MAPPO still does the local driving and the collision avoidance.
"""
import numpy as np
from skimage.graph import MCP_Geometric

RES = 0.05

def occupancy(env, e):
    n = int(round(env.L / RES)); xs = (np.arange(n) + .5) * RES
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    occ = np.zeros((n, n), bool)
    m = env.r + 0.08                                   # robot radius + safety margin
    occ |= (X < m) | (Y < m) | (X > env.L - m) | (Y > env.L - m)
    for c, r in zip(env.obs_c[e], env.obs_r[e]):
        if r > 0: occ |= (X - c[0])**2 + (Y - c[1])**2 < (r + m)**2
    return occ

def dist_field(occ, goal):
    cost = np.where(occ, 1e6, 1.0)
    g = tuple(np.clip((goal / RES).astype(int), 0, occ.shape[0] - 1))
    d, _ = MCP_Geometric(cost).find_costs([g]); return d * RES

def clear(env, e, p, q):
    v = q - p; L2 = (v**2).sum() + 1e-12
    for c, r in zip(env.obs_c[e], env.obs_r[e]):
        if r <= 0: continue
        t = np.clip(np.dot(c - p, v) / L2, 0, 1)
        if np.linalg.norm(p + t*v - c) < r + env.r + 0.03: return False
    return True

ANG = np.arange(24) * 2*np.pi/24
CAND = np.concatenate([np.stack([np.cos(ANG), np.sin(ANG)], -1) * d for d in (0.5, 1.0, 1.5)])

class Guide:
    def __init__(self, env):
        self.env = env
        self.D = [[dist_field(occupancy(env, e), env.goal[e, i]) for i in range(env.N)] for e in range(env.E)]
    def waypoints(self):
        env = self.env; W = env.goal.copy(); n = self.D[0][0].shape[0]
        for e in range(env.E):
            for i in range(env.N):
                if env.done[e, i]: continue
                p, g = env.pos[e, i], env.goal[e, i]
                if clear(env, e, p, g): continue           # goal visible: aim at it directly
                best, bd = g, np.inf
                for q in p + CAND:
                    if np.any(q < env.r) or np.any(q > env.L - env.r): continue
                    k = np.clip((q / RES).astype(int), 0, n - 1); d = self.D[e][i][k[0], k[1]]
                    if d < bd and clear(env, e, p, q): best, bd = q, d
                W[e, i] = best
        return W

def guided_obs(env, guide):
    real = env.goal; env.goal = guide.waypoints()
    try: return env.observe()
    finally: env.goal = real


from swarm_env import _DIRS

class Rescue:
    """Stuck detector: if a robot's walking distance to its goal has not dropped by 0.25 m
    in the last 20 steps (and no other robot is within 1 m), the planner drives it for 6 steps along the route, then MAPPO takes over."""
    def __init__(self, env, guide, window=20, need=0.3, hold=6):
        self.env, self.g, self.window, self.need, self.hold = env, guide, window, need, hold
        self.hist = []; self.left = np.zeros((env.E, env.N), int); self.n_rescues = 0
    def geo(self):
        env = self.env; n = self.g.D[0][0].shape[0]; k = np.clip((env.pos / RES).astype(int), 0, n-1)
        return np.array([[self.g.D[e][i][k[e,i,0], k[e,i,1]] for i in range(env.N)] for e in range(env.E)])
    def act(self, actions, W):
        env = self.env; d = self.geo(); self.hist.append(d)
        if len(self.hist) > self.window:
            old = self.hist[-self.window - 1]
            stuck = (old - d < self.need) & ~env.done & (self.left == 0)
            # a robot that is waiting for a neighbour is not stuck: leave it to MAPPO
            P = env.pos; dd = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1) + np.eye(env.N) * 99
            busy = (dd < 1.0) & ~env.done[:, None, :]
            stuck &= ~busy.any(-1)
            self.n_rescues += int(stuck.sum()); self.left[stuck] = self.hold
        act = actions.copy()
        for e, i in zip(*np.nonzero(self.left)):
            v = W[e, i] - env.pos[e, i]
            if np.linalg.norm(v) < 1e-6: continue
            best, bs = 0, -9
            for k in range(1, 9):
                q = env.pos[e, i] + _DIRS[k] * env.speed
                if not clear(env, e, env.pos[e, i], q): continue
                if any(np.linalg.norm(q - env.pos[e, j]) < 2*env.r + 0.3 for j in range(env.N) if j != i): continue
                s = np.dot(_DIRS[k], v) / np.linalg.norm(v)
                if s > bs: best, bs = k, s
            act[e, i] = best
        self.left = np.maximum(self.left - 1, 0)
        return act
