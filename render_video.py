"""High-quality demo videos (1920x1080, 60 fps) drawn with cairo.

    python render_video.py corridor   # RVO vs MAPPO+curriculum in the narrow corridor
    python render_video.py random     # APF+escape vs MAPPO on a random map
    python render_video.py swarm8     # one MAPPO policy (trained with 4) driving 8 robots
    python render_video.py all

Needs: pip install cairocffi   (and ffmpeg on the PATH)
For a quick live window during the defense use demo.py instead.
"""
import math, subprocess, sys
import numpy as np
import cairocffi as cairo
import torch

from swarm_env import SwarmNavEnv
from baselines import APFPolicy, APFEscapePolicy, RVOPolicy
from evaluate import LearnedPolicy

W, H, FPS, SUB = 1920, 1080, 60, 6          # 10 simulation steps per second, 6 frames each
BG = (0.059, 0.102, 0.2)                    # #0F1A33
FLOOR = (0.957, 0.965, 0.976)
GRID = (0.886, 0.906, 0.937)
OBST = (0.267, 0.314, 0.416)
TEXT = (0.965, 0.969, 0.957)
MUTED = (0.62, 0.67, 0.76)
GOOD = (0.10, 0.70, 0.45)
BAD = (0.93, 0.45, 0.18)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
          "#4fc3f7", "#c0ca33", "#8d6e63", "#ab47bc", "#26a69a", "#ff7043", "#5c6bc0", "#9ccc65"]
FONT = "Inter"


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ----------------------------------------------------------------- recording
def record(policy, n_agents, seed, scenario):
    env = SwarmNavEnv(n_envs=1, n_agents=n_agents, seed=seed, scenario=scenario)
    obs = env.reset()
    torch.manual_seed(seed)
    P, D, Hh, Li = [env.pos[0].copy()], [env.done[0].copy()], [np.zeros(n_agents, bool)], [1 - env.lidar()[0]]
    while True:
        obs, r, ad, ed, al = env.step(policy.act(env, obs))
        P.append(env.pos[0].copy()); D.append(env.done[0].copy())
        Hh.append(env.last_hit[0].copy()); Li.append(1 - env.lidar()[0])
        if ed[0]:
            break
    return dict(pos=np.array(P), done=np.array(D), hit=np.array(Hh), lidar=np.array(Li),
                goal=env.goal[0].copy(), obs_c=env.obs_c[0].copy(), obs_r=env.obs_r[0].copy(),
                L=env.L, r=env.r, gr=env.gr, sense=env.sense, rays=env.rays.copy(), N=n_agents)


# ------------------------------------------------------------------- drawing
def text(ctx, s, x, y, size, color, bold=False, align="left", alpha=1.0):
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    x_bearing, _, width, _, _, _ = ctx.text_extents(s)
    if align == "center":
        x -= width / 2 + x_bearing
    elif align == "right":
        x -= width + x_bearing
    ctx.set_source_rgba(*color, alpha)
    ctx.move_to(x, y)
    ctx.show_text(s)
    return width


def rounded_rect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def check_mark(ctx, cx, cy, s, color, width):
    ctx.set_source_rgb(*color)
    ctx.set_line_width(width)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(cx - 0.45 * s, cy + 0.02 * s)
    ctx.line_to(cx - 0.12 * s, cy + 0.33 * s)
    ctx.line_to(cx + 0.48 * s, cy - 0.30 * s)
    ctx.stroke()


class Panel:
    """One arena view: static layer drawn once, dynamic layer every frame."""

    def __init__(self, ep, x, y, size, title, subtitle):
        self.ep, self.x, self.y, self.S = ep, x, y, size
        self.k = size / ep["L"]
        self.title, self.subtitle = title, subtitle
        self.T = len(ep["pos"]) - 1
        self.heading = np.zeros((ep["N"], 2)); self.heading[:, 0] = 1
        self.static = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
        c = cairo.Context(self.static)
        c.set_source_rgb(*FLOOR); c.paint()
        c.set_source_rgb(*GRID); c.set_line_width(1)
        for i in range(1, int(ep["L"])):
            c.move_to(i * self.k + 0.5, 0); c.line_to(i * self.k + 0.5, size)
            c.move_to(0, i * self.k + 0.5); c.line_to(size, i * self.k + 0.5)
        c.stroke()
        live = ep["obs_r"] > 0
        for (cx, cy), r in zip(ep["obs_c"][live], ep["obs_r"][live]):        # soft shadow
            c.set_source_rgba(0, 0, 0, 0.10)
            c.arc(self.px(cx) + 4, self.py(cy) + 5, r * self.k, 0, 2 * math.pi); c.fill()
        for (cx, cy), r in zip(ep["obs_c"][live], ep["obs_r"][live]):
            c.set_source_rgb(*OBST)
            c.arc(self.px(cx), self.py(cy), r * self.k, 0, 2 * math.pi); c.fill()

    def px(self, x):
        return x * self.k

    def py(self, y):
        return self.S - y * self.k                  # y axis up

    def state(self, s):
        """Interpolated positions at simulation time s (in steps)."""
        t0 = min(int(s), self.T); t1 = min(t0 + 1, self.T); a = s - int(s) if t0 < self.T else 0.0
        P = self.ep["pos"]
        return t0, t1, a, P[t0] * (1 - a) + P[t1] * a

    def draw(self, ctx, s, time_s):
        ep, k = self.ep, self.k
        t0, t1, a, pos = self.state(s)
        finished = s >= self.T
        step_now = min(int(round(s)), self.T)

        # header
        text(ctx, self.title, self.x, self.y - 56, 22, MUTED, bold=True)
        text(ctx, self.subtitle, self.x, self.y - 18, 38, TEXT, bold=True)

        ctx.save()
        ctx.translate(self.x, self.y)
        rounded_rect(ctx, 0, 0, self.S, self.S, 18); ctx.clip()
        ctx.set_source_surface(self.static, 0, 0); ctx.paint()

        N = ep["N"]
        done_now = ep["done"][step_now]
        cols = [hexrgb(COLORS[i % len(COLORS)]) for i in range(N)]

        # goals (pulsing target rings; filled with a check when reached)
        for i in range(N):
            gx, gy = self.px(ep["goal"][i, 0]), self.py(ep["goal"][i, 1])
            R = ep["gr"] * k
            ctx.new_path()
            if done_now[i]:
                ctx.set_source_rgba(*cols[i], 0.35); ctx.arc(gx, gy, R * 1.15, 0, 2 * math.pi); ctx.fill()
            else:
                pulse = 1 + 0.12 * math.sin(time_s * 4 + i)
                for rr, al in ((R * pulse, 0.85), (R * 0.55, 0.85)):
                    ctx.set_source_rgba(*cols[i], al); ctx.set_line_width(3)
                    ctx.arc(gx, gy, rr, 0, 2 * math.pi); ctx.stroke()
                ctx.set_source_rgba(*cols[i], 1); ctx.arc(gx, gy, 4, 0, 2 * math.pi); ctx.fill()

        # trails: older parts fade out
        P = ep["pos"]
        ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for i in range(N):
            pts = [P[t, i] for t in range(0, t0 + 1)] + [pos[i]]
            n = len(pts)
            for j in range(1, n):
                age = (n - 1 - j)
                al = 0.75 * max(0.12, 1 - age / 40)
                ctx.set_source_rgba(*cols[i], al)
                ctx.set_line_width(3.2)
                ctx.move_to(self.px(pts[j - 1][0]), self.py(pts[j - 1][1]))
                ctx.line_to(self.px(pts[j][0]), self.py(pts[j][1]))
                ctx.stroke()

        # lidar rays of moving robots
        lid = ep["lidar"][t0]
        for i in range(N):
            if done_now[i]:
                continue
            cx, cy = self.px(pos[i, 0]), self.py(pos[i, 1])
            for rdir, frac in zip(ep["rays"], lid[i]):
                L = frac * ep["sense"] * k
                ex, ey = cx + rdir[0] * L, cy - rdir[1] * L
                ctx.set_source_rgba(*cols[i], 0.16); ctx.set_line_width(1.2)
                ctx.move_to(cx, cy); ctx.line_to(ex, ey); ctx.stroke()
                if frac < 0.999:
                    ctx.set_source_rgba(*cols[i], 0.55); ctx.arc(ex, ey, 2.6, 0, 2 * math.pi); ctx.fill()

        # collision flashes (expanding red ring for ~0.4 s after a bump)
        for t in range(max(1, t0 - 3), t0 + 1):
            for i in np.where(ep["hit"][t])[0]:
                age = (s - t) / 4
                if 0 <= age < 1:
                    x, y = self.px(P[t, i, 0]), self.py(P[t, i, 1])
                    ctx.set_source_rgba(0.92, 0.2, 0.2, 0.85 * (1 - age)); ctx.set_line_width(4)
                    ctx.arc(x, y, ep["r"] * k * (1.2 + 1.6 * age), 0, 2 * math.pi); ctx.stroke()

        # robots
        R = ep["r"] * k
        for i in range(N):
            cx, cy = self.px(pos[i, 0]), self.py(pos[i, 1])
            mv = P[t1, i] - P[t0, i]
            if np.linalg.norm(mv) > 1e-6:
                self.heading[i] = mv / np.linalg.norm(mv)
            alpha = 0.55 if done_now[i] else 1.0
            ctx.set_source_rgba(0, 0, 0, 0.18); ctx.arc(cx + 3, cy + 4, R, 0, 2 * math.pi); ctx.fill()
            ctx.set_source_rgba(*cols[i], alpha); ctx.arc(cx, cy, R, 0, 2 * math.pi); ctx.fill()
            ctx.set_source_rgba(1, 1, 1, alpha); ctx.set_line_width(3); ctx.arc(cx, cy, R, 0, 2 * math.pi); ctx.stroke()
            if done_now[i]:
                check_mark(ctx, cx, cy, R * 1.0, (1, 1, 1), 3.5)
            else:
                hx, hy = self.heading[i][0], -self.heading[i][1]
                tip = (cx + hx * R * 0.72, cy + hy * R * 0.72)
                bl = (cx - hx * R * 0.35 - hy * R * 0.45, cy - hy * R * 0.35 + hx * R * 0.45)
                br = (cx - hx * R * 0.35 + hy * R * 0.45, cy - hy * R * 0.35 - hx * R * 0.45)
                ctx.set_source_rgba(1, 1, 1, 0.95)
                ctx.move_to(*tip); ctx.line_to(*bl); ctx.line_to(*br); ctx.close_path(); ctx.fill()

        # result banner when this panel's episode is over
        if finished:
            fade = min(1.0, (s - self.T) / 1.5)
            ok = bool(ep["done"][-1].all())
            msg = (f"ALL {N} ARRIVED  ·  {self.T} STEPS" if ok
                   else f"TIME OUT  ·  {int(ep['done'][-1].sum())} OF {N} ARRIVED")
            bw, bh = self.S * 0.78, 74
            bx, by = (self.S - bw) / 2, self.S - bh - 28
            rounded_rect(ctx, bx, by, bw, bh, 37)
            ctx.set_source_rgba(*(GOOD if ok else BAD), 0.95 * fade); ctx.fill()
            text(ctx, msg, self.S / 2, by + 48, 30, (1, 1, 1), bold=True, align="center", alpha=fade)
        ctx.restore()

        # live counters under the arena
        n_coll = int(ep["hit"][:step_now + 1].sum())
        y = self.y + self.S + 52
        text(ctx, f"step {step_now:3d}", self.x, y, 28, TEXT)
        text(ctx, f"collisions {n_coll}", self.x + self.S, y, 28, TEXT, align="right")
        # arrival dots
        dx0 = self.x + self.S / 2 - (N * 26) / 2
        for i in range(N):
            ctx.new_path()
            ctx.arc(dx0 + i * 26 + 10, y - 10, 9, 0, 2 * math.pi)
            if done_now[i]:
                ctx.set_source_rgb(*hexrgb(COLORS[i % len(COLORS)])); ctx.fill()
            else:
                ctx.set_source_rgba(*MUTED, 0.8); ctx.set_line_width(2); ctx.stroke()


def sim_times(panels, hold_s=2.5, fast=4):
    """Real time until the first panel finishes (+0.5 s), then fast-forward x`fast`
    so nobody waits for a robot that is stuck."""
    T_end, T_first = max(p.T for p in panels), min(p.T for p in panels)
    t_switch = min(T_end, T_first + 5)
    out, s = [], 0.0
    while s < T_end:
        out.append((s, s > t_switch))
        s += (1 if s <= t_switch else fast) / SUB
    out += [(T_end + 5 * j / (hold_s * FPS), False) for j in range(int(hold_s * FPS))]
    return out


def render(panels, title, out, hold_s=2.5):
    times = sim_times(panels, hold_s)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f, (s, ff) in enumerate(times):
        ctx.set_source_rgb(*BG); ctx.paint()
        text(ctx, title, W / 2, 78, 40, TEXT, bold=True, align="center")
        if ff:      # fast-forward badge
            ctx.new_path(); rounded_rect(ctx, W / 2 - 110, 94, 220, 40, 20)
            ctx.set_source_rgba(1, 1, 1, 0.14); ctx.fill()
            text(ctx, "FAST-FORWARD ×4", W / 2, 121, 20, TEXT, bold=True, align="center")
        for p in panels:
            p.draw(ctx, s, f / FPS)
        surf.flush()
        proc.stdin.write(bytes(surf.get_data()))
    proc.stdin.close(); proc.wait()
    print("saved", out)


def two_panels(ep_a, ep_b, name_a, name_b):
    S = 760
    gap = 120
    x0 = (W - 2 * S - gap) / 2
    return [Panel(ep_a, x0, 210, S, "BASELINE", name_a),
            Panel(ep_b, x0 + S + gap, 210, S, "OURS (LEARNED)", name_b)]


def make(kind):
    torch.set_num_threads(2)
    if kind == "corridor":
        a = record(RVOPolicy(), 4, 7, "corridor")
        b = record(LearnedPolicy("runs/mappo_curr_s0.pt", "m"), 4, 7, "corridor")
        render(two_panels(a, b, "RVO (ORCA family)", "MAPPO + curriculum"),
               "Narrow corridor  ·  same map, same start", "results/video_corridor.mp4")
    elif kind == "random":
        a = record(APFEscapePolicy(), 4, 3, "random")
        b = record(LearnedPolicy("runs/mappo_s0.pt", "m"), 4, 3, "random")
        render(two_panels(a, b, "APF + escape", "MAPPO"),
               "Random obstacles  ·  same map, same start", "results/video_random.mp4")
    elif kind == "swarm8":
        e = record(LearnedPolicy("runs/mappo_s0.pt", "m"), 8, 5, "random")
        S = 760
        render([Panel(e, (W - S) / 2, 210, S, "ONE POLICY, TRAINED WITH 4 ROBOTS", "MAPPO driving 8 robots")],
               "Scalability  ·  no retraining", "results/video_swarm8.mp4")


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["corridor"]
    if kinds == ["all"]:
        kinds = ["corridor", "random", "swarm8"]
    for k in kinds:
        make(k)
