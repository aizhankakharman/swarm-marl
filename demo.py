"""Live demo / video of the swarm.

Examples
  python demo.py                                  # live window, MAPPO, 4 robots
  python demo.py --agents 8                       # same policy, 8 robots (trained with 4!)
  python demo.py --compare                        # APF+escape vs MAPPO on the same layout
  python demo.py --compare --save demo.mp4        # save a video instead of a window
"""
import argparse
import numpy as np
import matplotlib
import torch

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def run_episode(policy, n_agents, seed, blind=False, scenario="random"):
    from swarm_env import SwarmNavEnv
    env = SwarmNavEnv(n_envs=1, n_agents=n_agents, seed=seed, blind=blind, scenario=scenario)
    obs = env.reset()
    torch.manual_seed(seed)
    frames, done_hist, coll = [env.pos[0].copy()], [env.done[0].copy()], [0]
    while True:
        before = env.n_coll_agent[0] + env.n_coll_obst[0]
        obs, r, ad, ed, al = env.step(policy.act(env, obs))
        frames.append(env.pos[0].copy())
        done_hist.append(env.done[0].copy())
        coll.append(int(env.n_coll_agent[0] + env.n_coll_obst[0] - before))
        if ed[0]:
            break
    return dict(env=env, pos=np.array(frames), done=np.array(done_hist), coll=np.cumsum(coll))


def make_policy(name, model):
    from baselines import APFPolicy, APFEscapePolicy, RandomPolicy, RVOPolicy
    from evaluate import LearnedPolicy
    if name == "apf":
        return APFPolicy()
    if name == "apf_escape":
        return APFEscapePolicy()
    if name == "random":
        return RandomPolicy()
    if name == "rvo":
        return RVOPolicy()
    return LearnedPolicy(model, "MAPPO")


def animate(episodes, titles, save=None, fps=20):
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    k = len(episodes)
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k, 5.6), dpi=100)
    axes = np.atleast_1d(axes)
    T = max(len(ep["pos"]) for ep in episodes)
    artists = []
    for ax, ep, title in zip(axes, episodes, titles):
        env = ep["env"]
        ax.set_xlim(0, env.L); ax.set_ylim(0, env.L); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for c, r in zip(env.obs_c[0], env.obs_r[0]):
            if r <= 0:
                continue
            ax.add_patch(Circle(c, r, color="#8a8a8a", zorder=1))
        robots, trails, sensors = [], [], []
        for i in range(env.N):
            col = COLORS[i % len(COLORS)]
            ax.plot(*env.goal[0, i], marker="*", ms=16, color=col, mec="black", mew=0.6, zorder=2)
            ax.add_patch(Circle(env.goal[0, i], env.gr, fill=False, ls="--", color=col, lw=1))
            sensors.append(ax.add_patch(Circle(ep["pos"][0, i], env.sense, color=col, alpha=0.05, zorder=0)))
            trails.append(ax.plot([], [], color=col, lw=1.6, alpha=0.8, zorder=3)[0])
            robots.append(ax.add_patch(Circle(ep["pos"][0, i], env.r, color=col, ec="black", lw=1, zorder=4)))
        label = ax.set_title(title, fontsize=13)
        status = ax.set_xlabel(" ", fontsize=12)
        artists.append((ep, robots, trails, sensors, status))

    def update(t):
        for ep, robots, trails, sensors, status in artists:
            tt = min(t, len(ep["pos"]) - 1)
            for i, (rb, tr, sn) in enumerate(zip(robots, trails, sensors)):
                rb.center = ep["pos"][tt, i]; sn.center = ep["pos"][tt, i]
                tr.set_data(ep["pos"][:tt + 1, i, 0], ep["pos"][:tt + 1, i, 1])
                rb.set_alpha(0.45 if ep["done"][tt, i] else 1.0)
            n_done = int(ep["done"][tt].sum())
            status.set_text(f"step {tt:3d}   arrived {n_done}/{len(robots)}   collisions {ep['coll'][tt]}")
        return []

    anim = FuncAnimation(fig, update, frames=T + fps, interval=1000 / fps, blit=False, repeat=not save)
    fig.tight_layout()
    if save:
        if save.endswith(".gif"):
            anim.save(save, writer="pillow", fps=fps)
        else:
            anim.save(save, writer="ffmpeg", fps=fps, bitrate=1800)
        print("saved", save)
    else:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="mappo", choices=["mappo", "apf", "apf_escape", "rvo", "random"])
    p.add_argument("--model", default=None, help="default: runs/mappo_s0.pt, or runs/mappo_curr_s0.pt for --corridor")
    p.add_argument("--corridor", action="store_true", help="narrow corridor map")
    p.add_argument("--baseline", default="apf_escape", choices=["apf", "apf_escape", "rvo"],
                   help="left side of --compare")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--seed", type=int, default=7, help="layout seed")
    p.add_argument("--compare", action="store_true", help="APF+escape vs MAPPO side by side")
    p.add_argument("--save", default=None, help="file.mp4 or file.gif")
    a = p.parse_args()
    if a.save:
        matplotlib.use("Agg")
    sc = "corridor" if a.corridor else "random"
    model = a.model or ("runs/mappo_curr_s0.pt" if a.corridor else "runs/mappo_s0.pt")
    names = {"apf": "APF", "apf_escape": "APF + escape", "rvo": "RVO (ORCA family)"}
    if a.compare:
        eps = [run_episode(make_policy(a.baseline, model), a.agents, a.seed, scenario=sc),
               run_episode(make_policy("mappo", model), a.agents, a.seed, scenario=sc)]
        animate(eps, [f"Baseline: {names[a.baseline]}", "Ours: MAPPO (learned)"], a.save)
    else:
        ep = run_episode(make_policy(a.policy, model), a.agents, a.seed, scenario=sc)
        animate([ep], [f"{a.policy.upper()}  –  {a.agents} robots"], a.save)
