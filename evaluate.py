"""Evaluate all methods on the SAME held-out maps (fixed test seed).

    python evaluate.py        # writes results/results.json and prints tables

Experiments
  main      – random maps, 4 robots, 500 episodes
  corridor  – bottleneck corridor, 4 robots (2 go left->right, 2 right->left), 500 episodes
  scaling   – random maps, 2 / 4 / 8 / 16 robots (policies trained with 4)

Learned models: mean over training seeds, 95% CI across seeds (t-distribution).
Rule-based methods: one run, 95% CI over the 500 episodes (binomial).
"""
import glob, json, os
import numpy as np
import torch
from swarm_env import SwarmNavEnv
from baselines import RandomPolicy, APFPolicy, APFEscapePolicy, RVOPolicy
from ppo import Actor

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
TEST_SEED = 12345        # never used in training (training seeds are 0..4 and 1000..1004)
N_EPISODES = 500
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # t(0.975, n-1) for n seeds


class LearnedPolicy:
    def __init__(self, path, name, blind=False):
        self.name, self.blind, self.path, self.actor = name, blind, path, None

    def act(self, env, obs):
        if self.actor is None:
            self.actor = Actor(env.obs_dim)
            self.actor.load_state_dict(torch.load(self.path))
        return self.actor.act(obs, greedy=False)


def rollout(policy, n_agents=4, n_episodes=N_EPISODES, seed=TEST_SEED, blind=False, scenario="random"):
    env = SwarmNavEnv(n_envs=n_episodes, n_agents=n_agents, seed=seed, blind=blind, scenario=scenario)
    torch.manual_seed(seed)
    obs = env.reset()
    while True:
        obs, r, ad, ed, al = env.step(policy.act(env, obs))
        if ed.all():
            break
    return env.stats(range(n_episodes)), env


def summarize(res, n_agents=4):
    succ = np.array([x["success"] for x in res])
    mk = [x["makespan"] for x in res if x["makespan"] is not None]
    eff = [e for x in res for e in x["efficiency"]]
    coll = np.array([x["coll_agent"] + x["coll_obst"] for x in res])
    return dict(
        success_rate=float(succ.mean()),
        success_ci95=float(1.96 * np.sqrt(succ.mean() * (1 - succ.mean()) / len(succ))),
        arrived_frac=float(np.mean([x["arrived_frac"] for x in res])),
        coll_agent=float(np.mean([x["coll_agent"] for x in res])),
        coll_obst=float(np.mean([x["coll_obst"] for x in res])),
        collisions=float(coll.mean()),
        coll_per_robot=float(coll.mean() / n_agents),
        makespan=float(np.mean(mk)) if mk else None,
        path_efficiency=float(np.mean(eff)) if eff else None,
    )


BASELINES = {
    "random": ("Random", lambda: [RandomPolicy()], False),
    "apf": ("APF (Khatib 1986)", lambda: [APFPolicy()], False),
    "apf_escape": ("APF + escape", lambda: [APFEscapePolicy()], False),
    "rvo": ("RVO (ORCA family)", lambda: [RVOPolicy()], False),
}
LEARNED = [("mappo", "MAPPO (ours)", False), ("ippo", "IPPO", False),
           ("mappo_blind", "MAPPO, no neighbour sensing", True),
           ("mappo_curr", "MAPPO + corridor curriculum", False),
           ("ippo_curr", "IPPO + corridor curriculum", False)]


def all_methods(run_dir="runs"):
    methods = dict(BASELINES)
    for tag, label, blind in LEARNED:
        paths = sorted(glob.glob(os.path.join(run_dir, f"{tag}_s[0-9].pt")))
        if paths:
            methods[tag] = (label, lambda paths=paths, label=label, blind=blind:
                            [LearnedPolicy(p, label, blind) for p in paths], blind)
    return methods


def evaluate_method(label, make, blind, n_agents=4, scenario="random"):
    per_seed = [summarize(rollout(p, n_agents=n_agents, blind=blind, scenario=scenario)[0], n_agents)
                for p in make()]
    agg = {k: (float(np.mean([s[k] for s in per_seed])) if all(s[k] is not None for s in per_seed) else None)
           for k in per_seed[0]}
    n = len(per_seed)
    if n > 1:   # CI across training seeds
        sr = np.array([s["success_rate"] for s in per_seed])
        agg["success_ci95"] = float(T95[n] * sr.std(ddof=1) / np.sqrt(n))
        cr = np.array([s["coll_per_robot"] for s in per_seed])
        agg["coll_per_robot_ci95"] = float(T95[n] * cr.std(ddof=1) / np.sqrt(n))
    agg["per_seed_success"] = [s["success_rate"] for s in per_seed]
    agg["n_seeds"], agg["label"] = n, label
    return agg


def fmt(r):
    mk = "-" if r["makespan"] is None else f"{r['makespan']:.1f}"
    return (f"{r['label']:30s} success {r['success_rate']*100:5.1f}% ±{r['success_ci95']*100:4.1f} "
            f"(n={r['n_seeds']})  coll/robot {r['coll_per_robot']:.3f}  makespan {mk}")


def main():
    os.makedirs("results", exist_ok=True)
    M = all_methods()
    out = {"main": {}, "corridor": {}, "scaling": {}}

    print("== Random maps, 4 robots ==")
    for key, (label, mk, blind) in M.items():
        out["main"][key] = evaluate_method(label, mk, blind)
        print(fmt(out["main"][key]), flush=True)

    print("== Corridor (bottleneck), 4 robots ==")
    for key in ["random", "apf", "apf_escape", "rvo", "mappo", "ippo", "mappo_curr", "ippo_curr"]:
        if key in M:
            label, mk, blind = M[key]
            out["corridor"][key] = evaluate_method(label, mk, blind, scenario="corridor")
            print(fmt(out["corridor"][key]), flush=True)

    print("== Scalability (random maps) ==")
    for n in [2, 4, 8, 16]:
        out["scaling"][n] = {}
        for key in ["apf", "apf_escape", "rvo", "mappo", "ippo", "mappo_blind"]:
            if key in M:
                label, mk, blind = M[key]
                out["scaling"][n][key] = evaluate_method(label, mk, blind, n_agents=n)
        print("N =", n, {k: round(v["success_rate"], 3) for k, v in out["scaling"][n].items()}, flush=True)

    with open("results/results.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
