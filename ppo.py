"""
MAPPO / IPPO for swarm navigation (PyTorch, CPU friendly).

* Parameter sharing: ALL robots use one actor network -> the policy works
  for any swarm size (we test 2..8 robots after training with 4).
* Decentralized execution: the actor only sees the robot's LOCAL observation.
* MAPPO (Yu et al., 2022): critic sees an agent-specific GLOBAL state during
  training only (Centralized Training, Decentralized Execution = CTDE).
* IPPO (de Witt et al., 2020): critic sees only the local observation.

Usage:
    python ppo.py --algo mappo --seed 0
    python ppo.py --algo ippo  --seed 0
    python ppo.py --algo mappo --blind --seed 0     # ablation: no neighbour sensing
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from swarm_env import SwarmNavEnv, N_ACTIONS

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = mlp(obs_dim, N_ACTIONS)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.net(obs))

    @torch.no_grad()
    def act(self, obs_np, greedy=True):
        logits = self.net(torch.as_tensor(obs_np))
        if greedy:
            return logits.argmax(-1).numpy()
        return torch.distributions.Categorical(logits=logits).sample().numpy()


def run_name(algo, blind):
    return f"{algo}{'_blind' if blind else ''}"


def train(algo="mappo", blind=False, seed=0, n_envs=16, n_agents=4, rollout=128,
          updates=800, lr=5e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=8,
          minibatch=1024, ent_coef=0.01, vf_coef=0.5, out_dir="runs",
          scenario="random", init_actor=None, critic_warmup=0, tag=""):
    """init_actor: start from a trained actor (curriculum stage 2).
    critic_warmup: first updates train only the (new) critic."""
    np.random.seed(seed); torch.manual_seed(seed)
    env = SwarmNavEnv(n_envs=n_envs, n_agents=n_agents, blind=blind, seed=seed + 1000 * bool(init_actor),
                      scenario=scenario)
    central = algo == "mappo"
    v_dim = env.state_dim if central else env.obs_dim
    actor, critic = Actor(env.obs_dim), mlp(v_dim, 1)
    if init_actor:
        actor.load_state_dict(torch.load(init_actor))
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr, eps=1e-5)

    E, N, T = n_envs, n_agents, rollout
    obs = env.reset()
    log, ep_buf = [], []
    t0 = time.time()
    for upd in range(updates):
        # linear LR decay
        for g in opt.param_groups:
            g["lr"] = lr * (1 - upd / updates)
        B_obs = np.zeros((T, E, N, env.obs_dim), np.float32)
        B_v_in = np.zeros((T, E, N, v_dim), np.float32)
        B_act = np.zeros((T, E, N), np.int64)
        B_logp = np.zeros((T, E, N), np.float32)
        B_val = np.zeros((T + 1, E, N), np.float32)
        B_rew = np.zeros((T, E, N), np.float32)
        B_done = np.zeros((T, E, N), np.float32)
        B_alive = np.zeros((T, E, N), np.float32)

        for t in range(T):
            v_in = env.global_state(obs) if central else obs
            with torch.no_grad():
                d = actor.dist(torch.as_tensor(obs))
                a = d.sample()
                B_logp[t] = d.log_prob(a).numpy()
                B_val[t] = critic(torch.as_tensor(v_in)).squeeze(-1).numpy()
            B_obs[t], B_v_in[t], B_act[t] = obs, v_in, a.numpy()
            obs, r, adone, edone, alive = env.step(a.numpy())
            B_rew[t], B_done[t], B_alive[t] = r, adone, alive
            if edone.any():
                idx = np.where(edone)[0]
                ep_buf += env.stats(idx)
                env.reset_idx(idx)
                obs = env.observe()
        v_in = env.global_state(obs) if central else obs
        with torch.no_grad():
            B_val[T] = critic(torch.as_tensor(v_in)).squeeze(-1).numpy()

        # GAE
        adv = np.zeros((T, E, N), np.float32)
        last = np.zeros((E, N), np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * B_val[t + 1] * nonterm - B_val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + B_val[:T]

        m = B_alive.reshape(-1) > 0
        f = lambda x: torch.as_tensor(x.reshape(T * E * N, *x.shape[3:])[m])
        o, vi, ac, lp, ad, rt = f(B_obs), f(B_v_in), f(B_act), f(B_logp), f(adv), f(ret)
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        n = len(o)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, minibatch):
                b = perm[s:s + minibatch]
                d = actor.dist(o[b])
                ratio = torch.exp(d.log_prob(ac[b]) - lp[b])
                pl = -torch.min(ratio * ad[b], torch.clamp(ratio, 1 - clip, 1 + clip) * ad[b]).mean()
                vl = ((critic(vi[b]).squeeze(-1) - rt[b]) ** 2).mean()
                ent = d.entropy().mean()
                if upd < critic_warmup:
                    pl, ent = pl * 0, ent * 0
                loss = pl + vf_coef * vl - ent_coef * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()

        if ep_buf:
            recent = ep_buf[-64:]
            row = dict(update=upd + 1, env_steps=(upd + 1) * T * E,
                       success=float(np.mean([x["success"] for x in recent])),
                       arrived=float(np.mean([x["arrived_frac"] for x in recent])),
                       collisions=float(np.mean([x["coll_agent"] + x["coll_obst"] for x in recent])),
                       ep_return=float((B_rew.sum() / max(1, len(ep_buf[-E:]))) / N))
            log.append(row)
            if (upd + 1) % 25 == 0:
                print(f"[{run_name(algo, blind)} s{seed}] upd {upd+1:4d} succ {row['success']:.2f} "
                      f"arrived {row['arrived']:.2f} coll {row['collisions']:.2f}  {time.time()-t0:.0f}s", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    name = f"{run_name(algo, blind)}{tag}_s{seed}"
    torch.save(actor.state_dict(), os.path.join(out_dir, name + ".pt"))
    with open(os.path.join(out_dir, name + "_log.json"), "w") as fh:
        json.dump(log, fh)
    return actor


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="mappo", choices=["mappo", "ippo"])
    p.add_argument("--blind", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=800)
    p.add_argument("--curriculum", action="store_true",
                   help="stage 2: start from runs/<algo>_s<seed>.pt and train on mixed open/corridor maps")
    a = p.parse_args()
    if a.curriculum:
        train(a.algo, a.blind, a.seed, updates=a.updates, scenario="mixed",
              init_actor=f"runs/{run_name(a.algo, a.blind)}_s{a.seed}.pt", critic_warmup=20, tag="_curr")
    else:
        train(a.algo, a.blind, a.seed, updates=a.updates)
