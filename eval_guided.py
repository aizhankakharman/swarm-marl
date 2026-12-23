import numpy as np, torch, glob, sys
from swarm_env import SwarmNavEnv
from ppo import Actor
from guided import Guide, guided_obs, Rescue
scen=sys.argv[1]; tag=sys.argv[2]; NE=500; SEED=int(sys.argv[3]) if len(sys.argv)>3 else 12345
per=[]; colls=[]; resc=[]
for p in sorted(glob.glob(f'runs/{tag}_s[0-9].pt')):
    env=SwarmNavEnv(n_envs=NE,n_agents=4,seed=SEED,scenario=scen); torch.manual_seed(SEED)
    a=Actor(env.obs_dim); a.load_state_dict(torch.load(p)); obs=env.reset()
    g=Guide(env); R=Rescue(env,g)
    while True:
        W=g.waypoints(); real=env.goal; env.goal=W; obs=env.observe(); env.goal=real
        act=R.act(a.act(obs,greedy=False),W)
        obs,r,ad,ed,al=env.step(act)
        if ed.all(): break
    st=env.stats(range(NE)); per.append(np.mean([s['success'] for s in st])); colls.append(np.mean([s['coll_agent']+s['coll_obst'] for s in st])/4); resc.append(R.n_rescues/NE)
per=np.array(per); ci=2.776*per.std(ddof=1)/np.sqrt(len(per))
print(f"seed {SEED} {scen:9s} {tag:11s} + guide + rescue: success {per.mean()*100:5.1f}% ±{ci*100:.1f}  coll/robot {np.mean(colls):.3f}  rescues/episode {np.mean(resc):.2f}  per-seed {np.round(per*100,1)}")
