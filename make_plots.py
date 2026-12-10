"""Make the figures used in the presentation (results/*.png)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#888888", "axes.titleweight": "bold",
                     "axes.axisbelow": True, "text.color": "#191919", "axes.labelcolor": "#444444",
                     "xtick.color": "#555555", "ytick.color": "#555555"})

STYLE = {  # fixed colour per method (never changes between charts)
    "random": ("Random", "#c4c4c4"),
    "apf": ("APF", "#9a9a9a"),
    "apf_escape": ("APF + escape", "#f2a600"),
    "rvo": ("RVO (ORCA family)", "#6a4ce2"),
    "mappo_blind": ("MAPPO, no neighbour sensing", "#00b894"),
    "ippo": ("IPPO", "#f47230"),
    "mappo": ("MAPPO (ours)", "#257de0"),
    "ippo_curr": ("IPPO + curriculum", "#a8440f"),
    "mappo_curr": ("MAPPO + curriculum (ours)", "#0b4fa8"),
}
ORDER = ["random", "apf", "apf_escape", "rvo", "mappo_blind", "ippo", "mappo"]


def smooth(y, k=15):
    y = np.asarray(y, float)
    out = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([np.full(k - 1, np.nan), out])


def learning_curves():
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    for tag in ["mappo_blind", "ippo", "mappo"]:
        logs = [json.load(open(f)) for f in sorted(glob.glob(f"runs/{tag}_s*_log.json"))]
        if not logs:
            continue
        L = min(len(l) for l in logs)
        x = np.array([r["env_steps"] for r in logs[0][:L]]) / 1e6
        Y = np.array([smooth([r["success"] for r in l[:L]]) for l in logs]) * 100
        m, s = np.nanmean(Y, 0), np.nanstd(Y, 0)
        name, col = STYLE[tag]
        ax.plot(x, m, color=col, lw=2, label=f"{name} ({len(logs)} seeds)")
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.18, lw=0)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("episode success rate, %")
    ax.set_title("Training on random maps: success rate (mean ± std over seeds)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("results/learning_curves.png")


def bars(block, keys_order, title_left, fname, n_ep=500, rename=None):
    keys = [k for k in keys_order if k in block]
    rename = rename or {}
    names = [rename.get(k, STYLE[k][0]) for k in keys]
    cols = [STYLE[k][1] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.62 * len(keys) + 1.6), dpi=200)
    sr = [block[k]["success_rate"] * 100 for k in keys]
    err = [block[k]["success_ci95"] * 100 for k in keys]
    y = np.arange(len(keys))
    axes[0].barh(y, sr, color=cols, height=0.62, xerr=err, error_kw=dict(ecolor="#444", lw=1, capsize=3))
    for i, v in enumerate(sr):
        axes[0].text(v + err[i] + 1.5, i, f"{v:.1f}%", va="center", fontsize=11)
    axes[0].set_yticks(y, names); axes[0].set_xlim(0, 110)
    axes[0].set_title(title_left)
    axes[0].set_xlabel(f"% of {n_ep} test episodes (error bar: 95% CI)")
    co = [block[k]["coll_per_robot"] for k in keys]
    axes[1].barh(y, co, color=cols, height=0.62)
    for i, v in enumerate(co):
        axes[1].text(v * 1.08 + 0.002, i, f"{v:.2f}", va="center", fontsize=11)
    axes[1].set_yticks(y, [""] * len(keys))
    axes[1].set_xscale("symlog", linthresh=0.1)
    axes[1].set_xlim(0, max(co) * 3)
    axes[1].set_title("Collisions per robot per episode (lower is better)")
    axes[1].set_xlabel("robot–robot + robot–obstacle bumps (symlog scale)")
    fig.tight_layout()
    fig.savefig(fname)


def scaling(res):
    sc = res["scaling"]
    ns = sorted(int(n) for n in sc)
    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=200)
    for tag in ["apf", "apf_escape", "rvo", "mappo_blind", "ippo", "mappo"]:
        if tag not in sc[str(ns[0])]:
            continue
        v = [sc[str(n)][tag]["success_rate"] * 100 for n in ns]
        name, col = STYLE[tag]
        ax.plot(ns, v, marker="o", ms=8, lw=2, color=col, label=name)
    ax.axvline(4, color="#999", ls=":", lw=1)
    ax.text(4.08, 96, "trained with 4", color="#666", fontsize=10, va="top")
    ax.set_xticks(ns); ax.set_ylim(0, 100)
    ax.set_xlabel("number of robots at test time")
    ax.set_ylabel("success rate, %")
    ax.set_title("Scalability: same policy, bigger swarm")
    ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig("results/scaling.png")


if __name__ == "__main__":
    res = json.load(open("results/results.json"))
    learning_curves()
    bars(res["main"], ORDER, "Success rate — random maps, 4 robots", "results/main_results.png")
    bars(res["corridor"], ["random", "apf", "apf_escape", "rvo", "ippo", "mappo", "ippo_curr", "mappo_curr"],
         "Success rate — narrow corridor, 4 robots", "results/corridor_results.png",
         rename={"mappo": "MAPPO, open arena only", "ippo": "IPPO, open arena only"})
    scaling(res)
    print("figures written to results/")
