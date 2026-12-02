#!/usr/bin/env python3
"""python plot_runs.py RUN [RUN ...] [--out plots/runs.png]
Draws evaluation reward and success rate, and training reward and success rate, for each run."""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
out = "plots/runs.png"
if "--out" in args:
    i = args.index("--out")
    out = args[i + 1]
    del args[i:i + 2]
runs = args


def eval_curve(run):
    p = f"runs/{run}/eval_logs/evaluations.npz"
    if not os.path.exists(p):
        return None
    d = np.load(p)
    r = d["results"]
    s = d["successes"].mean(1) * 100 if "successes" in d else None
    return d["timesteps"], r.mean(1), r.std(1), s


def train_curve(run):
    p = f"logs/{run}.log"
    if not os.path.exists(p):
        return None
    pat = re.compile(r"\|\s*(\w+)\s*\|\s*([-+\d.eE]+)\s*\|")
    in_roll, vals, T, R, S = False, {}, [], [], []
    for line in open(p, errors="ignore"):
        if "rollout/" in line:
            in_roll, vals = True, {}
        elif "eval/" in line:
            in_roll = False
        m = pat.search(line)
        if m and in_roll:
            k, v = m.group(1), float(m.group(2))
            if k in ("ep_rew_mean", "success_rate"):
                vals[k] = v
            elif k == "total_timesteps" and "ep_rew_mean" in vals:
                T.append(v)
                R.append(vals["ep_rew_mean"])
                S.append(vals.get("success_rate", 0.0) * 100)
                in_roll = False
    return np.array(T), np.array(R), np.array(S)


fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for run in runs:
    e, t = eval_curve(run), train_curve(run)
    if e is None and t is None:
        print("nothing found for", run)
        continue
    if e is not None:
        ax[0, 0].plot(e[0], e[1], marker="o", ms=3, label=run)
        ax[0, 0].fill_between(e[0], e[1] - e[2], e[1] + e[2], alpha=0.15)
        if e[3] is not None:
            ax[0, 1].plot(e[0], e[3], marker="o", ms=3, label=run)
    if t is not None and len(t[0]):
        ax[1, 0].plot(t[0], t[1], label=run)
        ax[1, 1].plot(t[0], t[2], label=run)
titles = [["Evaluation reward (mean, band = spread)", "Evaluation success rate (%)"],
          ["Training reward (average of recent episodes)", "Training success rate (%)"]]
for i in range(2):
    for j in range(2):
        ax[i, j].set_title(titles[i][j])
        ax[i, j].set_xlabel("training steps")
        ax[i, j].grid(alpha=0.3)
        ax[i, j].legend(fontsize=7)
ax[0, 1].set_ylim(-3, 103)
ax[1, 1].set_ylim(-3, 103)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("saved", out)