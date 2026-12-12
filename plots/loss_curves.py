"""Loss-curve figure: training loss and validation loss vs step (3 seeds, median and min-max).
Usage: python -m plots.loss_curves   (reads results/final/mnist.json)  ->  results/figures/loss_curves.pdf"""
import json
import os
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from experiments import FINAL_SEEDS

# fixed categorical order (dataviz reference palette slots 1-5); markers + dashes as secondary encoding
STYLE = [("adamw", "AdamW", "#2a78d6", "o", (0, (4, 1.5))), ("muon", "Muon", "#eb6834", "s", "-"),
         ("newton_muon", "Newton–Muon", "#1baf7a", "^", (0, (1.5, 1))),
         ("snowball", "Snowball (ours)", "#eda100", "D", "-"), ("snowflake", "Snowflake (ours)", "#e87ba4", "v", (0, (6, 1.5, 1.5, 1.5)))]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8})


def smooth(y, k=101):
    t = torch.tensor(y, dtype=torch.float64).view(1, 1, -1)
    return F.avg_pool1d(t, k, 1, padding=k // 2, count_include_pad=False).view(-1)


def band(ax, x, ys, col, ls, mk, lab, every):
    Y = torch.stack([torch.as_tensor(y, dtype=torch.float64) for y in ys])
    ax.fill_between(x, Y.min(0).values, Y.max(0).values, color=col, alpha=0.18, lw=0)
    ax.plot(x, Y.median(0).values, color=col, lw=1.3, ls=ls, marker=mk, ms=3.5, markevery=every, mec="white", mew=0.5, label=lab)


fig, axes = plt.subplots(1, 2, squeeze=False, figsize=(7.0, 2.65))
for r, (ds, title) in enumerate([("mnist", "MNIST")]):
    runs = json.load(open("results/final/mnist.json"))
    a0, a1 = axes[r]
    for key, lab, col, mk, ls in STYLE:
        hs = sorted(runs[key], key=lambda h: h["seed"])
        assert tuple(h["seed"] for h in hs) == FINAL_SEEDS
        steps = hs[0]["step"]
        band(a0, steps, [smooth(h["train_loss"]) for h in hs], col, ls, mk, lab, len(steps) // 6)
        ev = hs[0]["eval_step"]
        band(a1, ev, [h["val_loss"] for h in hs], col, ls, mk, lab, max(1, len(ev) // 6))
    a0.set_ylabel(f"{title}\ntrain loss (minibatch, smoothed)")
    a1.set_ylabel("validation loss")
    for a in (a0, a1):
        a.set_yscale("log"); a.grid(color=GRID, lw=0.6, which="major")
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for a in (a0, a1):
        a.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        a.yaxis.set_major_formatter(fmt)
        a.yaxis.set_minor_formatter(NullFormatter())
    a0.set_xlabel("step"); a1.set_xlabel("step")
axes[0, 0].set_title("Training loss vs. step", loc="left", fontsize=8.5, color=INK)
axes[0, 1].set_title("Validation loss vs. step", loc="left", fontsize=8.5, color=INK)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.5, handlelength=3, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.2, w_pad=1.0)
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/loss_curves.pdf")
