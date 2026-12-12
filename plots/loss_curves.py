"""Training and validation curves and final validation losses (3 seeds, median and min-max).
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


fig, (train_ax, val_ax, final_ax) = plt.subplots(1, 3, figsize=(7.0, 2.65))
with open("results/final/mnist.json") as f:
    runs = json.load(f)

for position, (key, label, color, marker, linestyle) in enumerate(STYLE):
    histories = sorted(runs[key], key=lambda h: h["seed"])
    assert tuple(h["seed"] for h in histories) == FINAL_SEEDS
    steps = histories[0]["step"]
    eval_steps = histories[0]["eval_step"]
    band(train_ax, steps, [smooth(h["train_loss"]) for h in histories],
         color, linestyle, marker, label, len(steps) // 6)
    band(val_ax, eval_steps, [h["val_loss"] for h in histories],
         color, linestyle, marker, label, max(1, len(eval_steps) // 6))

    low, median, high = sorted(h["val_loss"][-1] for h in histories)
    final_ax.bar(position, median, width=0.68, color=color,
                 yerr=[[median - low], [high - median]], capsize=3,
                 error_kw={"ecolor": INK, "elinewidth": 1, "capthick": 1})

for ax, title in ((train_ax, "Training loss vs. step"), (val_ax, "Validation loss vs. step")):
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.set_xlabel("Step")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(color=GRID, lw=0.6, which="major")
final_ax.set_title("Final validation loss", loc="left", fontsize=8.5, color=INK)
final_ax.set_ylim(bottom=0.04)
final_ax.set_axisbelow(True)
final_ax.grid(axis="y", color=GRID, lw=0.6)
final_ax.set_xticks(range(len(STYLE)), [label.removesuffix(" (ours)") for _, label, *_ in STYLE],
                    rotation=35, ha="right", rotation_mode="anchor", fontsize=7)

handles, labels = train_ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
           handlelength=3, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.0)
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/loss_curves.pdf", metadata={"CreationDate": None})
