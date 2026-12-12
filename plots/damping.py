"""MNIST train/validation curves for the seed-0 winner at each damping."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import FINAL_SEEDS

data = json.loads(Path("results/final/damping.json").read_text())
sweeps = json.loads(Path("results/sweeps/mnist.json").read_text())
gammas = [.1,.3,1.,10.,50.,100.]
colors = ["#0072B2","#D55E00","#009E73","#CC79A7","#262626","#8B6508"]
styles = ["-",(0,(4,1.4)),(0,(1,1)),(0,(5,1,1,1)),"-",(0,(3,1,1,1,1,1))]
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
outputs = [
    ("train_loss", "step", ("snowball", "snowflake", "newton_muon"), "Minibatch training loss", "mnist_damping_training.pdf"),
    ("val_loss", "eval_step", ("snowball", "snowflake"), "Validation loss", "mnist_damping_curves.pdf"),
]
for field, steps, methods, ylabel, filename in outputs:
    fig, axes = plt.subplots(1, len(methods), figsize=(7.1, 2.8), sharey=True)
    for ax, method in zip(axes, methods):
        for g, color, style in zip(gammas, colors, styles):
            entry = data[method][str(g)]
            trials = (r for r in sweeps[method]["sweep"] if r["cfg"]["gamma"] == g)
            best = min(trials, key=lambda r: r["val_loss"])
            assert best["cfg"] == entry["config"]
            runs = sorted(entry["runs"], key=lambda r: r["seed"])
            assert tuple(r["seed"] for r in runs) == FINAL_SEEDS
            assert all(r[steps] == runs[0][steps] for r in runs)
            ys = np.asarray([r[field] for r in runs])
            if field == "train_loss":
                window = np.ones(101)
                counts = np.convolve(np.ones(ys.shape[1]), window, "same")
                ys = np.array([np.convolve(y, window, "same") / counts for y in ys])
            x = np.asarray(runs[0][steps]) / 429
            ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=.09, lw=0)
            ax.plot(x, np.median(ys, axis=0), color=color, linestyle=style, lw=1.35, label=f"{g:g}")
        ax.set_title("Newton–Muon" if method == "newton_muon" else method.capitalize())
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel(ylabel)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlim(0, 5)
        ax.set_xticks(range(6))
        ax.grid(axis="y", alpha=.23)
    handles, labels = axes[0].get_legend_handles_labels()
    if ylabel == "Validation loss":
        fig.set_figheight(2.25)
        fig.tight_layout(rect=(0, .12, 1, 1), pad=.35)
        fig.legend(handles, [f"γ = {v}" for v in labels], loc="lower center",
                   ncol=6, frameon=False, borderaxespad=0)
        fig.savefig(Path("results/figures") / filename, bbox_inches="tight", pad_inches=.02, metadata={"CreationDate": None})
    else:
        fig.legend(handles, labels, title="Damping γ", loc="lower center", ncol=6, frameon=False)
        fig.tight_layout(rect=(0, .19, 1, 1))
        fig.savefig(Path("results/figures") / filename, metadata={"CreationDate": None})
