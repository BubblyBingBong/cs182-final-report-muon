"""Render the layer input spectra in Figure 1 from the saved MNIST measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

from experiments import FINAL_SEEDS

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e1e0d9"
STYLES = [(INK, "-"), ("#6250d6", (0, (4, 1.5))), ("#1baf7a", (0, (1.5, 1)))]


def main():
    runs = json.loads(Path("results/diagnosis/input_spectrum.json").read_text())["runs"]
    if tuple(sorted(run["seed"] for run in runs)) != FINAL_SEEDS:
        raise ValueError(f"Input spectrum requires evaluation seeds {FINAL_SEEDS}")

    plt.rcParams.update({
        "font.size": 8, "font.family": "serif", "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    for i, (color, linestyle) in enumerate(STYLES):
        layers = [run["layers"][i] for run in runs]
        spectrum = np.mean([layer["spectrum"] for layer in layers], axis=0)
        rank = np.mean([layer["effective_rank"] for layer in layers])
        print(f"layer {i + 1}: d_in={len(spectrum)}, mean effective rank {rank:.1f}")
        ax.plot(
            np.arange(1, len(spectrum) + 1), spectrum, color=color, ls=linestyle, lw=1.4,
            label=f"layer {i + 1} ($d_{{in}}={len(spectrum)}$, mean effective rank {rank:.1f})",
        )
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=":")
    ax.annotate("isotropic", (1.3, 1.0), xytext=(0, 3), textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 3e3)  # Zero eigenvalues from blank border pixels fall below the log scale.
    ax.set_xlabel("eigenvalue index $i$ (sorted)")
    ax.set_ylabel(r"$\lambda_i$ / mean eigenvalue")
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    output = Path("results/figures/input_spectrum.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
