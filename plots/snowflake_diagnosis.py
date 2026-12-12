"""Compare Snowflake's estimated and exact moments on their shared damping grid."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results")
sweeps = json.loads((root / "diagnosis/snowflake_oracle/mnist.json").read_text())["sweeps"]
# Match the oracle experiment's fixed weight decay and learning-rate candidates.
losses = {}
for method in ("est", "oracle"):
    losses[method] = {
        (row["cfg"]["gamma"], row["cfg"]["lr"]): row["val_loss"]
        for row in sweeps[method] if row["cfg"]["wd"] == 0.3
    }
shared = losses["est"].keys() & losses["oracle"].keys()
gammas = sorted({gamma for gamma, lr in shared})
rates = sorted({lr for gamma, lr in shared})
assert len(gammas) == 6 and len(rates) == 7 and len(shared) == len(gammas) * len(rates)

plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.6, 2.35), layout="constrained")
for method, label, color, style in (("est", "Estimated moment", "#ac4777", "o--"),
                                    ("oracle", "Exact moment", "#6250d6", "s-")):
    best = [min(losses[method][gamma, lr] for lr in rates) for gamma in gammas]
    ax.plot(gammas, best, style, color=color, label=label, markersize=4)
ax.set_xscale("log")
ax.set_xticks(gammas, labels=[f"{g:g}" for g in gammas])
ax.set_xlabel("Damping γ")
ax.set_ylabel("Final validation loss")
ax.grid(axis="y", alpha=.25)
ax.legend(frameon=False)
fig.savefig(root / "figures/snowflake_diagnosis.pdf")
