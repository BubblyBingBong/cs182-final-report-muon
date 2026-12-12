"""Is Snowflake held back by its second-moment estimate (H2)?  Three Snowflake variants, same update rule:

  est       normal Snowflake (EMA estimate of M, refreshed every 10 steps)
  oracle    exact M every step, one step ahead: layers are updated front to back; layer i's M is
            E[u u^T] (u = input/||input||) over the WHOLE training set, pushed through the already-updated
            layers 1..i-1, i.e. exactly the inputs layer i will see at the next step. Layer 1's M is fixed.
  identity  M = I/d_in forever (no input awareness) -> normalized gradient descent with momentum

Sweep: oracle lr x gamma (wd=0.3, the best wd of est Snowflake on MNIST), identity lr x wd.
Best config (lowest final val loss, seed 0) of each variant + Muon is then evaluated on seeds 1, 2 and 3 for validation loss and test accuracy.

The report runs this on MNIST only.
Usage: python -m experiments.snowflake_oracle --dataset mnist  ->  results/diagnosis/snowflake_oracle/{dataset}.json
"""
import argparse
import json
import math
from statistics import mean, stdev

import torch
import torch.nn.functional as F
from core import load, train, evaluate, MatrixOpt, damped_inverse, cfg_str
from experiments import FINAL_SEEDS, SELECTION_SEED
from experiments.paper_runs import EPOCHS, RESULTS, cached_run, configurations, save


@torch.no_grad()
def norm_second_moment(Z, chunk=10000):
    m = Z.size(1)
    M = Z.new_zeros(m, m)
    for i in range(0, len(Z), chunk):
        U = Z[i:i + chunk]
        U = U / U.norm(dim=1, keepdim=True).clamp_min(1e-12)
        M += U.T @ U
    return M / len(Z)


class SnowflakeVariant(MatrixOpt):
    def __init__(self, model, mode, lr, wd, gamma, Xfull):
        super().__init__(model, "snowflake", lr, wd, gamma=gamma)
        self.mode, self.X = mode, Xfull
        p0 = self.param_groups[0]["params"][0]
        if mode == "oracle":                                   # layer 1 inputs never change: exact once
            self.state[p0]["M"] = norm_second_moment(Xfull)
            self.state[p0]["P"] = damped_inverse(self.state[p0]["M"], gamma, rescale=True)

    @torch.no_grad()
    def step(self):
        if self.mode == "est":
            return super().step()
        self.t += 1
        g = self.param_groups[0]
        params = g["params"]
        cur = self.X
        for i, p in enumerate(params):
            st, G = self.state[p], p.grad
            d_out, d_in = p.shape
            if self.mode == "oracle" and i > 0:
                cur = F.relu(cur @ params[i - 1].T)            # params[i-1] was already updated this step
                st["M"] = norm_second_moment(cur)
                st["P"] = damped_inverse(st["M"], self.gamma, rescale=True)
            buf = st["buf"].mul_(g["momentum"]).add_(G)
            U = G.add(buf, alpha=g["momentum"])                # Nesterov momentum
            p.mul_(1 - g["lr"] * g["weight_decay"])
            D = U @ st["P"]                                    # U H^-1
            eps = g["lr"] * math.sqrt(d_out / d_in)
            p.sub_(D * (eps * (D * U).sum().clamp_min(1e-30).rsqrt()))


LEARNING_RATES = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
GRIDS = {
    "est": {
        "lr": LEARNING_RATES,
        "wd": [0.1, 0.3],
        "gamma": [0.2, 1.0, 5.0, 20.0, 50.0, 100.0],
    },
    "oracle": {
        "lr": LEARNING_RATES,
        "wd": [0.3],
        "gamma": [0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 50.0, 100.0],
    },
    "identity": {
        "lr": [0.0005, 0.001, *LEARNING_RATES, 0.5],
        "wd": [0.1, 0.3],
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="mnist", choices=["mnist"])
    parser.add_argument("--seeds", type=int, default=len(FINAL_SEEDS),
                        help="Number of final evaluation seeds, starting at seed 1")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    sweep_path = RESULTS / "sweeps" / f"{args.dataset}.json"
    previous_sweeps = json.loads(sweep_path.read_text())
    best = {"muon": previous_sweeps["muon"]["best"]}
    cache = RESULTS / "diagnosis/runs" / args.dataset
    data = load(args.dataset)

    def train_one(variant, cfg, seed):
        if variant == "muon":
            model, history = train("muon", cfg, data, EPOCHS, seed=seed)
        else:
            def make_variant(model):
                return SnowflakeVariant(model, variant, cfg["lr"], cfg["wd"],
                                        cfg.get("gamma", 0.0), data[0][0])

            model, history = train("snowflake", cfg, data, EPOCHS, seed=seed,
                                   make_opt=make_variant)

        result = {"val_loss": history["val_loss"][-1], "val_acc": history["val_acc"][-1]}
        if seed == SELECTION_SEED:
            return {"cfg": cfg, **result}
        test_loss, test_acc = evaluate(model, *data[2])
        return {"seed": seed, **result, "test_loss": test_loss, "test_acc": test_acc}

    sweeps = {}
    for variant, grid in GRIDS.items():
        rows = [
            cached_run(cache, variant, cfg, SELECTION_SEED, train_one)
            for cfg in configurations(grid)
        ]
        if variant != "est":
            rows.sort(key=lambda row: row["val_loss"])
        sweeps[variant] = rows
        best[variant] = min(rows, key=lambda row: row["val_loss"])["cfg"]
        print(f"Selected {variant}: {cfg_str(best[variant])}", flush=True)

    final, table = {}, {}
    for variant, cfg in best.items():
        rows = [cached_run(cache, variant, cfg, seed, train_one)
                for seed in range(1, args.seeds + 1)]
        final[variant] = rows
        # The table reports accuracy as a percentage; per-seed records use fractions.
        accuracies = [row["test_acc"] * 100 for row in rows]
        losses = [row["val_loss"] for row in rows]
        table[variant] = {
            "cfg": cfg,
            "test_acc_mean": mean(accuracies),
            "test_acc_std": stdev(accuracies) if len(rows) > 1 else 0.0,
            "val_loss_mean": mean(losses),
            "val_loss_std": stdev(losses) if len(rows) > 1 else 0.0,
        }
        print(f"{variant}: test accuracy {mean(accuracies):.2f}%, validation loss {mean(losses):.4f}")

    save(RESULTS / "diagnosis/snowflake_oracle" / f"{args.dataset}.json",
         {"best": best, "sweeps": sweeps, "final": final, "table": table})


if __name__ == "__main__":
    main()
