"""Accuracy of Snowflake's running second-moment estimate (MNIST, selected configuration, evaluation seeds). Every 50 steps,
and at the last step, the estimate M_t of each layer is compared with the exact M over the full training set under
the current weights (relative Frobenius error), as quoted in the appendix of the report.
Usage: python -m experiments.snowflake_diag   ->  results/diagnosis/snowflake_diag/mnist.json
"""
import json, os
import torch
from core import load, train
from experiments import FINAL_SEEDS

ds = "mnist"
cfg = json.load(open(f"results/sweeps/{ds}.json"))["snowflake"]["best"]
data = load(ds)
(Xtr, _), _, _ = data


@torch.no_grad()
def exact_second_moments(model, X, chunk=2500):
    acc = None
    for i in range(0, len(X), chunk):
        model(X[i:i + chunk])
        part = [((u := z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)).T @ u).double() for z in model.inputs]
        acc = part if acc is None else [a + b for a, b in zip(acc, part)]
    return [a / len(X) for a in acc]


def run(seed):
    log = dict(seed=seed, step=[], relerr=[[], [], []])

    @torch.no_grad()
    def callback(step, total, model, opt):
        if step % 50 != 0 and step != total:
            return
        moments = exact_second_moments(model, Xtr)
        log["step"].append(step)
        for layer, p in enumerate(opt.param_groups[0]["params"]):
            estimate = opt.state[p]["M"].double()
            target = moments[layer]
            log["relerr"][layer].append(((estimate - target).norm() / target.norm()).item())

    train("snowflake", cfg, data, 5, seed=seed, callback=callback)
    return log


runs = [run(seed) for seed in FINAL_SEEDS]
os.makedirs("results/diagnosis/snowflake_diag", exist_ok=True)
with open(f"results/diagnosis/snowflake_diag/{ds}.json", "w") as file:
    json.dump(dict(cfg=cfg, runs=runs), file, indent=1, allow_nan=False)
