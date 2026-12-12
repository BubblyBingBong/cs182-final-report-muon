"""Measure error in Snowflake's input-moment estimate against the full training set."""
import json

import torch

from core import load, train
from experiments import FINAL_SEEDS
from experiments.paper_runs import EPOCHS, RESULTS, save


@torch.no_grad()
def exact_second_moments(model, inputs, chunk=2500):
    totals = None
    for start in range(0, len(inputs), chunk):
        model(inputs[start:start + chunk])
        batch_moments = []
        for layer_inputs in model.inputs:
            directions = layer_inputs / layer_inputs.norm(dim=1, keepdim=True).clamp_min(1e-12)
            batch_moments.append((directions.T @ directions).double())
        if totals is None:
            totals = batch_moments
        else:
            for total, batch_moment in zip(totals, batch_moments):
                total.add_(batch_moment)
    return [total / len(inputs) for total in totals]


def run(seed, cfg, data):
    measurements = dict(seed=seed, step=[], relerr=[[], [], []])

    @torch.no_grad()
    def record(step, total, model, optimizer):
        if step % 50 and step != total:
            return
        exact = exact_second_moments(model, data[0][0])
        measurements["step"].append(step)
        for layer, weight in enumerate(optimizer.param_groups[0]["params"]):
            estimate = optimizer.state[weight]["M"].double()
            error = (estimate - exact[layer]).norm() / exact[layer].norm()
            measurements["relerr"][layer].append(error.item())

    train("snowflake", cfg, data, EPOCHS, seed=seed, callback=record)
    return measurements


def main():
    cfg = json.loads((RESULTS / "sweeps/mnist.json").read_text())["snowflake"]["best"]
    data = load("mnist")
    runs = [run(seed, cfg, data) for seed in FINAL_SEEDS]
    save(RESULTS / "diagnosis/snowflake_diag/mnist.json", dict(cfg=cfg, runs=runs))


if __name__ == "__main__":
    main()
