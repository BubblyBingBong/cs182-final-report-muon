"""Matched estimated, bias-corrected and exact Snowflake controls in the Discussion."""
import json

import torch
from torch.nn.functional import normalize

import core
from experiments import FINAL_SEEDS
from experiments.paper_runs import RESULTS, save
from experiments.snowflake_oracle import SnowflakeVariant


class CorrectedSnowflake(core.MatrixOpt):
    @torch.no_grad()
    def refresh(self, i, state):
        directions = normalize(self.model.inputs[i], dim=1)
        refresh_count = self.t // self.k
        alpha = (1 - self.beta) / (1 - self.beta**refresh_count)
        batch_moment = directions.T @ directions / len(directions)
        state["M"].lerp_(batch_moment, alpha)
        state["P"] = self.preconditioner(state["M"])


def main():
    sweep = json.loads((RESULTS / "sweeps/mnist.json").read_text())
    cfg = sweep["snowflake"]["best"]
    data = core.load("mnist")
    train_inputs = data[0][0]

    def corrected(model):
        return CorrectedSnowflake(model, "snowflake", **cfg)

    def exact(model):
        return SnowflakeVariant(model, "oracle", cfg["lr"], cfg["wd"], cfg["gamma"], train_inputs)

    results = {}
    for method, factory in [("estimated", None), ("corrected", corrected), ("exact", exact)]:
        runs = []
        for seed in FINAL_SEEDS:
            model, history = core.train("snowflake", cfg, data, 5, seed=seed, make_opt=factory)
            train_loss, _ = core.evaluate(model, *data[0])
            runs.append(dict(seed=seed, train_loss=train_loss, val_loss=history["val_loss"][-1]))
        results[method] = runs
    save(RESULTS / "diagnosis/matched_moments.json", results)


if __name__ == "__main__":
    main()
