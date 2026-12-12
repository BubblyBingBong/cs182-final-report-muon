"""Regenerate the final models selected for the checkpoint release from the published runs."""
from functools import partial
from pathlib import Path

import torch

import core
from experiments.checkpoint_inventory import selected_runs
from experiments.matched_moments import CorrectedSnowflake
from experiments.paper_runs import EPOCHS
from experiments.snowflake_oracle import SnowflakeVariant

OUTPUT = Path("results/checkpoints")


def checkpoint_path(method, cfg, seed):
    config = "_".join(f"{key}={cfg[key]:g}" for key in sorted(cfg))
    return OUTPUT / method / f"{config}_seed={seed}.pt"


def train_final(method, cfg, seed, reference, data):
    kind, factory = method, None
    if method in ("oracle", "identity"):
        kind = "snowflake"
        factory = partial(SnowflakeVariant, mode=method, lr=cfg["lr"], wd=cfg["wd"],
                          gamma=cfg.get("gamma", 0), Xfull=data[0][0])
    elif method == "corrected":
        kind = "snowflake"
        factory = partial(CorrectedSnowflake, kind=kind, **cfg)

    model, history = core.train(kind, cfg, data, EPOCHS, seed=seed, make_opt=factory)
    steps = EPOCHS * (len(data[0][0]) // core.BATCH)
    if history["eval_step"][-1] != steps:
        raise RuntimeError(f"Run stopped before step {steps}")
    path = checkpoint_path(method, cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "method": method, "cfg": cfg, "seed": seed, "epochs": EPOCHS, "step": steps,
        "published_val_loss": reference, "val_loss": history["val_loss"][-1],
        "state_dict": {name: weight.cpu() for name, weight in model.state_dict().items()},
    }
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)
    print(f"{path}: validation {checkpoint['val_loss']:.8f}, published {reference:.8f}", flush=True)


def main():
    data = core.load("mnist")
    for method, cfg, seed, reference in selected_runs():
        if not checkpoint_path(method, cfg, seed).exists():
            train_final(method, cfg, seed, reference, data)


if __name__ == "__main__":
    main()
