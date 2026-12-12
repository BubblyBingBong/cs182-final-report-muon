"""Run the five-epoch MNIST optimizer sweeps and evaluate the selected configurations."""
import itertools
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import core
from experiments import FINAL_SEEDS, SELECTION_SEED

RESULTS = Path("results")
EPOCHS = 5
MATRIX_LRS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
MATCHED = {
    "lr": [0.0003, 0.001, 0.003, 0.01, 0.03],
    "wd": [0.0, 0.01, 0.1, 0.3, 1.0],
    "gamma": [0.1, 0.3, 1.0, 10.0, 50.0, 100.0],
}
GRIDS = {
    "adamw": {"lr": [0.0001, 0.0003, 0.001, 0.003, 0.01], "wd": [0.0, 0.1, 1.0]},
    "muon": {"lr": MATRIX_LRS, "wd": [0.0, 0.1, 0.3]},
    "newton_muon": {**MATCHED, "k": [32]},
    "snowball": MATCHED,
    "snowflake": MATCHED,
}


def save(path, rows):
    """Atomically publish completed JSON results, including per-run checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
        try:
            json.dump(rows, file, allow_nan=False)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    temp_path.replace(path)


def configurations(grid):
    for values in itertools.product(*grid.values()):
        yield dict(zip(grid, values))


def cached_run(cache, method, cfg, seed, train_one):
    name = core.cfg_str(cfg).replace(", ", "_")
    path = cache / method / f"{name}_epochs={EPOCHS}_seed={seed}.json"
    if path.exists():
        return json.loads(path.read_text())

    print(f"Training {method}, {core.cfg_str(cfg)}, seed={seed}", flush=True)
    result = train_one(method, cfg, seed)
    save(path, result)
    return result


def main():
    data = core.load("mnist")
    cache = RESULTS / "sweeps/runs/mnist"

    def train_one(method, cfg, seed):
        model, history = core.train(method, cfg, data, EPOCHS, seed=seed)
        if seed == SELECTION_SEED:
            return {"cfg": cfg, "val_loss": history["val_loss"][-1]}

        history["seed"] = seed
        history["full_train_loss"] = core.evaluate(model, *data[0])[0]
        history["test_acc"] = core.evaluate(model, *data[2])[1]
        return history

    sweeps, final, damping = {}, {}, {}
    for method, grid in GRIDS.items():
        trials = [
            cached_run(cache, method, cfg, SELECTION_SEED, train_one)
            for cfg in configurations(grid)
        ]
        winner = min(trials, key=lambda row: row["val_loss"])["cfg"]
        sweeps[method] = {"best": winner, "sweep": trials}
        print(f"Selected {method}: {core.cfg_str(winner)}", flush=True)

        selected = [winner]
        if "gamma" in grid:
            damping[method] = {}
            selected = [
                min((row for row in trials if row["cfg"]["gamma"] == gamma),
                    key=lambda row: row["val_loss"])["cfg"]
                for gamma in grid["gamma"]
            ]

        for cfg in selected:
            runs = [cached_run(cache, method, cfg, seed, train_one) for seed in FINAL_SEEDS]
            if "gamma" in cfg:
                damping[method][str(cfg["gamma"])] = {"config": cfg, "runs": runs}
            if cfg == winner:
                final[method] = runs

    save(RESULTS / "sweeps/mnist.json", sweeps)
    save(RESULTS / "final/mnist.json", final)
    save(RESULTS / "final/damping.json", damping)


if __name__ == "__main__":
    main()
