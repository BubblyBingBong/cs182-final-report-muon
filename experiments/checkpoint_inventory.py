"""Unique final model weights needed to verify the paper's selected MNIST runs."""
import json
from pathlib import Path

from experiments import SELECTION_SEED


def selected_runs(results=Path("results")):
    """Yield (method, config, seed, published final validation loss) once per model."""
    def read(name):
        return json.loads((results / name).read_text())

    selected = {}

    def add(method, cfg, seed, loss):
        key = method, tuple(sorted(cfg.items())), seed
        if key in selected and selected[key][3] != loss:
            raise ValueError(f"Published validation losses disagree for {key}")
        selected[key] = (method, cfg, seed, loss)

    # Figure 4 and the main results table. Figure 1 uses these same Muon weights.
    sweeps = read("sweeps/mnist.json")
    for method, histories in read("final/mnist.json").items():
        cfg = sweeps[method]["best"]
        winning_row = next(row for row in sweeps[method]["sweep"] if row["cfg"] == cfg)
        add(method, cfg, SELECTION_SEED, winning_row["val_loss"])
        for history in histories:
            add(method, cfg, history["seed"], history["val_loss"][-1])

    # The damping table uses seed 0; Figures 5 and 7 use the three evaluation seeds.
    for method, entries in read("final/damping.json").items():
        for entry in entries.values():
            cfg = entry["config"]
            candidates = (r for r in sweeps[method]["sweep"] if r["cfg"]["gamma"] == cfg["gamma"])
            winner = min(candidates, key=lambda r: r["val_loss"])
            if winner["cfg"] != cfg:
                raise ValueError(f"Damping winner disagrees with evaluation settings for {method}, {cfg}")
            add(method, cfg, SELECTION_SEED, winner["val_loss"])
            for history in entry["runs"]:
                add(method, cfg, history["seed"], history["val_loss"][-1])

    # Three-seed oracle table, then the matched controls quoted in the discussion.
    oracle = read("diagnosis/snowflake_oracle/mnist.json")
    for variant, rows in oracle["final"].items():
        method = "snowflake" if variant == "est" else variant
        for row in rows:
            add(method, oracle["best"][variant], row["seed"], row["val_loss"])
    matched_methods = {"estimated": "snowflake", "exact": "oracle", "corrected": "corrected"}
    for variant, rows in read("diagnosis/matched_moments.json").items():
        for row in rows:
            add(matched_methods[variant], sweeps["snowflake"]["best"], row["seed"], row["val_loss"])

    # Figure 6 plots the seed-0 minima over learning rates common to both grids at wd=0.3.
    candidates = {
        variant: {(r["cfg"]["gamma"], r["cfg"]["lr"]): r for r in oracle["sweeps"][variant]
                  if r["cfg"]["wd"] == 0.3}
        for variant in ("est", "oracle")
    }
    shared = candidates["est"].keys() & candidates["oracle"].keys()
    for variant, method in (("est", "snowflake"), ("oracle", "oracle")):
        for gamma in sorted({g for g, _ in shared}):
            rows = (candidates[variant][key] for key in sorted(shared) if key[0] == gamma)
            winner = min(rows, key=lambda r: r["val_loss"])
            add(method, winner["cfg"], SELECTION_SEED, winner["val_loss"])

    yield from selected.values()
