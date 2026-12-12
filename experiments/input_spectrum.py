"""Measure normalized input spectra for the selected MNIST Muon model on evaluation seeds."""
import json
from pathlib import Path

import torch

from core import load, train
from experiments import FINAL_SEEDS

SAMPLE_SIZE = 20_000


@torch.no_grad()
def layer_spectra(model, inputs):
    model(inputs)  # Records the inputs to each layer in model.inputs.
    layers = []
    for layer_inputs in model.inputs:
        directions = (layer_inputs / layer_inputs.norm(dim=1, keepdim=True).clamp_min(1e-12)).double()
        moment = directions.T @ directions / len(directions)
        eigenvalues = torch.linalg.eigvalsh(moment).flip(0).clamp_min(0).cpu()
        effective_rank = eigenvalues.sum().square() / eigenvalues.square().sum()
        layers.append({
            "spectrum": (eigenvalues / eigenvalues.mean()).tolist(),
            "effective_rank": effective_rank.item(),
        })
    return layers


def main():
    data = load("mnist")
    config = json.loads(Path("results/sweeps/mnist.json").read_text())["muon"]["best"]
    inputs = data[0][0][:SAMPLE_SIZE]
    runs = []
    for seed in FINAL_SEEDS:
        model, _ = train("muon", config, data, epochs=5, seed=seed)
        runs.append({"seed": seed, "layers": layer_spectra(model, inputs)})

    output = Path("results/diagnosis/input_spectrum.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"config": config, "sample_size": len(inputs), "runs": runs}, allow_nan=False))


if __name__ == "__main__":
    main()
