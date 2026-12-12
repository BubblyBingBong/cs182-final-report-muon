"""Print the paper's MNIST results from the saved experiment measurements."""
import json
from pathlib import Path
from statistics import mean, stdev

from experiments import FINAL_SEEDS

RESULTS = Path("results")


def read(name):
    return json.loads((RESULTS / name).read_text())


def check_final_seeds(runs):
    seeds = sorted(run["seed"] for run in runs)
    if tuple(seeds) != FINAL_SEEDS:
        raise ValueError(f"Expected evaluation seeds {FINAL_SEEDS}, found {seeds}")


def mean_sd(values):
    return f"{mean(values):.6f} ± {stdev(values):.6f}"


def main():
    sweeps = read("sweeps/mnist.json")
    print("Five-epoch MNIST results (mean ± sample SD over evaluation seeds)")
    for method, runs in read("final/mnist.json").items():
        check_final_seeds(runs)
        print(f"\n{method}  {sweeps[method]['best']}")
        print("  Full training loss:", mean_sd([r["full_train_loss"] for r in runs]))
        print("  Validation loss:", mean_sd([r["val_loss"][-1] for r in runs]))
        print("  Test accuracy (%):", mean_sd([100 * r["test_acc"] for r in runs]))

    print("\nBest final validation loss at each damping (selection seed 0)")
    for method in ("newton_muon", "snowball", "snowflake"):
        best = {}
        for row in sweeps[method]["sweep"]:
            gamma = row["cfg"]["gamma"]
            if gamma not in best or row["val_loss"] < best[gamma]["val_loss"]:
                best[gamma] = row
        # Select on the original sweep; optionally report the reloaded winner's endpoint.
        print(method, "  ".join(
            f"γ={g:g}: {row.get('checkpoint_val_loss', row['val_loss']):.6f}"
            for g, row in sorted(best.items())
        ))

    print("\nSeparately tuned oracle controls")
    oracle = read("diagnosis/snowflake_oracle/mnist.json")
    for method, runs in oracle["final"].items():
        check_final_seeds(runs)
        print(f"{method}  {oracle['best'][method]}")
        print("  Validation loss:", mean_sd([r["val_loss"] for r in runs]))
        print("  Test accuracy (%):", mean_sd([100 * r["test_acc"] for r in runs]))

    print("\nMatched controls at the selected Snowflake hyperparameters")
    for method, runs in read("diagnosis/matched_moments.json").items():
        check_final_seeds(runs)
        print(f"{method}: train {mean_sd([r['train_loss'] for r in runs])}, "
              f"validation {mean_sd([r['val_loss'] for r in runs])}")

    runs = read("diagnosis/snowflake_diag/mnist.json")["runs"]
    check_final_seeds(runs)
    print("\nMean relative error of the estimated input moment")
    for layer, _ in enumerate(runs[0]["relerr"]):
        errors = [run["relerr"][layer] for run in runs]
        print(f"Layer {layer + 1}: step {runs[0]['step'][0]} "
              f"{mean(e[0] for e in errors):.2%}, final {mean(e[-1] for e in errors):.2%}")


if __name__ == "__main__":
    main()
