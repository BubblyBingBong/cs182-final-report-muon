"""Reproduce endpoint measurements and Muon spectra from the selected model checkpoints."""
import argparse
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import core
from analysis.evaluate_checkpoint import load_evaluation_data, read_and_evaluate
from analysis.render import render
from experiments import FINAL_SEEDS, SELECTION_SEED
from experiments.checkpoint_inventory import selected_runs
from experiments.final_checkpoints import checkpoint_path
from experiments.input_spectrum import SAMPLE_SIZE, layer_spectra
from experiments.paper_runs import RESULTS, save


def key(method, cfg, seed):
    return method, tuple(sorted(cfg.items())), seed


def evaluate_all(device):
    """Verify the released inventory and evaluate the same network on all three splits."""
    inventory = list(selected_runs())
    missing = [checkpoint_path(m, c, s) for m, c, s, _ in inventory
               if not checkpoint_path(m, c, s).is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} checkpoints, including {missing[0]}. "
                         "Run python3 -m analysis.download_checkpoints from the repository root.")
    data = load_evaluation_data(device)
    model = core.MLP(data[0][0].shape[1]).to(device).eval()
    scores, spectra, verification = {}, [], []
    for method, cfg, seed, reference in inventory:
        path = checkpoint_path(method, cfg, seed)
        cp, measured = read_and_evaluate(path, model, data)
        if (cp["method"], cp["cfg"], cp["seed"], cp["published_val_loss"]) != (method, cfg, seed, reference):
            raise ValueError(f"{path} does not match the published run")
        scores[key(method, cfg, seed)] = measured
        verification.append(dict(path=str(path), method=method, cfg=cfg, seed=seed, **measured,
                                 published_val_loss=reference, saved_val_loss=cp["val_loss"],
                                 val_loss_difference=measured["val_loss"] - reference))
        if method == "muon" and seed in FINAL_SEEDS:
            spectra.append(dict(seed=seed, layers=layer_spectra(model, data[0][0][:SAMPLE_SIZE])))
    return scores, spectra, verification


def populate(destination, scores, spectra):
    def read(name):
        return json.loads((RESULTS / name).read_text())

    def update_history(history, method, cfg):
        measured = scores[key(method, cfg, history["seed"])]
        history["val_loss"][-1] = measured["val_loss"]
        if "val_acc" in history:
            history["val_acc"][-1] = measured["val_acc"]
        history["full_train_loss"] = measured["train_loss"]
        if "final_train_loss" in history:
            history["final_train_loss"] = measured["train_loss"]
        history.update(test_acc=measured["test_acc"], test_loss=measured["test_loss"])

    def annotate_selection(method, rows):
        # Preserve the original seed-0 ranking and attach measurements from selected weights.
        for row in rows:
            measured = scores.get(key(method, row["cfg"], SELECTION_SEED))
            if measured is not None:
                row["checkpoint_val_loss"] = measured["val_loss"]

    sweeps = read("sweeps/mnist.json")
    main = read("final/mnist.json")
    for method, histories in main.items():
        for history in histories:
            update_history(history, method, sweeps[method]["best"])
        annotate_selection(method, sweeps[method]["sweep"])
    save(destination / "sweeps/mnist.json", sweeps)
    save(destination / "final/mnist.json", main)
    damping = read("final/damping.json")
    for method, entries in damping.items():
        for entry in entries.values():
            for history in entry["runs"]:
                update_history(history, method, entry["config"])
    save(destination / "final/damping.json", damping)

    oracle = read("diagnosis/snowflake_oracle/mnist.json")
    for variant, rows in oracle["final"].items():
        method = "snowflake" if variant == "est" else variant
        for row in rows:
            measured = scores[key(method, oracle["best"][variant], row["seed"])]
            row.update({f: measured[f] for f in ("val_loss", "val_acc", "test_loss", "test_acc")})
        losses = [r["val_loss"] for r in rows]
        accuracies = [100 * r["test_acc"] for r in rows]
        oracle["table"][variant].update(val_loss_mean=mean(losses), val_loss_std=stdev(losses),
                                        test_acc_mean=mean(accuracies), test_acc_std=stdev(accuracies))
        annotate_selection(method, oracle["sweeps"].get(variant, []))
    save(destination / "diagnosis/snowflake_oracle/mnist.json", oracle)
    matched = read("diagnosis/matched_moments.json")
    for variant, method in (("estimated", "snowflake"), ("corrected", "corrected"), ("exact", "oracle")):
        for row in matched[variant]:
            measured = scores[key(method, sweeps["snowflake"]["best"], row["seed"])]
            row.update(train_loss=measured["train_loss"], val_loss=measured["val_loss"])
    save(destination / "diagnosis/matched_moments.json", matched)
    save(destination / "diagnosis/input_spectrum.json",
         dict(config=sweeps["muon"]["best"], sample_size=SAMPLE_SIZE, runs=spectra))
    # Moment-estimation error requires the running optimizer state at each measurement step.
    save(destination / "diagnosis/snowflake_diag/mnist.json", read("diagnosis/snowflake_diag/mnist.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    scores, spectra, verified = evaluate_all(args.device)
    output = RESULTS / "from_checkpoints"
    with TemporaryDirectory(dir=RESULTS) as temp:
        work = Path(temp).resolve()
        derived = work / "results"
        populate(derived, scores, spectra)
        save(derived / "verification.json", verified)
        with (derived / "tables.txt").open("w") as tables:
            render(work, stdout=tables)
        shutil.copytree(derived, output, dirs_exist_ok=True)
    largest = max(abs(row["val_loss_difference"]) for row in verified)
    print(f"Verified {len(verified)} checkpoints. Largest absolute validation-loss difference "
          f"from the published runs: {largest:.8g}")
    print(f"Figures, tables, and per-run validation differences: {output}/")


if __name__ == "__main__":
    main()
