"""Re-evaluate final MNIST checkpoint files on the paper's train, validation and test splits."""
import argparse
import math
from pathlib import Path

import torch

import core


def load_evaluation_data(device):
    if device == "cpu":
        # The small dense MNIST layers evaluate faster with a modest thread count.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return core.load("mnist", device=device)


def read_and_evaluate(path, model, data):
    """Load one model and measure its endpoints using the paper's evaluation function."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    train, validation, test = data
    train_loss, _ = core.evaluate(model, *train)
    val_loss, val_acc = core.evaluate(model, *validation)
    test_loss, test_acc = core.evaluate(model, *test)
    # Float32 reductions can differ slightly across CPU and CUDA.
    if not math.isclose(val_loss, checkpoint["val_loss"], abs_tol=1e-6, rel_tol=1e-5):
        raise ValueError(f"{path}: reloaded validation loss {val_loss:.8f} differs from "
                         f"the saved value {checkpoint['val_loss']:.8f}")
    return checkpoint, dict(train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
                            test_loss=test_loss, test_acc=test_acc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="One or more final .pt files")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    data = load_evaluation_data(args.device)
    model = core.MLP(data[0][0].shape[1]).to(args.device).eval()
    for path in args.checkpoints:
        checkpoint, scores = read_and_evaluate(path, model, data)
        print(f"{path} ({checkpoint['method']}, seed {checkpoint['seed']}, "
              f"{core.cfg_str(checkpoint['cfg'])})")
        print(f"  Train loss {scores['train_loss']:.8f}  Validation loss {scores['val_loss']:.8f}  "
              f"Test accuracy {100 * scores['test_acc']:.2f}%")
        print(f"  Validation loss recorded with weights {checkpoint['val_loss']:.8f}  "
              f"Published {checkpoint['published_val_loss']:.8f}")


if __name__ == "__main__":
    main()
