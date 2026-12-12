# Input-Aware Muon Optimizers

Reproduce the five-epoch MNIST comparison of AdamW, Muon, Newton–Muon, Snowball and Snowflake. After setup, choose a command.

| Command | What it does |
|---|---|
| `./reproduce.sh --checkpoints` | Downloads the trained weights, re-evaluates the models on MNIST, and produces the tables and figures. Runs on CPU. |
| `./reproduce.sh --train` | Retrains from scratch on CUDA, including hyperparameter selection, the three-seed evaluations and the exact-moment experiments. |
| `./reproduce.sh` | Redraws the figures and prints the tables from the published measurements. Works offline after setup. |

## Clone with or without trained weights

**Without weights** (code, measurements and plots only):

```bash
git clone https://github.com/BubblyBingBong/cs182-final-report-muon.git
cd cs182-final-report-muon
```

**With weights** (also downloads and verifies the 244 MiB checkpoint archive):

```bash
git clone https://github.com/BubblyBingBong/cs182-final-report-muon.git
cd cs182-final-report-muon
python3 -m analysis.download_checkpoints
```

If you already cloned the repository, run just `python3 -m analysis.download_checkpoints` from its root to add the weights. The downloader uses only the Python standard library.

## Set up

From the cloned repository, create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For training, install a CUDA-enabled pair of PyTorch and torchvision packages compatible with your GPU and driver first. The PyTorch installer provides the command for your platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

The reproduction environment used Python 3.14.5, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.4 and Matplotlib 3.11.2.

## Reproduce from trained checkpoints

```bash
./reproduce.sh --checkpoints
```

This uses the weights in `results/checkpoints/`, downloading them if needed, and checks each file's SHA-256. On the first run it also downloads MNIST into `data/`. The command recomputes final losses, test accuracies and Muon's layer-input spectra from the weights. For learning curves and moment-estimation errors during training it uses the step-by-step measurements tracked in Git. The generated PDFs are in `results/from_checkpoints/figures/`, the numerical tables in `results/from_checkpoints/tables.txt`, and the per-model comparisons in `results/from_checkpoints/verification.json`. [Download the checkpoint release](https://github.com/BubblyBingBong/cs182-final-report-muon/releases/tag/mnist-checkpoints-v1)

The release contains one final checkpoint per training run (102 total), each saved after update 2,145. We regenerated these weights with the original configurations and seeds. All 102 final validation losses matched the archived GPU measurements exactly. The inventory below counts a checkpoint once when multiple figures or tables use it. The manifest lists each file, seed, optimizer settings, validation loss and checksum. [Checkpoint manifest](results/checkpoint_manifest.csv)

| Training runs | Final checkpoints |
|---|---:|
| Main comparison (Figure 4) — one winning configuration for each of five optimizers × seeds 1, 2, 3. Figure 1 reuses the Muon runs. | 15 |
| Damping curves (Figures 5 and 7) — Newton–Muon, Snowball and Snowflake each tested six damping values. One value per optimizer already appears in Figure 4. The other five use the best seed-0 learning rate and weight decay at each damping × three evaluation seeds. | 45 |
| Snowflake with hyperparameters held fixed — bias-corrected and exact training-set moments, both at the main Snowflake settings (lr 0.01, wd 0.3, damping 50) × three evaluation seeds. The ordinary estimate reuses Figure 4. | 6 |
| Snowflake with each variant tuned separately — exact training-set moments (lr 0.01, wd 0.3, damping 20) and a fixed isotropic moment (lr 0.005, wd 0.1) × three evaluation seeds. The estimated-moment and Muon entries reuse Figure 4. | 6 |
| Seed-0 winners for the main comparison, damping table and Figure 6 | 30 |

To inspect a single downloaded model, run the following from the repository root.

```bash
python -m analysis.evaluate_checkpoint results/checkpoints/muon/lr=0.02_wd=0.1_seed=1.pt
```

## Reproduce from the saved results

```bash
./reproduce.sh
```

This runs on CPU, reads the tracked JSON measurements in `results/`, prints the numerical summaries, and writes the following PDFs to `results/figures/`. It works without downloading MNIST.

| Figure | PDF |
|---|---|
| 1 · Muon input spectra | `input_spectrum.pdf` |
| 4 · Training and validation curves and median final validation loss at each optimizer's selected settings | `loss_curves.pdf` |
| 5 · Snowball and Snowflake validation by damping | `mnist_damping_curves.pdf` |
| 6 · Snowflake estimated vs. exact moments at matched sweep settings | `snowflake_diagnosis.pdf` |
| 7 · Appendix training curves by damping | `mnist_damping_training.pdf` |

Figures 2 and 3 are diagrams drawn in the paper's LaTeX source. To print only the tables, run `python -m analysis.tables`.

## Train from scratch

```bash
python -c "import torch; print(torch.cuda.is_available())"  # should print True
./reproduce.sh --train
```

Use a fresh checkout to rerun every trial. The first training run downloads MNIST into `data/`. The command runs the stages below in order, writes new measurements in `results/`, then regenerates the PDFs and prints the tables. The exact-moment controls are the most expensive stage: they propagate all 55,000 training images through the updated preceding layers at every step.

To reproduce a single experiment, run its command below. Stages 2–5 read winning configurations from `results/sweeps/mnist.json`; a published copy is included, so each can also be run independently. After individual stages, run `./reproduce.sh` to redraw the plots.

| Stage | Command | Measurements written under `results/` |
|---|---|---|
| 1. Main sweep, final runs, and best configuration per damping | `python -m experiments.paper_runs` | `sweeps/mnist.json`, `final/mnist.json`, `final/damping.json` |
| 2. Separately tuned estimated, exact, and isotropic moment controls, with Muon baseline | `python -m experiments.snowflake_oracle --dataset mnist` | `diagnosis/snowflake_oracle/mnist.json` |
| 3. Estimated, bias-corrected, and exact moments at fixed Snowflake settings | `python -m experiments.matched_moments` | `diagnosis/matched_moments.json` |
| 4. Error of the running moment estimate against the full training set | `python -m experiments.snowflake_diag` | `diagnosis/snowflake_diag/mnist.json` |
| 5. Muon's input spectra on 20,000 training examples | `python -m experiments.input_spectrum` | `diagnosis/input_spectrum.json` |

The main and oracle sweeps cache completed runs under `results/sweeps/runs/` and `results/diagnosis/runs/`. Rerun the same command to resume an interrupted sweep. Use a fresh checkout or move those cache directories aside for a new training run after changing the data or optimizer code.

To regenerate just the final checkpoint inventory on CUDA, run `python -m experiments.final_checkpoints` in a checkout with the published measurement JSONs. It trains the selected configurations and skips weights already present under `results/checkpoints/`.

## Experimental protocol

The model is a bias-free 784 → 512 → 512 → 10 ReLU MLP. All methods use the same 55,000/5,000 train/validation split, batch size 128 and five-epoch linear learning-rate schedule (2,145 updates). Final test accuracy uses the official 10,000-image test set.

**Seed 0 selects hyperparameters by final validation loss. Seeds 1, 2 and 3 evaluate the selected configurations.** The main sweep covers 15 AdamW, 18 Muon and 150 configurations each for Newton–Muon, Snowball and Snowflake. Newton–Muon refreshes its preconditioner every 32 steps; Snowball and Snowflake refresh every 10. The grids are defined in `experiments/paper_runs.py` and the optimizer updates in `core.py`.

The main results table reports means and sample standard deviations across the three evaluation seeds. The loss curves show pointwise medians and min–max bands, with training losses smoothed separately for each seed. Figure 6 and the damping-sweep table report seed-0 selection results.
