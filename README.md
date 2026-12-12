# Input-Aware Muon Optimizers

Code and saved measurements for the five-epoch MNIST comparison of AdamW, Muon, Newton–Muon, Snowball and Snowflake. To reproduce the paper's tables and empirical figures from the published measurements, run `./reproduce.sh`. To train the models and generate those measurements yourself, run `./reproduce.sh --train`.

## Set up

Run these commands in Bash. All experiment commands below assume the repository root is the current directory and the virtual environment is active.

```bash
git clone https://github.com/BubblyBingBong/cs182-final-report-muon.git
cd cs182-final-report-muon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For training, install a CUDA-enabled pair of PyTorch and torchvision packages compatible with your GPU and driver first. The PyTorch installer provides the command for your platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

The reproduction environment used Python 3.14.5, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.4 and Matplotlib 3.11.2.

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

The first training run downloads MNIST into `data/`. The command runs the stages below in order, writes new measurements in `results/`, then regenerates the PDFs and prints the tables. The exact-moment controls are the most expensive stage: they propagate all 55,000 training images through the updated preceding layers at every step.

To reproduce a single experiment, run its command below. Stages 2–5 read winning configurations from `results/sweeps/mnist.json`; a published copy is included, so each can also be run independently. After individual stages, run `./reproduce.sh` to redraw the plots.

| Stage | Command | Measurements written under `results/` |
|---|---|---|
| 1. Main sweep, final runs, and best configuration per damping | `python -m experiments.paper_runs` | `sweeps/mnist.json`, `final/mnist.json`, `final/damping.json` |
| 2. Separately tuned estimated, exact, and isotropic moment controls, with Muon baseline | `python -m experiments.snowflake_oracle --dataset mnist` | `diagnosis/snowflake_oracle/mnist.json` |
| 3. Estimated, bias-corrected, and exact moments at fixed Snowflake settings | `python -m experiments.matched_moments` | `diagnosis/matched_moments.json` |
| 4. Error of the running moment estimate against the full training set | `python -m experiments.snowflake_diag` | `diagnosis/snowflake_diag/mnist.json` |
| 5. Muon's input spectra on 20,000 training examples | `python -m experiments.input_spectrum` | `diagnosis/input_spectrum.json` |

The main and oracle sweeps cache completed runs under `results/sweeps/runs/` and `results/diagnosis/runs/`. Rerun the same command to resume an interrupted sweep. Use a fresh checkout or move those cache directories aside for a new training run after changing the data or optimizer code.

## Experimental protocol

The model is a bias-free 784 → 512 → 512 → 10 ReLU MLP. All methods use the same 55,000/5,000 train/validation split, batch size 128 and five-epoch linear learning-rate schedule (2,145 updates). Final test accuracy uses the official 10,000-image test set.

**Seed 0 selects hyperparameters by final validation loss. Seeds 1, 2 and 3 evaluate the selected configurations.** The main sweep covers 15 AdamW, 18 Muon and 150 configurations each for Newton–Muon, Snowball and Snowflake. Newton–Muon refreshes its preconditioner every 32 steps; Snowball and Snowflake refresh every 10. The grids are defined in `experiments/paper_runs.py` and the optimizer updates in `core.py`.

The main results table reports means and sample standard deviations across the three evaluation seeds. The loss curves show pointwise medians and min–max bands, with training losses smoothed separately for each seed. Figure 6 and the damping-sweep table report seed-0 selection results.
