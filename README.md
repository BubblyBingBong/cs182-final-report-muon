# Input-Aware Muon Optimizers

Code, checkpoints and measurements for the CS182 report comparing AdamW, Muon, Newton–Muon, Snowball and Snowflake on MNIST. The model is a bias-free 784 → 512 → 512 → 10 ReLU MLP. Each run trains for five epochs (2,145 updates) with batch size 128 and linear learning-rate decay. The split contains 55,000 training images, 5,000 validation images and 10,000 test images.

## Clone with or without trained weights

```bash
git clone https://github.com/BubblyBingBong/cs182-final-report-muon.git
cd cs182-final-report-muon
```

A normal clone contains the code, figures and recorded measurements. To add weights, choose a download below. Both commands use only the Python standard library, install into `results/checkpoints/`, and verify every file's SHA-256. Running both reuses their 21 shared checkpoints.

| Collection | Command from the repository root | Contents |
|---|---|---|
| Paper checkpoints | `python3 -m analysis.download_checkpoints` | 102 final models used in the paper, including the three-seed evaluations (244 MiB). [Manifest](results/checkpoint_manifest.csv) · [Release](https://github.com/BubblyBingBong/cs182-final-report-muon/releases/tag/mnist-checkpoints-v1) |
| Full main sweep | `python3 -m analysis.download_checkpoints --full-sweep` | Final weights for all 483 seed-0 trials: 15 AdamW, 18 Muon, 150 Newton–Muon, 150 Snowball and 150 Snowflake (1.12 GiB). [Manifest](results/main_sweep_checkpoint_manifest.csv) · [Release by optimizer](https://github.com/BubblyBingBong/cs182-final-report-muon/releases/tag/mnist-main-sweep-v1) |

Seed 0 selects hyperparameters by final validation loss. Seeds 1, 2 and 3 evaluate the winners. The main results table reports means and sample standard deviations. Curves show pointwise medians and min–max bands. [All sweep scores and winning configurations](results/sweeps/mnist.json)

## Set up

Use Python with `venv` and `pip`. Run the following from the repository root in Bash.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux, for a smaller CPU-only install, run `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision` **before** installing the requirements. Training requires a CUDA-enabled PyTorch and torchvision installation. The training environment used Python 3.14.5, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.4 and Matplotlib 3.11.2. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Reproduce the paper

| Goal | Command | Output |
|---|---|---|
| Redraw the five empirical figures and print the tables from recorded measurements | `./reproduce.sh` | PDFs in `results/figures/`, tables in the terminal. Works offline after setup. |
| Re-evaluate the 102 paper checkpoints on CPU | `./reproduce.sh --checkpoints` | PDFs in `results/from_checkpoints/figures/`, plus `tables.txt` and per-run `verification.json` in `results/from_checkpoints/`. Downloads MNIST and any missing paper weights automatically. |
| Retrain the sweeps, final runs and diagnostics on CUDA | `./reproduce.sh --train` | New measurements in `results/`, PDFs in `results/figures/`, tables in the terminal. Use a fresh clone for a new sweep. |

Checkpoint evaluation recomputes the train/validation losses, test accuracies and Muon layer-input spectra from the weights. For the earlier points on the learning curves and the moment errors during training, it reads the stepwise measurements in Git.

| Figure | PDF filename |
|---|---|
| 1 · Muon layer-input spectra | `input_spectrum.pdf` |
| 4 · Optimizer comparison and final validation losses | `loss_curves.pdf` |
| 5 · Validation loss by damping | `mnist_damping_curves.pdf` |
| 6 · Estimated vs. exact Snowflake moments | `snowflake_diagnosis.pdf` |
| 7 · Training loss by damping | `mnist_damping_training.pdf` |

Figures 2 and 3 are diagrams. To rebuild their two-page PDF with Tectonic, run `tectonic --outdir results/figures plots/schematics.tex`. [Diagram source](plots/schematics.tex)

To evaluate one checkpoint, pass its path to the evaluator, for example `python -m analysis.evaluate_checkpoint results/checkpoints/muon/lr=0.02_wd=0.1_seed=1.pt` after downloading the paper checkpoints.

## Which runs make up the 102 paper checkpoints?

| Runs counted once across figures and tables | Checkpoints |
|---|---:|
| Five winning optimizer configurations × three evaluation seeds. Figure 1 reuses the Muon runs. | 15 |
| Three optimizers × five other damping values × three evaluation seeds. Each damping value uses its own best seed-0 learning rate and weight decay. | 45 |
| Snowflake at fixed lr 0.01, wd 0.3 and damping 50: bias-corrected and exact training-set moments × three evaluation seeds. The ordinary estimate reuses the main comparison. | 6 |
| Separately tuned Snowflake controls: exact moments (lr 0.01, wd 0.3, damping 20) and fixed isotropic moments (lr 0.005, wd 0.1) × three evaluation seeds. | 6 |
| Seed-0 winners for the main comparison, damping table and Figure 6. | 30 |

## Run an individual experiment

The shared model, data split and optimizer updates are in [core.py](core.py). Run any stage below with `python -m` followed by its module name. The published selection results in `results/sweeps/mnist.json` let you run stages 2–5 independently.

| Stage | Module |
|---|---|
| 1. Main hyperparameter sweep, three-seed finals and damping curves | `experiments.paper_runs` |
| 2. Separately tune the estimated, exact and isotropic moment controls | `experiments.snowflake_oracle` |
| 3. Compare estimated, bias-corrected and exact moments at fixed settings | `experiments.matched_moments` |
| 4. Measure moment-estimation error during training | `experiments.snowflake_diag` |
| 5. Measure Muon input spectra on 20,000 training examples | `experiments.input_spectrum` |

Run `./reproduce.sh` after training to regenerate figures and tables. An interrupted sweep resumes from individual run records under `results/sweeps/runs/` and `results/diagnosis/runs/`. The full-training-set exact moment is the most expensive control: each step propagates all 55,000 training images through the updated preceding layers.

To regenerate only missing weights on CUDA, run `python -m experiments.final_checkpoints` for the paper collection or add `--full-sweep` for every main-sweep trial.
