#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: ./reproduce.sh [--train]"
    echo "  (no arguments)  Render all five empirical figure PDFs and print the results from saved measurements."
    echo "  --train         Run all MNIST experiments on CUDA, then render the figures and print the results."
}
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

case "${1:-}" in
    --train)
        python -c 'import torch; import sys; sys.exit(0 if torch.cuda.is_available() else "Training requires CUDA. Check the PyTorch installation and GPU visibility.")'
        python -m experiments.paper_runs
        python -m experiments.snowflake_oracle --dataset mnist
        python -m experiments.matched_moments
        python -m experiments.snowflake_diag
        python -m experiments.input_spectrum
        ;;
    --help|-h) usage; exit 0 ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac

python -m plots.input_spectrum
python -m plots.loss_curves
python -m plots.damping
python -m plots.snowflake_diagnosis
python -m analysis.tables
