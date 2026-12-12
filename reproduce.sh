#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: ./reproduce.sh [--checkpoints | --train]"
    echo "  (no arguments)  Render all five empirical figure PDFs and print the results from saved measurements."
    echo "  --checkpoints   Download final weights, re-evaluate on MNIST and render the report using the saved histories."
    echo "  --train         Run all MNIST experiments on CUDA, then render the figures and print the results."
}
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

case "${1:-}" in
    --checkpoints)
        python -m analysis.download_checkpoints
        python -m analysis.from_checkpoints
        exit 0
        ;;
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

python -m analysis.render
