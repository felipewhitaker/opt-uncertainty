#!/usr/bin/env zsh
# Sweep the KL radius rho across models through article.main's CLI.
# Usage: ./scripts/rho_sweep.sh [outdir]
# NOTE: assumes main.py's flag is --rho; if main.py names it differently,
# change RHO_FLAG below (single place to fix).

set -euo pipefail

OUTDIR="${1:-results}"
RHO_FLAG="--rho"
RHOS=(0.0 0.01 0.02 0.05 0.1 0.2 0.5)
MODELS=(dddro multistage)   # linear ignores rho; omit it from the sweep

mkdir -p "$OUTDIR"
for model in $MODELS; do
  for rho in $RHOS; do
    echo "== $model  rho=$rho =="
    python -m article.main --model "$model" $RHO_FLAG "$rho" --outdir "$OUTDIR"
  done
done
