#!/usr/bin/env zsh
# Cross-model table via the CLI: own objective (labeled) + common yardstick.

set -euo pipefail
for spec in "linear 0" "dddro 0" "dddro 0.05" "dddro 0.2" "multistage 0" "multistage 0.05"; do
  model=${spec% *}; rho=${spec#* }
  python -m article.main --model "$model" --rho "$rho" --no-plot
done