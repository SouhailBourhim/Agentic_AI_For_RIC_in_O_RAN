#!/usr/bin/env bash
# Builds the final report's TikZ figures: each fig-*.tex gives fig-*.pdf (included by the report) and fig-*.png
# (a preview for docs/Rapport_final_plan.md). The computed plots (plot-*) come from `uv run python -m eval.plot_report`.
#
#   docs/report/figures/build.sh                  # every figure
#   docs/report/figures/build.sh fig-garde-fous   # one figure
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -eq 0 ]; then
  set -- fig-*.tex
fi
for arg in "$@"; do
  name="${arg%.tex}"
  latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet "$name.tex" >/dev/null \
    || { echo "FAILED: $name (see $name.log)"; exit 1; }
  pdftoppm -png -r 200 -singlefile "$name.pdf" "$name"
  echo "built $name.pdf and $name.png"
done
latexmk -c >/dev/null 2>&1
