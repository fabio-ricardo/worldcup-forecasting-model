#!/usr/bin/env bash
# Reproduce every number, table and figure in the revised paper.
set -euo pipefail
mkdir -p data
if [ ! -d data/international_results ]; then
  git clone https://github.com/martj42/international_results data/international_results
fi
git -C data/international_results checkout ca84241bb3eed854a1956a2fab442fe4daad40dd
python pipeline.py data/international_results out
python evaluate.py out original_v1
python summarize.py out
python figures.py out fig
