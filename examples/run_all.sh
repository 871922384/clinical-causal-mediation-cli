#!/usr/bin/env bash
# Complete CLI walkthrough using the bundled example dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="examples/out"
mkdir -p "$OUT"

clinical-mediation analyze \
  --data examples/subject_level.csv \
  --covariates age,severity \
  --bootstrap 2000 --monte-carlo 2000 --seed 42 \
  --json "$OUT/analysis.json" --csv "$OUT/analysis.csv" \
  --md "$OUT/analysis.md" --svg "$OUT/path.svg"

clinical-mediation sensitivity \
  --data examples/subject_level.csv \
  --covariates age,severity \
  --rho-min -0.9 --rho-max 0.9 --steps 37 \
  --json "$OUT/sensitivity.json" --csv "$OUT/sensitivity.csv" \
  --md "$OUT/sensitivity.md" --svg "$OUT/sensitivity.svg"

clinical-mediation validate --json "$OUT/validation.json"
clinical-mediation demo --out-dir "$OUT/demo" --bootstrap 500 --monte-carlo 1000

echo "wrote artifacts to $OUT"
