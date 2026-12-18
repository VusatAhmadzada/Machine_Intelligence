#!/bin/bash
# Regenerate tables, figures, report numbers and slides from the experiment
# outputs, then check every number in the deliverables.
# Run from the project root after the experiments:  bash update_deliverables.sh
set -euo pipefail
cd "$(dirname "$0")"

cd src
python make_figures.py          # results/RESULTS.md, results/tables, results/figures
python timeline.py ../app/examples/azerbaijani_mehelle_2003_excerpt_16m30s.wav --model bilingual4_svm \
    --output ../results/figures/timeline_mehelle_excerpt.png --csv ../results/tables/timeline_mehelle_excerpt.csv >/dev/null
python supporting_stats.py      # results/experiments/supporting_stats.json (+ leakage checks)
python report_numbers.py        # report/numbers.tex, presentation/numbers.json
cd ..

if command -v pdflatex >/dev/null; then
  (cd report && pdflatex -interaction=nonstopmode final_report.tex >/dev/null \
             && pdflatex -interaction=nonstopmode final_report.tex >/dev/null)
  rm -f report/*.aux report/*.log report/*.out
  echo "report/final_report.pdf rebuilt"
else
  echo "pdflatex not found: report not rebuilt (see docs/LOCAL_SETUP.md, step 8)"
fi

if command -v node >/dev/null && [ -d presentation/node_modules/pptxgenjs ]; then
  node presentation/build_slides.js
  echo "presentation/slides.pptx rebuilt: export it to presentation/slides.pdf (File > Export > PDF)"
else
  echo "Node.js/pptxgenjs not found: slides not rebuilt (see docs/LOCAL_SETUP.md, step 8)"
fi

python src/verify_deliverables.py
