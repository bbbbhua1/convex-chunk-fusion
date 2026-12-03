#!/bin/bash
# Render one figure script on the server and run the nature-figure QA gates (collision + 5 pt text floor).
# Usage: analysis/render_and_audit.sh fig_solver [extra args]
source "$(dirname "$0")/../tools/env.sh"
cd "$(dirname "$0")/.."
name=$1; shift
PY=$PROJ/envs/analysis/bin/python
$PY analysis/$name.py $DATA/results $DATA/figures "$@" 2>&1 | grep -v -i warn | tail -3
for pdf in $DATA/figures/${name}*.pdf; do
  case $pdf in *collision*) continue;; esac
  echo "== $(basename $pdf)"
  $PY analysis/qa/audit_figure_collisions.py $pdf --json-out ${pdf%.pdf}.collision.json 2>&1 | grep -E "^summary|^verdict"
  $PY analysis/qa/audit_pdf_text.py $pdf 2>&1 | grep -E "minimum found|verdict"
done
