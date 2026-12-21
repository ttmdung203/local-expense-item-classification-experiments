#!/usr/bin/env bash
# All tables, figures and numbers of the paper from the predictions in outputs/experiments.
# No training and no API calls.
#   conda activate eicd_env && bash scripts/run_analysis.sh
source "$(dirname "$0")/_common.sh"
require_env "$EICD_ENV"

log "Collect run summaries"
python analysis/collect_results.py
log "Bootstrap confidence intervals"
python analysis/bootstrap_ci.py
log "Numbers quoted in the paper"
python analysis/paper_numbers.py
log "Figures"
python analysis/make_figures.py
log "Done. Outputs in $ANALYSIS_DIR"