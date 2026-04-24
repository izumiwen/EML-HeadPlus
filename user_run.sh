#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

mkdir -p outputs

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
LOG_PATH="$PROJECT_ROOT/outputs/eml_headpp_stage_c_hard_stress_${TIMESTAMP}.log"

echo "Running EML-Head++ Stage C hard-stress benchmark"
echo "Log: $LOG_PATH"

# source /home/yukihatarin/miniconda3/etc/profile.d/conda.sh
# conda activate eml-head
# Alternatively, if using venv:
if [ -d "venv" ]; then
    source venv/bin/activate
fi

export PYTHONPATH=$PYTHONPATH:$(pwd)/src

python -m eml_head.cli sweep --config configs/eml_headpp_stage_c_hard_stress.yaml | tee "$LOG_PATH"
python -m eml_head.cli index-notes | tee -a "$LOG_PATH"
