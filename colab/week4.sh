#!/usr/bin/env bash
# Week 4 on Colab (GPU): all neural models, hybrids, ablation, validation reports, notebook.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/environment.txt

echo "== Data"
python scripts/prepare_data.py

echo "== Train 40 neural models"
python -u scripts/train_neural.py | tee logs/train_neural.txt
python scripts/evaluate.py --suite neural | tee logs/evaluate_neural.txt

echo "== Train 30 hybrids and 10 controls"
python -u scripts/train_hybrid.py | tee logs/train_hybrid.txt

echo "== Ablation"
python -u scripts/run_ablation.py | tee logs/ablation.txt

echo "== Notebook"
jupyter-execute --inplace notebooks/04_ablation_analysis.ipynb || echo "== NOTEBOOK FAILED, results are still packed"

zip -qr results.zip models mlflow.db reports logs notebooks/04_ablation_analysis.ipynb
echo "== DONE: $(find models -type f | wc -l) models"
