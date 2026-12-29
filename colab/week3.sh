#!/usr/bin/env bash
# Week 3 on Colab (GPU): 30 MLP, GCN and GraphSAGE runs, validation report, notebook.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/environment.txt

echo "== Data"
python scripts/prepare_data.py

echo "== Train 30 neural models"
python -u scripts/train_neural.py | tee logs/train_neural.txt

echo "== Validation report"
python scripts/evaluate.py --suite neural | tee logs/evaluate_neural.txt

echo "== Notebook"
jupyter-execute --inplace notebooks/03_gnn_analysis.ipynb

zip -qr results.zip models mlflow.db reports logs notebooks/03_gnn_analysis.ipynb
echo "== DONE: $(ls models | wc -l) models"
