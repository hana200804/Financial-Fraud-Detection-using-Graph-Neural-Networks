#!/usr/bin/env bash
# Week 2 on Colab: data, tests, 60 baseline runs, validation report, notebook.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/environment.txt

echo "== Data"
python scripts/prepare_data.py

echo "== Tests"
python -m pytest -q | tee logs/pytest.txt

echo "== Train 60 baselines"
rm -rf models mlflow.db
python -u scripts/train_baselines.py | tee logs/train.txt

echo "== Validation report"
python scripts/evaluate.py | tee logs/evaluate.txt

echo "== Test split must stay locked"
if python scripts/evaluate.py --split test > logs/locked.txt 2>&1; then
  echo "ERROR: evaluate.py opened the test split"; exit 1
fi
cat logs/locked.txt

echo "== Reproduce E04 in a separate copy"
rm -rf /tmp/repro && mkdir /tmp/repro
cp -r configs data scripts src /tmp/repro/
(cd /tmp/repro && PYTHONPATH=src python -u scripts/train_baselines.py --experiments E04) | grep '^E04 ' > logs/repro_e04.txt
grep '^E04 ' logs/train.txt | diff - logs/repro_e04.txt && echo "E04 reproduced exactly"

echo "== Notebook"
jupyter-execute --inplace notebooks/02_baseline_analysis.ipynb

zip -qr results.zip models mlflow.db reports logs notebooks/02_baseline_analysis.ipynb
echo "== DONE: $(ls models | wc -l) models, results.zip $(du -h results.zip | cut -f1)"
