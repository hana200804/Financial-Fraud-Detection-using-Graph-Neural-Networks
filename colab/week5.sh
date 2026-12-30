#!/usr/bin/env bash
# Week 5 on Colab: reproduce the baselines, then open the test split once.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== Install"
pip install -q -e ".[dev]"
pip freeze > logs/environment.txt

echo "== Data"
[ -f data/processed/nodes.parquet ] || python scripts/prepare_data.py

echo "== Baselines must match the committed validation results"
python -u scripts/train_baselines.py | tee logs/train.txt
python scripts/evaluate.py > logs/evaluate.txt
python - <<'P'
import io, subprocess, pandas as pd
name = "reports/baseline_val_runs.csv"
old = pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"HEAD:{name}"], text=True)))
gap = (pd.read_csv(name).set_index(["experiment", "seed"]) - old.set_index(["experiment", "seed"])).abs()
print(gap.groupby("experiment").max().to_string())
# lbfgs stops at the default tolerance before full convergence, so Logistic Regression (E01, E02)
# lands on a slightly different solution on each CPU type. It is never selected or compared.
linear = gap.index.get_level_values("experiment").str.match("E0[12]")
assert gap.loc[~linear, "average_precision"].max() < 1e-4, "Tree baselines were not reproduced"
assert gap.loc[linear, "average_precision"].max() < 5e-3, "Logistic Regression moved too far"
P
git checkout -q -- reports

echo "== Neural and hybrid models from week 4"
ls models/*.pt > /dev/null 2>&1 || python -u scripts/train_neural.py | tee logs/train_neural.txt
ls models/hybrid/*.joblib > /dev/null 2>&1 || python -u scripts/train_hybrid.py | tee logs/train_hybrid.txt
git checkout -q -- reports

echo "== Inference cost on validation"
python scripts/benchmark_inference.py | tee logs/benchmark.txt

echo "== Open the test split"
git diff --quiet HEAD -- configs/final.yaml || {
    echo "ERROR: configs/final.yaml differs from git HEAD" >&2
    exit 1
}
git log -1 --format='final.yaml frozen in %h at %cI' -- configs/final.yaml | tee logs/frozen.txt
python scripts/predict_test.py --unlock-test | tee logs/predict_test.txt
python scripts/analyze_final.py --unlock-test | tee logs/analyze_final.txt

echo "== Notebook"
jupyter-execute --inplace notebooks/05_final_analysis.ipynb || echo "== NOTEBOOK FAILED, results are still packed"

zip -qr results.zip models reports logs data/predictions notebooks/05_final_analysis.ipynb
echo "== DONE: $(find models -type f | wc -l) models"
