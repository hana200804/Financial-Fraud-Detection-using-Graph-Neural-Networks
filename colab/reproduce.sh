#!/usr/bin/env bash
# Reproduce the full README pipeline from scratch on a clean Colab runtime,
# then compare reproduced reports against committed CSVs in git HEAD.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs logs/done

run_step() {
    local marker="$1"
    local title="$2"
    local logfile="$3"
    shift 3
    if [[ -f "logs/done/${marker}" ]]; then
        echo "== ${title} (skipped: logs/done/${marker})"
        return 0
    fi
    echo "== ${title}"
    local start=$SECONDS
    "$@" 2>&1 | tee "${logfile}"
    local elapsed=$((SECONDS - start))
    touch "logs/done/${marker}"
    echo "== ${title} done in ${elapsed}s"
}

install_and_record_env() {
    pip install -q -e ".[dev]"
    {
        echo "=== Date ==="
        date -Iseconds
        echo "=== Git ==="
        git rev-parse HEAD
        echo "=== Python ==="
        python --version
        echo "=== GPU ==="
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null || echo "No GPU detected"
        echo "=== CPU ==="
        lscpu 2>/dev/null || grep -m1 'model name' /proc/cpuinfo 2>/dev/null || uname -a
        echo "=== pip freeze ==="
        pip freeze
    } > logs/environment.txt
    echo "Wrote logs/environment.txt"
}

clean_old_reports() {
    rm -f reports/{baseline,neural,hybrid,ablation}_val_*.csv reports/final_*.csv reports/inference_cost.csv
    echo "Removed committed validation, final, and inference_cost CSVs (kept api_benchmark.csv)"
}

# 1. Environment
run_step 01_install "1. Install .[dev] and record environment" logs/install.txt install_and_record_env

# 2. Data and clean committed CSVs before training
run_step 02_prepare_data "2. Prepare data" logs/prepare_data.txt python -u scripts/prepare_data.py
run_step 02b_clean_reports "2b. Clean old report CSVs" logs/clean_reports.txt clean_old_reports

# 3. Train & validate
run_step 03a_train_baselines "3a. Train baselines" logs/train_baselines.txt python -u scripts/train_baselines.py
run_step 03b_evaluate_baseline "3b. Evaluate baselines (val)" logs/evaluate_baseline.txt python -u scripts/evaluate.py --suite baseline
run_step 03c_train_neural "3c. Train neural models" logs/train_neural.txt python -u scripts/train_neural.py
run_step 03d_evaluate_neural "3d. Evaluate neural models (val)" logs/evaluate_neural.txt python -u scripts/evaluate.py --suite neural
run_step 03e_train_hybrid "3e. Train hybrid models" logs/train_hybrid.txt python -u scripts/train_hybrid.py
run_step 03f_run_ablation "3f. Run ablation" logs/run_ablation.txt python -u scripts/run_ablation.py

# 4. Verify frozen selection, open test split, and benchmark inference
echo "== 4. Verify configs/final.yaml matches git HEAD"
verify_start=$SECONDS
git diff --quiet HEAD -- configs/final.yaml || {
    echo "ERROR: configs/final.yaml differs from git HEAD" >&2
    exit 1
}
git log -1 --format='final.yaml frozen in %h at %cI' -- configs/final.yaml | tee logs/frozen.txt
echo "== 4. Verify configs/final.yaml done in $((SECONDS - verify_start))s"

run_step 04a_predict_test "4a. Predict test" logs/predict_test.txt python -u scripts/predict_test.py --unlock-test
run_step 04b_analyze_final "4b. Analyze final" logs/analyze_final.txt python -u scripts/analyze_final.py --unlock-test
run_step 04c_benchmark_inference "4c. Benchmark inference" logs/benchmark_inference.txt python -u scripts/benchmark_inference.py

# 5. Figures and serving
run_step 05a_make_figures "5a. Make figures" logs/make_figures.txt python -u scripts/make_figures.py
run_step 05b_build_serving "5b. Build serving" logs/build_serving.txt python -u scripts/build_serving.py --unlock-test

# 6. Compare reports against git HEAD and always pack reproduce.zip
echo "== 6. Compare reports"
compare_start=$SECONDS
set +e
python -u scripts/compare_reports.py 2>&1 | tee logs/compare.txt
compare_status=${PIPESTATUS[0]}
set -e
echo "== 6. Compare reports done in $((SECONDS - compare_start))s (exit ${compare_status})"

echo "== Pack reproduce.zip"
pack_start=$SECONDS
rm -f reproduce.zip
zip -qr reproduce.zip reports logs docs/figures
echo "== Pack reproduce.zip done in $((SECONDS - pack_start))s"
echo "== Total elapsed: ${SECONDS}s"

exit "${compare_status}"
