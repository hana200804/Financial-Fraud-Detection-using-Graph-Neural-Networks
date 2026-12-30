#!/usr/bin/env bash
# IBM AML on Colab. "train" stops after validation. "test" needs the committed selection.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
stage="${1:?usage: colab/ibm.sh train|test}"

case "$stage" in
train)
    echo "== Install"
    pip install -q -e ".[dev]"
    pip freeze > logs/ibm_environment.txt
    echo "== Data"
    python -u scripts/ibm_prepare.py | tee logs/ibm_prepare.txt
    echo "== Train"
    python -u scripts/ibm_train.py | tee logs/ibm_train.txt
    echo "== Validation"
    python -u scripts/ibm_predict.py --split val | tee logs/ibm_predict_val.txt
    python -u scripts/ibm_evaluate.py --split val | tee logs/ibm_evaluate_val.txt
    ;;
test)
    git diff --quiet HEAD -- configs/ibm.yaml configs/ibm_final.yaml || {
        echo "ERROR: configs/ibm.yaml or configs/ibm_final.yaml differs from git HEAD" >&2
        exit 1
    }
    git log -1 --format='ibm_final.yaml frozen in %h at %cI' -- configs/ibm_final.yaml | tee logs/ibm_frozen.txt
    echo "== Test"
    python -u scripts/ibm_predict.py --split test --unlock-test | tee logs/ibm_predict_test.txt
    python -u scripts/ibm_evaluate.py --split test --unlock-test | tee logs/ibm_evaluate_test.txt
    ;;
*)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac

rm -f "ibm_$stage.zip"
zip -qr "ibm_$stage.zip" models/ibm reports/ibm_* logs
echo "== DONE $stage: $(find models/ibm -type f | wc -l) models"
