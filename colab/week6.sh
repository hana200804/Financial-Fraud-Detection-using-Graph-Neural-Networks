#!/usr/bin/env bash
# Week 6 on Colab: build the serving folder, check the running API against the test report, measure latency.
# Needs models/ and data/predictions/ from week 5.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== Install"
pip install -q -e ".[api]"

echo "== Serving folder"
python scripts/build_serving.py --unlock-test | tee logs/build_serving.txt

echo "== API"
uvicorn finguard.api.app:app --host 127.0.0.1 --port 8000 --log-level warning > logs/api.txt 2>&1 &
trap 'kill %1' EXIT
for _ in $(seq 60); do curl -sf localhost:8000/health && break; sleep 1; done; echo

python scripts/check_serving.py | tee logs/check_api.txt

echo "== Latency"
python scripts/benchmark_api.py --requests 800
cat reports/api_benchmark.csv

zip -qr serving.zip data/serving reports/api_benchmark.csv logs
echo "== DONE: serving"
