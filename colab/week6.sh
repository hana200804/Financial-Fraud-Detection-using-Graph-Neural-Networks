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

python - <<'P' | tee logs/check_api.txt
import json, urllib.request
import pandas as pd

def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request("http://127.0.0.1:8000" + path, data, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=60))

table = pd.read_parquet("data/serving/transactions.parquet").set_index("tx_id")
ids = table.index.tolist()
scores = {}
for i in range(0, len(ids), 100):
    scores.update({p["tx_id"]: p["score"] for p in call("/predict", {"tx_ids": ids[i:i + 100]})["predictions"]})
gap = (pd.Series(scores).loc[table.index] - table["score"]).abs().max()
print(f"/predict recomputed {len(scores):,} scores, largest gap {gap:.2e}")
assert len(scores) == len(table) and gap <= 1e-6

run = call("/health")["model"]
report = pd.read_csv("reports/final_test_by_step.csv").query("run == @run and seed == 42").set_index("time_step")
for step, row in report.iterrows():
    items, total = [], 1
    while len(items) < total:
        page = call(f"/snapshots/{step}/alerts?limit=500&offset={len(items)}")
        items, total = items + page["items"], page["total"]
    illicit = sum(item["label"] == "illicit" for item in items)
    licit = sum(item["label"] == "licit" for item in items)
    truth = int((table["time_step"].eq(step) & table["label"].eq(1)).sum())
    f1 = 2 * illicit / (illicit + licit + truth) if truth else 0.0
    assert truth == row["illicit"] and abs(f1 - (row["f1"] if row["f1"] == row["f1"] else 0)) < 1e-9, (step, f1, row["f1"])
print(f"alerts of all {len(report)} time steps give the F1 in the test report")
P

echo "== Latency"
python scripts/benchmark_api.py --requests 800
cat reports/api_benchmark.csv

zip -qr serving.zip data/serving reports/api_benchmark.csv logs
echo "== DONE: serving"
