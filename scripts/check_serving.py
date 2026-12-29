from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_STEPS = set(range(35, 50))
SCORE_TOLERANCE = 1e-6
F1_TOLERANCE = 1e-9


def check_scores(call, table: pd.DataFrame) -> None:
    ids = table.index.tolist()
    if not ids:
        raise ValueError("transactions.parquet contains no transactions")

    scores = {}
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        predictions = call("/predict", {"tx_ids": batch})["predictions"]
        batch_scores = {item["tx_id"]: item["score"] for item in predictions}
        missing = set(batch) - batch_scores.keys()
        unexpected = batch_scores.keys() - set(batch)
        if missing or unexpected or len(predictions) != len(batch):
            raise ValueError(
                f"/predict returned {len(predictions)} scores for a batch of {len(batch)} "
                f"with {len(missing)} missing and {len(unexpected)} unexpected transaction IDs"
            )
        scores.update(batch_scores)

    gaps = (pd.Series(scores).reindex(table.index) - table["score"]).abs()
    gap = gaps.max()
    print(f"/predict recomputed {len(scores):,} scores, largest gap {gap:.2e}")
    mismatches = int((~gaps.le(SCORE_TOLERANCE)).sum())
    if mismatches:
        raise ValueError(
            f"/predict scores differ for {mismatches:,} of {len(table):,} transactions "
            f"(largest gap {gap:.2e}, tolerance {SCORE_TOLERANCE:.0e})"
        )


def check_alerts(call, table: pd.DataFrame, report_path: Path) -> None:
    run = call("/health")["model"]
    report = pd.read_csv(report_path).query("run == @run and seed == 42").set_index("time_step")
    missing = sorted(TEST_STEPS - set(report.index))
    unexpected = sorted(set(report.index) - TEST_STEPS)
    if missing or unexpected or len(report) != len(TEST_STEPS):
        raise ValueError(
            f"{report_path.name}: {run} seed 42 has {len(report)} time step rows, "
            f"expected {len(TEST_STEPS)} (missing {missing}, unexpected {unexpected})"
        )

    for step, row in report.iterrows():
        items, total = [], 1
        while len(items) < total:
            page = call(f"/snapshots/{step}/alerts?limit=500&offset={len(items)}")
            items.extend(page["items"])
            total = page["total"]
            if len(items) > total or (not page["items"] and len(items) < total):
                raise ValueError(f"Time step {step}: received {len(items)} of {total} alerts")

        illicit = sum(item["label"] == "illicit" for item in items)
        licit = sum(item["label"] == "licit" for item in items)
        truth = int((table["time_step"].eq(step) & table["label"].eq(1)).sum())
        f1 = 2 * illicit / (illicit + licit + truth) if truth else 0.0
        expected_f1 = 0.0 if pd.isna(row["f1"]) else row["f1"]
        if truth != row["illicit"] or abs(f1 - expected_f1) >= F1_TOLERANCE:
            raise ValueError(
                f"Time step {step}: F1 {f1:.12f} (report {expected_f1:.12f}), "
                f"illicit count {truth} (report {row['illicit']})"
            )
    print(f"alerts of all {len(report)} time steps give the F1 in the test report")


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Check the serving API against the final test report.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base URL")
    base_url = parser.parse_args(argv).url.rstrip("/")

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(base_url + path, data, {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except URLError as exc:
            raise ValueError(f"{request.full_url}: {exc}") from exc

    try:
        table = pd.read_parquet(root / "data/serving/transactions.parquet").set_index("tx_id")
        if not table.index.is_unique:
            raise ValueError(f"transactions.parquet contains {table.index.duplicated().sum()} duplicate IDs")
        check_scores(call, table)
        check_alerts(call, table, root / "reports/final_test_by_step.csv")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
