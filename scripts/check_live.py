"""Send real transactions one by one to the live API and compare with the batch scores."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from finguard.api.live import LiveStore, live_router

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["amount_paid", "payment_currency", "receiving_currency", "payment_format", "from_bank", "to_bank"]


def start_api(directory: Path) -> tuple[TestClient, LiveStore]:
    store = LiveStore(directory)
    app = FastAPI()
    app.include_router(live_router(store))
    return TestClient(app), store


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Check the live API against the batch pipeline.")
    parser.add_argument("--transactions", type=int, default=3000)
    args = parser.parse_args(argv)

    directory = root / "data/live"
    # Replay from midnight without gaps, because every transaction is history for the next ones.
    day = pd.read_parquet(directory / "replay_day.parquet").head(args.transactions)
    client, store = start_api(directory)
    scores, latency = [], []
    for number, row in enumerate(day.to_dict("records")):
        if number == len(day) // 2:
            store.db.close()
            client, store = start_api(directory)  # A restart in the middle must not change any score
        body = {
            **{field: row[field] for field in FIELDS},
            "tx_id": row["tx_id"],
            "timestamp": row["timestamp"].isoformat(),
            "from_account": str(row["src"]),
            "to_account": str(row["dst"]),
        }
        started = perf_counter()
        response = client.post("/v2/transactions", json=body)
        latency.append((perf_counter() - started) * 1000)
        if response.status_code != 201:
            raise SystemExit(f"tx_id {row['tx_id']}: {response.status_code} {response.text}")
        scores.append(response.json()["score"])

    gap = np.abs(np.array(scores) - day["batch_score"].to_numpy())
    p50, p95, worst = np.percentile(latency, [50, 95, 100])
    print(f"{len(day):,} transactions, largest score gap {gap.max():.1e}, above 1e-5: {(gap > 1e-5).sum()}")
    print(f"Latency in process: p50 {p50:.1f} ms, p95 {p95:.1f} ms, max {worst:.1f} ms")
    top = client.get("/v2/queue", params={"day": int(day["time_step"].iloc[0]), "k": 1}).json()["items"][0]
    detail = client.get(f"/v2/transactions/{top['tx_id']}").json()
    print(f"Top transaction: score {detail['score']:.4f}, {len(detail['related'])} related, reasons:")
    for reason in detail["reasons"]:
        print(f"  {reason['feature']} = {reason['value']:.3f} ({reason['contribution']:+.3f})")
    if not detail["reasons"] or detail["rank"] != 1:
        raise SystemExit("The top transaction has no reasons or a wrong rank")
    if gap.max() > 1e-5:
        raise SystemExit("Live scores differ from the batch pipeline")


if __name__ == "__main__":
    main()
