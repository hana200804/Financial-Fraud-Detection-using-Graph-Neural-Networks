from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from threading import Event
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Request = tuple[str, str, bytes | None]


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            return os.environ.get("PROCESSOR_IDENTIFIER") or platform.machine()
    proc_info = Path("/proc/cpuinfo")
    if proc_info.is_file():
        for line in proc_info.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def make_requests(rng: random.Random, ids: list[int], scenario: str, count: int) -> list[Request]:
    if scenario == "risk":
        return [("GET", f"/transactions/{rng.choice(ids)}/risk", None) for _ in range(count)]
    size = 1 if scenario == "predict_1" else 100
    return [
        ("POST", "/predict", json.dumps({"tx_ids": rng.sample(ids, size)}).encode("utf-8"))
        for _ in range(count)
    ]


def request_ms(connection: HTTPConnection, prefix: str, request: Request) -> float:
    method, path, body = request
    headers = {"Content-Type": "application/json"} if body is not None else {}
    start = perf_counter()
    connection.request(method, prefix + path, body=body, headers=headers)
    response = connection.getresponse()
    payload = response.read()
    elapsed = (perf_counter() - start) * 1000
    if response.status != 200:
        raise RuntimeError(f"{method} {path} returned {response.status}: {payload[:200]!r}")
    return elapsed


def measure(url: str, requests: list[Request], warmups: list[Request], connections: int) -> dict:
    target = urlsplit(url)
    connection_type = HTTPSConnection if target.scheme == "https" else HTTPConnection
    prefix = target.path.rstrip("/")
    stop = Event()

    def run(connection: HTTPConnection, batch: list[Request]) -> list[float]:
        times = []
        try:
            for request in batch:
                if stop.is_set():
                    break
                times.append(request_ms(connection, prefix, request))
        except Exception:
            stop.set()
            raise
        return times

    with ExitStack() as stack:
        clients = [
            stack.enter_context(closing(connection_type(target.hostname, target.port, timeout=30)))
            for _ in range(connections)
        ]
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=connections))
        batches = [
            executor.submit(run, client, warmups[n::connections]) for n, client in enumerate(clients)
        ]
        for batch in batches:
            batch.result()

        start = perf_counter()
        batches = [
            executor.submit(run, client, requests[n::connections]) for n, client in enumerate(clients)
        ]
        times = [entry for batch in batches for entry in batch.result()]
        elapsed = perf_counter() - start

    p50, p95 = np.percentile(times, [50, 95])
    return {
        "connections": connections,
        "requests": len(times),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "requests_per_second": len(times) / elapsed,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark the running FinGuard API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--serving-dir", type=Path, default=ROOT / "data/serving")
    parser.add_argument("--requests", type=int, default=160, help="Measured requests per scenario")
    args = parser.parse_args(argv)
    target = urlsplit(args.url)
    if target.scheme not in {"http", "https"} or not target.hostname:
        parser.error("--url must be an HTTP or HTTPS URL")
    if args.requests < 8:
        parser.error("--requests must be at least 8")
    transactions = pd.read_parquet(args.serving_dir / "transactions.parquet", columns=["tx_id"])
    ids = sorted(set(transactions["tx_id"].tolist()))
    if len(ids) < 100:
        parser.error("The benchmark requires at least 100 distinct serving transactions.")

    rng = random.Random(42)
    cpu = cpu_name()
    results = []
    for scenario in ("risk", "predict_1", "predict_100"):
        requests = make_requests(rng, ids, scenario, args.requests)
        warmups = make_requests(rng, ids, scenario, 16)
        for connections in (1, 8):
            metrics = measure(args.url, requests, warmups[:connections * 2], connections)
            results.append({"scenario": scenario, "cpu": cpu, **metrics})
    path = ROOT / "reports/api_benchmark.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
