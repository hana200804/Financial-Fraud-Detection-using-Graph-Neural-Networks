"""Prepare point-in-time feature views for the IBM research replay."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from finguard.ibm.columns import GRAPH_FEATURES
from finguard.ibm.data import download, load_patterns, load_transactions
from finguard.ibm.features import graph_features, transaction_features
from finguard.replay.history import history_features

if __package__:
    from .ibm_prepare import validate_expected
else:
    from ibm_prepare import validate_expected

ROOT = Path(__file__).resolve().parents[1]
DAY_ORIGIN = pd.Timestamp("2022-09-01")
MINUTES_PER_DAY = 1440
TRANSACTION_COLUMNS = [
    "tx_id", "timestamp", "minute", "time_step", "src", "dst", "label", "pattern", "attempt",
]


def peak_memory() -> str:
    try:
        import resource
    except ImportError:
        return "not measured on Windows"
    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB"


def _case_counts(tx: pd.DataFrame, raw_dir: Path, dataset: str, max_day: int) -> dict[str, int]:
    attempts = tx["attempt"]
    in_attempts = attempts.ne("") & attempts.ne("NONE")
    patterns = load_patterns(raw_dir, dataset)
    cutoff = DAY_ORIGIN + pd.Timedelta(days=max_day)
    return {
        "attempts": attempts.loc[in_attempts].nunique(),
        "transactions_in_attempts": int(in_attempts.sum()),
        "NONE": int(attempts.eq("NONE").sum()),
        f"attempts_cut_after_day_{max_day}": patterns.loc[
            patterns["timestamp"].ge(cutoff), "attempt"
        ].nunique(),
        "duplicate_pattern_rows": int(
            patterns.drop(columns=["attempt", "pattern"]).duplicated(keep=False).sum()
        ),
    }


def _validate_day_end(day_end: pd.DataFrame, baseline: pd.DataFrame) -> None:
    aliases = {"src_out_today": "src_out_tx_24h", "dst_in_today": "dst_in_tx_24h"}
    for baseline_name in GRAPH_FEATURES:
        name = aliases.get(baseline_name, f"{baseline_name}_72h")
        observed = day_end[name].to_numpy()
        expected = baseline[baseline_name].to_numpy()
        if "_amount_" in name:
            matches = np.allclose(observed, expected, atol=1e-4, rtol=0)
        else:
            matches = np.array_equal(observed, expected)
        if not matches:
            raise ValueError(f"day_end {name} differs from v1 {baseline_name}")


def _write_features(path: Path, ids: list[pa.Array], features: pd.DataFrame) -> None:
    columns = [column.to_numpy(dtype=np.float32) for _, column in features.items()]
    schema = pa.schema([
        ("tx_id", pa.int64()), ("time_step", pa.int64()),
        *((name, pa.float32()) for name in features.columns),
    ])
    # Arrow only needs to copy strided columns for one row group at a time.
    chunk_size = 131_072
    with pq.ParquetWriter(path, schema) as writer:
        for start in range(0, len(features), chunk_size):
            stop = start + chunk_size
            arrays = [column.slice(start, chunk_size) for column in ids]
            for name, column in zip(features.columns, columns, strict=True):
                chunk = column[start:stop]
                if not np.isfinite(chunk).all():
                    raise ValueError(f"Non-finite values in {path.name} column {name}")
                arrays.append(pa.array(chunk, type=pa.float32()))
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))


def prepare(root: Path = ROOT) -> None:
    total_start = perf_counter()
    ibm = yaml.safe_load((root / "configs/ibm.yaml").read_text(encoding="utf-8"))
    research = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    replay = research["replay"]
    raw_dir = root / ibm["raw_dir"]
    dataset = ibm.get("dataset", "HI-Small")
    output = root / replay["processed_dir"]
    first_fit, last_fit = replay["amount_fit"]
    max_day = max(research["folds"]["score_days"])
    split = {"train": [first_fit, last_fit], "score": [last_fit + 1, max_day]}
    windows = replay["windows"]
    timings: dict[str, float] = {}

    start = perf_counter()
    download(raw_dir, dataset)
    timings["download"] = perf_counter() - start

    start = perf_counter()
    tx = load_transactions(raw_dir, split, dataset)
    counts = {
        "transactions": int(tx.attrs["raw_transactions"]),
        "accounts": int(tx.attrs["raw_accounts"]),
        "kept": len(tx),
    }
    validate_expected(counts, ibm.get("expected"))
    cases = _case_counts(tx, raw_dir, dataset, max_day)
    timings["load_validate_and_count_cases"] = perf_counter() - start

    start = perf_counter()
    tx_features = transaction_features(tx)
    # The loader already sorts both views by timestamp and tx_id.
    minute = (tx["timestamp"] - DAY_ORIGIN) // pd.Timedelta(minutes=1)
    tx_contract = pd.DataFrame({
        name: minute if name == "minute" else tx[name] for name in TRANSACTION_COLUMNS
    }, copy=False)
    del tx
    minute = minute.to_numpy(dtype=np.int64)
    src = tx_contract["src"].to_numpy(dtype=np.int64)
    dst = tx_contract["dst"].to_numpy(dtype=np.int64)
    amount = tx_features["amount_z"].to_numpy(copy=True)
    end_of_day = tx_contract["time_step"].to_numpy(dtype=np.int64) * MINUTES_PER_DAY
    timings["transaction_features"] = perf_counter() - start

    start = perf_counter()
    day_end = history_features(minute, src, dst, amount, end_of_day, windows)
    timings["day_end_features"] = perf_counter() - start

    start = perf_counter()
    baseline = graph_features(tx_contract, amount, window_days=int(ibm["window_days"]))
    _validate_day_end(day_end, baseline)
    del baseline
    timings["v1_check"] = perf_counter() - start

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        start = perf_counter()
        tx_contract.to_parquet(staging / "transactions.parquet", index=False)
        ids = [
            pa.array(tx_contract[name].to_numpy(dtype=np.int64), type=pa.int64())
            for name in ("tx_id", "time_step")
        ]
        _write_features(staging / "tx.parquet", ids, tx_features)
        del tx_features
        _write_features(staging / "day_end.parquet", ids, day_end)
        del day_end
        timings["stage_transactions_tx_and_day_end"] = perf_counter() - start

        start = perf_counter()
        minute_features = history_features(minute, src, dst, amount, minute, windows)
        timings["minute_features"] = perf_counter() - start

        start = perf_counter()
        _write_features(staging / "minute.parquet", ids, minute_features)
        del minute_features
        for path in staging.iterdir():
            path.replace(output / path.name)
        timings["stage_minute_and_publish"] = perf_counter() - start

    timings["total"] = perf_counter() - total_start
    print(f"Transactions: raw={counts['transactions']:,}, kept={counts['kept']:,}")
    print("Cases: " + ", ".join(f"{name}={count:,}" for name, count in cases.items()))
    print("Timings: " + ", ".join(f"{name}={elapsed:.2f}s" for name, elapsed in timings.items()))
    print(f"Peak memory: {peak_memory()}")


if __name__ == "__main__":
    prepare()
