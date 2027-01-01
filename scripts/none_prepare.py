"""Prepare lifetime and account-owner blocks for the IBM research replay."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS
from finguard.ibm.data import download, load_transactions
from finguard.replay.lifetime import OWNER_KINDS, lifetime_features, owner_features

if __package__:
    from .replay_prepare import DAY_ORIGIN, _write_features, peak_memory as replay_peak_memory
else:
    from replay_prepare import DAY_ORIGIN, _write_features, peak_memory as replay_peak_memory

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
_BATCH_SIZE = 131_072


def peak_memory() -> str:
    if sys.platform != "win32":
        return replay_peak_memory()

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    read_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    read_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    read_memory.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not read_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return f"{counters.PeakWorkingSetSize / 1024**2:.0f} MiB"


def _check_replay_rows(path, tx):
    offset = 0
    with path.open("rb") as handle:
        replay = pq.ParquetFile(handle)
        if (replay.metadata.num_rows != len(tx)
                or any(replay.schema_arrow.field(key).type != pa.int64() for key in KEYS)):
            raise ValueError("Loaded transactions and transactions.parquet have different rows or key types")
        for batch in replay.iter_batches(batch_size=_BATCH_SIZE, columns=KEYS):
            stop = offset + batch.num_rows
            for key in KEYS:
                column = batch.column(key)
                if column.null_count or not np.array_equal(column.to_numpy(), tx[key].iloc[offset:stop]):
                    raise ValueError(f"Loaded transactions and transactions.parquet have different rows ({key})")
            offset = stop


def _account_attributes(path, tx):
    registry = pd.read_csv(
        path, usecols=["Bank ID", "Account Number", "Entity ID", "Entity Name"],
        dtype={"Bank ID": "int64", "Account Number": str, "Entity ID": str, "Entity Name": str},
        keep_default_na=False, na_values=[""],
    )
    registry = registry.drop_duplicates(["Bank ID", "Account Number"]).set_index(
        ["Bank ID", "Account Number"],
    )
    missing = registry["Entity ID"].isna()
    if missing.any():
        raise ValueError(f"Missing owner for bank/account {registry.index[missing][0]!r}")
    names = registry["Entity Name"].str.split(" #", n=1).str[0]
    kind = pd.Index(OWNER_KINDS).get_indexer(names)
    if (kind < 0).any():
        invalid = np.flatnonzero(kind < 0)[0]
        raise ValueError(f"Unknown owner kind {names.iloc[invalid]!r} for {registry.index[invalid]!r}")

    endpoints = []
    for node, side in (("src", "from"), ("dst", "to")):
        columns = [node, f"{side}_bank", f"{side}_account"]
        endpoint = tx.loc[~tx[node].duplicated(), columns]
        endpoint.columns = ["id", "bank", "account"]
        endpoints.append(endpoint)
    accounts = pd.concat(endpoints, ignore_index=True).drop_duplicates("id").sort_values("id")
    lookup = pd.MultiIndex.from_frame(accounts[["bank", "account"]])
    matches = registry.index.get_indexer(lookup)
    if (matches < 0).any():
        raise ValueError(f"Missing owner for bank/account {lookup[np.flatnonzero(matches < 0)[0]]!r}")
    try:
        owners = registry["Entity ID"].to_numpy().astype(np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path.name} Entity ID must be an int64 owner ID") from exc
    return owners[matches], kind[matches].astype(np.int8)


def _fit_amount_medians(paid, currency, time_step, amount_fit):
    first_fit, last_fit = amount_fit
    fit = (first_fit <= time_step) & (time_step <= last_fit)
    if not fit.any():
        raise ValueError("No transactions in amount_fit days")
    amounts = paid[fit]
    medians = pd.Series(amounts, copy=False).groupby(currency[fit]).median()
    fallback = np.median(amounts, overwrite_input=True)
    return medians.reindex(range(len(CURRENCIES)), fill_value=fallback).to_numpy()


def _relative_amounts(paid, currency, medians):
    if not np.isfinite(medians).all() or (medians == 0).any():
        raise ValueError("amount_fit medians must be finite and nonzero")
    relative = np.empty_like(paid)
    for start in range(0, len(paid), _BATCH_SIZE):
        rows = slice(start, start + _BATCH_SIZE)
        with np.errstate(over="ignore"):
            np.divide(paid[rows], medians[currency[rows]], out=relative[rows])
    if not np.isfinite(relative).all():
        raise ValueError("Non-finite amount_rel")
    return relative


def _write_extra(path, ids, tx, owners, kinds):
    schema = pa.schema([
        ("tx_id", pa.int64()), ("time_step", pa.int64()),
        ("amount_paid", pa.float64()), ("payment_format", pa.string()),
        ("from_kind", pa.string()), ("to_kind", pa.string()),
        ("from_owner", pa.int64()), ("to_owner", pa.int64()),
    ])
    names = np.asarray(OWNER_KINDS)
    with pq.ParquetWriter(path, schema) as writer:
        for start in range(0, len(tx), _BATCH_SIZE):
            stop = start + _BATCH_SIZE
            batch = tx.iloc[start:stop]
            src, dst = batch["src"].to_numpy(), batch["dst"].to_numpy()
            columns = [column.slice(start, _BATCH_SIZE) for column in ids]
            columns.extend([
                pa.array(batch["amount_paid"], type=pa.float64()),
                pa.array(batch["payment_format"], type=pa.string()),
                pa.array(names[kinds[src]], type=pa.string()),
                pa.array(names[kinds[dst]], type=pa.string()),
                pa.array(owners[src], type=pa.int64()),
                pa.array(owners[dst], type=pa.int64()),
            ])
            writer.write_table(pa.Table.from_arrays(columns, schema=schema))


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
    timings = {}

    start = perf_counter()
    download(raw_dir, dataset, include_accounts=True)
    timings["download"] = perf_counter() - start

    start = perf_counter()
    tx = load_transactions(raw_dir, split, dataset)
    _check_replay_rows(output / "transactions.parquet", tx)
    timings["load_and_align"] = perf_counter() - start

    start = perf_counter()
    owners, kinds = _account_attributes(raw_dir / f"{dataset}_accounts.csv", tx)
    paid = tx["amount_paid"].to_numpy()
    currency = pd.Categorical(tx["payment_currency"], categories=CURRENCIES).codes
    medians = _fit_amount_medians(paid, currency, tx["time_step"].to_numpy(), (first_fit, last_fit))
    relative = _relative_amounts(paid, currency, medians)
    del currency
    payment_format = pd.Categorical(tx["payment_format"], categories=PAYMENT_FORMATS).codes
    minute = ((tx["timestamp"] - DAY_ORIGIN) // pd.Timedelta(minutes=1)).to_numpy()
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    tx_id = tx["tx_id"].to_numpy()
    ids = [pa.array(tx[key].to_numpy(), type=pa.int64()) for key in KEYS]
    timings["owners_and_amount_fit"] = perf_counter() - start

    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        start = perf_counter()
        _write_extra(staging / "extra.parquet", ids, tx, owners, kinds)
        del tx
        timings["stage_extra"] = perf_counter() - start

        start = perf_counter()
        lifetime = lifetime_features(minute, tx_id, src, dst, paid, relative, payment_format)
        del paid, relative, payment_format
        timings["lifetime_features"] = perf_counter() - start

        start = perf_counter()
        _write_features(staging / "lifetime.parquet", ids, lifetime)
        del lifetime
        timings["stage_lifetime"] = perf_counter() - start

        start = perf_counter()
        owner = owner_features(minute, src, dst, owners, kinds)
        timings["owner_features"] = perf_counter() - start

        start = perf_counter()
        _write_features(staging / "owner.parquet", ids, owner)
        for path in staging.iterdir():
            path.replace(output / path.name)
        timings["stage_owner_and_publish"] = perf_counter() - start

    timings["total"] = perf_counter() - total_start
    print(f"Transactions: {len(tx_id):,}")
    print("Timings: " + ", ".join(f"{name}={elapsed:.2f}s" for name, elapsed in timings.items()))
    print(f"Peak memory: {peak_memory()}")


if __name__ == "__main__":
    prepare()
