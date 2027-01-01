"""Download, parse, and validate one IBM AML dataset, HI-Small unless told otherwise."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd

from finguard.data.split import assign_split
from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS

_BASE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
)
_DAY_ORIGIN = pd.Timestamp("2022-09-01")
_TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"

TRANSACTION_COLUMNS = [
    "tx_id",
    "timestamp",
    "time_step",
    "split",
    "src",
    "dst",
    "label",
    "pattern",
]

_RAW_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

_FIELD_COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "label",
]

_BEGIN_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT\s*-\s*([^:]+?)(?::.*)?$")
_END_RE = re.compile(r"^END LAUNDERING ATTEMPT(?:\s*[-:].*)?$")
_PATTERN_NAME_RE = re.compile(r"^[A-Z0-9][A-Z0-9 _-]*$")


def download(raw_dir: Path, dataset: str = "HI-Small", *, include_accounts: bool = False) -> None:
    """Download a dataset's files into raw_dir atomically, optionally including the registry."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    names = [f"{dataset}_Trans.csv", f"{dataset}_Patterns.txt"]
    if include_accounts:
        names.append(f"{dataset}_accounts.csv")
    for name in names:
        destination = raw_dir / name
        if destination.is_file():
            continue

        # Keep partial downloads and extractions away from the final destination.
        with TemporaryDirectory(dir=raw_dir) as temporary:
            temp_dir = Path(temporary)
            downloaded = temp_dir / f"{name}.download"
            with (
                urlopen(f"{_BASE_URL}/{name}", timeout=120) as response,
                downloaded.open("wb") as target,
            ):
                copyfileobj(response, target)

            if is_zipfile(downloaded):
                extracted = temp_dir / name
                with ZipFile(downloaded) as archive:
                    members = [
                        info for info in archive.infolist() if not info.is_dir()
                    ]
                    exact = [info for info in members if Path(info.filename).name == name]
                    if len(exact) == 1:
                        member = exact[0]
                    elif len(members) == 1:
                        member = members[0]
                    else:
                        raise ValueError(
                            f"Zip archive for {name} does not contain a unique matching file: "
                            f"{[info.filename for info in members]}"
                        )
                    with archive.open(member) as source, extracted.open("wb") as target:
                        copyfileobj(source, target)
                extracted.replace(destination)
            else:
                downloaded.replace(destination)


def _parse_timestamps(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format=_TIMESTAMP_FORMAT)


def _compute_time_step(timestamps: pd.Series) -> pd.Series:
    return ((timestamps.dt.normalize() - _DAY_ORIGIN).dt.days + 1).astype("int64")


def _factorize_accounts(
    from_bank: pd.Series,
    from_account: pd.Series,
    to_bank: pd.Series,
    to_account: pd.Series,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map (bank, account) pairs to contiguous int64 IDs without string joining."""
    n = len(from_bank)
    bank_codes, _ = pd.factorize(
        pd.concat([from_bank, to_bank], ignore_index=True), sort=False
    )
    acc_codes, acc_uniques = pd.factorize(
        pd.concat([from_account, to_account], ignore_index=True), sort=False
    )
    pair_keys = bank_codes.astype(np.int64) * len(acc_uniques) + acc_codes.astype(np.int64)
    account_ids, uniques = pd.factorize(pair_keys, sort=False)
    account_ids = account_ids.astype(np.int64, copy=False)
    return account_ids[:n], account_ids[n:], len(uniques)


def load_patterns(raw_dir: Path, dataset: str = "HI-Small") -> pd.DataFrame:
    """Parse the pattern file into one row per transaction with its pattern and attempt number."""
    path = Path(raw_dir) / f"{dataset}_Patterns.txt"
    rows: list[list[str]] = []
    current_pattern: str | None = None
    attempt = 0

    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            begin_match = _BEGIN_RE.match(line)
            if begin_match:
                if current_pattern is not None:
                    raise ValueError(
                        f"{path.name}:{line_no}: nested BEGIN inside {current_pattern}"
                    )
                pattern_name = begin_match.group(1).strip().upper()
                if not _PATTERN_NAME_RE.match(pattern_name):
                    raise ValueError(
                        f"{path.name}:{line_no}: invalid pattern name {pattern_name!r}"
                    )
                current_pattern = pattern_name
                attempt += 1
                continue

            if _END_RE.match(line):
                if current_pattern is None:
                    raise ValueError(f"{path.name}:{line_no}: unexpected END outside block")
                current_pattern = None
                continue

            if current_pattern is None:
                raise ValueError(
                    f"{path.name}:{line_no}: unrecognized line outside pattern block: {line!r}"
                )

            fields = next(csv.reader([line]))
            if len(fields) != 11:
                raise ValueError(
                    f"{path.name}:{line_no}: expected 11 fields, found {len(fields)}: {line!r}"
                )
            rows.append([*(field.strip() for field in fields), current_pattern, attempt])

    if current_pattern is not None:
        raise ValueError(f"{path.name}: unclosed pattern block {current_pattern!r}")

    df = pd.DataFrame(rows, columns=[*_FIELD_COLUMNS, "pattern", "attempt"])
    try:
        df["timestamp"] = _parse_timestamps(df["timestamp"])
        df["from_bank"] = df["from_bank"].astype("int64")
        df["to_bank"] = df["to_bank"].astype("int64")
        df["amount_received"] = df["amount_received"].astype("float64")
        df["amount_paid"] = df["amount_paid"].astype("float64")
        df["label"] = df["label"].astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path.name}: invalid field value in transaction row") from exc

    for col in (
        "from_account",
        "to_account",
        "receiving_currency",
        "payment_currency",
        "payment_format",
        "pattern",
    ):
        df[col] = df[col].astype(str)
    return df


def attach_patterns(tx: pd.DataFrame, patterns: pd.DataFrame, max_day: int) -> pd.Series:
    """Match pattern rows 1-to-1 against label-1 transactions on all 11 fields."""
    illicit_mask = tx["label"].eq(1).to_numpy()
    result = np.where(illicit_mask, "NONE", "").astype(object)

    if patterns.empty:
        return pd.Series(result, index=tx.index, dtype=str, name="pattern")

    pattern_days = _compute_time_step(patterns["timestamp"])
    kept_patterns = patterns.loc[pattern_days <= max_day].copy()
    if kept_patterns.empty:
        return pd.Series(result, index=tx.index, dtype=str, name="pattern")

    non_illicit = kept_patterns.loc[kept_patterns["label"] != 1]
    if not non_illicit.empty:
        raise ValueError(
            f"Pattern file contains {len(non_illicit)} row(s) with label != 1 in kept days"
        )

    illicit_positions = np.flatnonzero(illicit_mask)
    illicit = tx.iloc[illicit_positions][_FIELD_COLUMNS].copy()
    illicit["_tx_pos"] = illicit_positions
    # Sequence identical 11-field rows so duplicate transactions match in occurrence order.
    illicit["_occ"] = illicit.groupby(_FIELD_COLUMNS, sort=False).cumcount()
    kept_patterns["_occ"] = kept_patterns.groupby(_FIELD_COLUMNS, sort=False).cumcount()

    key_cols = [*_FIELD_COLUMNS, "_occ"]
    merged = kept_patterns[[*key_cols, "pattern"]].merge(
        illicit[[*key_cols, "_tx_pos"]],
        on=key_cols,
        how="left",
        validate="one_to_one",
    )

    unmatched = merged.loc[merged["_tx_pos"].isna()]
    if not unmatched.empty:
        sample = unmatched.iloc[0][[*_FIELD_COLUMNS, "pattern"]].to_dict()
        raise ValueError(
            f"{len(unmatched)} pattern row(s) did not match a label-1 transaction "
            f"(first unmatched: {sample})"
        )

    matched_positions = merged["_tx_pos"].astype("int64").to_numpy()
    result[matched_positions] = merged["pattern"].to_numpy()
    return pd.Series(result, index=tx.index, dtype=str, name="pattern")


def load_transactions(raw_dir: Path, split: dict, dataset: str = "HI-Small") -> pd.DataFrame:
    """Load the transactions, attach patterns, filter days, and sort by (timestamp, tx_id)."""
    path = Path(raw_dir) / f"{dataset}_Trans.csv"
    if not split:
        raise ValueError("split ranges must not be empty")
    max_day = max(int(end) for _, end in split.values())

    # Parse bank codes as int64 so leading-zero variants (012 vs 0012) match the pattern file.
    raw = pd.read_csv(
        path,
        dtype={
            "Timestamp": str,
            "From Bank": "int64",
            "Account": str,
            "To Bank": "int64",
            "Account.1": str,
            "Amount Received": "float64",
            "Receiving Currency": str,
            "Amount Paid": "float64",
            "Payment Currency": str,
            "Payment Format": str,
            "Is Laundering": "int64",
        },
        keep_default_na=False,
        na_values=[""],
    )

    if raw.columns.tolist() != _RAW_COLUMNS:
        raise ValueError(
            f"{path.name} columns mismatch: expected {_RAW_COLUMNS}, "
            f"found {raw.columns.tolist()}"
        )
    if raw.isna().any().any():
        missing = raw.columns[raw.isna().any()].tolist()
        raise ValueError(f"{path.name} contains missing values in {missing}")

    raw_transactions = len(raw)
    _, _, raw_accounts = _factorize_accounts(
        raw["From Bank"], raw["Account"], raw["To Bank"], raw["Account.1"]
    )

    invalid_labels = raw.loc[~raw["Is Laundering"].isin([0, 1]), "Is Laundering"]
    if not invalid_labels.empty:
        raise ValueError(f"Unexpected label values: {invalid_labels.unique().tolist()}")

    valid_currencies = set(CURRENCIES)
    for col in ("Receiving Currency", "Payment Currency"):
        unknown = raw.loc[~raw[col].isin(valid_currencies), col]
        if not unknown.empty:
            raise ValueError(f"Unknown {col} values: {unknown.unique().tolist()}")

    unknown_formats = raw.loc[~raw["Payment Format"].isin(PAYMENT_FORMATS), "Payment Format"]
    if not unknown_formats.empty:
        raise ValueError(f"Unknown Payment Format values: {unknown_formats.unique().tolist()}")

    if not np.isfinite(raw["Amount Paid"].to_numpy()).all() or (raw["Amount Paid"] < 0).any():
        raise ValueError("Amount Paid must be finite and non-negative")
    if (
        not np.isfinite(raw["Amount Received"].to_numpy()).all()
        or (raw["Amount Received"] < 0).any()
    ):
        raise ValueError("Amount Received must be finite and non-negative")

    timestamps = _parse_timestamps(raw["Timestamp"])
    time_step = _compute_time_step(timestamps)

    tx = pd.DataFrame(
        {
            "tx_id": np.arange(raw_transactions, dtype=np.int64),
            "timestamp": timestamps,
            "time_step": time_step,
            "from_bank": raw["From Bank"].astype("int64"),
            "from_account": raw["Account"].astype(str),
            "to_bank": raw["To Bank"].astype("int64"),
            "to_account": raw["Account.1"].astype(str),
            "amount_received": raw["Amount Received"].astype("float64"),
            "receiving_currency": raw["Receiving Currency"].astype(str),
            "amount_paid": raw["Amount Paid"].astype("float64"),
            "payment_currency": raw["Payment Currency"].astype(str),
            "payment_format": raw["Payment Format"].astype(str),
            "label": raw["Is Laundering"].astype("int64"),
        }
    )
    del raw

    tx = tx.loc[tx["time_step"] <= max_day].sort_values(
        ["timestamp", "tx_id"], kind="mergesort"
    ).reset_index(drop=True)

    tx["split"] = assign_split(tx["time_step"], split).astype(str)
    src, dst, kept_accounts = _factorize_accounts(
        tx["from_bank"], tx["from_account"], tx["to_bank"], tx["to_account"]
    )
    tx["src"] = src
    tx["dst"] = dst

    patterns = load_patterns(raw_dir, dataset)
    tx["pattern"] = attach_patterns(tx, patterns, max_day=max_day)
    # Same matching, but with the number of the BEGIN block. Only for scoring, never a model input.
    attempts = patterns.assign(pattern=patterns["attempt"].astype(str))
    tx["attempt"] = attach_patterns(tx, attempts, max_day=max_day)

    ordered_cols = [
        *TRANSACTION_COLUMNS,
        "attempt",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "payment_format",
    ]
    tx = tx[ordered_cols]
    tx.attrs["raw_transactions"] = raw_transactions
    tx.attrs["raw_accounts"] = raw_accounts
    tx.attrs["kept_accounts"] = kept_accounts
    return tx
