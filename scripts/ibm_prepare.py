"""Download, validate, and build processed parquet files for IBM AML (HI-Small)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from finguard.ibm.columns import GRAPH_FEATURES, TX_FEATURES
from finguard.ibm.data import TRANSACTION_COLUMNS, download, load_transactions
from finguard.ibm.features import graph_features, transaction_features

ROOT = Path(__file__).resolve().parents[1]


def validate_expected(actual: dict[str, int], expected: dict[str, int] | None) -> None:
    """Stop if raw or kept dataset counts diverge from configs/ibm.yaml."""
    if not expected:
        return
    errors = []
    for key, expected_val in expected.items():
        if key not in actual:
            errors.append(f"{key}: unknown expected count key")
        elif actual[key] != expected_val:
            errors.append(f"{key}: expected {expected_val:,}, found {actual[key]:,}")
    if errors:
        raise ValueError("IBM AML count check failed:\n" + "\n".join(errors))


def prepare(config_path: Path | None = None, root: Path = ROOT) -> None:
    total_start = perf_counter()
    cfg_path = config_path if config_path is not None else root / "configs/ibm.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    raw_dir = Path(config["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = root / raw_dir
    processed_dir = Path(config["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = root / processed_dir

    timings: dict[str, float] = {}

    t0 = perf_counter()
    download(raw_dir)
    timings["download"] = perf_counter() - t0

    t0 = perf_counter()
    tx = load_transactions(raw_dir, config["split"])
    timings["load"] = perf_counter() - t0

    counts = {
        "transactions": int(tx.attrs["raw_transactions"]),
        "accounts": int(tx.attrs["raw_accounts"]),
        "kept": len(tx),
    }
    validate_expected(counts, config.get("expected"))
    kept_accounts = int(tx.attrs["kept_accounts"])

    t0 = perf_counter()
    tx_feats = transaction_features(tx)
    # Drop raw string columns before graph aggregation to keep peak RAM low on Colab.
    tx_contract = tx[TRANSACTION_COLUMNS].copy()
    del tx
    gr_feats = graph_features(tx_contract, tx_feats["amount_z"], int(config["window_days"]))
    timings["features"] = perf_counter() - t0

    if not np.isfinite(tx_feats.to_numpy()).all():
        raise ValueError("Non-finite values found in transaction features")
    if not np.isfinite(gr_feats.to_numpy()).all():
        raise ValueError("Non-finite values found in graph features")

    t0 = perf_counter()
    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as temporary:
        staging = Path(temporary)
        tx_contract.to_parquet(staging / "transactions.parquet", index=False)

        # Build the PyArrow table column-by-column to avoid copying the 58-column float32 block.
        feature_arrays = [
            pa.array(tx_contract["tx_id"].to_numpy(dtype=np.int64), type=pa.int64()),
            pa.array(tx_contract["time_step"].to_numpy(dtype=np.int64), type=pa.int64()),
            *(
                pa.array(tx_feats[col].to_numpy(dtype=np.float32), type=pa.float32())
                for col in TX_FEATURES
            ),
            *(
                pa.array(gr_feats[col].to_numpy(dtype=np.float32), type=pa.float32())
                for col in GRAPH_FEATURES
            ),
        ]
        features_table = pa.Table.from_arrays(
            feature_arrays, names=["tx_id", "time_step", *TX_FEATURES, *GRAPH_FEATURES]
        )
        pq.write_table(features_table, staging / "features.parquet")
        del features_table, feature_arrays, tx_feats, gr_feats

        for path in staging.iterdir():
            path.replace(processed_dir / path.name)
    timings["write"] = perf_counter() - t0
    timings["total"] = perf_counter() - total_start

    # Never log test labels or patterns; test remains locked until final evaluation.
    train_mask = tx_contract["split"].eq("train")
    val_mask = tx_contract["split"].eq("val")
    train_pos = int(tx_contract.loc[train_mask, "label"].sum())
    val_pos = int(tx_contract.loc[val_mask, "label"].sum())

    print(
        f"Prepared {counts['kept']:,} kept transactions "
        f"(raw: {counts['transactions']:,}) and {kept_accounts:,} kept accounts "
        f"(raw: {counts['accounts']:,})"
    )
    print(
        f"Label-1 count: train={train_pos:,} / {int(train_mask.sum()):,}, "
        f"val={val_pos:,} / {int(val_mask.sum()):,}"
    )
    timing_summary = ", ".join(f"{name}={secs:.2f}s" for name, secs in timings.items())
    print(f"Timings: {timing_summary}")


def main() -> None:
    prepare()


if __name__ == "__main__":
    main()
