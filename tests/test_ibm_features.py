from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from finguard.ibm.columns import CURRENCIES, GRAPH_FEATURES, PAYMENT_FORMATS, TX_FEATURES
from finguard.ibm.features import graph_features, transaction_features


def _reference_graph_features(
    tx: pd.DataFrame, amount_z: pd.Series, window_days: int
) -> pd.DataFrame:
    """Independent pure-Python loop implementation of the 16 windowed graph features."""
    rows = []
    records = [
        (
            int(row.time_step),
            int(row.src),
            int(row.dst),
            float(az),
        )
        for row, az in zip(tx.itertuples(index=False), amount_z.to_numpy(), strict=True)
    ]

    for day, u, v, _ in records:
        win = [
            rec
            for rec in records
            if day - window_days + 1 <= rec[0] <= day and rec[1] != rec[2]
        ]
        today = [rec for rec in win if rec[0] == day]

        src_out = [rec for rec in win if rec[1] == u]
        src_in = [rec for rec in win if rec[2] == u]
        dst_out = [rec for rec in win if rec[1] == v]
        dst_in = [rec for rec in win if rec[2] == v]

        def mean_std(values: list[float]) -> tuple[float, float]:
            if not values:
                return 0.0, 0.0
            mean = sum(values) / len(values)
            var = sum((x - mean) ** 2 for x in values) / len(values)
            return mean, math.sqrt(var)

        src_out_mean, src_out_std = mean_std([rec[3] for rec in src_out])
        dst_in_mean, dst_in_std = mean_std([rec[3] for rec in dst_in])

        rows.append(
            {
                "src_out_tx": len(src_out),
                "src_in_tx": len(src_in),
                "dst_out_tx": len(dst_out),
                "dst_in_tx": len(dst_in),
                "src_out_partners": len({rec[2] for rec in src_out}),
                "src_in_partners": len({rec[1] for rec in src_in}),
                "dst_out_partners": len({rec[2] for rec in dst_out}),
                "dst_in_partners": len({rec[1] for rec in dst_in}),
                "pair_tx": sum(1 for rec in win if rec[1] == u and rec[2] == v),
                "pair_back_tx": sum(1 for rec in win if rec[1] == v and rec[2] == u),
                "src_out_today": sum(1 for rec in today if rec[1] == u),
                "dst_in_today": sum(1 for rec in today if rec[2] == v),
                "src_out_amount_mean": src_out_mean,
                "src_out_amount_std": src_out_std,
                "dst_in_amount_mean": dst_in_mean,
                "dst_in_amount_std": dst_in_std,
            }
        )

    return pd.DataFrame(rows, index=tx.index, columns=GRAPH_FEATURES, dtype="float32")


def _make_random_transactions(seed: int = 7, n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_accounts = 12
    days = rng.integers(1, 11, size=n_rows)
    minutes = rng.integers(0, 24 * 60, size=n_rows)
    timestamps = pd.Timestamp("2022-09-01") + pd.to_timedelta(days - 1, unit="D") + pd.to_timedelta(
        minutes, unit="m"
    )
    src = rng.integers(0, n_accounts, size=n_rows)
    dst = rng.integers(0, n_accounts, size=n_rows)
    # Guarantee self-transfers, repeated edges, and bidirectional edges exist.
    dst[:10] = src[:10]
    src[10:15], dst[10:15] = 0, 1
    src[15:20], dst[15:20] = 1, 0

    banks = [i % 4 for i in range(n_accounts)]
    paid_curr = [CURRENCIES[i] for i in rng.integers(0, 4, size=n_rows)]
    recv_curr = [CURRENCIES[i] for i in rng.integers(0, 4, size=n_rows)]
    fmts = [PAYMENT_FORMATS[i] for i in rng.integers(0, len(PAYMENT_FORMATS), size=n_rows)]
    amounts = rng.uniform(1.0, 5000.0, size=n_rows).round(2)
    labels = rng.integers(0, 2, size=n_rows)

    splits = np.where(days <= 6, "train", np.where(days <= 8, "val", "test"))
    patterns = np.where(labels == 1, "CYCLE", "")

    df = pd.DataFrame(
        {
            "tx_id": np.arange(n_rows, dtype=np.int64),
            "timestamp": timestamps,
            "time_step": days.astype(np.int64),
            "split": splits,
            "src": src.astype(np.int64),
            "dst": dst.astype(np.int64),
            "label": labels.astype(np.int64),
            "pattern": patterns,
            "from_bank": [banks[i] for i in src],
            "from_account": [f"ACC{i}" for i in src],
            "to_bank": [banks[i] for i in dst],
            "to_account": [f"ACC{i}" for i in dst],
            "amount_received": amounts,
            "receiving_currency": recv_curr,
            "amount_paid": amounts,
            "payment_currency": paid_curr,
            "payment_format": fmts,
        }
    )
    return df.sort_values(["timestamp", "tx_id"], kind="mergesort").reset_index(drop=True)


@pytest.mark.parametrize("window_days", [1, 3])
def test_graph_features_match_python_reference_with_self_loops_and_bidirectional_edges(
    window_days,
):
    tx = _make_random_transactions(seed=42, n_rows=140)
    tx_feats = transaction_features(tx)
    actual = graph_features(tx, tx_feats["amount_z"], window_days=window_days)
    expected = _reference_graph_features(tx, tx_feats["amount_z"], window_days=window_days)

    assert actual.columns.tolist() == GRAPH_FEATURES
    assert actual.index.equals(tx.index)
    assert all(actual[col].dtype == "float32" for col in GRAPH_FEATURES)
    assert not actual.isna().any().any()
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-5, atol=1e-5)

    # Self-transfer rows are excluded from counts, so pair_tx/pair_back_tx are 0,
    # while their src/dst account stats still reflect non-self activity.
    self_mask = tx["src"] == tx["dst"]
    assert self_mask.any()
    assert (actual.loc[self_mask, "pair_tx"] == 0).all()
    assert (actual.loc[self_mask, "pair_back_tx"] == 0).all()
    assert (actual.loc[self_mask, "src_out_tx"] > 0).any()


def test_graph_features_no_future_or_outside_window_leakage():
    tx = _make_random_transactions(seed=99, n_rows=160)
    tx_feats = transaction_features(tx)
    base = graph_features(tx, tx_feats["amount_z"], window_days=3)

    target_day = 6
    target_mask = tx["time_step"] == target_day
    assert target_mask.any()

    # 1. Modify transactions strictly after target_day.
    future_mod = tx.copy()
    future_az = tx_feats["amount_z"].copy()
    future_mask = future_mod["time_step"] > target_day
    future_mod.loc[future_mask, "src"] = (future_mod.loc[future_mask, "src"] + 1) % 12
    future_az.loc[future_mask] = 99.0
    after_future_mod = graph_features(future_mod, future_az, window_days=3)
    pd.testing.assert_frame_equal(base.loc[target_mask], after_future_mod.loc[target_mask])

    # 2. Delete transactions strictly after target_day.
    no_future = tx.loc[~future_mask].copy()
    no_future_az = tx_feats["amount_z"].loc[~future_mask].copy()
    after_future_del = graph_features(no_future, no_future_az, window_days=3)
    pd.testing.assert_frame_equal(
        base.loc[target_mask],
        after_future_del.loc[no_future["time_step"] == target_day],
    )

    # 3. Modify and delete transactions older than the 3-day window (days <= 3 for day 6).
    old_mask = tx["time_step"] <= target_day - 3
    assert old_mask.any()
    old_mod = tx.copy()
    old_az = tx_feats["amount_z"].copy()
    old_mod.loc[old_mask, "dst"] = (old_mod.loc[old_mask, "dst"] + 2) % 12
    old_az.loc[old_mask] = -50.0
    after_old_mod = graph_features(old_mod, old_az, window_days=3)
    pd.testing.assert_frame_equal(base.loc[target_mask], after_old_mod.loc[target_mask])

    no_old = tx.loc[~old_mask].copy()
    no_old_az = tx_feats["amount_z"].loc[~old_mask].copy()
    after_old_del = graph_features(no_old, no_old_az, window_days=3)
    pd.testing.assert_frame_equal(
        base.loc[target_mask],
        after_old_del.loc[no_old["time_step"] == target_day],
    )


def test_amount_z_uses_train_only_stats_and_global_fallback():
    tx = pd.DataFrame(
        {
            "tx_id": [0, 1, 2, 3, 4],
            "timestamp": pd.to_datetime(
                [
                    "2022/09/01 00:00",
                    "2022/09/02 06:30",
                    "2022/09/03 12:00",
                    "2022/09/07 18:15",
                    "2022/09/09 23:59",
                ],
                format="%Y/%m/%d %H:%M",
            ),
            "time_step": [1, 2, 3, 7, 9],
            "split": ["train", "train", "train", "val", "test"],
            "src": [0, 1, 2, 0, 1],
            "dst": [1, 2, 2, 1, 0],
            "label": [0, 1, 0, 1, 0],
            "pattern": ["", "CYCLE", "", "NONE", ""],
            "from_bank": [10, 10, 12, 10, 12],
            "from_account": ["A", "B", "C", "A", "B"],
            "to_bank": [12, 10, 12, 12, 10],
            "to_account": ["B", "C", "C", "B", "A"],
            "amount_received": [10.0, 100.0, 50.0, 50.0, 200.0],
            "receiving_currency": ["US Dollar", "Euro", "Yen", "Yen", "Bitcoin"],
            "amount_paid": [10.0, 100.0, 50.0, 50.0, 200.0],
            "payment_currency": ["US Dollar", "US Dollar", "Yen", "Yen", "Bitcoin"],
            "payment_format": ["ACH", "Wire", "Reinvestment", "Cash", "Bitcoin"],
        }
    )

    feats = transaction_features(tx)
    assert feats.columns.tolist() == TX_FEATURES
    assert all(feats[col].dtype == "float32" for col in TX_FEATURES)
    assert not feats.isna().any().any()

    # Modifying val/test amounts must not change train amount_z.
    tx_modified = tx.copy()
    tx_modified.loc[tx_modified["split"] != "train", "amount_paid"] = 999999.0
    feats_modified = transaction_features(tx_modified)
    train_mask = tx["split"] == "train"
    pd.testing.assert_series_equal(
        feats.loc[train_mask, "amount_z"], feats_modified.loc[train_mask, "amount_z"]
    )

    # Check exact values: US Dollar has 2 distinct train values -> currency stats.
    usd_logs = np.log1p(np.array([10.0, 100.0]))
    expected_usd = (usd_logs - usd_logs.mean()) / usd_logs.std(ddof=0)
    np.testing.assert_allclose(feats.loc[[0, 1], "amount_z"].to_numpy(), expected_usd, rtol=1e-6)

    # Yen has 1 train row (std=0) and Bitcoin is unseen in train -> both use global train stats.
    all_train_logs = np.log1p(np.array([10.0, 100.0, 50.0]))
    g_mean, g_std = all_train_logs.mean(), all_train_logs.std(ddof=0)
    np.testing.assert_allclose(
        feats.loc[2, "amount_z"], (np.log1p(50.0) - g_mean) / g_std, rtol=1e-6
    )
    np.testing.assert_allclose(
        feats.loc[3, "amount_z"], (np.log1p(50.0) - g_mean) / g_std, rtol=1e-6
    )
    np.testing.assert_allclose(
        feats.loc[4, "amount_z"], (np.log1p(200.0) - g_mean) / g_std, rtol=1e-6
    )

    # Check hour, binary flags, and one-hot positions from columns.py.
    np.testing.assert_allclose(
        feats["hour"].to_numpy(),
        np.array([0.0, 6.5 / 24.0, 0.5, 18.25 / 24.0, (23 * 60 + 59) / 1440.0], dtype=np.float32),
        rtol=1e-6,
    )
    assert feats["same_bank"].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert feats["same_account"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert feats["same_currency"].tolist() == [1.0, 0.0, 1.0, 1.0, 1.0]

    usd_idx = CURRENCIES.index("US Dollar")
    btc_idx = CURRENCIES.index("Bitcoin")
    ach_idx = PAYMENT_FORMATS.index("ACH")
    assert feats.loc[0, f"paid_currency_{usd_idx}"] == 1.0
    assert feats.loc[4, f"paid_currency_{btc_idx}"] == 1.0
    assert feats.loc[4, f"received_currency_{btc_idx}"] == 1.0
    assert feats.loc[0, f"format_{ach_idx}"] == 1.0
    # Exactly one active bit per one-hot group.
    assert (feats[[f"paid_currency_{i}" for i in range(len(CURRENCIES))]].sum(axis=1) == 1.0).all()
    assert (
        feats[[f"received_currency_{i}" for i in range(len(CURRENCIES))]].sum(axis=1) == 1.0
    ).all()
    assert (
        feats[[f"format_{i}" for i in range(len(PAYMENT_FORMATS))]].sum(axis=1) == 1.0
    ).all()


def test_labels_patterns_and_payment_format_do_not_leak():
    tx = _make_random_transactions(seed=123, n_rows=80)
    tx_base = transaction_features(tx)
    gr_base = graph_features(tx, tx_base["amount_z"], window_days=3)

    # Flip every label and overwrite every pattern -> neither tx nor graph features change.
    tx_flipped = tx.copy()
    tx_flipped["label"] = 1 - tx_flipped["label"]
    tx_flipped["pattern"] = "FAN-OUT"
    tx_after = transaction_features(tx_flipped)
    gr_after = graph_features(tx_flipped, tx_after["amount_z"], window_days=3)

    pd.testing.assert_frame_equal(tx_base, tx_after)
    pd.testing.assert_frame_equal(gr_base, gr_after)

    # Changing payment_format must not change any graph feature (needed for *N experiments).
    tx_fmt = tx.copy()
    tx_fmt["payment_format"] = "Wire"
    gr_fmt = graph_features(tx_fmt, tx_base["amount_z"], window_days=3)
    pd.testing.assert_frame_equal(gr_base, gr_fmt)
