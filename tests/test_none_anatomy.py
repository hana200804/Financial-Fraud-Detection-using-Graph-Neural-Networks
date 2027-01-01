"""Tests for NONE anatomy tables, twin detection, trails, and input alignment."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import none_anatomy
from scripts.none_anatomy import (
    GROUPS,
    ILLICIT_GROUPS,
    KINDS,
    TRAILS,
    lottery_test,
    trail_table,
    transaction_groups,
    transaction_kinds,
    twin_table,
)


def test_transaction_kinds_hand_worked():
    lifetime = pd.DataFrame(
        {
            "src_out_n": np.array([1001, 1000, 5, 5, 5, 1500], dtype=np.float32),
            "pair_n": np.array([0, 0, 1, 0, 0, 4], dtype=np.float32),
            "src_same_n": np.array([0, 0, 0, 1, 0, 2], dtype=np.float32),
        },
        index=[10, 11, 12, 13, 14, 15],
    )
    payment_format = ["ACH", "ACH", "ACH", "ACH", "Wire", "Wire"]

    actual = transaction_kinds(lifetime, payment_format, big_payer=1000)

    # Row 10 satisfies both big_payer and one_off; big_payer must take precedence.
    expected = pd.Series(
        ["big_payer", "one_off", "other", "other", "other", "big_payer"],
        index=lifetime.index,
        name="kind",
    )
    pd.testing.assert_series_equal(actual, expected)

    with pytest.raises(ValueError, match="length"):
        transaction_kinds(lifetime, payment_format[:-1], big_payer=1000)


def test_twins_format_label_and_minute_rules():
    # Scored days are [6, 7]; day 1 tests cross-day licit twins.
    tx = pd.DataFrame({
        "tx_id": np.arange(11, dtype=np.int64),
        "minute": np.array([100, 7500, 7500, 7600, 7600, 7700, 7700, 7700, 7800, 7900, 9000], dtype=np.int64),
        "time_step": np.array([1, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7], dtype=np.int64),
        "src": np.array([1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 1], dtype=np.int64),
        "dst": np.array([10, 10, 10, 20, 20, 30, 30, 30, 40, 40, 10], dtype=np.int64),
        "label": np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0], dtype=np.int64),
        "attempt": ["", "NONE", "", "NONE", "", "1", "NONE", "", "1", "1", ""],
    })
    # Cases:
    # - tx 1 (NONE, one_off): licit twins at min 100 (day 1), 7500 (same min), 9000 (day 7) -> 3 twins, earlier=True
    # - tx 3 (NONE, one_off): licit tx 4 has same src/dst/amount but Wire != ACH -> 0 twins
    # - tx 5 (attempt, other): tx 6 is same key & earlier/same min, but illicit (NOT a twin);
    #   tx 7 is licit at SAME minute 7700 -> 1 twin, earlier=False
    # - tx 6 (NONE, other): licit twin tx 7 at SAME minute 7700 -> 1 twin, earlier=False
    # - tx 8 (attempt, big_payer) & tx 9 (attempt, big_payer): both illicit, no licit twin -> 0 twins
    extra = pd.DataFrame({
        "tx_id": tx["tx_id"],
        "time_step": tx["time_step"],
        "amount_paid": np.array([50.0, 50.0, 50.0, 60.0, 60.0, 70.0, 70.0, 70.0, 80.0, 80.0, 50.0]),
        "payment_format": ["ACH", "ACH", "ACH", "ACH", "Wire", "Wire", "Wire", "Wire", "ACH", "ACH", "ACH"],
        "from_kind": ["Individual"] * len(tx),
        "from_owner": np.arange(len(tx), dtype=np.int64),
        "to_owner": np.arange(len(tx), dtype=np.int64) + 100,
    })
    scored = tx["time_step"].isin([6, 7]).to_numpy()
    scored_group = transaction_groups(
        tx.loc[scored, "label"], tx.loc[scored, "attempt"]
    ).reset_index(drop=True)
    # Assign explicit kinds to scored rows (tx 1..10).
    scored_kind = pd.Series(
        ["one_off", "other", "one_off", "other", "other", "other", "other", "big_payer", "big_payer", "other"],
        name="kind",
    )

    result = twin_table(tx, extra, scored, scored_kind, scored_group).set_index(["kind", "group"])

    row = result.loc[("one_off", "NONE")]
    assert row["rows"] == 2
    assert row["with_twin"] == 1
    assert row["share"] == pytest.approx(0.5)
    assert row["median_twins"] == pytest.approx(3.0)
    assert row["with_earlier_twin"] == 1

    row = result.loc[("other", "attempt")]
    assert row["rows"] == 1
    assert row["with_twin"] == 1
    assert row["share"] == pytest.approx(1.0)
    assert row["median_twins"] == pytest.approx(1.0)
    assert row["with_earlier_twin"] == 0

    row = result.loc[("other", "NONE")]
    assert row["rows"] == 1
    assert row["with_twin"] == 1
    assert row["median_twins"] == pytest.approx(1.0)
    assert row["with_earlier_twin"] == 0

    row = result.loc[("big_payer", "attempt")]
    assert row["rows"] == 2
    assert row["with_twin"] == 0
    assert row["share"] == 0.0
    assert np.isnan(row["median_twins"])
    assert row["with_earlier_twin"] == 0


def test_trails_exclude_same_minute_and_future_laundering():
    # Day 1 (min 100): illicit tx from acc 1 (owner 10) -> acc 2 (owner 20).
    # Day 6 (min 7500):
    #   tx 1 (NONE): acc 3 (owner 10) -> acc 4 (owner 40). Earlier owner_out=True (via acc 1), all others False.
    #   tx 2 (attempt): acc 3 (owner 10) -> acc 5 (owner 50) at SAME minute 7500.
    #     Even though tx 1 is illicit at min 7500 with src=3, same minute MUST NOT trigger src_out for tx 2.
    #   tx 3 (licit): acc 2 (owner 20) -> acc 1 (owner 10) at min 7500.
    #     Earlier src_in=True (acc 2 was dst at 100), owner_in=True (owner 20 was to_owner at 100),
    #     dst_out=True (acc 1 was src at 100); future tx 4 must not trigger anything.
    # Day 7 (min 9000):
    #   tx 4 (NONE): acc 4 (owner 40) -> acc 3 (owner 10).
    #     At 9000, acc 3 was src of illicit tx 1 & 2 at 7500 -> dst_out=True.
    #     acc 4 was dst of illicit tx 1 at 7500 -> src_in=True, owner_in=True.
    tx = pd.DataFrame({
        "tx_id": np.arange(5, dtype=np.int64),
        "minute": np.array([100, 7500, 7500, 7500, 9000], dtype=np.int64),
        "time_step": np.array([1, 6, 6, 6, 7], dtype=np.int64),
        "src": np.array([1, 3, 3, 2, 4], dtype=np.int64),
        "dst": np.array([2, 4, 5, 1, 3], dtype=np.int64),
        "label": np.array([1, 1, 1, 0, 1], dtype=np.int64),
        "attempt": ["1", "NONE", "2", "", "NONE"],
    })
    extra = pd.DataFrame({
        "tx_id": tx["tx_id"],
        "time_step": tx["time_step"],
        "amount_paid": np.full(5, 10.0),
        "payment_format": ["ACH"] * 5,
        "from_kind": ["Corporation"] * 5,
        "from_owner": np.array([10, 10, 10, 20, 40], dtype=np.int64),
        "to_owner": np.array([20, 40, 50, 10, 10], dtype=np.int64),
    })
    scored = tx["time_step"].isin([6, 7]).to_numpy()
    scored_group = transaction_groups(
        tx.loc[scored, "label"], tx.loc[scored, "attempt"]
    ).reset_index(drop=True)

    table = trail_table(tx, extra, scored, scored_group).set_index(["trail", "group"])

    # NONE rows on scored days: tx 1 (min 7500) and tx 4 (min 9000) -> 2 rows.
    # tx 1: owner_out=True only.
    # tx 4: src_in=True, owner_in=True, dst_out=True.
    expected_none = {
        "src_in": 1, "src_out": 0, "owner_in": 1, "owner_out": 1, "dst_in": 0, "dst_out": 1,
    }
    for trail, expected in expected_none.items():
        assert table.loc[(trail, "NONE"), "with_trail"] == expected
        assert table.loc[(trail, "NONE"), "rows"] == 2
        assert table.loc[(trail, "NONE"), "share"] == pytest.approx(expected / 2)

    # attempt row on scored days: tx 2 (min 7500) -> only owner_out=True (not src_out from same-minute tx 1).
    expected_attempt = {
        "src_in": 0, "src_out": 0, "owner_in": 0, "owner_out": 1, "dst_in": 0, "dst_out": 0,
    }
    for trail, expected in expected_attempt.items():
        assert table.loc[(trail, "attempt"), "with_trail"] == expected

    # licit row on scored days: tx 3 (min 7500) -> src_in, owner_in, dst_out are True.
    expected_licit = {
        "src_in": 1, "src_out": 0, "owner_in": 1, "owner_out": 0, "dst_in": 0, "dst_out": 1,
    }
    for trail, expected in expected_licit.items():
        assert table.loc[(trail, "licit"), "with_trail"] == expected


def test_lottery_chi_square():
    equal = pd.DataFrame({
        "payer": [1, 2, 3],
        "owner_kind": ["Corporation", "Corporation", "Individual"],
        "rows": [1000, 2000, 500],  # payer 3 excluded (< 1000)
        "none": [10, 20, 250],
        "rate": [0.01, 0.01, 0.50],
    })
    res = lottery_test(equal, min_rows=1000)
    assert res is not None
    assert res["accounts"] == 2
    assert res["dof"] == 1
    assert res["statistic"] == pytest.approx(0.0)
    assert res["pvalue"] == pytest.approx(1.0)

    skewed = pd.DataFrame({
        "payer": [1, 2],
        "owner_kind": ["Corporation", "Corporation"],
        "rows": [1000, 1000],
        "none": [50, 10],
        "rate": [0.05, 0.01],
    })
    res = lottery_test(skewed, min_rows=1000)
    assert res is not None
    assert res["dof"] == 1
    # Pooled rate = 60 / 2000 = 0.03; expected = [30, 970] for each row.
    expected_chi2 = 2 * ((50 - 30) ** 2 / 30 + (950 - 970) ** 2 / 970)
    assert res["statistic"] == pytest.approx(expected_chi2)
    assert res["pvalue"] < 1e-6

    assert lottery_test(equal.iloc[[0, 2]], min_rows=1000) is None


def _build_small_project(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    (root / "configs/research.yaml").write_text(
        yaml.safe_dump({
            "folds": {"score_days": [6, 7, 8]},
            "replay": {"processed_dir": "processed"},
        }),
        encoding="utf-8",
    )
    (root / "configs/none.yaml").write_text(yaml.safe_dump({"big_payer": 1000}), encoding="utf-8")

    tx = pd.DataFrame({
        "tx_id": np.arange(12, dtype=np.int64),
        "timestamp": pd.date_range("2022-09-01", periods=12, freq="h"),
        "minute": np.array([100, 200, 7500, 7500, 7510, 7520, 8900, 8900, 8950, 10100, 10100, 10200], dtype=np.int64),
        "time_step": np.array([1, 2, 6, 6, 6, 6, 7, 7, 7, 8, 8, 8], dtype=np.int64),
        "src": np.array([1, 5, 1, 2, 1, 3, 2, 5, 4, 1, 6, 2], dtype=np.int64),
        "dst": np.array([2, 6, 2, 3, 7, 4, 3, 1, 5, 2, 1, 3], dtype=np.int64),
        "label": np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int64),
        "pattern": ["", "FAN-OUT", "NONE", "", "", "NONE", "CYCLE", "", "NONE", "", "NONE", "CYCLE"],
        "attempt": ["", "1", "NONE", "", "", "NONE", "2", "", "NONE", "", "NONE", "2"],
    })
    extra = pd.DataFrame({
        "tx_id": tx["tx_id"],
        "time_step": tx["time_step"],
        "amount_paid": np.array([10.0, 20.0, 10.0, 30.0, 15.0, 40.0, 30.0, 25.0, 50.0, 10.0, 60.0, 30.0]),
        "payment_format": [
            "ACH", "Wire", "ACH", "ACH", "Cheque", "ACH", "ACH", "Wire", "ACH", "ACH", "Wire", "Wire",
        ],
        "from_kind": [
            "Corporation", "Individual", "Corporation", "Partnership", "Corporation",
            "Individual", "Partnership", "Individual", "Direct", "Corporation", "Country", "Partnership",
        ],
        "to_kind": ["Individual"] * len(tx),
        "from_owner": np.array([100, 500, 100, 200, 100, 300, 200, 500, 400, 100, 500, 200], dtype=np.int64),
        "to_owner": np.array([200, 500, 200, 300, 700, 400, 300, 100, 500, 200, 100, 300], dtype=np.int64),
    })
    lifetime = pd.DataFrame({
        "tx_id": tx["tx_id"],
        "time_step": tx["time_step"],
        "src_out_n": np.array([0, 0, 1200, 1000, 1201, 2, 1001, 5, 0, 1202, 0, 1002], dtype=np.float32),
        "pair_n": np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 2], dtype=np.float32),
        "src_same_n": np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32),
    })
    tx.to_parquet(processed / "transactions.parquet", index=False)
    extra.to_parquet(processed / "extra.parquet", index=False)
    lifetime.to_parquet(processed / "lifetime.parquet", index=False)
    return tx, extra, lifetime


def _direct_anatomy(tx: pd.DataFrame, extra: pd.DataFrame, lifetime: pd.DataFrame, score_days: list[int], big_payer: int):
    """Straightforward row-by-row reference implementation for small test datasets."""
    n = len(tx)
    rows_all = [
        {
            "minute": int(tx.loc[i, "minute"]),
            "day": int(tx.loc[i, "time_step"]),
            "src": int(tx.loc[i, "src"]),
            "dst": int(tx.loc[i, "dst"]),
            "label": int(tx.loc[i, "label"]),
            "attempt": str(tx.loc[i, "attempt"]),
            "amount_paid": float(extra.loc[i, "amount_paid"]),
            "fmt": str(extra.loc[i, "payment_format"]),
            "from_kind": str(extra.loc[i, "from_kind"]),
            "from_owner": int(extra.loc[i, "from_owner"]),
            "to_owner": int(extra.loc[i, "to_owner"]),
            "src_out_n": float(lifetime.loc[i, "src_out_n"]),
            "pair_n": float(lifetime.loc[i, "pair_n"]),
            "src_same_n": float(lifetime.loc[i, "src_same_n"]),
        }
        for i in range(n)
    ]
    for r in rows_all:
        r["group"] = "licit" if r["label"] == 0 else ("NONE" if r["attempt"] == "NONE" else "attempt")
        if r["src_out_n"] > big_payer:
            r["kind"] = "big_payer"
        elif r["fmt"] == "ACH" and r["pair_n"] == 0 and r["src_same_n"] == 0:
            r["kind"] = "one_off"
        else:
            r["kind"] = "other"

    scored = [r for r in rows_all if r["day"] in score_days]
    licit_all = [r for r in rows_all if r["label"] == 0]
    illicit_all = [r for r in rows_all if r["label"] == 1]

    kinds = {}
    for k in KINDS:
        for g in GROUPS:
            sub = [r for r in scored if r["kind"] == k and r["group"] == g]
            g_tot = sum(1 for r in scored if r["group"] == g)
            k_tot = sum(1 for r in scored if r["kind"] == k)
            kinds[(k, g)] = (
                len(sub),
                len({r["src"] for r in sub}),
                len(sub) / g_tot if g_tot else 0.0,
                len(sub) / k_tot if k_tot else 0.0,
            )

    formats = {}
    for fmt in sorted({r["fmt"] for r in scored}):
        for g in GROUPS:
            sub = [r for r in scored if r["fmt"] == fmt and r["group"] == g]
            g_tot = sum(1 for r in scored if r["group"] == g)
            formats[(fmt, g)] = (len(sub), len(sub) / g_tot if g_tot else 0.0)

    twins = {}
    for k in KINDS:
        for g in ILLICIT_GROUPS:
            sub = [r for r in scored if r["kind"] == k and r["group"] == g]
            counts = []
            earlier = 0
            for r in sub:
                matches = [
                    x for x in licit_all
                    if (x["src"], x["dst"], x["amount_paid"], x["fmt"])
                    == (r["src"], r["dst"], r["amount_paid"], r["fmt"])
                ]
                counts.append(len(matches))
                if any(x["minute"] < r["minute"] for x in matches):
                    earlier += 1
            pos = [c for c in counts if c > 0]
            twins[(k, g)] = (
                len(sub),
                len(pos),
                len(pos) / len(sub) if sub else 0.0,
                float(np.median(pos)) if pos else float("nan"),
                earlier,
            )

    trails = {}
    for trail in TRAILS:
        for g in GROUPS:
            sub = [r for r in scored if r["group"] == g]
            hits = 0
            for r in sub:
                prev = [x for x in illicit_all if x["minute"] < r["minute"]]
                if trail == "src_in":
                    ok = any(x["dst"] == r["src"] for x in prev)
                elif trail == "src_out":
                    ok = any(x["src"] == r["src"] for x in prev)
                elif trail == "owner_in":
                    ok = any(x["to_owner"] == r["from_owner"] for x in prev)
                elif trail == "owner_out":
                    ok = any(x["from_owner"] == r["from_owner"] for x in prev)
                elif trail == "dst_in":
                    ok = any(x["dst"] == r["dst"] for x in prev)
                else:
                    ok = any(x["src"] == r["dst"] for x in prev)
                hits += int(ok)
            trails[(trail, g)] = (len(sub), hits, hits / len(sub) if sub else 0.0)

    return kinds, formats, twins, trails


def test_main_end_to_end_matches_direct_reference(capsys):
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "data") as temp:
        root = Path(temp)
        tx, extra, lifetime = _build_small_project(root)

        none_anatomy.main(root)
        output = capsys.readouterr().out
        assert "=== none_kinds ===" in output
        assert "Lottery chi-square test" in output

        reports = root / "reports"
        kinds_df = pd.read_csv(reports / "none_kinds.csv")
        formats_df = pd.read_csv(reports / "none_formats.csv")
        twins_df = pd.read_csv(reports / "none_twins.csv")
        bp_df = pd.read_csv(reports / "none_big_payers.csv")
        trail_df = pd.read_csv(reports / "none_trail.csv")

        scored_count = int(tx["time_step"].isin([6, 7, 8]).sum())
        assert kinds_df["rows"].sum() == scored_count
        assert formats_df["rows"].sum() == scored_count
        assert bp_df["rows"].sum() == kinds_df.loc[kinds_df["kind"].eq("big_payer"), "rows"].sum()

        ref_kinds, ref_formats, ref_twins, ref_trails = _direct_anatomy(tx, extra, lifetime, [6, 7, 8], 1000)

        for _, r in kinds_df.iterrows():
            exp_rows, exp_payers, exp_share, exp_rate = ref_kinds[(r["kind"], r["group"])]
            assert r["rows"] == exp_rows
            assert r["payers"] == exp_payers
            assert r["share"] == pytest.approx(exp_share)
            assert r["rate"] == pytest.approx(exp_rate)

        for _, r in formats_df.iterrows():
            exp_rows, exp_share = ref_formats[(r["payment_format"], r["group"])]
            assert r["rows"] == exp_rows
            assert r["share"] == pytest.approx(exp_share)

        for _, r in twins_df.iterrows():
            exp_rows, exp_with, exp_share, exp_med, exp_earlier = ref_twins[(r["kind"], r["group"])]
            assert r["rows"] == exp_rows
            assert r["with_twin"] == exp_with
            assert r["share"] == pytest.approx(exp_share)
            if np.isnan(exp_med):
                assert np.isnan(r["median_twins"])
            else:
                assert r["median_twins"] == pytest.approx(exp_med)
            assert r["with_earlier_twin"] == exp_earlier

        for _, r in trail_df.iterrows():
            exp_rows, exp_with, exp_share = ref_trails[(r["trail"], r["group"])]
            assert r["rows"] == exp_rows
            assert r["with_trail"] == exp_with
            assert r["share"] == pytest.approx(exp_share)

        # The split by kind covers the same rows and adds up to the table above.
        by_kind = pd.read_csv(reports / "none_trail_kinds.csv")
        rows = by_kind.groupby(["kind", "group"])["rows"].first()
        pd.testing.assert_series_equal(rows, kinds_df.set_index(["kind", "group"])["rows"].sort_index())
        total = by_kind.groupby(["trail", "group"])["with_trail"].sum()
        pd.testing.assert_series_equal(total, trail_df.set_index(["trail", "group"])["with_trail"].sort_index())
        assert by_kind.loc[by_kind["kind"].eq("big_payer"), "with_trail"].sum() > 0

        # Spot-check big payers table directly (payers 1 and 2 have kind == big_payer on scored days).
        bp_by_payer = bp_df.set_index("payer")
        assert bp_by_payer.loc[1, "owner_kind"] == "Corporation"
        assert bp_by_payer.loc[1, "rows"] == 3
        assert bp_by_payer.loc[1, "none"] == 1
        assert bp_by_payer.loc[1, "rate"] == pytest.approx(1 / 3)
        assert bp_by_payer.loc[2, "owner_kind"] == "Partnership"
        assert bp_by_payer.loc[2, "rows"] == 2
        assert bp_by_payer.loc[2, "none"] == 0


@pytest.mark.parametrize("target", ["extra.parquet", "lifetime.parquet"])
@pytest.mark.parametrize("mode", ["drop_row", "swap_rows", "bad_tx_id", "bad_time_step"])
def test_misaligned_input_files_raise(target, mode):
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "data") as temp:
        root = Path(temp)
        _build_small_project(root)
        path = root / "processed" / target
        df = pd.read_parquet(path)
        if mode == "drop_row":
            df = df.iloc[:-1]
        elif mode == "swap_rows":
            df = df.iloc[[1, 0, *range(2, len(df))]].reset_index(drop=True)
        elif mode == "bad_tx_id":
            df.loc[0, "tx_id"] = 999
        elif mode == "bad_time_step":
            df.loc[0, "time_step"] = 99
        df.to_parquet(path, index=False)

        with pytest.raises(ValueError, match=target):
            none_anatomy.main(root)
