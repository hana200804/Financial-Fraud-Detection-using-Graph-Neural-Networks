"""Synthetic checks for the IBM replay and its preparation entry point."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from finguard.ibm.columns import TX_FEATURES
from finguard.ibm.features import graph_features
from finguard.replay.history import HISTORY_FEATURES, history_features
from scripts import replay_prepare

WINDOWS = {"1h": 60, "24h": 1440, "72h": 4320}
WINDOW_FEATURES = [
    "src_out_tx", "src_in_tx", "dst_out_tx", "dst_in_tx",
    "src_out_partners", "src_in_partners", "dst_out_partners", "dst_in_partners",
    "pair_tx", "pair_back_tx", "src_out_amount_mean", "src_out_amount_std",
    "dst_in_amount_mean", "dst_in_amount_std",
]
RECENCY = ["minutes_since_src_out", "minutes_since_dst_in", "minutes_since_pair"]
EXPECTED_COLUMNS = [
    f"{name}_{suffix}" for suffix in WINDOWS for name in WINDOW_FEATURES
] + RECENCY


def _sample(seed):
    rng = np.random.default_rng(seed)
    minute = rng.choice([0, 1, 2, 58, 59, 60, 61, 120, 1440, 1441, 2880, 4320, 4380], 400)
    src = rng.integers(0, 8, len(minute))
    dst = rng.integers(0, 8, len(minute))
    src[0], dst[0] = 8, 9
    amount = rng.normal(size=len(minute)).astype(np.float32)
    return minute.astype(np.int64), src, dst, amount


def _direct(minute, src, dst, amount, queries):
    amount = amount.astype(np.float64)
    rows = []
    for a, b, q in zip(src, dst, queries, strict=True):
        row = []
        for width in WINDOWS.values():
            active = (minute >= q - width) & (minute < q) & (src != dst)
            a_out, a_in = active & (src == a), active & (dst == a)
            b_out, b_in = active & (src == b), active & (dst == b)
            pair = a_out & b_in
            row.extend([
                a_out.sum(), a_in.sum(), b_out.sum(), b_in.sum(),
                len(set(dst[a_out])), len(set(src[a_in])),
                len(set(dst[b_out])), len(set(src[b_in])),
                pair.sum(), (a_in & b_out).sum(),
            ])
            for selection in (a_out, b_in):
                values = amount[selection]
                row.extend([values.mean(), values.std()] if values.size else [0, 0])
        row.extend(q - minute[mask].max() if mask.any() else width
                   for mask in (a_out, b_in, pair))
        rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS, dtype=np.float32)


@pytest.mark.parametrize("seed", [3, 42, 2026])
@pytest.mark.parametrize("end_of_day", [False, True])
def test_matches_direct_reference(seed, end_of_day):
    batch = _sample(seed)
    minute = batch[0]
    queries = (minute // 1440 + 1) * 1440 if end_of_day else minute
    actual = history_features(*batch, queries, WINDOWS)
    assert HISTORY_FEATURES == EXPECTED_COLUMNS
    pd.testing.assert_frame_equal(actual, _direct(*batch, queries), atol=1e-6)


def _assert_same_bits(left, right):
    np.testing.assert_array_equal(
        left.to_numpy().view(np.uint32), right.to_numpy().view(np.uint32)
    )


def test_future_additions_removals_and_edits_leave_past_bits_unchanged():
    batch = _sample(42)
    minute = batch[0]
    past = minute < 1440
    prefix = tuple(col[past] for col in batch)
    rng = np.random.default_rng(50)
    edited = (
        minute,
        np.where(past, batch[1], rng.integers(0, 22, len(minute))),
        np.where(past, batch[2], rng.integers(0, 4, len(minute))),
        np.where(past, batch[3], rng.normal(100, 50, len(minute))).astype(np.float32),
    )
    added = tuple(np.concatenate((col, col[~past])) for col in edited)
    original = history_features(*batch, minute, WINDOWS).loc[past]
    for changed in (prefix, edited, added):
        result = history_features(*changed, changed[0], WINDOWS).loc[changed[0] < 1440]
        _assert_same_bits(original, result)


def test_permuting_rows_within_minute_preserves_features_by_tx_id():
    batch = _sample(42)
    minute = batch[0]
    rng = np.random.default_rng(4)
    perm = np.lexsort((rng.random(len(minute)), minute))
    for queries in (minute, (minute // 1440 + 1) * 1440):
        original = history_features(*batch, queries, WINDOWS)
        permuted = history_features(*(col[perm] for col in batch), queries[perm], WINDOWS)
        permuted.index = perm
        _assert_same_bits(original, permuted.sort_index())


@pytest.mark.parametrize("suffix", WINDOWS)
def test_window_boundaries(suffix):
    width = WINDOWS[suffix]
    minute = np.array([10, 11, 11 + width])
    src, dst = np.array([2, 2, 2]), np.array([3, 3, 3])
    amount = np.array([50, 7, 100], dtype=np.float32)
    result = history_features(minute, src, dst, amount, minute, WINDOWS).iloc[-1]
    assert result[f"pair_tx_{suffix}"] == 1
    assert result[f"src_out_partners_{suffix}"] == 1
    assert result[f"src_out_amount_mean_{suffix}"] == 7
    assert result[f"src_out_amount_std_{suffix}"] == 0


def test_repeated_and_near_constant_amounts_have_small_population_std():
    minute = np.array([0, 59, 60, 61, 62, 120])
    src = np.full(len(minute), 2)
    dst = np.full(len(minute), 3)
    amount = np.array([20, 10, 2, 2, 2.000004, 100], dtype=np.float32)
    actual = history_features(minute, src, dst, amount, minute, WINDOWS)
    expected = _direct(minute, src, dst, amount, minute)
    std = actual["src_out_amount_std_1h"].iloc[-1]
    assert std > 0
    assert std == pytest.approx(expected["src_out_amount_std_1h"].iloc[-1], abs=1e-7)


def test_hand_worked_example():
    minute = np.array([540, 541, 541, 900])
    src, dst = np.array([0, 1, 1, 2]), np.array([1, 2, 3, 0])
    amount = np.array([5, 20, 70, 41], dtype=np.float32)
    result = history_features(minute, src, dst, amount, minute, WINDOWS)
    assert result.loc[0, WINDOW_FEATURES[0] + "_1h"] == 0
    for i in (1, 2):
        assert result.loc[i, "src_in_tx_1h"] == 1
        assert result.loc[i, "src_in_partners_1h"] == 1
        assert result.loc[i, "src_out_tx_1h"] == 0
        assert result.loc[i, "dst_in_tx_1h"] == 0
        assert result.loc[i, "minutes_since_src_out"] == 4320
    short = history_features(minute[:3], src[:3], dst[:3], amount[:3], minute[:3], WINDOWS)
    _assert_same_bits(result.iloc[:3], short)


def test_empty_history_and_large_account_ids():
    minute = np.array([0, 1], dtype=np.int64)
    src = np.array([-10, np.iinfo(np.int64).max], dtype=np.int64)
    dst = src.copy()
    amount = np.array([1.0, 2.0], dtype=np.float32)
    result = history_features(minute, src, dst, amount, minute, WINDOWS)
    pd.testing.assert_frame_equal(result, _direct(minute, src, dst, amount, minute))
    assert history_features(minute[:0], src[:0], dst[:0], amount[:0], minute[:0], WINDOWS).empty
    non_self = dst[::-1]
    result = history_features(minute, src, non_self, amount, minute, WINDOWS)
    pd.testing.assert_frame_equal(result, _direct(minute, src, non_self, amount, minute))


def test_day_end_matches_v1():
    minute, src, dst, amount = _sample(21)
    day = minute // 1440 + 1
    tx = pd.DataFrame({"src": src, "dst": dst, "time_step": day})
    expected = graph_features(tx, amount, window_days=3)
    result = history_features(minute, src, dst, amount, day * 1440, WINDOWS)
    for feature in WINDOW_FEATURES:
        if "_amount_" in feature:
            np.testing.assert_allclose(result[f"{feature}_72h"], expected[feature], atol=1e-4, rtol=0)
        else:
            np.testing.assert_array_equal(result[f"{feature}_72h"], expected[feature])
    np.testing.assert_array_equal(result["src_out_tx_24h"], expected["src_out_today"])
    np.testing.assert_array_equal(result["dst_in_tx_24h"], expected["dst_in_today"])


@pytest.fixture
def replay_root(monkeypatch):
    header = ("Timestamp,From Bank,Account,To Bank,Account.1,Amount Received,"
              "Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering")
    first = "2022/09/01 09:00,1,A,1,B,4,US Dollar,4,US Dollar,Wire,0"
    paired = "2022/09/04 09:00,1,A,1,B,9,US Dollar,9,US Dollar,Wire,1"
    none = "2022/09/06 09:01,1,B,1,C,19,US Dollar,19,US Dollar,Wire,1"
    last = "2022/09/10 09:01,1,C,1,B,39,US Dollar,39,US Dollar,Wire,0"
    cut = "2022/09/11 09:01,1,C,1,A,79,US Dollar,79,US Dollar,Wire,1"
    cut_only = "2022/09/11 09:02,1,B,1,A,99,US Dollar,99,US Dollar,Wire,1"
    blocks = [(paired, cut), (paired,), (cut_only,)]
    description = [
        line for block in blocks
        for line in ("BEGIN LAUNDERING ATTEMPT - FAN-OUT", *block, "END LAUNDERING ATTEMPT")
    ]

    # Keep synthetic inputs and outputs inside the worktree for the duration of each test.
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "data") as temp:
        root = Path(temp)
        raw = root / "raw"
        raw.mkdir()
        (raw / "HI-Small_Trans.csv").write_text(
            "\n".join([header, last, paired, cut, first, none, paired, cut_only]) + "\n",
            encoding="utf-8",
        )
        (raw / "HI-Small_Patterns.txt").write_text("\n".join(description) + "\n", encoding="utf-8")
        configs = root / "configs"
        configs.mkdir()
        (configs / "ibm.yaml").write_text(yaml.safe_dump({
            "raw_dir": "raw",
            "expected": {"transactions": 7, "accounts": 3, "kept": 5},
            "window_days": 3,
        }), encoding="utf-8")
        (configs / "research.yaml").write_text(yaml.safe_dump({
            "folds": {"score_days": [6, 7, 8, 9, 10]},
            "replay": {"amount_fit": [1, 4], "windows": WINDOWS, "processed_dir": "processed"},
        }), encoding="utf-8")
        monkeypatch.setattr(replay_prepare, "download", lambda path, dataset: None)
        yield root


def test_prepare_writes_all_parquets_in_the_same_order(replay_root, capsys):
    replay_prepare.prepare(root=replay_root)
    output = capsys.readouterr().out
    assert "attempts=2" in output
    assert "transactions_in_attempts=2" in output
    assert "NONE=1" in output
    assert "attempts_cut_after_day_10=2" in output
    assert "duplicate_pattern_rows=2" in output

    contracts = {
        "transactions": ["tx_id", "timestamp", "minute", "time_step",
                         "src", "dst", "label", "pattern", "attempt"],
        "tx": ["tx_id", "time_step", *TX_FEATURES],
        "minute": ["tx_id", "time_step", *EXPECTED_COLUMNS],
        "day_end": ["tx_id", "time_step", *EXPECTED_COLUMNS],
    }
    output_dir = replay_root / "processed"
    assert sorted(path.name for path in output_dir.iterdir()) == sorted(
        f"{name}.parquet" for name in contracts
    )
    for name, columns in contracts.items():
        table = pq.read_table(output_dir / f"{name}.parquet")
        assert table.column_names == columns
        assert table["tx_id"].to_pylist() == [3, 1, 5, 4, 0]
        assert table["time_step"].to_pylist() == [1, 4, 4, 6, 10]
        assert table.schema.field("tx_id").type == pa.int64()
        assert table.schema.field("time_step").type == pa.int64()
        if name == "transactions":
            assert pa.types.is_timestamp(table.schema.field("timestamp").type)
            assert table["minute"].to_pylist() == [540, 4860, 4860, 7741, 13501]
            assert table["attempt"].to_pylist() == ["", "1", "2", "NONE", ""]
            assert table["pattern"].to_pylist() == ["", "FAN-OUT", "FAN-OUT", "NONE", ""]
            for key in ("src", "dst", "label", "minute"):
                assert table.schema.field(key).type == pa.int64()
            for key in ("pattern", "attempt"):
                assert table.schema.field(key).type in (pa.string(), pa.large_string())
        else:
            assert all(table.schema.field(col).type == pa.float32() for col in columns[2:])
    tx = pq.read_table(output_dir / "tx.parquet")
    fit = np.log1p([4, 9, 9])
    expected_amount = (np.log1p([4, 9, 9, 19, 39]) - fit.mean()) / fit.std()
    np.testing.assert_allclose(tx["amount_z"].to_numpy(), expected_amount, atol=1e-6)
    minute = pq.read_table(output_dir / "minute.parquet")
    day_end = pq.read_table(output_dir / "day_end.parquet")
    assert minute["pair_tx_24h"].to_pylist()[1:3] == [0, 0]
    assert day_end["pair_tx_24h"].to_pylist()[1:3] == [2, 2]


@pytest.mark.parametrize("feature", ["pair_tx", "dst_in_amount_mean"])
@pytest.mark.parametrize("existing", [False, True])
def test_prepare_v1_mismatch_does_not_write_parquet(replay_root, monkeypatch, feature, existing):
    output_dir = replay_root / "processed"
    old = {}
    if existing:
        output_dir.mkdir()
        old = {f"{name}.parquet": name.encode() for name in ("transactions", "tx", "minute", "day_end")}
        for name, contents in old.items():
            (output_dir / name).write_bytes(contents)

    def mismatching_graph(*args, **kwargs):
        expected = graph_features(*args, **kwargs)
        expected.loc[0, feature] += 1
        return expected

    with monkeypatch.context() as patch:
        patch.setattr(replay_prepare, "graph_features", mismatching_graph)

        def unexpected_write(*args, **kwargs):
            pytest.fail("v1 must be checked before writing any parquet")

        patch.setattr(pd.DataFrame, "to_parquet", unexpected_write)
        patch.setattr(pq, "ParquetWriter", unexpected_write)
        with pytest.raises(ValueError, match=feature):
            replay_prepare.prepare(root=replay_root)
    found = {path.name: path.read_bytes() for path in output_dir.iterdir()} if output_dir.exists() else {}
    assert found == old
