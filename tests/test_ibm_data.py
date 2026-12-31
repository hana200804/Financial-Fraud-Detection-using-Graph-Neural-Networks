from __future__ import annotations

import importlib.util
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
import yaml

from finguard.ibm import data as ibm_data
from finguard.ibm.columns import GRAPH_FEATURES, TX_FEATURES
from finguard.ibm.data import TRANSACTION_COLUMNS, download, load_patterns, load_transactions

CSV_HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,"
    "Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
)

SPLIT = {"train": [1, 6], "val": [7, 8], "test": [9, 10]}

ALL_EIGHT_PATTERNS = [
    "FAN-OUT",
    "FAN-IN",
    "GATHER-SCATTER",
    "SCATTER-GATHER",
    "CYCLE",
    "RANDOM",
    "BIPARTITE",
    "STACK",
]


def _write_raw(raw_dir: Path, rows: list[str], patterns_text: str) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "HI-Small_Trans.csv").write_text(
        "\n".join([CSV_HEADER, *rows]) + "\n", encoding="utf-8"
    )
    (raw_dir / "HI-Small_Patterns.txt").write_text(patterns_text, encoding="utf-8")


def _load_prepare_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ibm_prepare.py"
    spec = importlib.util.spec_from_file_location("ibm_prepare_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_handles_zip_and_plain_and_skips_existing(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    requested = []

    def fake_urlopen(url, **kwargs):
        name = url.rsplit("/", 1)[-1]
        requested.append(name)
        if name == "HI-Small_Trans.csv":
            buf = BytesIO()
            with ZipFile(buf, "w") as zf:
                zf.writestr(f"nested/{name}", b"csv-content")
            buf.seek(0)
            return buf
        return BytesIO(b"plain-pattern-content")

    monkeypatch.setattr(ibm_data, "urlopen", fake_urlopen)
    download(raw)

    assert requested == ["HI-Small_Trans.csv", "HI-Small_Patterns.txt"]
    assert (raw / "HI-Small_Trans.csv").read_bytes() == b"csv-content"
    assert (raw / "HI-Small_Patterns.txt").read_bytes() == b"plain-pattern-content"

    # Second call skips already downloaded files.
    requested.clear()
    download(raw)
    assert requested == []


def test_download_does_not_leave_partial_file_on_error(tmp_path, monkeypatch):
    class InterruptedResponse(BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("network dropped")
            return super().read(1)

    monkeypatch.setattr(
        ibm_data, "urlopen", lambda *args, **kwargs: InterruptedResponse(b"partial")
    )
    raw = tmp_path / "raw"
    with pytest.raises(OSError, match="network dropped"):
        download(raw)
    assert list(raw.iterdir()) == []


def test_load_transactions_parses_csv_order_tx_id_leading_zeros_and_drops_day_11(tmp_path):
    rows = [
        # Row 0: day 11 -> dropped
        "2022/09/11 08:15,010,ACC1,012,ACC2,50.00,US Dollar,50.00,US Dollar,ACH,0",
        # Row 1: day 9 (test), later than row 2
        "2022/09/09 14:30,001,8000EBD30,010,8000EBD30,100.00,Euro,100.00,Euro,Wire,0",
        # Row 2: day 1 (train), earliest
        "2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0",
        # Row 3: day 7 (val), same timestamp tie test with row 4
        "2022/09/07 10:00,021174,AAA,001,BBB,25.50,Yen,25.50,Yen,Cash,0",
        # Row 4: day 7 (val), identical timestamp as row 3 -> comes after row 3 by tx_id
        "2022/09/07 10:00,021174,AAA,001,BBB,30.00,Yen,30.00,Yen,Cash,0",
    ]
    _write_raw(tmp_path, rows, "")

    tx = load_transactions(tmp_path, SPLIT)

    # Sorted by (timestamp, tx_id), day 11 dropped, 0..n-1 index.
    assert tx.index.tolist() == [0, 1, 2, 3]
    assert tx["tx_id"].tolist() == [2, 3, 4, 1]
    assert tx["time_step"].tolist() == [1, 7, 7, 9]
    assert tx["split"].tolist() == ["train", "val", "val", "test"]
    assert tx["from_bank"].tolist() == [10, 21174, 21174, 1]
    assert tx["to_bank"].tolist() == [10, 1, 1, 10]
    assert tx["from_bank"].dtype == "int64"
    assert tx["to_bank"].dtype == "int64"
    assert tx["from_account"].tolist() == ["8000EBD30", "AAA", "AAA", "8000EBD30"]
    assert tx["to_account"].tolist() == ["8000EBD30", "BBB", "BBB", "8000EBD30"]
    assert tx["pattern"].tolist() == ["", "", "", ""]

    # Contract column types.
    for col in ("tx_id", "time_step", "src", "dst", "label"):
        assert tx[col].dtype == "int64"
    assert pd.api.types.is_datetime64_any_dtype(tx["timestamp"])
    assert pd.api.types.is_string_dtype(tx["split"])
    assert pd.api.types.is_string_dtype(tx["pattern"])

    # Raw vs kept statistics preserved in attrs.
    assert tx.attrs["raw_transactions"] == 5
    # Accounts in raw: (010,ACC1), (012,ACC2), (001,8000EBD30), (010,8000EBD30), (021174,AAA), (001,BBB) = 6
    assert tx.attrs["raw_accounts"] == 6
    # Kept accounts are contiguous 0..3 (4 distinct kept accounts).
    used_accounts = set(tx["src"]).union(set(tx["dst"]))
    assert used_accounts == {0, 1, 2, 3}
    assert tx.attrs["kept_accounts"] == 4


def test_same_account_number_different_bank_creates_distinct_accounts(tmp_path):
    rows = [
        "2022/09/01 01:00,010,SAME_ACC,011,SAME_ACC,10.00,US Dollar,10.00,US Dollar,ACH,0",
        "2022/09/01 02:00,0010,SAME_ACC,10,SAME_ACC,20.00,US Dollar,20.00,US Dollar,Reinvestment,0",
    ]
    _write_raw(tmp_path, rows, "")

    tx = load_transactions(tmp_path, SPLIT)
    # Row 0: (10, SAME_ACC) -> (11, SAME_ACC): distinct accounts.
    assert tx.loc[0, "src"] != tx.loc[0, "dst"]
    # Row 1: 0010 and 10 both parse to bank 10, matching row 0's src.
    assert tx.loc[1, "src"] == tx.loc[1, "dst"] == tx.loc[0, "src"]
    assert set(tx["src"]).union(set(tx["dst"])) == {0, 1}


def test_load_transactions_rejects_malformed_timestamp(tmp_path):
    bad_row = "01/09/2022 00:10,010,A,012,B,10.0,US Dollar,10.0,US Dollar,ACH,0"
    _write_raw(tmp_path, [bad_row], "")
    with pytest.raises(ValueError):
        load_transactions(tmp_path, SPLIT)


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        (
            "2022/09/01 00:10,010,A,012,B,10.0,Martian Coin,10.0,US Dollar,ACH,0",
            "Unknown Receiving Currency",
        ),
        (
            "2022/09/01 00:10,010,A,012,B,10.0,US Dollar,10.0,Gold Bar,ACH,0",
            "Unknown Payment Currency",
        ),
        (
            "2022/09/01 00:10,010,A,012,B,10.0,US Dollar,10.0,US Dollar,Barter,0",
            "Unknown Payment Format",
        ),
    ],
)
def test_load_transactions_rejects_unknown_currency_or_format(tmp_path, bad_row, message):
    _write_raw(tmp_path, [bad_row], "")
    with pytest.raises(ValueError, match=message):
        load_transactions(tmp_path, SPLIT)


def test_patterns_all_eight_types_duplicates_none_and_dropped_day(tmp_path):
    # Create one transaction for each of the 8 pattern types, plus duplicates, plus NONE, plus day 12.
    pattern_rows = [
        f"2022/09/0{i + 1} 00:0{i},00{i},SRC{i},01{i},DST{i},{100 + i}.50,Euro,{100 + i}.50,Euro,ACH,1"
        for i in range(8)
    ]
    dup_row = "2022/09/02 05:00,021174,DUP_S,012,DUP_D,500.00,US Dollar,500.00,US Dollar,ACH,1"
    unmatched_launder = "2022/09/03 06:00,010,UNM_S,012,UNM_D,99.00,Euro,99.00,Euro,ACH,1"
    licit_row = "2022/09/01 00:00,010,LIC_S,012,LIC_D,12.00,Euro,12.00,Euro,Wire,0"
    dropped_day_launder = "2022/09/12 09:00,010,DROP_S,012,DROP_D,77.00,Euro,77.00,Euro,ACH,1"

    # CSV has 3 identical copies of dup_row; pattern file matches 2 of them (first FAN-OUT, second CYCLE).
    csv_rows = [
        *pattern_rows,
        dup_row,
        dup_row,
        dup_row,
        unmatched_launder,
        licit_row,
        dropped_day_launder,
    ]

    # Exercise different BEGIN/END formats (with/without colon, plain END, END with suffix).
    blocks = []
    for idx, (ptype, row) in enumerate(zip(ALL_EIGHT_PATTERNS, pattern_rows, strict=True)):
        if idx % 3 == 0:
            begin = f"BEGIN LAUNDERING ATTEMPT - {ptype}:  Max 4-degree {ptype}"
            end = f"END LAUNDERING ATTEMPT - {ptype}"
        elif idx % 3 == 1:
            begin = f"BEGIN LAUNDERING ATTEMPT - {ptype}"
            end = "END LAUNDERING ATTEMPT"
        else:
            begin = f"BEGIN LAUNDERING ATTEMPT - {ptype}: extra info"
            end = f"END LAUNDERING ATTEMPT - {ptype}: done"
        blocks.append(f"{begin}\n{row}\n{end}")

    blocks.append(f"BEGIN LAUNDERING ATTEMPT - FAN-OUT: dup 1\n{dup_row}\nEND LAUNDERING ATTEMPT - FAN-OUT")
    blocks.append(f"BEGIN LAUNDERING ATTEMPT - CYCLE: dup 2\n{dup_row}\nEND LAUNDERING ATTEMPT - CYCLE")
    blocks.append(
        f"BEGIN LAUNDERING ATTEMPT - RANDOM: dropped day\n{dropped_day_launder}\nEND LAUNDERING ATTEMPT - RANDOM"
    )

    _write_raw(tmp_path, csv_rows, "\n\n".join(blocks) + "\n")

    parsed = load_patterns(tmp_path)
    assert len(parsed) == 11

    tx = load_transactions(tmp_path, SPLIT)
    # 8 + 3 dup + 1 unmatched_launder + 1 licit = 13 kept rows (day 12 dropped).
    assert len(tx) == 13

    # Verify all 8 pattern types attached to their exact tx_id.
    by_tx_id = tx.set_index("tx_id")
    for idx, ptype in enumerate(ALL_EIGHT_PATTERNS):
        assert by_tx_id.loc[idx, "pattern"] == ptype

    # Duplicates matched sequentially by occurrence order (tx_id 8 -> FAN-OUT, 9 -> CYCLE, 10 -> NONE).
    assert by_tx_id.loc[8, "pattern"] == "FAN-OUT"
    assert by_tx_id.loc[9, "pattern"] == "CYCLE"
    assert by_tx_id.loc[10, "pattern"] == "NONE"

    # Unmatched laundering tx -> NONE; licit tx -> empty string.
    assert by_tx_id.loc[11, "pattern"] == "NONE"
    assert by_tx_id.loc[12, "pattern"] == ""

    # Each BEGIN block has its own number, so two attempts of the same type stay apart.
    expected = [str(number) for number in range(1, 11)] + ["NONE", "NONE", ""]
    assert by_tx_id["attempt"].sort_index().tolist() == expected


def test_patterns_match_bank_codes_across_leading_zero_variants(tmp_path):
    csv_rows = [
        "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1",
        "2022/09/01 00:07,010,A,012,C,20.00,Euro,20.00,Euro,ACH,1",
    ]
    patterns_text = (
        "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
        "2022/09/01 00:06,10,A,0012,B,10.00,Euro,10.00,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
        "BEGIN LAUNDERING ATTEMPT - STACK\n"
        "2022/09/01 00:07,0010,A,12,C,20.00,Euro,20.00,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - STACK\n"
    )
    _write_raw(tmp_path, csv_rows, patterns_text)
    tx = load_transactions(tmp_path, SPLIT)
    assert tx["pattern"].tolist() == ["CYCLE", "STACK"]


@pytest.mark.parametrize(
    ("csv_rows", "patterns_text", "message"),
    [
        # Pattern row missing from CSV
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1"],
            "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
            "2022/09/01 00:06,010,A,012,B,99.00,Euro,99.00,Euro,ACH,1\n"
            "END LAUNDERING ATTEMPT - CYCLE\n",
            "did not match",
        ),
        # Pattern row has label 0
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,0"],
            "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
            "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,0\n"
            "END LAUNDERING ATTEMPT - CYCLE\n",
            "label != 1",
        ),
        # Pattern row claims label 1, but CSV row has label 0
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,0"],
            "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
            "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1\n"
            "END LAUNDERING ATTEMPT - CYCLE\n",
            "did not match",
        ),
        # More duplicate pattern rows than CSV rows
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1"],
            "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
            "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1\n"
            "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1\n"
            "END LAUNDERING ATTEMPT - CYCLE\n",
            "did not match",
        ),
        # Unrecognized line in pattern file
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1"],
            "SOMETHING UNKNOWN\n",
            "unrecognized line",
        ),
        # Unclosed block in pattern file
        (
            ["2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1"],
            "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
            "2022/09/01 00:06,010,A,012,B,10.00,Euro,10.00,Euro,ACH,1\n",
            "unclosed pattern block",
        ),
    ],
)
def test_patterns_rejects_unmatched_or_malformed(tmp_path, csv_rows, patterns_text, message):
    _write_raw(tmp_path, csv_rows, patterns_text)
    with pytest.raises(ValueError, match=message):
        load_transactions(tmp_path, SPLIT)


def test_ibm_prepare_writes_contract_parquets_checks_expected_and_hides_test_labels(
    tmp_path, capsys
):
    ibm_prepare = _load_prepare_module()
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    rows = [
        "2022/09/01 08:00,010,A1,012,A2,100.00,US Dollar,100.00,US Dollar,ACH,1",
        "2022/09/02 09:00,012,A2,010,A1,200.00,US Dollar,200.00,US Dollar,Wire,0",
        "2022/09/07 10:00,010,A1,012,A2,150.00,Euro,150.00,Euro,ACH,1",
        "2022/09/09 11:00,010,A1,012,A2,300.00,US Dollar,300.00,US Dollar,ACH,1",
        "2022/09/11 12:00,010,A1,013,A3,50.00,US Dollar,50.00,US Dollar,Cash,0",
    ]
    patterns_text = (
        "BEGIN LAUNDERING ATTEMPT - STACK\n"
        f"{rows[3]}\n"
        "END LAUNDERING ATTEMPT - STACK\n"
    )
    _write_raw(raw_dir, rows, patterns_text)

    cfg = {
        "raw_dir": str(raw_dir),
        "processed_dir": str(processed_dir),
        "expected": {"transactions": 5, "accounts": 3, "kept": 4},
        "split": SPLIT,
        "window_days": 3,
    }
    cfg_path = tmp_path / "ibm.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ibm_prepare.prepare(config_path=cfg_path, root=tmp_path)
    output = capsys.readouterr().out

    # Test labels and test pattern name must not appear in printed output.
    assert "train=1 / 2" in output
    assert "val=1 / 1" in output
    assert "test" not in output.lower()
    assert "STACK" not in output

    tx_pq = pd.read_parquet(processed_dir / "transactions.parquet")
    feat_pq = pd.read_parquet(processed_dir / "features.parquet")

    assert tx_pq.columns.tolist() == TRANSACTION_COLUMNS
    assert tx_pq.index.tolist() == list(range(4))
    for col in ("tx_id", "time_step", "src", "dst", "label"):
        assert tx_pq[col].dtype == "int64"
    assert pd.api.types.is_datetime64_any_dtype(tx_pq["timestamp"])
    assert pd.api.types.is_string_dtype(tx_pq["split"])
    assert pd.api.types.is_string_dtype(tx_pq["pattern"])
    assert feat_pq.columns.tolist() == ["tx_id", "time_step", *TX_FEATURES, *GRAPH_FEATURES]
    assert feat_pq["tx_id"].dtype == "int64"
    assert feat_pq["time_step"].dtype == "int64"
    assert tx_pq["tx_id"].tolist() == feat_pq["tx_id"].tolist()
    assert tx_pq["time_step"].tolist() == feat_pq["time_step"].tolist()
    assert len(tx_pq) == 4
    assert all(feat_pq[c].dtype == "float32" for c in TX_FEATURES + GRAPH_FEATURES)
    assert not feat_pq.isna().any().any()

    # Verify Part A can filter out test rows on read using time_step.
    train_val_pq = pd.read_parquet(
        processed_dir / "features.parquet", filters=[("time_step", "<=", 8)]
    )
    assert train_val_pq["time_step"].tolist() == [1, 2, 7]

    # Mismatched expected count must fail and include actual count.
    cfg["expected"]["kept"] = 999
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 999, found 4"):
        ibm_prepare.prepare(config_path=cfg_path, root=tmp_path)

    # Unknown expected key (e.g. typo in config) must also fail loudly.
    cfg["expected"] = {"transactions": 5, "accounts": 3, "kept": 4, "typo_key": 1}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="typo_key: unknown expected count key"):
        ibm_prepare.prepare(config_path=cfg_path, root=tmp_path)
