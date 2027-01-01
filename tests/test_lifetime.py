import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from finguard.ibm import data as ibm_data
from finguard.replay.lifetime import lifetime_features, owner_features
from scripts import none_prepare, replay_prepare


def _reference(rows, accounts):
    lifetime, owners = [], []
    for row in rows.itertuples(index=False):
        prior = rows[rows.minute < row.minute]
        transfers = prior[prior.src != prior.dst]
        self_transfers = prior[prior.src == prior.dst]
        sent, received = transfers[transfers.src == row.src], transfers[transfers.dst == row.src]
        dst_sent = transfers[transfers.src == row.dst]
        dst_received = transfers[transfers.dst == row.dst]
        src_self = self_transfers[self_transfers.src == row.src]
        pair = sent[sent.dst == row.dst]
        same_amount = sent[sent.paid == row.paid]
        values = {
            "amount_rel": row.relative,
            "src_out_n": len(sent), "src_in_n": len(received),
            "dst_out_n": len(dst_sent), "dst_in_n": len(dst_received),
            "src_out_sum": sent.relative.sum(), "src_in_sum": received.relative.sum(),
            "dst_out_sum": dst_sent.relative.sum(), "dst_in_sum": dst_received.relative.sum(),
            "src_net": received.relative.sum() - sent.relative.sum(),
            "src_self_n": len(src_self), "src_self_sum": src_self.relative.sum(),
            "dst_self_n": (self_transfers.dst == row.dst).sum(),
            "pair_n": len(pair),
            "pair_same_n": ((pair.paid == row.paid) & (pair.format == row.format)).sum(),
            "src_same_n": len(same_amount),
            "src_out_ach_n": (sent.format == 0).sum(),
            "dst_in_ach_n": (dst_received.format == 0).sum(),
        }
        values.update(since_src_out=14400, since_src_in=14400, ratio_last_out=-1, ratio_last_in=-1)
        for direction, history in (("out", sent), ("in", received)):
            if len(history):
                last = history.sort_values(["minute", "tx_id"]).iloc[-1]
                values[f"since_src_{direction}"] = row.minute - last.minute
                if last.relative != 0:
                    values[f"ratio_last_{direction}"] = row.relative / last.relative
        lifetime.append(values)

        from_owner, from_kind = accounts[row.src]
        to_owner, to_kind = accounts[row.dst]
        seen = set(prior.src) | set(prior.dst)
        owners.append({
            "from_kind": from_kind,
            "to_kind": to_kind,
            "from_owner_accounts": sum(accounts[i, 0] == from_owner for i in seen),
            "to_owner_accounts": sum(accounts[i, 0] == to_owner for i in seen),
            "same_owner": from_owner == to_owner,
            "owner_out_n": (accounts[transfers.src, 0] == from_owner).sum(),
            "owner_in_n": (accounts[transfers.dst, 0] == from_owner).sum(),
        })
    return pd.DataFrame(lifetime, dtype="float32"), pd.DataFrame(owners, dtype="float32")


def _blocks(rows, accounts):
    life = lifetime_features(rows.minute, rows.tx_id, rows.src, rows.dst, rows.paid,
                             rows.relative, rows.format)
    owner = owner_features(rows.minute, rows.src, rows.dst, accounts[:, 0], accounts[:, 1])
    return tuple(block.set_axis(rows.tx_id) for block in (life, owner))


@pytest.fixture
def history():
    rng = np.random.default_rng(42)
    n = 150
    amounts = rng.choice([0.0, 2.0, 2.25, 10.0], n)
    rows = pd.DataFrame({
        "minute": rng.integers(0, 10, n) * 2000,
        "tx_id": rng.permutation(n),
        "src": rng.integers(0, 6, n),
        "dst": rng.integers(0, 6, n),
        "paid": amounts,
        "relative": amounts / rng.choice([1.0, 2.0, 3.0], n),
        "format": rng.integers(0, 3, n),
    })
    # Owners can have multiple accounts, including one that is opened later.
    accounts = np.array([[71, 0], [22, 1], [91, 2], [22, 1], [51, 4], [71, 0], [71, 0]])
    return rows, accounts


def test_all_features_match_a_loop_and_preserve_order(history):
    rows, accounts = history
    for actual, expected in zip(_blocks(rows, accounts), _reference(rows, accounts), strict=True):
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_exact=False)
    for actual, reverse in zip(_blocks(rows, accounts), _blocks(rows[::-1], accounts), strict=True):
        pd.testing.assert_frame_equal(actual.sort_index(), reverse.sort_index(), check_exact=True)


def test_same_minute_and_future_are_invisible_with_fixed_amount_fit(history):
    rows, accounts = history
    target = rows[rows.src == 0].loc[lambda source: source.minute > 0].iloc[0]
    earlier = rows[rows.minute < target.minute]
    future = rows[(rows.minute >= target.minute) & (rows.tx_id != target.tx_id)]
    changed = future.assign(src=6, dst=6, paid=3.0, relative=1.0, format=0)
    removed = pd.concat([earlier, target.to_frame().T.astype(rows.dtypes)])
    added = pd.concat([rows, changed.iloc[:5].assign(tx_id=np.arange(200, 205))])
    replaced = pd.concat([removed, changed])
    for variant in (removed, added, replaced):
        for original, altered in zip(_blocks(rows, accounts), _blocks(variant, accounts), strict=True):
            pd.testing.assert_series_equal(original.loc[target.tx_id], altered.loc[target.tx_id],
                                           check_exact=True)


def test_packed_integer_keys_refuse_to_overflow():
    minute = np.array([0, np.iinfo(np.int64).max // 2 + 1], dtype=np.int64)
    with pytest.raises(OverflowError, match="int64"):
        lifetime_features(minute, [0, 1], [2, 0], [0, 2], [1., 1.], [1., 1.], [0, 0])
    with pytest.raises(OverflowError, match="int64"):
        owner_features(minute, [2, 0], [0, 2], [11, 12, 13], [0, 0, 0])
    with pytest.raises(OverflowError, match="Minute range"):
        lifetime_features([-1, np.iinfo(np.int64).max], [0, 1], [0, 0], [0, 0], [1., 1.], [1., 1.], [0, 0])


@pytest.fixture
def prepared_replay(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    header = ("Timestamp,From Bank,Account,To Bank,Account.1,Amount Received,"
              "Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering")
    rows = [
        "2022/09/06 09:00,2,0001,1,0001,22,Yen,22,Yen,ACH,0",
        "2022/09/01 09:00,1,0001,1,B,4,US Dollar,4,US Dollar,ACH,0",
        "2022/09/02 09:00,1,0001,1,B,8,US Dollar,8,US Dollar,Wire,0",
        "2022/09/03 09:00,1,B,1,0001,10,Euro,10,Euro,Wire,0",
        "2022/09/06 09:30,1,0001,1,B,99,Euro,12,US Dollar,ACH,0",
    ]
    (raw / "HI-Small_Trans.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    (raw / "HI-Small_Patterns.txt").write_text("", encoding="utf-8")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "ibm.yaml").write_text(
        yaml.safe_dump({"raw_dir": "raw", "window_days": 3}), encoding="utf-8",
    )
    (configs / "research.yaml").write_text(yaml.safe_dump({
        "folds": {"score_days": [6, 7, 8, 9, 10]},
        "replay": {
            "amount_fit": [1, 4], "windows": {"1h": 60, "24h": 1440, "72h": 4320},
            "processed_dir": "processed",
        },
    }), encoding="utf-8")
    replay_prepare.prepare(tmp_path)
    return tmp_path


_ACCOUNTS_CSV = (
    "Bank Name,Bank ID,Account Number,Entity ID,Entity Name\n"
    "One,001,0001,80062E240,Corporation #77\n"
    "One,001,B,8006AD5D0,Sole Proprietorship #88\n"
    "One,1,0001,800737690,Individual #99\n"
    "Two,002,0001,80062E240,Corporation #77\n"
    "Two,2,FUTURE,80062E240,Corporation #77\n"
    "Two,2,UNUSED,80062E250,Trust #5\n"
)


def test_prepare_downloads_accounts_only_and_writes_contract(prepared_replay, monkeypatch, capsys):
    from io import BytesIO

    requested = []

    def fake_urlopen(url, **kwargs):
        requested.append(url.rsplit("/", 1)[-1])
        return BytesIO(_ACCOUNTS_CSV.encode("utf-8"))

    monkeypatch.setattr(ibm_data, "urlopen", fake_urlopen)
    none_prepare.prepare(prepared_replay)
    assert requested == ["HI-Small_accounts.csv"]
    output = prepared_replay / "processed"
    keys = pq.read_table(output / "transactions.parquet", columns=["tx_id", "time_step"])
    assert keys["tx_id"].to_pylist() == [1, 2, 3, 0, 4]
    extra = pq.read_table(output / "extra.parquet")
    assert extra.schema == pa.schema([
        ("tx_id", pa.int64()), ("time_step", pa.int64()), ("amount_paid", pa.float64()),
        ("payment_format", pa.string()), ("from_kind", pa.string()), ("to_kind", pa.string()),
        ("from_owner", pa.int64()), ("to_owner", pa.int64()),
    ])
    assert extra["from_owner"].to_pylist() == [0, 0, 1, 0, 0]
    assert extra["to_kind"].to_pylist() == [
        "Sole Proprietorship", "Sole Proprietorship", "Corporation",
        "Corporation", "Sole Proprietorship",
    ]
    life = pq.read_table(output / "lifetime.parquet")
    owner = pq.read_table(output / "owner.parquet")
    for table in (extra, life, owner):
        assert table.select(keys.column_names).equals(keys)
    for table in (life, owner):
        assert all(field.type == pa.float32() for field in list(table.schema)[2:])

    assert life["amount_rel"].to_pylist() == pytest.approx([4 / 6, 8 / 6, 1, 22 / 8, 2])
    # The last row pays 30 minutes after the same account received. Each column depends on another input.
    assert life["since_src_in"].to_pylist()[-1] == 30
    assert life["src_out_ach_n"].to_pylist() == [0, 1, 0, 0, 1]
    assert life["pair_n"].to_pylist() == [0, 1, 0, 0, 2]
    assert owner["from_owner_accounts"].to_pylist() == [0, 1, 1, 1, 2]
    assert owner["same_owner"].to_pylist() == [0, 0, 0, 1, 0]
    assert owner["to_kind"].to_pylist() == [5, 5, 0, 0, 5]
    assert "Peak memory:" in capsys.readouterr().out


@pytest.mark.parametrize(("accounts", "error"), [
    (_ACCOUNTS_CSV.replace("Two,002,0001,80062E240,Corporation #77\n", ""), "Missing owner"),
    (_ACCOUNTS_CSV.replace("Sole Proprietorship", "Unknown"), "Unknown owner kind"),
    (_ACCOUNTS_CSV.replace(",B,8006AD5D0,", ",B,,"), "Missing owner"),
])
def test_prepare_rejects_invalid_registry(prepared_replay, accounts, error):
    (prepared_replay / "raw/HI-Small_accounts.csv").write_text(accounts, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        none_prepare.prepare(prepared_replay)
    assert not (prepared_replay / "processed/extra.parquet").exists()


def test_prepare_rejects_misaligned_replay(prepared_replay):
    (prepared_replay / "raw/HI-Small_accounts.csv").write_text(_ACCOUNTS_CSV, encoding="utf-8")
    path = prepared_replay / "processed/transactions.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="different rows"):
        none_prepare.prepare(prepared_replay)
    assert not (prepared_replay / "processed/extra.parquet").exists()

def test_invalid_amount_median_leaves_prepared_files_in_place(prepared_replay):
    raw = prepared_replay / "raw"
    (raw / "HI-Small_accounts.csv").write_text(_ACCOUNTS_CSV, encoding="utf-8")
    none_prepare.prepare(prepared_replay)
    outputs = {
        path: path.read_bytes() for path in (prepared_replay / "processed").glob("*.parquet")
    }

    path = raw / "HI-Small_Trans.csv"
    text = path.read_text(encoding="utf-8")
    text = text.replace(",B,4,US Dollar,4,", ",B,0,US Dollar,0,")
    text = text.replace(",B,8,US Dollar,8,", ",B,0,US Dollar,0,")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="amount_fit medians"):
        none_prepare.prepare(prepared_replay)
    assert all(path.read_bytes() == contents for path, contents in outputs.items())
