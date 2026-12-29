import pandas as pd
import pytest


@pytest.fixture
def raw_dir(tmp_path):
    features = [
        [tx_id, step, *([float(tx_id)] * 165)]
        for tx_id, step in [(40, 2), (10, 1), (20, 1), (30, 2)]
    ]
    pd.DataFrame(features).to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)
    (tmp_path / "elliptic_txs_classes.csv").write_text(
        "txId,class\n10,1\n20,2\n30,1\n40,unknown\n", encoding="utf-8"
    )
    (tmp_path / "elliptic_txs_edgelist.csv").write_text(
        "txId1,txId2\n10,20\n40,30\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def ranges():
    return {"train": [1, 29], "val": [30, 34], "test": [35, 49]}
