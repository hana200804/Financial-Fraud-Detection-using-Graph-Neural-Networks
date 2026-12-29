from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from finguard.data import loader
from finguard.data.loader import download, load_edges, load_nodes
from finguard.data.validation import validate


def test_load_nodes_and_edges(raw_dir):
    nodes, edges = load_nodes(raw_dir), load_edges(raw_dir)
    local = [f"local_{i}" for i in range(1, 94)]
    aggregated = [f"agg_{i}" for i in range(1, 73)]

    assert nodes.columns.tolist() == ["tx_id", "time_step", *local, *aggregated, "label"]
    assert nodes.dtypes.astype(str).tolist() == ["int64"] * 2 + ["float32"] * 165 + ["int64"]
    assert nodes["tx_id"].tolist() == [40, 10, 20, 30]
    assert nodes["label"].tolist() == [-1, 1, 0, 1]
    assert nodes.loc[0, "local_1"] == nodes.loc[0, "agg_72"] == 40.0
    pd.testing.assert_frame_equal(edges, pd.DataFrame({"src": [10, 40], "dst": [20, 30]}))
    validate(
        nodes,
        edges,
        {"nodes": 4, "edges": 2, "time_steps": 2, "illicit": 2, "licit": 1, "unknown": 1},
    )


@pytest.mark.parametrize("width", [166, 168])
def test_load_nodes_checks_feature_width(raw_dir, width):
    (raw_dir / "elliptic_txs_features.csv").write_text(
        ",".join(["1"] * width) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="167 columns"):
        load_nodes(raw_dir)


@pytest.mark.parametrize(
    ("classes", "message"),
    [
        ("10,other\n20,2\n30,1\n40,unknown\n", "Unexpected class"),
        ("10,1\n20,2\n40,unknown\n", "Missing class"),
    ],
)
def test_load_nodes_rejects_invalid_labels(raw_dir, classes, message):
    (raw_dir / "elliptic_txs_classes.csv").write_text("txId,class\n" + classes, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_nodes(raw_dir)


@pytest.mark.parametrize(
    ("table", "row", "column", "value", "message"),
    [
        ("nodes", 0, "tx_id", 10, "Duplicate tx_id"),
        ("nodes", 0, "local_1", np.nan, "Non-finite features"),
        ("nodes", 0, "agg_72", np.inf, "Non-finite features"),
        ("nodes", 0, "label", 2, "Invalid labels"),
        ("nodes", [0, 3], "time_step", 3, "Time steps must be consecutive"),
        ("edges", 0, "src", 99, "unknown tx_id"),
        ("edges", 0, "dst", 99, "unknown tx_id"),
        ("edges", 1, ["src", "dst"], [10, 20], "Duplicate edges"),
        ("edges", 0, "dst", 10, "Self-loops"),
        ("edges", 0, "dst", 40, "different time steps"),
    ],
)
def test_validate_rejects_each_integrity_error(raw_dir, table, row, column, value, message):
    nodes, edges = load_nodes(raw_dir), load_edges(raw_dir)
    tables = {"nodes": nodes, "edges": edges}
    tables[table].loc[row, column] = value

    with pytest.raises(ValueError, match=message):
        validate(nodes, edges)


def test_validate_collects_integrity_and_count_errors(raw_dir):
    nodes, edges = load_nodes(raw_dir), load_edges(raw_dir)
    nodes.loc[0, "local_1"] = np.nan
    edges.loc[0, "dst"] = 10
    expected = dict.fromkeys(["nodes", "edges", "time_steps", "illicit", "licit", "unknown"], 99)

    with pytest.raises(ValueError) as error:
        validate(nodes, edges, expected)

    for message in ["Non-finite features", "Self-loops", *(f"{key}: expected" for key in expected)]:
        assert message in str(error.value)


def test_download_extracts_expected_csvs_and_skips_existing(tmp_path, monkeypatch):
    names = ["elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv"]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / names[0]).write_bytes(b"existing")
    requested = []

    def open_archive(url, **kwargs):
        name = Path(url).stem
        requested.append(name)
        archive = BytesIO()
        with ZipFile(archive, "w") as zipped:
            zipped.writestr(name, name.encode())
        archive.seek(0)
        return archive

    monkeypatch.setattr(loader, "urlopen", open_archive)
    download(raw)

    assert requested == names[1:]
    assert (raw / names[0]).read_bytes() == b"existing"
    for name in names[1:]:
        assert (raw / name).read_bytes() == name.encode()


def test_download_does_not_publish_an_interrupted_csv(tmp_path, monkeypatch):
    class InterruptedResponse(BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("connection lost")
            return super().read(1)

    monkeypatch.setattr(loader, "urlopen", lambda *args, **kwargs: InterruptedResponse(b"zip"))
    raw = tmp_path / "raw"
    with pytest.raises(OSError, match="connection lost"):
        download(raw)
    assert list(raw.iterdir()) == []
