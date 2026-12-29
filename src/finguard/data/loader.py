from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

LOCAL = [f"local_{i}" for i in range(1, 94)]
AGGREGATED = [f"agg_{i}" for i in range(1, 73)]

_BASE_URL = "https://data.pyg.org/datasets/elliptic"
_FEATURES = "elliptic_txs_features.csv"
_CLASSES = "elliptic_txs_classes.csv"
_EDGES = "elliptic_txs_edgelist.csv"
_LABELS = {"1": 1, "2": 0, "unknown": -1}


def download(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in (_FEATURES, _CLASSES, _EDGES):
        destination = raw_dir / name
        if destination.is_file():
            continue

        # Keep interrupted downloads and extractions out of the final CSV path.
        with TemporaryDirectory(dir=raw_dir) as temporary:
            archive = Path(temporary) / f"{name}.zip"
            extracted = Path(temporary) / name
            with (
                urlopen(f"{_BASE_URL}/{archive.name}", timeout=60) as response,
                archive.open("wb") as target,
            ):
                copyfileobj(response, target)
            with (
                ZipFile(archive) as zipped,
                zipped.open(name) as source,
                extracted.open("wb") as target,
            ):
                copyfileobj(source, target)
            extracted.replace(destination)


def load_nodes(raw_dir: Path) -> pd.DataFrame:
    columns = ["tx_id", "time_step", *LOCAL, *AGGREGATED]
    dtypes = {0: "int64", 1: "int64", **dict.fromkeys(range(2, len(columns)), "float32")}
    nodes = pd.read_csv(raw_dir / _FEATURES, header=None, dtype=dtypes)
    if nodes.shape[1] != len(columns):
        raise ValueError(f"{_FEATURES} must have 167 columns, found {nodes.shape[1]}")
    nodes.columns = columns

    classes = pd.read_csv(raw_dir / _CLASSES, dtype={"txId": "int64", "class": "string"})
    unexpected = classes.loc[~classes["class"].isin(_LABELS), "class"]
    if not unexpected.empty:
        raise ValueError(f"Unexpected class values: {unexpected.unique().tolist()}")
    labels = nodes["tx_id"].map(classes.set_index("txId")["class"].map(_LABELS))
    if labels.isna().any():
        raise ValueError(f"Missing class for {labels.isna().sum()} transactions")
    labels = labels.astype("int64").rename("label").copy()
    return pd.concat([nodes, labels], axis=1)


def load_edges(raw_dir: Path) -> pd.DataFrame:
    columns = {"txId1": "src", "txId2": "dst"}
    edges = pd.read_csv(raw_dir / _EDGES, dtype=dict.fromkeys(columns, "int64"))
    return edges[list(columns)].rename(columns=columns)
