from pathlib import Path

import pandas as pd

from finguard.data.loader import AGGREGATED, LOCAL
from finguard.data.split import assign_split


def feature_columns(feature_set: str, with_time_step: bool = False) -> list[str]:
    columns = {"local": LOCAL, "all": LOCAL + AGGREGATED}
    if feature_set not in columns:
        raise ValueError(f"Unknown feature set: {feature_set}")
    metadata = ["time_step"] if with_time_step else []
    return metadata + columns[feature_set]


def load_processed(processed_dir: Path, ranges: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_parquet(processed_dir / "nodes.parquet")
    edges = pd.read_parquet(processed_dir / "edges.parquet")
    nodes["split"] = assign_split(nodes["time_step"], ranges)
    return nodes, edges


def labelled(nodes: pd.DataFrame, split: str, columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    selected = nodes["split"].eq(split) & nodes["label"].isin([0, 1])
    return nodes.loc[selected, columns], nodes.loc[selected, "label"]
