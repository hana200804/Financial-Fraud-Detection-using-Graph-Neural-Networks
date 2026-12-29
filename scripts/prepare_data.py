from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from finguard.data.loader import download, load_edges, load_nodes
from finguard.data.split import assign_split
from finguard.data.validation import validate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
    ranges = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))["split"]
    raw_dir = ROOT / config["raw_dir"]
    processed_dir = ROOT / config["processed_dir"]

    download(raw_dir)
    nodes, edges = load_nodes(raw_dir), load_edges(raw_dir)
    validate(nodes, edges, config["expected"])
    split = assign_split(nodes["time_step"], ranges)

    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as temporary:
        staging = Path(temporary)
        nodes.to_parquet(staging / "nodes.parquet", index=False)
        edges.to_parquet(staging / "edges.parquet", index=False)
        for path in staging.iterdir():
            path.replace(processed_dir / path.name)

    counts = pd.crosstab(split, nodes["label"]).reindex(
        index=list(ranges), columns=[1, 0, -1], fill_value=0
    )
    counts.columns = ["illicit", "licit", "unknown"]
    counts.index.name = "split"
    print(f"Validated {len(nodes):,} nodes and {len(edges):,} edges")
    print(counts.to_string())


if __name__ == "__main__":
    main()
