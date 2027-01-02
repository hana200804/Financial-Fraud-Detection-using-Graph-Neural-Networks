"""Train the model behind POST /v2/transactions and prepare the last scored day for a replay."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from finguard.api.live import MINUTES_PER_DAY, LiveStore
from finguard.ibm.data import load_transactions
from finguard.ibm.features import fit_amounts
from finguard.models import baselines

ROOT = Path(__file__).resolve().parents[1]
VIEW, SEED = "minute", 42


def set_aside(database: Path) -> None:
    """A new model needs a new history, but the old one holds the investigators' decisions."""
    if database.exists():
        used = datetime.fromtimestamp(database.stat().st_mtime)
        backup = database.rename(database.with_name(f"{database.stem}-{used:%Y%m%d-%H%M%S}.sqlite"))
        print(f"Kept the old transactions and decisions in {backup}")


def main(root: Path = ROOT) -> None:
    ibm = yaml.safe_load((root / "configs/ibm.yaml").read_text(encoding="utf-8"))
    research = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    data = root / research["replay"]["processed_dir"]
    day = max(research["folds"]["score_days"])

    tx = pd.read_parquet(data / "transactions.parquet", columns=["tx_id", "time_step", "minute", "label"])
    features = pd.concat(
        [pd.read_parquet(data / f"{name}.parquet").drop(columns=["tx_id", "time_step"]) for name in ("tx", VIEW)],
        axis=1,
    )
    # Same fold as scripts/research_train.py: train to day - 2, stop early on day - 1.
    known = tx["time_step"].lt(day)
    nodes = features.loc[known].assign(
        label=tx.loc[known, "label"], split=np.where(tx.loc[known, "time_step"].eq(day - 1), "val", "train")
    )
    artifact = baselines.train(nodes, "xgboost", features.columns.tolist(), ibm["params"]["xgboost"], SEED)
    del nodes

    first, last = research["replay"]["amount_fit"]
    raw = load_transactions(root / ibm["raw_dir"], {"train": [first, last], "score": [last + 1, day]})
    if not np.array_equal(raw["tx_id"], tx["tx_id"]):
        raise ValueError("Raw transactions and replay features have different rows")
    output = root / "data/live"
    output.mkdir(parents=True, exist_ok=True)
    set_aside(output / "events.sqlite")
    baselines.save_model(artifact, output / "model.joblib")
    windows = research["replay"]["windows"]
    metadata = {"model": f"{VIEW} seed {SEED}", "windows": windows, "amounts": fit_amounts(raw)}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    raw = raw.assign(minute=tx["minute"].to_numpy(), amount_z=features["amount_z"].to_numpy(dtype="float64"))
    start = (day - 1) * MINUTES_PER_DAY
    past = raw.loc[raw["minute"].between(start - max(windows.values()), start - 1)]
    # Account numbers stand in for (bank, account), which is what they were made from.
    LiveStore(output).add_history(past.assign(
        src=past["from_bank"].astype(str) + ":" + past["src"].astype(str),
        dst=past["to_bank"].astype(str) + ":" + past["dst"].astype(str),
    ))
    today = raw["minute"].ge(start).to_numpy()
    scores = artifact["model"].predict_proba(features.loc[today])[:, 1]
    raw.loc[today].assign(batch_score=scores).to_parquet(output / "replay_day.parquet", index=False)
    print(f"Day {day}: {today.sum():,} transactions to replay, {len(past):,} of history")


if __name__ == "__main__":
    main()
