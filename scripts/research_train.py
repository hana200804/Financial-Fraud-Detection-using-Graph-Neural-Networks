"""Train one XGBoost per view, scored day, and seed, and save the score of every transaction."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from finguard.ibm.columns import FORMAT_FEATURES
from finguard.models import baselines

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
VIEWS = {
    "tx": {},
    "minute": {"history": "minute"},
    "day_end": {"history": "day_end"},
    # Does the result rest on the payment format, which the simulator ties to laundering?
    "minute_noformat": {"history": "minute", "drop": FORMAT_FEATURES},
    # Learns only laundering outside every described attempt. Rows of attempts are left out.
    "none": {"history": "minute", "only_none": True},
}


def read_block(directory: Path, name: str, keys: pd.DataFrame) -> pd.DataFrame:
    block = pd.read_parquet(directory / f"{name}.parquet")
    if not block[KEYS].equals(keys):
        raise ValueError(f"{name}.parquet and transactions.parquet have different rows")
    return block.drop(columns=KEYS)


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train the research views on IBM AML HI-Small.")
    parser.add_argument("--views", nargs="+", choices=VIEWS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED")
    args = parser.parse_args(argv)

    configs = root / "configs"
    research = yaml.safe_load((configs / "research.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((configs / "ibm.yaml").read_text(encoding="utf-8"))["params"]["xgboost"]
    seeds = args.seeds or evaluation["seeds"]
    score_days = research["folds"]["score_days"]

    import torch

    if torch.cuda.is_available():
        params = {**params, "device": "cuda"}

    data = root / research["replay"]["processed_dir"]
    tx = pd.read_parquet(data / "transactions.parquet", columns=[*KEYS, "label", "attempt"])
    outside_attempts = tx["attempt"].isin(["", "NONE"]).to_numpy()
    day = tx["time_step"].to_numpy()
    base = read_block(data, "tx", tx[KEYS])
    destination = root / "data/predictions/research"
    destination.mkdir(parents=True, exist_ok=True)

    for view in args.views:
        options = VIEWS[view]
        features = base
        if "history" in options:
            features = pd.concat([base, read_block(data, options["history"], tx[KEYS])], axis=1)
        features = features.drop(columns=options.get("drop", []))
        columns = features.columns.tolist()
        scored = []
        for score_day in score_days:
            # Nothing from the scored day or later reaches training, early stopping, or the threshold.
            known = day < score_day
            if options.get("only_none"):
                known &= outside_attempts
            training = features.loc[known].assign(
                label=tx.loc[known, "label"],
                split=np.where(day[known] == score_day - 1, "val", "train"),
            )
            target = day == score_day
            scores = tx.loc[target, KEYS].copy()
            for seed in seeds:
                started = perf_counter()
                model = baselines.train(training, "xgboost", columns, params, seed)["model"]
                scores[f"seed_{seed}"] = model.predict_proba(features.loc[target])[:, 1]
                print(
                    f"{view} day={score_day} seed={seed} trees={model.best_iteration + 1} "
                    f"time={perf_counter() - started:.1f}s",
                    flush=True,
                )
            scored.append(scores)
            del training
        with TemporaryDirectory(dir=destination) as staging:
            path = Path(staging) / f"{view}.parquet"
            pd.concat(scored).to_parquet(path, index=False)
            path.replace(destination / path.name)


if __name__ == "__main__":
    main()
