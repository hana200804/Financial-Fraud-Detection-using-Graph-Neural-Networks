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
    "minute_life": {"history": "minute", "additional_blocks": ("lifetime",)},
    "minute_owner": {"history": "minute", "additional_blocks": ("owner",)},
    "minute_both": {"history": "minute", "additional_blocks": ("lifetime", "owner")},
    "none_life": {"history": "minute", "additional_blocks": ("lifetime",), "only_none": True},
    "none_owner": {"history": "minute", "additional_blocks": ("owner",), "only_none": True},
    "none_both": {"history": "minute", "additional_blocks": ("lifetime", "owner"), "only_none": True},
    # Labels of a day become known this many days late.
    "delay_1": {"history": "minute", "delay": 1},
    "delay_3": {"history": "minute", "delay": 3},
}


def read_block(directory: Path, name: str, keys: pd.DataFrame) -> pd.DataFrame:
    block = pd.read_parquet(directory / f"{name}.parquet")
    if not block[KEYS].equals(keys):
        raise ValueError(f"{name}.parquet and transactions.parquet have different rows")
    return block.drop(columns=KEYS)


def xgboost_params(configs: Path) -> dict:
    import torch

    params = yaml.safe_load((configs / "ibm.yaml").read_text(encoding="utf-8"))["params"]["xgboost"]
    return {**params, "device": "cuda"} if torch.cuda.is_available() else params


def train_seeds(features, label, train, val, target, params: dict, seeds: list[int]):
    """Yield (seed, scores, trees). The models equal baselines.train, but all seeds share one copy of the data."""
    import xgboost as xgb

    train_data = xgb.QuantileDMatrix(features.loc[train], label[train])
    val_data = xgb.QuantileDMatrix(features.loc[val], label[val], ref=train_data)
    target_data = xgb.DMatrix(features.loc[target])
    for seed in seeds:
        model = baselines.build_model("xgboost", params, seed)
        booster = xgb.train(
            model.get_xgb_params(), train_data, model.get_num_boosting_rounds(), evals=[(val_data, "val")],
            early_stopping_rounds=model.early_stopping_rounds, verbose_eval=False,
        )
        trees = booster.best_iteration + 1
        yield seed, booster.predict(target_data, iteration_range=(0, trees)), trees


def write_scores(root: Path, run: str, scores: pd.DataFrame) -> None:
    destination = root / "data/predictions/research"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging:
        path = Path(staging) / f"{run}.parquet"
        scores.to_parquet(path, index=False)
        path.replace(destination / path.name)


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train the research views on IBM AML HI-Small.")
    parser.add_argument("--views", nargs="+", choices=VIEWS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED")
    args = parser.parse_args(argv)

    configs = root / "configs"
    research = yaml.safe_load((configs / "research.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    params = xgboost_params(configs)
    seeds = args.seeds or evaluation["seeds"]
    score_days = research["folds"]["score_days"]

    data = root / research["replay"]["processed_dir"]
    tx = pd.read_parquet(data / "transactions.parquet", columns=[*KEYS, "label", "attempt"])
    outside_attempts = tx["attempt"].isin(["", "NONE"]).to_numpy()
    day = tx["time_step"].to_numpy()

    for view in args.views:
        options = VIEWS[view]
        names = ["tx", *([options["history"]] if "history" in options else []), *options.get("additional_blocks", ())]
        features = pd.concat([read_block(data, name, tx[KEYS]) for name in names], axis=1)
        features = features.drop(columns=options.get("drop", []))
        scored = []
        for score_day in score_days:
            # Nothing from the scored day or later reaches training, early stopping, or the threshold.
            last_known = score_day - 1 - options.get("delay", 0)
            known = day <= last_known
            if options.get("only_none"):
                known &= outside_attempts
            target = day == score_day
            scores = tx.loc[target, KEYS].copy()
            started = perf_counter()
            for seed, score, trees in train_seeds(
                features, tx["label"], known & (day < last_known), known & (day == last_known), target, params, seeds,
            ):
                scores[f"seed_{seed}"] = score
                print(f"{view} day={score_day} seed={seed} trees={trees} time={perf_counter() - started:.1f}s", flush=True)
                started = perf_counter()
            scored.append(scores)
        write_scores(root, view, pd.concat(scored))
        del features


if __name__ == "__main__":
    main()
