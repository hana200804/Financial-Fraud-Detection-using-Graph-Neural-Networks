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
    base = read_block(data, "tx", tx[KEYS])

    for view in args.views:
        options = VIEWS[view]
        blocks = [base]
        if "history" in options:
            blocks.append(read_block(data, options["history"], tx[KEYS]))
        for name in options.get("additional_blocks", ()):
            blocks.append(read_block(data, name, tx[KEYS]))
        features = pd.concat(blocks, axis=1) if len(blocks) > 1 else base
        del blocks
        if "drop" in options:
            features = features.drop(columns=options["drop"])
        columns = features.columns.tolist()
        scored = []
        for score_day in score_days:
            # Nothing from the scored day or later reaches training, early stopping, or the threshold.
            last_known = score_day - 1 - options.get("delay", 0)
            known = day <= last_known
            if options.get("only_none"):
                known &= outside_attempts
            training = features.loc[known].assign(
                label=tx.loc[known, "label"],
                split=np.where(day[known] == last_known, "val", "train"),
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
        write_scores(root, view, pd.concat(scored))
        del features


if __name__ == "__main__":
    main()
