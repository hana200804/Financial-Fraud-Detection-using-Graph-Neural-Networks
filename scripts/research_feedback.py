"""Retrain day after day when only reviewed transactions ever get a true label."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.queue import review_rank
from finguard.models import baselines

if __package__:
    from .research_train import KEYS, read_block, write_scores, xgboost_params
else:
    from research_train import KEYS, read_block, write_scores, xgboost_params

ROOT = Path(__file__).resolve().parents[1]
MODES = ("frozen", "full", "reviewed", "reviewed_random")


def add_random_reviews(tx_id, score, budget: int, random_reviews: int, rng) -> np.ndarray:
    """Give the last places of the daily budget to random transactions. Returns new scores."""
    rank = review_rank(np.zeros(len(tx_id)), tx_id, score)
    rest = np.flatnonzero(rank > budget - random_reviews)
    picked = rng.choice(rest, size=min(random_reviews, len(rest)), replace=False)
    order = rank.astype("float64")
    order[picked] = budget - random_reviews + 0.5  # Ahead of every other transaction left over
    return -order


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train with the labels that reviews reveal.")
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    args = parser.parse_args(argv)

    configs = root / "configs"
    research = yaml.safe_load((configs / "research.yaml").read_text(encoding="utf-8"))
    seeds = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))["seeds"]
    params = xgboost_params(configs)
    feedback, budget = research["feedback"], research["queue"]["primary_k"]
    last_history = feedback["history_days"][1]
    score_days = research["folds"]["score_days"]

    data = root / research["replay"]["processed_dir"]
    tx = pd.read_parquet(data / "transactions.parquet", columns=[*KEYS, "label"])
    features = pd.concat([read_block(data, name, tx[KEYS]) for name in ("tx", "minute")], axis=1)
    columns = features.columns.tolist()
    day, truth, tx_id = (tx[name].to_numpy() for name in ("time_step", "label", "tx_id"))

    for mode in args.modes:
        scores = tx.loc[tx["time_step"].isin(score_days), KEYS].copy()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            # After the labelled past, a transaction counts as licit until a review says otherwise.
            labels = np.where(day <= last_history, truth, 0)
            model, column = None, []
            for today in [feedback["first_queue_day"], *score_days]:
                if model is None or mode != "frozen":
                    started = perf_counter()
                    known = day < today
                    training = features.loc[known].assign(
                        label=labels[known], split=np.where(day[known] == last_history, "val", "train")
                    )
                    model = baselines.train(training, "xgboost", columns, params, seed)["model"]
                    del training
                    print(
                        f"{mode} day={today} seed={seed} trees={model.best_iteration + 1} "
                        f"time={perf_counter() - started:.1f}s",
                        flush=True,
                    )
                rows = np.flatnonzero(day == today)
                score = model.predict_proba(features.iloc[rows])[:, 1]
                if mode == "reviewed_random":
                    score = add_random_reviews(tx_id[rows], score, budget, feedback["random_reviews"], rng)
                if mode == "full":
                    labels[rows] = truth[rows]
                elif mode != "frozen":
                    opened = rows[review_rank(np.zeros(len(rows)), tx_id[rows], score) <= budget]
                    labels[opened] = truth[opened]
                if today in score_days:
                    column.append(score)
            scores[f"seed_{seed}"] = np.concatenate(column)
        write_scores(root, mode, scores)


if __name__ == "__main__":
    main()
