"""Count again without attempts that were already visible in earlier labels. Exploratory, after R6.

The main metric counts every attempt with a transaction on the scored days, also when it began
earlier and the labels of those days were already used for training. Two stricter counts:
started_later keeps attempts that begin on the first scored day or after it, and first_day also
asks that the attempt is opened on the very day it begins, before any of its labels is known.
"""

from pathlib import Path

import pandas as pd
import yaml

from finguard.evaluation.attempts import attempt_hits, compare_queues
from finguard.evaluation.queue import review_rank

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
PAIRS = [
    ("minute", "tx"), ("minute", "day_end"), ("gnn", "minute"), ("blend", "minute"),
    ("full", "frozen"), ("minute_noformat", "minute"),
]


def count_new(
    tx: pd.DataFrame, scores: dict[str, pd.DataFrame], days: list[int], k: int, bootstrap: dict, pairs=PAIRS,
) -> pd.DataFrame:
    """tx holds every day, scores only the scored days in the same order."""
    first_day = tx.groupby("attempt")["time_step"].transform("min")
    scored = tx["time_step"].isin(days)
    tx, first_day = tx.loc[scored].reset_index(drop=True), first_day.loc[scored].reset_index(drop=True)
    kept = {
        "all": first_day.ge(0),
        "started_later": first_day.ge(min(days)),
        "first_day": first_day.eq(tx["time_step"]) & first_day.ge(min(days)),
    }
    opened = {}
    for run, frame in scores.items():
        if not frame[KEYS].equals(tx[KEYS]):
            raise ValueError(f"Scores of {run} do not cover the scored days in order")
        opened[run] = {
            column: review_rank(tx["time_step"], tx["tx_id"], frame[column].astype("float64")) <= k
            for column in frame.columns.drop(KEYS)
        }
    none = {
        run: sum((tx["attempt"].eq("NONE") & rows).sum() for rows in seeds.values()) / len(seeds)
        for run, seeds in opened.items()
    }
    return pd.DataFrame([
        {"counted": name, "a": a, "b": b, "k": k, "attempts_total": tx.loc[rows, "attempt"].replace("NONE", "").replace("", pd.NA).nunique(),
         **compare_queues(*(
             pd.DataFrame({seed: attempt_hits(tx.loc[rows, "attempt"], mask[rows.to_numpy()]) for seed, mask in opened[run].items()})
             for run in (a, b)
         ), none[a], none[b], **bootstrap)}
        for name, rows in kept.items() for a, b in pairs
    ])


def main(root: Path = ROOT) -> None:
    tables = []
    for dataset, base in (("HI-Small", root), ("LI-Small", root / "data/processed/final")):
        config = yaml.safe_load((base / "configs/research.yaml").read_text(encoding="utf-8"))
        tx = pd.read_parquet(
            base / config["replay"]["processed_dir"] / "transactions.parquet", columns=[*KEYS, "attempt"]
        )
        scores = {
            run: pd.read_parquet(base / f"data/predictions/research/{run}.parquet")
            for run in dict.fromkeys(name for pair in PAIRS for name in pair)
        }
        table = count_new(tx, scores, config["folds"]["score_days"], config["queue"]["primary_k"], config["bootstrap"])
        tables.append(table.assign(dataset=dataset))
    result = pd.concat(tables)
    result.insert(0, "dataset", result.pop("dataset"))
    result.to_csv(root / "reports/research_new_attempts.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
