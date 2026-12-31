"""Measure the daily review queues of saved research scores and compare them attempt by attempt."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from finguard.evaluation.attempts import attempt_hits, compare_queues
from finguard.evaluation.queue import queue_counts, review_rank

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Evaluate one research question.")
    parser.add_argument("question", help="Key under comparisons in configs/research.yaml, such as r1")
    question = parser.parse_args(argv).question

    config = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    pairs = config["comparisons"][question]
    runs = list(dict.fromkeys(run for pair in pairs for run in (pair["b"], pair["a"])))
    ks = config["queue"]["k"]
    tx = pd.read_parquet(
        root / config["replay"]["processed_dir"] / "transactions.parquet",
        columns=[*KEYS, "label", "attempt"],
    )
    tx = tx.loc[tx["time_step"].isin(config["folds"]["score_days"])].reset_index(drop=True)
    period, label, attempt = tx["time_step"], tx["label"], tx["attempt"]

    daily, totals, hits = [], [], {}
    for run in runs:
        scores = pd.read_parquet(root / f"data/predictions/research/{run}.parquet")
        if not scores[KEYS].equals(tx[KEYS]):
            raise ValueError(f"Scores of {run} do not cover the scored days in order")
        for column in scores.columns.drop(KEYS):
            keys = {"run": run, "seed": int(column.removeprefix("seed_"))}
            score = scores[column].astype("float64")
            ap = {day: average_precision_score(label[rows], score[rows])
                  for day, rows in tx.groupby("time_step").groups.items()}
            counts = queue_counts(period, tx["tx_id"], label, score, ks, attempt=attempt)
            daily.append(counts.assign(average_precision=counts["period"].map(ap), **keys))
            rank = review_rank(period, tx["tx_id"], score)
            for k in ks:
                hit = attempt_hits(attempt, rank <= k)
                hits.setdefault((run, k), {})[keys["seed"]] = hit
                of_k = counts.loc[counts["k"].eq(k), ["reviewed", "illicit", "none", "illicit_total", "none_total"]]
                # An attempt seen on several days counts once, so daily attempts cannot be added up.
                totals.append({**keys, "k": k, "attempts": hit.sum(), "attempts_total": hit.size, **of_k.sum()})

    totals = pd.DataFrame(totals)
    none = totals.groupby(["run", "k"])["none"].mean()
    comparisons = pd.DataFrame([
        {**pair, "k": k, **compare_queues(
            pd.DataFrame(hits[pair["a"], k]), pd.DataFrame(hits[pair["b"], k]),
            none[pair["a"], k], none[pair["b"], k], **config["bootstrap"],
        )}
        for pair in pairs for k in ks
    ])
    for name, table in {"daily": pd.concat(daily), "runs": totals, "comparisons": comparisons}.items():
        table.to_csv(root / f"reports/research_{question}_{name}.csv", index=False)

    primary = config["queue"]["primary_k"]
    means = totals.loc[totals["k"].eq(primary)].groupby("run", sort=False).mean().drop(columns=["seed", "k"])
    print(f"Mean over seeds, {primary} transactions per day\n{means.round(2).to_string()}\n")
    print(comparisons.loc[comparisons["k"].eq(primary)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
