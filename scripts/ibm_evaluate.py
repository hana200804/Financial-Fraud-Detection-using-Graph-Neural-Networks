from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.report import format_summary, write_reports
from finguard.evaluation.temporal import metrics_by_step
from finguard.evaluation.uncertainty import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
MAIN_RUNS = ["I01", "I02", "I03", "I04", "I05"]
PREDICTION_COLUMNS = ["run", "seed", "tx_id", "time_step", "label", "score", "threshold"]
COMPARISON_COLUMNS = ["name", "a", "b", "metric", "difference", "low", "high"]


def check_prediction_files(directory: Path, runs: set[str]) -> None:
    found = {path.stem for path in directory.glob("*.parquet") if path.is_file()}
    if missing := sorted(runs - found):
        raise FileNotFoundError(f"Missing prediction files in {directory}: {', '.join(missing)}")
    if extra := sorted(found - runs):
        raise ValueError(f"Unexpected prediction files in {directory}: {', '.join(extra)}")


def recall_by_pattern(
    patterns: np.ndarray, positive: np.ndarray, scores: np.ndarray, threshold: float, top_k: int
) -> pd.DataFrame:
    cutoff_index = scores.size - top_k
    cutoff = np.partition(scores, cutoff_index)[cutoff_index]
    above = scores > cutoff
    tied = scores == cutoff
    # Every transaction tied at the cutoff has the same chance of filling a remaining slot.
    tie_weight = (top_k - above.sum()) / tied.sum()
    hits_at_k = above[positive] + tied[positive] * tie_weight

    return (
        pd.DataFrame(
            {"pattern": patterns, "hit": scores[positive] >= threshold, "hit_at_k": hits_at_k}
        )
        .groupby("pattern", as_index=False)
        .agg(n=("hit", "size"), recall=("hit", "mean"), recall_at_k=("hit_at_k", "mean"))
    )


def evaluate_run(
    path: Path, seeds: set[int], transactions: pd.DataFrame, max_fpr: float, top_k: int
) -> tuple[list[dict], list[pd.DataFrame], pd.DataFrame]:
    run = path.stem
    frame = pd.read_parquet(path, columns=PREDICTION_COLUMNS)
    if not frame["run"].eq(run).fillna(False).all():
        raise ValueError(f"{run}: run column does not match the prediction filename")
    found_seeds = set(frame["seed"])
    if found_seeds != seeds:
        missing = sorted(seeds - found_seeds)
        extra = sorted(found_seeds - seeds, key=str)
        raise ValueError(f"{run}: seed mismatch, missing {missing}, unexpected {extra}")
    if frame.duplicated(["seed", "tx_id"]).any():
        raise ValueError(f"{run}: duplicate (seed, tx_id) predictions")

    metrics, by_step, by_pattern = [], [], []
    for seed, group in frame.groupby("seed", sort=True):
        locations = transactions.index.get_indexer(group["tx_id"])
        unexpected = int((locations == -1).sum())
        missing = len(transactions) - len(group) + unexpected
        if missing or unexpected:
            raise ValueError(
                f"{run}, seed {seed}: tx_id mismatch, {missing} missing, {unexpected} unexpected"
            )

        labels = group["label"].to_numpy()
        steps = group["time_step"].to_numpy()
        if not np.array_equal(labels, transactions["label"].to_numpy()[locations]):
            raise ValueError(f"{run}, seed {seed}: label mismatch with transactions.parquet")
        if not np.array_equal(steps, transactions["time_step"].to_numpy()[locations]):
            raise ValueError(f"{run}, seed {seed}: time_step mismatch with transactions.parquet")

        thresholds = group["threshold"].to_numpy(dtype=np.float64)
        threshold = float(thresholds[0])
        if not np.isfinite(threshold) or not (thresholds == threshold).all():
            raise ValueError(f"{run}, seed {seed}: expected one finite threshold for all transactions")
        scores = group["score"].to_numpy(dtype=np.float64)
        metrics.append(
            {"run": run, "seed": seed, **compute_metrics(labels, scores, threshold, max_fpr, top_k)}
        )
        by_step.append(metrics_by_step(steps, labels, scores, threshold).assign(run=run, seed=seed))
        positive = labels == 1
        patterns = transactions["pattern"].iloc[locations[positive]].to_numpy()
        by_pattern.append(recall_by_pattern(patterns, positive, scores, threshold, top_k))

    patterns = (
        pd.concat(by_pattern, ignore_index=True)
        .groupby("pattern", as_index=False)
        .agg(n=("n", "first"), recall=("recall", "mean"), recall_at_k=("recall_at_k", "mean"))
        .assign(run=run)
    )
    return metrics, by_step, patterns[["run", "pattern", "n", "recall", "recall_at_k"]]


def compare_pair(directory: Path, comparison: dict, bootstrap: dict) -> pd.DataFrame:
    a, b = comparison["a"], comparison["b"]
    predictions = pd.concat(
        (pd.read_parquet(directory / f"{run}.parquet", columns=PREDICTION_COLUMNS) for run in (a, b)),
        ignore_index=True,
    )
    result = paired_bootstrap(predictions, a, b, samples=bootstrap["samples"], seed=bootstrap["seed"])
    return result.assign(name=comparison["name"], a=a, b=b)[COMPARISON_COLUMNS]


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved IBM AML transaction scores.")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--unlock-test", action="store_true", help="Allow held-out test evaluation.")
    args = parser.parse_args(argv)

    if args.split == "test" and not args.unlock_test:
        parser.error("The test split is locked. Pass --unlock-test after freezing model selection.")
    configs = root / "configs"
    final = None
    if args.split == "test":
        final = yaml.safe_load((configs / "ibm_final.yaml").read_text(encoding="utf-8")) or {}
        if final.get("selected") is None:
            raise ValueError("configs/ibm_final.yaml has selected=null. Freeze model selection first.")

    ibm = yaml.safe_load((configs / "ibm.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    seeds = set(evaluation["seeds"])
    directory = root / "data/predictions/ibm" / args.split
    check_prediction_files(directory, set(ibm["experiments"]))

    first, last = ibm["split"][args.split]
    transactions = pd.read_parquet(
        root / ibm["processed_dir"] / "transactions.parquet",
        columns=["tx_id", "time_step", "label", "pattern"],
        filters=[("split", "==", args.split), ("time_step", ">=", first), ("time_step", "<=", last)],
    ).set_index("tx_id")
    if not transactions.index.is_unique:
        raise ValueError("transactions.parquet has duplicate tx_id values in the requested split")
    illicit_patterns = transactions.loc[transactions["label"].eq(1), "pattern"]
    if illicit_patterns.isna().any() or illicit_patterns.eq("").any():
        raise ValueError("transactions.parquet has illicit transactions without a pattern")

    runs, by_step, patterns = [], [], []
    for run in ibm["experiments"]:
        run_rows, run_steps, run_patterns = evaluate_run(
            directory / f"{run}.parquet", seeds, transactions, ibm["max_fpr"], ibm["top_k"]
        )
        runs.extend(run_rows)
        by_step.extend(run_steps)
        patterns.append(run_patterns)
    del transactions

    comparisons = None
    if final is not None:
        comparisons = pd.concat(
            [compare_pair(directory, pair, final["bootstrap"]) for pair in final["comparisons"]],
            ignore_index=True,
        )

    reports = root / "reports"
    prefix = f"ibm_{args.split}"
    summary = write_reports(pd.DataFrame(runs), pd.concat(by_step), ["run"], reports, prefix)
    pd.concat(patterns).sort_values(["run", "pattern"]).to_csv(
        reports / f"{prefix}_patterns.csv", index=False
    )
    if comparisons is not None:
        comparisons.to_csv(reports / "ibm_test_comparisons.csv", index=False)

    print(format_summary(summary, ["run"]))
    if args.split == "val":
        main_ap = summary.set_index("run").loc[MAIN_RUNS, "average_precision_mean"]
        best = main_ap.idxmax()
        print(f"Best validation run (I01-I05): {best} (mean AP {main_ap.loc[best]:.6f})")


if __name__ == "__main__":
    main()
