from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from finguard.api.store import MODEL_FILES, TRANSACTION_FIELDS, Scorer
from finguard.data.loader import AGGREGATED, LOCAL
from finguard.evaluation.report import METRIC_NAMES
from finguard.evaluation.temporal import metrics_by_step

if __package__:
    from .evaluate import _predict_positive_proba
    from .predict_test import ROOT, _induced_edges, _model_files, _read_nodes, _run_name
else:
    from evaluate import _predict_positive_proba
    from predict_test import ROOT, _induced_edges, _model_files, _read_nodes, _run_name

SEED = 42
SCORE_TOLERANCE = 1e-6


def git_commit(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def check_reference(path: Path, run: str, threshold: float, transactions: pd.DataFrame) -> None:
    labelled = transactions.loc[transactions["label"].isin([0, 1])].set_index("tx_id")
    reference = pd.read_parquet(path, filters=[("run", "==", run), ("seed", "==", SEED)])
    reference = reference.set_index("tx_id", verify_integrity=True)
    if len(reference) != len(labelled) or not labelled.index.isin(reference.index).all():
        raise ValueError(f"{path.name}: transaction IDs differ for {run}, seed {SEED}")
    reference = reference.loc[labelled.index]
    for column in ("label", "time_step"):
        if not labelled[column].eq(reference[column]).all():
            raise ValueError(f"{path.name}: {column} differs for {run}, seed {SEED}")
    if not np.allclose(labelled["score"], reference["score"], rtol=0, atol=SCORE_TOLERANCE):
        raise ValueError(f"{path.name}: score differs by more than {SCORE_TOLERANCE} for {run}")
    if not reference["threshold"].eq(threshold).all() or not labelled["alert"].eq(
        reference["score"].ge(reference["threshold"])
    ).all():
        raise ValueError(f"{path.name}: threshold or alert differs for {run}, seed {SEED}")


def number_or_none(value) -> float | None:
    return float(value) if math.isfinite(value) else None


def summary_metrics(row: dict) -> dict:
    return {
        metric: {stat: number_or_none(row[f"{metric}_{stat}"]) for stat in ("mean", "std")}
        for metric in METRIC_NAMES
    }


def evaluation_report(reports: Path, selected: str) -> dict:
    validation = {}
    for suite in MODEL_FILES:
        path = reports / f"{suite}_val_summary.csv"
        if path.is_file():
            for row in pd.read_csv(path).to_dict("records"):
                run = _run_name(row["experiment"], row["mode"] if suite == "hybrid" else None)
                validation[run] = summary_metrics(row)

    test = pd.read_csv(reports / "final_test_summary.csv")
    missing = set(test["run"]) - validation.keys()
    if missing:
        raise ValueError(f"Missing validation summary for: {', '.join(sorted(missing))}")
    if selected not in set(test["run"]):
        raise ValueError(f"Selected run is missing from final_test_summary.csv: {selected}")
    comparisons = pd.read_csv(reports / "final_comparisons.csv")
    comparisons = comparisons.replace([np.inf, -np.inf], np.nan)
    comparisons = comparisons.astype(object).where(comparisons.notna(), None)
    return {
        "runs": [
            {"run": row["run"], "val": validation[row["run"]], "test": summary_metrics(row)}
            for row in test.to_dict("records")
        ],
        "comparisons": comparisons.to_dict("records"),
    }


def drift_report(reports: Path, transactions: pd.DataFrame, threshold: float, drift_step: int) -> dict:
    labelled = transactions.loc[transactions["label"].isin([0, 1])]
    metrics = metrics_by_step(
        labelled["time_step"], labelled["label"], labelled["score"], threshold
    ).set_index("time_step")
    counts = transactions.groupby("time_step").size().rename("transactions")
    drift = pd.read_csv(reports / "final_drift.csv")
    steps = counts.to_frame().join(metrics[["illicit", "average_precision", "f1"]])
    steps["illicit"] = steps["illicit"].fillna(0).astype(int)
    for name, features in (("psi_local", LOCAL), ("psi_aggregated", AGGREGATED)):
        steps[name] = drift.loc[drift["feature"].isin(features)].groupby("time_step")["psi"].mean()
    steps = steps.reset_index().replace([np.inf, -np.inf], np.nan).astype(object)
    steps = steps.where(steps.notna(), None)
    return {"drift_step": drift_step, "steps": steps.to_dict("records")}


def publish(staged: Path, destination: Path) -> None:
    backup = destination.with_name(f".{destination.name}-previous")
    previous = backup / destination.name
    if previous.exists():  # An earlier run stopped midway.
        if destination.exists():
            shutil.rmtree(previous)
        else:
            previous.rename(destination)
    backup.mkdir(exist_ok=True)
    try:
        if destination.exists():
            destination.rename(previous)
        try:
            staged.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise
        if previous.exists():
            shutil.rmtree(previous)
    finally:
        if not previous.exists():
            backup.rmdir()


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Package serving data after final evaluation.")
    parser.add_argument("--unlock-test", action="store_true", help="Allow access to final test data")
    args = parser.parse_args(argv)
    if not args.unlock_test:
        parser.error("The test split is locked. Pass --unlock-test after freezing the selection.")

    base = Path(root).resolve()
    configs = base / "configs"
    final = yaml.safe_load((configs / "final.yaml").read_text(encoding="utf-8")) or {}
    selected = final.get("selected")
    if selected is None:
        parser.error("configs/final.yaml must have a non-null selected model.")
    run = _run_name(selected["experiment"], selected.get("mode"))
    model_files = _model_files(base)
    if (run, SEED) not in model_files:
        raise FileNotFoundError(f"No saved model for {run}, seed {SEED}")
    suite, model_path = model_files[run, SEED]
    scorer = Scorer(suite, model_path)
    artifact = scorer.artifact
    if (_run_name(artifact["experiment"], artifact.get("mode")), artifact["seed"]) != (run, SEED):
        raise ValueError(f"Model metadata does not match {run}, seed {SEED}: {model_path}")
    threshold = float(artifact["threshold"])

    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    processed = base / data["processed_dir"]
    reference = base / "data/predictions/test_scores.parquet"
    if not reference.is_file():
        raise FileNotFoundError(f"Missing {reference}. Run scripts/predict_test.py first.")
    nodes = _read_nodes(processed, evaluation["split"]["test"])
    edges = _induced_edges(pd.read_parquet(processed / "edges.parquet"), nodes)[["src", "dst"]]
    if nodes.empty:
        raise ValueError("No transactions in the test split")

    if scorer.uses_graph:
        # Score complete snapshots, matching the graph scope and CPU device used by the API.
        scores = pd.concat([
            scorer.score(group, _induced_edges(edges, group))
            for _, group in nodes.groupby("time_step")
        ]).reindex(nodes.index)
    elif suite == "baseline":
        scores = _predict_positive_proba(artifact["model"], nodes[scorer.columns])
    else:
        scores = scorer.score(nodes, edges.iloc[:0])
    if not math.isfinite(threshold) or not np.isfinite(scores).all():
        raise ValueError(f"Non-finite threshold or score for {run}")
    nodes = nodes.assign(
        in_degree=nodes["tx_id"].map(edges["dst"].value_counts()).fillna(0).astype("int64"),
        out_degree=nodes["tx_id"].map(edges["src"].value_counts()).fillna(0).astype("int64"),
        score=scores,
        alert=scores >= threshold,
    )
    columns = list(dict.fromkeys([*TRANSACTION_FIELDS, "score", "alert", *scorer.columns]))
    transactions = nodes[columns]
    check_reference(reference, run, threshold, transactions)

    reports = base / "reports"
    documents = {
        "evaluation": evaluation_report(reports, run),
        "drift": drift_report(reports, transactions, threshold, int(final["drift_step"])),
        "metadata": {
            "run": run,
            "seed": SEED,
            "suite": suite,
            "threshold": threshold,
            "created_at": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(base),
        },
    }
    destination = base / "data/serving"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".serving-", dir=destination.parent) as staging:
        staged = Path(staging) / "serving"
        staged.mkdir()
        transactions.to_parquet(staged / "transactions.parquet", index=False)
        edges.to_parquet(staged / "edges.parquet", index=False)
        shutil.copyfile(model_path, staged / MODEL_FILES[suite])
        for name, document in documents.items():
            (staged / f"{name}.json").write_text(
                json.dumps(document, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
        publish(staged, destination)
    print(f"Wrote {len(transactions)} transactions and {len(edges)} edges for {run} to {destination}")


if __name__ == "__main__":
    main()
