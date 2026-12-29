from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from finguard.data.preprocessing import load_processed
from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.temporal import COLUMNS as TEMPORAL_COLUMNS, metrics_by_step
from finguard.models.baselines import load_model

ROOT = Path(__file__).resolve().parents[1]

METRIC_NAMES = [
    "average_precision",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "recall_at_fpr",
    "precision_at_k",
]

NEURAL_EXTRA_COLUMNS = ["best_epoch", "epochs_run"]


def _predict_positive_proba(model, features: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(features)
    if hasattr(model, "classes_"):
        matches = np.where(np.asarray(model.classes_) == 1)[0]
        if matches.size == 0:
            raise ValueError("Model classes_ does not contain positive class 1")
        pos_idx = int(matches[0])
    else:
        pos_idx = 1
    # Cast to float64 so float32 model outputs match saved threshold comparisons.
    return np.asarray(proba[:, pos_idx], dtype=np.float64)


def _load_and_score(
    suite: str,
    path: Path,
    split_nodes: pd.DataFrame,
    split_edges: pd.DataFrame,
    labelled_nodes: pd.DataFrame,
    device: str | None,
) -> tuple[dict[str, object], np.ndarray]:
    if suite == "baseline":
        artifact = load_model(path)
        columns = list(artifact["columns"])
        scores = _predict_positive_proba(artifact["model"], labelled_nodes[columns])
        extra: dict[str, object] = {}
    else:
        import torch
        from finguard.models.neural import score as neural_score

        artifact = torch.load(path, map_location="cpu", weights_only=True)
        # Pass only split nodes so train/test nodes cannot participate in message passing.
        all_scores = neural_score(artifact, split_nodes, split_edges, device or "cpu")
        scores = np.asarray(all_scores.loc[labelled_nodes.index], dtype=np.float64)
        extra = {
            "best_epoch": int(artifact["best_epoch"]),
            "epochs_run": int(artifact["epochs_run"]),
        }

    meta: dict[str, object] = {
        "experiment": str(artifact["experiment"]),
        "seed": int(artifact["seed"]),
        "threshold": float(artifact["threshold"]),
        **extra,
    }
    return meta, scores


def _build_summary(runs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for experiment, group in runs_df.groupby("experiment", sort=True):
        row: dict[str, object] = {"experiment": experiment}
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    columns = ["experiment"] + [
        f"{metric}_{stat}" for metric in METRIC_NAMES for stat in ("mean", "std")
    ]
    return pd.DataFrame(rows, columns=columns)


def _format_summary_table(summary_df: pd.DataFrame) -> str:
    display_rows = []
    for _, row in summary_df.iterrows():
        formatted: dict[str, str] = {"experiment": str(row["experiment"])}
        for metric in METRIC_NAMES:
            mean_val = float(row[f"{metric}_mean"])
            std_val = float(row[f"{metric}_std"])
            formatted[metric] = (
                f"{mean_val:.4f}" if np.isnan(std_val) else f"{mean_val:.4f} ± {std_val:.4f}"
            )
        display_rows.append(formatted)
    return pd.DataFrame(display_rows).to_string(index=False)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved baseline or neural models.")
    parser.add_argument(
        "--suite",
        choices=("baseline", "neural"),
        default="baseline",
        help="Model suite to evaluate: baseline (*.joblib) or neural (*.pt).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Dataset split to evaluate (default: val).",
    )
    parser.add_argument(
        "--unlock-test",
        action="store_true",
        help="Required flag to allow evaluation on the held-out test split.",
    )
    args = parser.parse_args(argv)

    # Guard the held-out test split before touching configs, data, or model files.
    if args.split == "test" and not args.unlock_test:
        parser.error(
            "Evaluating on the test split is locked. Pass --unlock-test only when authorized."
        )

    base = Path(root).resolve()
    data_cfg = yaml.safe_load((base / "configs/data.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((base / "configs/evaluation.yaml").read_text(encoding="utf-8"))

    pattern = "*.joblib" if args.suite == "baseline" else "*.pt"
    models_dir = base / "models"
    model_paths = sorted(models_dir.glob(pattern))
    if not model_paths:
        raise FileNotFoundError(f"No model files ({pattern}) found in {models_dir}")

    # Defer torch import so baseline evaluation does not pay torch startup overhead.
    device: str | None = None
    if args.suite == "neural":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    nodes, edges = load_processed(base / data_cfg["processed_dir"], eval_cfg["split"])
    split_nodes = nodes.loc[nodes["split"].eq(args.split)]
    split_tx = set(split_nodes["tx_id"].tolist())
    split_edges = edges.loc[edges["src"].isin(split_tx) & edges["dst"].isin(split_tx)]
    labelled_nodes = split_nodes.loc[split_nodes["label"].isin([0, 1])]
    y_true = labelled_nodes["label"]
    time_steps = labelled_nodes["time_step"]

    max_fpr = float(eval_cfg["max_fpr"])
    top_k = int(eval_cfg["top_k"])
    extra_cols = NEURAL_EXTRA_COLUMNS if args.suite == "neural" else []

    run_rows = []
    step_frames = []
    for path in model_paths:
        meta, scores = _load_and_score(
            args.suite, path, split_nodes, split_edges, labelled_nodes, device
        )
        threshold = float(meta["threshold"])
        metrics = compute_metrics(
            y_true, scores, threshold=threshold, max_fpr=max_fpr, top_k=top_k
        )
        row: dict[str, object] = {
            "experiment": meta["experiment"],
            "seed": meta["seed"],
            **metrics,
        }
        for col in extra_cols:
            row[col] = meta[col]
        run_rows.append(row)

        step_df = metrics_by_step(time_steps, y_true, scores, threshold=threshold)
        step_df.insert(0, "seed", meta["seed"])
        step_df.insert(0, "experiment", meta["experiment"])
        step_frames.append(step_df)

    runs_columns = ["experiment", "seed", *METRIC_NAMES, *extra_cols]
    runs_df = (
        pd.DataFrame(run_rows, columns=runs_columns)
        .sort_values(["experiment", "seed"], kind="mergesort")
        .reset_index(drop=True)
    )
    summary_df = _build_summary(runs_df)
    by_step_df = (
        pd.concat(step_frames, ignore_index=True)[["experiment", "seed", *TEMPORAL_COLUMNS]]
        .sort_values(["experiment", "seed", "time_step"], kind="mergesort")
        .reset_index(drop=True)
    )

    reports_dir = base / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    runs_df.to_csv(reports_dir / f"{args.suite}_{args.split}_runs.csv", index=False)
    summary_df.to_csv(reports_dir / f"{args.suite}_{args.split}_summary.csv", index=False)
    by_step_df.to_csv(reports_dir / f"{args.suite}_{args.split}_by_step.csv", index=False)

    print(f"Evaluated {len(runs_df)} {args.suite} models on split='{args.split}':")
    print(_format_summary_table(summary_df))


if __name__ == "__main__":
    main()
