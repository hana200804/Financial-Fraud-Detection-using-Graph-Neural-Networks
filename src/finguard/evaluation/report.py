from pathlib import Path

import pandas as pd

METRIC_NAMES = [
    "average_precision",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "recall_at_fpr",
    "precision_at_k",
]


def write_reports(
    runs: pd.DataFrame, by_step: pd.DataFrame, keys: list[str], reports_dir: Path, name: str
) -> pd.DataFrame:
    """Write <name>_{runs,summary,by_step}.csv and return the mean and std over seeds."""
    runs = runs.sort_values([*keys, "seed"], kind="mergesort")
    by_step = by_step.sort_values([*keys, "seed", "time_step"], kind="mergesort")
    summary = runs.groupby(keys, sort=True)[METRIC_NAMES].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    reports_dir.mkdir(parents=True, exist_ok=True)
    for kind, table in {"runs": runs, "summary": summary, "by_step": by_step}.items():
        table.to_csv(reports_dir / f"{name}_{kind}.csv", index=False)
    return summary


def format_summary(summary: pd.DataFrame, keys: list[str]) -> str:
    table = summary[keys].copy()
    for metric in METRIC_NAMES:
        pairs = zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])
        table[metric] = [f"{m:.4f}" if pd.isna(s) else f"{m:.4f} ± {s:.4f}" for m, s in pairs]
    return table.to_string(index=False)
