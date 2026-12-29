from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yaml

from finguard.data.preprocessing import feature_columns, load_processed
from finguard.evaluation.drift import psi_by_step
from finguard.evaluation.uncertainty import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]

COMPARISON_COLUMNS = ["name", "a", "b", "period", "metric", "difference", "low", "high"]


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(
        description="Compute feature drift and paired bootstrap test comparisons."
    )
    parser.add_argument(
        "--unlock-test",
        action="store_true",
        help="Required flag to unlock analysis on held-out test predictions.",
    )
    args = parser.parse_args(argv)

    # Layer 1 lock: refuse before reading any config, data, or prediction file.
    if not args.unlock_test:
        parser.error(
            "Final test analysis is locked. Pass --unlock-test only after freezing configs/final.yaml."
        )

    base_dir = Path(root).resolve()
    configs = base_dir / "configs"
    final_cfg = yaml.safe_load((configs / "final.yaml").read_text(encoding="utf-8"))

    # Layer 2 lock: refuse if the selected model has not been frozen from validation results.
    if final_cfg.get("selected") is None:
        raise ValueError(
            "configs/final.yaml has selected=null; freeze model selection from validation first."
        )

    data_cfg = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))

    scores_path = base_dir / "data/predictions/test_scores.parquet"
    if not scores_path.exists():
        raise FileNotFoundError(f"Test predictions not found: {scores_path}")

    nodes, _ = load_processed(base_dir / data_cfg["processed_dir"], eval_cfg["split"])
    drift_df = psi_by_step(nodes, feature_columns("all"))

    scores_df = pd.read_parquet(scores_path)
    drift_step = int(final_cfg["drift_step"])
    boot_cfg = final_cfg["bootstrap"]
    samples = int(boot_cfg["samples"])
    seed = int(boot_cfg["seed"])

    periods = [
        ("all", scores_df),
        (f"before_{drift_step}", scores_df.loc[scores_df["time_step"] < drift_step]),
        (f"from_{drift_step}", scores_df.loc[scores_df["time_step"] >= drift_step]),
    ]

    comparison_frames: list[pd.DataFrame] = []
    for comp in final_cfg.get("comparisons") or []:
        name = str(comp["name"])
        run_a = str(comp["a"])
        run_b = str(comp["b"])
        for period_name, period_df in periods:
            ci_df = paired_bootstrap(period_df, run_a, run_b, samples=samples, seed=seed)
            ci_df.insert(0, "period", period_name)
            ci_df.insert(0, "b", run_b)
            ci_df.insert(0, "a", run_a)
            ci_df.insert(0, "name", name)
            comparison_frames.append(ci_df)

    if comparison_frames:
        comparisons_df = pd.concat(comparison_frames, ignore_index=True)[COMPARISON_COLUMNS]
    else:
        comparisons_df = pd.DataFrame(columns=COMPARISON_COLUMNS)

    reports_dir = base_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    drift_df.to_csv(reports_dir / "final_drift.csv", index=False)
    comparisons_df.to_csv(reports_dir / "final_comparisons.csv", index=False)

    print(f"Wrote {len(drift_df):,} drift rows to {reports_dir / 'final_drift.csv'}")
    print(f"Wrote {len(comparisons_df):,} comparison rows to {reports_dir / 'final_comparisons.csv'}")
    if not comparisons_df.empty:
        print(comparisons_df.to_string(index=False))


if __name__ == "__main__":
    main()
