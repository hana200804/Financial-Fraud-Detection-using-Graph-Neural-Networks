from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.queue import BASE_COLUMNS, queue_counts
from finguard.evaluation.temporal import metrics_by_step
from finguard.models.baselines import load_model

if __package__:
    from .evaluate import _predict_positive_proba
    from .predict_test import _read_nodes
else:
    from evaluate import _predict_positive_proba
    from predict_test import _read_nodes

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("E02", "E05")
AP_TOLERANCES = {"E02": 5e-3, "E05": 1e-4}
POLICIES = ("rank", "threshold", "labelled_only")
OUTPUT_COLUMNS = [
    "run",
    "seed",
    "policy",
    "time_step",
    *BASE_COLUMNS[1:],
]
COUNT_COLUMNS = ["reviewed", "illicit", "licit", "unknown", "illicit_total"]


def _verify_ap(
    by_step: pd.DataFrame,
    reference_path: Path,
    tolerances: dict[str, float],
) -> dict[str, float]:
    ref_all = pd.read_csv(reference_path)
    max_gaps: dict[str, float] = {}
    for run, tol in tolerances.items():
        ref = (
            ref_all.loc[ref_all["run"].eq(run)]
            .set_index(["seed", "time_step"])
            .sort_index()
        )
        act = (
            by_step.loc[by_step["run"].eq(run)]
            .set_index(["seed", "time_step"])
            .sort_index()
        )
        if (
            ref.empty
            or act.empty
            or not ref.index.is_unique
            or not act.index.is_unique
            or not act.index.equals(ref.index)
        ):
            raise ValueError(f"{run} rows do not match {reference_path.name}")
        gaps = (
            act["average_precision"].astype(np.float64)
            - ref["average_precision"].astype(np.float64)
        ).abs()
        if not np.isfinite(gaps).all():
            raise ValueError(f"Non-finite {run} AP differences against {reference_path.name}")
        max_gap = float(gaps.max())
        largest = gaps.groupby("time_step").max().nlargest(5).map("{:.1e}".format)
        print(f"{run} largest AP gaps by step: {largest.to_dict()}")
        if max_gap > tol:
            raise ValueError(
                f"{run} AP differs from {reference_path.name} by {max_gap:.6e} (> {tol:.0e})"
            )
        max_gaps[run] = max_gap
    return max_gaps


def _period_totals(queue_df: pd.DataFrame, primary_k: int, drift_step: int) -> pd.DataFrame:
    at_k = queue_df.loc[queue_df["k"].eq(primary_k)]
    periods = [
        (f"before_{drift_step}", at_k.loc[at_k["time_step"] < drift_step]),
        (f"from_{drift_step}", at_k.loc[at_k["time_step"] >= drift_step]),
    ]
    frames = []
    for name, subset in periods:
        if subset.empty:
            continue
        grouped = (
            subset.groupby(["run", "seed", "policy"], sort=False, as_index=False)[COUNT_COLUMNS]
            .sum()
        )
        reviewed = grouped["reviewed"].to_numpy(dtype=np.float64)
        illicit = grouped["illicit"].to_numpy(dtype=np.float64)
        unknown = grouped["unknown"].to_numpy(dtype=np.float64)
        grouped["illicit_rate_min"] = np.divide(
            illicit, reviewed, out=np.full_like(reviewed, np.nan), where=reviewed > 0
        )
        grouped["illicit_rate_max"] = np.divide(
            illicit + unknown, reviewed, out=np.full_like(reviewed, np.nan), where=reviewed > 0
        )
        grouped.insert(0, "period", name)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Elliptic review queues for saved E02 and E05 models."
    )
    parser.add_argument("--unlock-test", action="store_true", help="Allow test-split evaluation")
    args = parser.parse_args(argv)
    if not args.unlock_test:
        parser.error("The test split is locked. Pass --unlock-test to evaluate test queues.")

    base = Path(root).resolve()
    configs = base / "configs"
    eval_cfg = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    research_cfg = yaml.safe_load((configs / "research.yaml").read_text(encoding="utf-8"))
    final_cfg = yaml.safe_load((configs / "final.yaml").read_text(encoding="utf-8"))

    seeds = [int(seed) for seed in eval_cfg["seeds"]]
    ks = [int(k) for k in research_cfg["queue"]["k"]]
    primary_k = int(research_cfg["queue"]["primary_k"])
    if primary_k not in ks:
        raise ValueError(f"primary_k={primary_k} must be in queue.k={ks}")
    drift_step = int(final_cfg["drift_step"])

    models_dir = base / "models"
    model_paths = {
        (run, seed): models_dir / f"{run}_seed{seed}.joblib"
        for run in RUNS
        for seed in seeds
    }
    missing = [path.name for path in model_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing saved baseline models: {', '.join(missing)}")

    reference_path = base / "reports/final_test_by_step.csv"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing reference report: {reference_path}")

    processed = base / data_cfg["processed_dir"]
    nodes = _read_nodes(processed, eval_cfg["split"]["test"])
    if nodes.empty:
        raise ValueError("No transactions in the test split")
    labelled_mask = nodes["label"].isin([0, 1]).to_numpy()
    labelled = nodes.loc[labelled_mask]

    by_step_frames: list[pd.DataFrame] = []
    queue_frames: list[pd.DataFrame] = []

    for run in RUNS:
        for seed in seeds:
            path = model_paths[(run, seed)]
            artifact = load_model(path)
            if (str(artifact["experiment"]), int(artifact["seed"])) != (run, seed):
                raise ValueError(f"Model metadata does not match {run}, seed {seed}: {path}")
            threshold = float(artifact["threshold"])
            if not math.isfinite(threshold):
                raise ValueError(f"Non-finite threshold for {run}, seed {seed}: {path}")

            columns = list(artifact["columns"])
            scores = _predict_positive_proba(artifact["model"], nodes[columns])
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite scores for {run}, seed {seed}: {path}")

            labelled_scores = scores[labelled_mask]
            step_metrics = metrics_by_step(
                labelled["time_step"],
                labelled["label"],
                labelled_scores,
                threshold,
            )
            by_step_frames.append(step_metrics.assign(run=run, seed=seed))

            policy_results = [
                ("rank", queue_counts(nodes["time_step"], nodes["tx_id"], nodes["label"], scores, ks)),
                (
                    "threshold",
                    queue_counts(
                        nodes["time_step"],
                        nodes["tx_id"],
                        nodes["label"],
                        scores,
                        ks,
                        threshold=threshold,
                    ),
                ),
                (
                    "labelled_only",
                    queue_counts(
                        labelled["time_step"],
                        labelled["tx_id"],
                        labelled["label"],
                        labelled_scores,
                        ks,
                    ),
                ),
            ]
            for policy, counts in policy_results:
                frame = counts.rename(columns={"period": "time_step"}).assign(
                    run=run, seed=np.int64(seed), policy=policy
                )[OUTPUT_COLUMNS]
                queue_frames.append(frame)

    max_gaps = _verify_ap(pd.concat(by_step_frames, ignore_index=True), reference_path, AP_TOLERANCES)
    queue_df = pd.concat(queue_frames, ignore_index=True)

    destination = base / "reports/queue_elliptic.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / destination.name
        queue_df.to_csv(staged, index=False)
        staged.replace(destination)

    gap_text = ", ".join(f"{run}={gap:.6e}" for run, gap in max_gaps.items())
    print(f"Verified step AP against final_test_by_step.csv ({gap_text})")
    print(f"Wrote {len(queue_df)} rows to {destination}")

    totals = _period_totals(queue_df, primary_k, drift_step)
    summary_cols = [*COUNT_COLUMNS, "illicit_rate_min", "illicit_rate_max"]
    mean_summary = totals.groupby(["period", "run", "policy"], sort=False, as_index=False)[
        summary_cols
    ].mean()
    print(
        f"\nMean across {len(seeds)} seeds at K={primary_k} "
        f"(illicit rate bounds: min=illicit/reviewed, max=(illicit+unknown)/reviewed):\n"
        + mean_summary.to_string(index=False)
    )

    if 42 in set(seeds):
        seed42 = totals.loc[totals["seed"].eq(42)].drop(columns=["seed"])
        print(f"\nSeed 42 totals at K={primary_k}:\n" + seed42.to_string(index=False))


if __name__ == "__main__":
    main()
