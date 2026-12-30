from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from finguard.data.preprocessing import feature_columns, labelled
from finguard.data.split import assign_split
from finguard.evaluation.temporal import metrics_by_step
from finguard.evaluation.uncertainty import paired_bootstrap
from finguard.models.baselines import build_model, train

if __package__:
    from .evaluate import _predict_positive_proba
else:
    from evaluate import _predict_positive_proba

ROOT = Path(__file__).resolve().parents[1]
PRED_COLS = ["run", "seed", "tx_id", "time_step", "label", "score", "threshold"]
RUN_COLS = ["run", "seed", "period", "illicit", "alerts", "detected", "precision", "recall", "f1", "step_ap"]
COMP_COLS = ["name", "a", "b", "period", "metric", "difference", "low", "high"]
CHECK_COLS = ["average_precision", "f1", "precision", "recall"]
TOLERANCE = 1e-4


def _periods(frame: pd.DataFrame, drift_step: int) -> list[tuple[str, pd.DataFrame]]:
    return [
        ("all", frame),
        (f"before_{drift_step}", frame.loc[frame["time_step"] < drift_step]),
        (f"from_{drift_step}", frame.loc[frame["time_step"] >= drift_step]),
    ]


def _score_and_record(
    run: str, seed: int, nodes: pd.DataFrame, model, columns: list[str], threshold: float,
    predictions: list[pd.DataFrame], by_step: list[pd.DataFrame],
) -> None:
    scores = _predict_positive_proba(model, nodes[columns])
    predictions.append(
        nodes[["tx_id", "time_step", "label"]].astype("int64").assign(
            run=run, seed=np.int64(seed), score=scores, threshold=np.float64(threshold),
        )[PRED_COLS]
    )
    by_step.append(metrics_by_step(nodes["time_step"], nodes["label"], scores, threshold).assign(run=run, seed=seed))


def _verify_fixed_run(by_step: pd.DataFrame, reference_path: Path, experiment: str) -> float:
    ref = pd.read_csv(reference_path)
    ref = ref.loc[ref["run"].eq(experiment)].set_index(["seed", "time_step"]).sort_index()
    act = by_step.loc[by_step["run"].eq(experiment)].set_index(["seed", "time_step"]).sort_index()
    if ref.empty or act.empty or not ref.index.is_unique or not act.index.is_unique or not act.index.equals(ref.index):
        raise ValueError(f"{experiment} rows do not match {reference_path.name}")
    gaps = (act[CHECK_COLS].astype(np.float64) - ref[CHECK_COLS].astype(np.float64)).abs().to_numpy()
    if not np.isfinite(gaps).all():
        raise ValueError(f"Non-finite {experiment} metric differences against {reference_path.name}")
    max_gap = float(gaps.max())
    if max_gap > TOLERANCE:
        raise ValueError(f"{experiment} differs from {reference_path.name} by {max_gap:.6e} (> {TOLERANCE:.0e})")
    return max_gap


def _summarize_runs(
    predictions: pd.DataFrame, by_step: pd.DataFrame, runs: Sequence[str], seeds: Sequence[int], drift_step: int
) -> pd.DataFrame:
    rows = []
    for run in runs:
        for seed in seeds:
            pred_rs = predictions.loc[predictions["run"].eq(run) & predictions["seed"].eq(seed)]
            step_rs = dict(_periods(by_step.loc[by_step["run"].eq(run) & by_step["seed"].eq(seed)], drift_step))
            for period, sub in _periods(pred_rs, drift_step):
                y = sub["label"].to_numpy(dtype=np.int64)
                flagged = sub["score"].to_numpy(dtype=np.float64) >= sub["threshold"].to_numpy(dtype=np.float64)
                illicit, alerts = int(y.sum()), int(flagged.sum())
                detected = int((flagged & (y == 1)).sum())
                rows.append({
                    "run": run, "seed": seed, "period": period,
                    "illicit": illicit, "alerts": alerts, "detected": detected,
                    "precision": detected / alerts if alerts else 0.0,
                    "recall": detected / illicit if illicit else 0.0,
                    "f1": (2.0 * detected) / (alerts + illicit) if (alerts + illicit) else 0.0,
                    "step_ap": float(step_rs[period]["average_precision"].mean()),
                })
    return pd.DataFrame(rows, columns=RUN_COLS)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Run rolling retraining analysis on FinGuard.")
    parser.add_argument("--unlock-test", action="store_true", help="Allow test-split evaluation")
    if not parser.parse_args(argv).unlock_test:
        parser.error("The test split is locked. Pass --unlock-test to run rolling retraining.")

    base = Path(root).resolve()
    configs = base / "configs"
    final_cfg = yaml.safe_load((configs / "final.yaml").read_text(encoding="utf-8")) or {}
    if final_cfg.get("selected") is None:
        parser.error("configs/final.yaml must have a non-null selected model.")
    experiment = str(final_cfg["selected"]["experiment"])
    baseline_cfg = yaml.safe_load((configs / "baseline.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))

    spec = baseline_cfg["experiments"][experiment]
    kind, params = spec["model"], dict(baseline_cfg["params"][spec["model"]])
    columns = feature_columns(spec["features"], spec["with_time_step"])
    split = eval_cfg["split"]
    train_start = int(split["train"][0])
    val_len = int(split["val"][1]) - int(split["val"][0]) + 1
    test_start, test_end = map(int, split["test"])
    seeds = [int(s) for s in eval_cfg["seeds"]]
    drift_step = int(final_cfg["drift_step"])
    boot_cfg = final_cfg["bootstrap"]

    nodes = pd.read_parquet(base / data_cfg["processed_dir"] / "nodes.parquet")
    nodes = nodes.loc[nodes["label"].isin([0, 1])].copy()
    test_nodes = nodes.loc[nodes["time_step"].between(test_start, test_end)]
    retrain_run, refit_run = f"{experiment}/retrain", f"{experiment}/refit"
    runs = [experiment, retrain_run, refit_run]

    predictions, by_step = [], []
    for idx, seed in enumerate(seeds, start=1):
        started = perf_counter()
        for step in range(test_start, test_end + 1):
            # Strict temporal boundary: only transactions prior to step enter training.
            known = nodes.loc[nodes["time_step"] < step].copy()
            ranges = {"train": [train_start, step - val_len - 1], "val": [step - val_len, step - 1]}
            known["split"] = assign_split(known["time_step"], ranges)
            retrain_art = train(known, kind, columns, params, seed)
            retrain_model, threshold = retrain_art["model"], float(retrain_art["threshold"])

            refit_params = {**params, "n_estimators": int(retrain_model.best_iteration) + 1}
            refit_params.pop("early_stopping_rounds", None)
            x_all, y_all = labelled(known.assign(split="all"), "all", columns)
            refit_model = build_model(kind, refit_params, seed)
            refit_model.fit(x_all, y_all)

            if step == test_start:
                # Retrain at the first test step is identical to the fixed E05 model.
                _score_and_record(experiment, seed, test_nodes, retrain_model, columns, threshold, predictions, by_step)
            step_nodes = test_nodes.loc[test_nodes["time_step"].eq(step)]
            _score_and_record(retrain_run, seed, step_nodes, retrain_model, columns, threshold, predictions, by_step)
            _score_and_record(refit_run, seed, step_nodes, refit_model, columns, threshold, predictions, by_step)
        print(f"Completed seed {seed} ({idx}/{len(seeds)}) in {perf_counter() - started:.1f}s", flush=True)

    run_order = {run: i for i, run in enumerate(runs)}
    by_step_df = pd.concat(by_step, ignore_index=True).sort_values(
        by=["run", "seed", "time_step"], key=lambda col: col.map(run_order) if col.name == "run" else col, ignore_index=True
    )
    max_gap = _verify_fixed_run(by_step_df, base / "reports/final_test_by_step.csv", experiment)
    print(f"Verified {experiment} against final_test_by_step.csv (max abs diff: {max_gap:.6e})")

    predictions_df = pd.concat(predictions, ignore_index=True)
    runs_df = _summarize_runs(predictions_df, by_step_df, runs, seeds, drift_step)
    pairs = [(retrain_run, experiment), (refit_run, experiment), (refit_run, retrain_run)]
    comparisons_df = pd.concat(
        [
            paired_bootstrap(period_df, a, b, samples=int(boot_cfg["samples"]), seed=int(boot_cfg["seed"])).assign(
                name=f"{a} - {b}", a=a, b=b, period=period_name
            )[COMP_COLS]
            for a, b in pairs
            for period_name, period_df in _periods(predictions_df, drift_step)
        ],
        ignore_index=True,
    )

    reports_dir = base / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    by_step_df.to_csv(reports_dir / "rolling_by_step.csv", index=False)
    runs_df.to_csv(reports_dir / "rolling_runs.csv", index=False)
    comparisons_df.to_csv(reports_dir / "rolling_comparisons.csv", index=False)

    mean_runs = runs_df.groupby(["period", "run"], sort=False, as_index=False)[RUN_COLS[3:]].mean()
    print("\nMean across seeds (rolling_runs.csv):\n" + mean_runs.to_string(index=False))
    print("\nPaired bootstrap comparisons (rolling_comparisons.csv):\n" + comparisons_df.to_string(index=False))


if __name__ == "__main__":
    main()
