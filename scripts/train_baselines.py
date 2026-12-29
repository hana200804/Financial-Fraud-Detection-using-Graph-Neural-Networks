import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import yaml

from finguard.data.preprocessing import feature_columns, labelled, load_processed
from finguard.evaluation.metrics import compute_metrics
from finguard.models.baselines import train
from finguard.tracking.mlflow_tracker import log_run, start_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train and log FinGuard validation baselines.")
    parser.add_argument("--experiments", nargs="+", metavar="ID", help="Experiment IDs to run")
    args = parser.parse_args(argv)
    configs = root / "configs"
    baseline = yaml.safe_load((configs / "baseline.yaml").read_text(encoding="utf-8"))
    experiments = baseline["experiments"]
    selected = list(dict.fromkeys(args.experiments or experiments))
    unknown = [experiment for experiment in selected if experiment not in experiments]
    if unknown:
        parser.error(f"unknown experiment IDs: {', '.join(unknown)}")

    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    start = perf_counter()
    nodes, _ = load_processed(root / data["processed_dir"], evaluation["split"])
    nodes = nodes.loc[nodes["split"].ne("test")]

    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    start_experiment(root, "finguard-baselines")
    run_count = 0
    for experiment in selected:
        spec = experiments[experiment]
        kind, features = spec["model"], spec["features"]
        columns = feature_columns(features, spec["with_time_step"])
        params = baseline["params"][kind]
        x_val, y_val = labelled(nodes, "val", columns)
        for seed in evaluation["seeds"]:
            result = train(nodes, kind, columns, params, seed)
            model = result["model"]
            threshold = result["threshold"]
            scores = model.predict_proba(x_val)[:, 1]
            metrics = compute_metrics(
                y_val, scores, threshold, evaluation["max_fpr"], evaluation["top_k"]
            )
            if kind == "xgboost":
                metrics["best_iteration"] = float(model.best_iteration)

            run_name = f"{experiment}_seed{seed}"
            artifact = {"experiment": experiment, "seed": seed, **result}
            run_params = {
                **params,
                **spec,
                "n_features": len(columns),
                "seed": seed,
                "threshold": threshold,
            }
            tags = {"experiment": experiment, "split": "val"}
            with TemporaryDirectory(dir=model_dir) as staging:
                path = Path(staging) / f"{run_name}.joblib"
                joblib.dump(artifact, path)
                log_run(run_name, run_params, metrics, tags)
                path.replace(model_dir / path.name)

            run_count += 1
            print(
                f"{experiment} seed={seed} AP={metrics['average_precision']:.12f} "
                f"F1={metrics['f1']:.12f}"
            )

    print(f"Completed {run_count} runs in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
