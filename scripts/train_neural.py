import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml

from finguard.data.preprocessing import feature_columns, load_processed
from finguard.evaluation.metrics import compute_metrics
from finguard.models.neural import score, train_neural
from finguard.tracking.mlflow_tracker import log_run, start_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train and log FinGuard validation neural models.")
    parser.add_argument("--experiments", nargs="+", metavar="ID", help="Experiment IDs to run")
    args = parser.parse_args(argv)
    configs = root / "configs"
    neural = yaml.safe_load((configs / "neural.yaml").read_text(encoding="utf-8"))
    experiments = neural["experiments"]
    selected = list(dict.fromkeys(args.experiments or experiments))
    unknown = [experiment for experiment in selected if experiment not in experiments]
    if unknown:
        parser.error(f"unknown experiment IDs: {', '.join(unknown)}")

    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    start = perf_counter()
    nodes, edges = load_processed(root / data["processed_dir"], evaluation["split"])
    nodes = nodes.loc[nodes["split"].ne("test")]
    val = nodes.loc[nodes["split"].eq("val")]
    val_labelled = val["label"].isin([0, 1])
    y_val = val.loc[val_labelled, "label"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    start_experiment(root, "finguard-neural")
    run_count = 0
    for experiment in selected:
        spec = experiments[experiment]
        kind, features = spec["model"], spec["features"]
        columns = feature_columns(features)
        params = neural["params"]
        for seed in evaluation["seeds"]:
            result = train_neural(nodes, edges, kind, columns, params, seed, device)
            artifact = {"experiment": experiment, **result}
            run_name = f"{experiment}_seed{seed}"
            with TemporaryDirectory(dir=model_dir) as staging:
                path = Path(staging) / f"{run_name}.pt"
                torch.save(artifact, path)
                saved = torch.load(path, map_location="cpu", weights_only=True)
                scores = score(saved, val, edges, device).loc[val_labelled]
                threshold = saved["threshold"]
                metrics = compute_metrics(
                    y_val, scores, threshold, evaluation["max_fpr"], evaluation["top_k"]
                )
                metrics.update(
                    best_epoch=float(saved["best_epoch"]), epochs_run=float(saved["epochs_run"])
                )
                run_params = {
                    **params,
                    "model": kind,
                    "features": features,
                    "n_features": len(columns),
                    "seed": seed,
                    "threshold": threshold,
                    "device": device,
                }
                log_run(run_name, run_params, metrics, {"experiment": experiment, "split": "val"})
                path.replace(model_dir / path.name)

            run_count += 1
            print(
                f"{experiment} seed={seed} AP={metrics['average_precision']:.12f} "
                f"F1={metrics['f1']:.12f} best_epoch={saved['best_epoch']} "
                f"epochs_run={saved['epochs_run']}"
            )

    print(f"Completed {run_count} runs in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
