import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from finguard.evaluation.metrics import compute_metrics
from finguard.ibm.columns import feature_columns
from finguard.ibm.gnn import score_edges, train_edges
from finguard.models import baselines

ROOT = Path(__file__).resolve().parents[1]


def experiment_ids(parser, requested, experiments):
    selected = list(dict.fromkeys(requested or experiments))
    unknown = [experiment for experiment in selected if experiment not in experiments]
    if unknown:
        parser.error(f"unknown experiment IDs: {', '.join(unknown)}")
    return selected


def model_path(root, experiment, seed, kind):
    suffix = ".joblib" if kind == "xgboost" else ".pt"
    return root / "models" / "ibm" / f"{experiment}_seed{seed}{suffix}"


def read_inputs(processed, columns, first_day, last_day, *, message_passing=True):
    filters = [("time_step", ">=", first_day), ("time_step", "<=", last_day)]
    tx_columns = ["tx_id", "time_step", "split", "label"]
    if message_passing:
        tx_columns += ["src", "dst"]
    tx = pd.read_parquet(
        processed / "transactions.parquet", engine="pyarrow", columns=tx_columns, filters=filters
    )
    features = pd.read_parquet(
        processed / "features.parquet", engine="pyarrow", columns=["tx_id", "time_step", *columns],
        filters=filters,
    )
    if not np.array_equal(tx["tx_id"], features.pop("tx_id")):
        raise ValueError("Transactions and features have different tx_id row order")
    if not np.array_equal(tx["time_step"], features.pop("time_step")):
        raise ValueError("Transactions and features have different time_step values")
    return tx, features


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train and log IBM AML validation runs.")
    parser.add_argument("--experiments", nargs="+", metavar="ID", help="Experiment IDs to run")
    parser.add_argument("--seeds", nargs="+", type=int, metavar="SEED")
    parser.add_argument("--max-epochs", type=int, help="Override the neural epoch cap")
    args = parser.parse_args(argv)
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error("--max-epochs must be positive")

    configs = root / "configs"
    config = yaml.safe_load((configs / "ibm.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    experiments = config["experiments"]
    selected = experiment_ids(parser, args.experiments, experiments)
    seeds = list(dict.fromkeys(args.seeds or evaluation["seeds"]))
    first_day = config["split"]["train"][0]
    val_first, val_last = config["split"]["val"]
    val_days = list(range(val_first, val_last + 1))
    window_days = config["window_days"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from finguard.tracking.mlflow_tracker import log_run, start_experiment

    start_experiment(root, "finguard-ibm")
    for experiment in selected:
        spec = experiments[experiment]
        kind = spec["model"]
        columns = feature_columns(spec["features"], spec.get("payment_format", True))
        tree = kind == "xgboost"
        params = dict(config["params"]["xgboost" if tree else "neural"])
        if tree and device == "cuda":
            params["device"] = device
            # Release memory cached by PyTorch for XGBoost's CUDA allocator.
            torch.cuda.empty_cache()
        if not tree and args.max_epochs is not None:
            params["max_epochs"] = args.max_epochs
        tx, features = read_inputs(
            root / config["processed_dir"], columns, first_day, val_last,
            message_passing=kind in {"gine", "gine_bi"},
        )
        if not tx["split"].isin(["train", "val"]).all():
            raise ValueError("Training data must only contain train and val rows")
        val = tx["split"].eq("val").to_numpy()
        val_labels = tx.loc[val, "label"]
        if tree:
            training = features.assign(split=tx["split"].to_numpy(), label=tx["label"].to_numpy())
            x_val = features.loc[val, columns]

        for seed in seeds:
            started = perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if tree:
                result = baselines.train(training, kind, columns, params, seed)
                model = result["model"]
                scores = model.predict_proba(x_val)[:, 1]
                trees = model.best_iteration + 1
                extra_metrics = {"best_iteration": trees - 1}
                progress = f"trees={trees}"
            else:
                result = train_edges(tx, features, kind, columns, params, window_days, seed, device)
                scores = score_edges(result, tx, features, val_days, device)
                extra_metrics = {key: result[key] for key in ("best_epoch", "epochs_run")}
                progress = f"epochs={result['best_epoch']}/{result['epochs_run']}"
            threshold = result["threshold"]
            metrics = compute_metrics(
                val_labels, scores, threshold, config["max_fpr"], config["top_k"]
            )
            peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
            path = model_path(root, experiment, seed, kind)
            path.parent.mkdir(parents=True, exist_ok=True)
            artifact = {**result, "experiment": experiment, "seed": seed}
            run_params = {**params, **spec, "n_features": len(columns), "seed": seed, "threshold": threshold}
            if not tree:
                run_params["window_days"] = window_days
            with TemporaryDirectory(dir=path.parent) as staging:
                temporary = Path(staging) / path.name
                if tree:
                    baselines.save_model(artifact, temporary)
                else:
                    torch.save(artifact, temporary)
                log_run(
                    path.stem, run_params, {**metrics, **extra_metrics},
                    {"experiment": experiment, "split": "val"},
                )
                temporary.replace(path)
            print(
                f"{experiment} seed={seed} AP={metrics['average_precision']:.12f} "
                f"F1={metrics['f1']:.12f} {progress} time={perf_counter() - started:.1f}s "
                f"torch_gpu_peak={peak / (1024 ** 2):.1f}MiB",
                flush=True,
            )
            del artifact, result, scores
            if tree:
                del model

        del tx, features
        if tree:
            del training, x_val


if __name__ == "__main__":
    main()
