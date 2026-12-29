import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
import torch
import yaml

from finguard.data.preprocessing import load_processed
from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.report import METRIC_NAMES, format_summary, write_reports
from finguard.evaluation.temporal import metrics_by_step
from finguard.models.hybrid import score_hybrid, train_hybrid
from finguard.tracking.mlflow_tracker import log_run, start_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Train and log FinGuard hybrid validation runs.")
    parser.add_argument("--experiments", nargs="+", metavar="ID", help="Experiment IDs to run")
    args = parser.parse_args(argv)
    configs = root / "configs"
    config = yaml.safe_load((configs / "hybrid.yaml").read_text(encoding="utf-8"))
    controls = config["controls"]
    experiments = {**config["experiments"], **controls}
    selected = list(dict.fromkeys(args.experiments or experiments))
    unknown = [experiment for experiment in selected if experiment not in experiments]
    if unknown:
        parser.error(f"unknown experiment IDs: {', '.join(unknown)}")

    neural = yaml.safe_load((configs / "neural.yaml").read_text(encoding="utf-8"))["params"]
    baseline = yaml.safe_load((configs / "baseline.yaml").read_text(encoding="utf-8"))
    forest = baseline["params"]["random_forest"]
    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    start = perf_counter()
    nodes, edges = load_processed(root / data["processed_dir"], evaluation["split"])
    nodes = nodes.loc[nodes["split"].ne("test")]
    val = nodes.loc[nodes["split"].eq("val")]
    labelled = val["label"].isin([0, 1])
    y_val = val.loc[labelled, "label"]
    val_steps = val.loc[labelled, "time_step"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model_dir = root / "models" / "hybrid"
    model_dir.mkdir(parents=True, exist_ok=True)
    start_experiment(root, "finguard-hybrid")
    runs, by_step = [], []
    for experiment in selected:
        spec = experiments[experiment]
        modes = ["holdout"] if experiment in controls else config["modes"]
        for mode in modes:
            for seed in evaluation["seeds"]:
                result = train_hybrid(
                    nodes, edges, spec, mode, config, neural, forest, seed, device
                )
                key = {"experiment": experiment, "mode": mode, "seed": seed}
                run_name = f"{experiment}_{mode}_seed{seed}"
                with TemporaryDirectory(dir=model_dir) as staging:
                    path = Path(staging) / f"{run_name}.hybrid.joblib"
                    joblib.dump({**key, **result}, path)
                    saved = joblib.load(path)
                    scores = score_hybrid(saved, val, edges, device).loc[labelled]
                    threshold = saved["threshold"]
                    metrics = compute_metrics(
                        y_val, scores, threshold, evaluation["max_fpr"], evaluation["top_k"]
                    )
                    per_step = metrics_by_step(val_steps, y_val, scores, threshold)
                    run_params = {
                        **forest,
                        "model": "random_forest",
                        "features": spec["features"],
                        "n_features": len(saved["columns"]),
                        "seed": seed,
                        "threshold": threshold,
                        "device": device,
                    }
                    if saved["gnn"] is not None:
                        run_params["gnn"] = saved["gnn"]["kind"]
                        run_params.update({f"gnn_{name}": value for name, value in neural.items()})
                    tags = {"experiment": experiment, "mode": mode, "split": "val"}
                    log_run(run_name, run_params, metrics, tags)
                    path.replace(model_dir / path.name)

                runs.append({**key, **metrics})
                by_step.append(per_step.assign(**key))
                print(
                    f"{experiment} mode={mode} seed={seed} "
                    f"AP={metrics['average_precision']:.12f} F1={metrics['f1']:.12f}"
                )

    keys = ["experiment", "mode"]
    summary = write_reports(
        pd.DataFrame(runs, columns=[*keys, "seed", *METRIC_NAMES]),
        pd.concat(by_step, ignore_index=True),
        keys,
        root / "reports",
        "hybrid_val",
    )
    print(format_summary(summary, keys))
    print(f"Completed {len(runs)} runs in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
