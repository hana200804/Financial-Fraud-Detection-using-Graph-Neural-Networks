from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import yaml

from finguard.data.preprocessing import feature_columns, load_processed
from finguard.data.rewire import rewire
from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.report import METRIC_NAMES, format_summary, write_reports
from finguard.evaluation.temporal import metrics_by_step
from finguard.models.neural import score, train_neural
from finguard.tracking.mlflow_tracker import log_run, start_experiment

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Run FinGuard validation ablation experiments.")
    parser.add_argument(
        "--variants",
        nargs="+",
        metavar="NAME",
        help="Variant names from configs/ablation.yaml to run (default: all).",
    )
    args = parser.parse_args(argv)

    base_dir = Path(root).resolve()
    configs = base_dir / "configs"
    ablation_cfg = yaml.safe_load((configs / "ablation.yaml").read_text(encoding="utf-8"))
    base_exp = ablation_cfg.get("base")
    if base_exp is None:
        raise ValueError("Set base after week 3")

    variants = ablation_cfg["variants"]
    selected = list(dict.fromkeys(args.variants or variants))
    unknown = [name for name in selected if name not in variants]
    if unknown:
        parser.error(f"unknown variant names: {', '.join(unknown)}")

    neural_cfg = yaml.safe_load((configs / "neural.yaml").read_text(encoding="utf-8"))
    if base_exp not in neural_cfg["experiments"]:
        raise ValueError(f"Unknown base experiment in configs/neural.yaml: {base_exp}")
    base_spec = neural_cfg["experiments"][base_exp]
    kind = str(base_spec["model"])
    features = str(base_spec["features"])
    columns = feature_columns(features)
    base_params = dict(neural_cfg["params"])

    data_cfg = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))

    start = perf_counter()
    nodes, edges = load_processed(base_dir / data_cfg["processed_dir"], eval_cfg["split"])
    # Drop held-out test rows and edges immediately after loading.
    nodes = nodes.loc[nodes["split"].ne("test")]
    kept_tx = set(nodes["tx_id"].tolist())
    edges = edges.loc[edges["src"].isin(kept_tx) & edges["dst"].isin(kept_tx)]

    val_nodes = nodes.loc[nodes["split"].eq("val")]
    val_labelled = val_nodes["label"].isin([0, 1])
    y_val = val_nodes.loc[val_labelled, "label"]
    val_steps = val_nodes.loc[val_labelled, "time_step"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Base: {base_exp} ({kind}, {features}) | Device: {device}")
    start_experiment(base_dir, "finguard-ablation")

    run_rows = []
    step_frames = []
    for variant in selected:
        spec = variants[variant] or {}
        edge_mode = spec.get("edges")
        # Copy shared parameters so overrides never leak into later variants.
        params = {**base_params, **(spec.get("params") or {})}

        for seed in eval_cfg["seeds"]:
            run_edges = edges if edge_mode is None else rewire(nodes, edges, edge_mode, seed)
            artifact = train_neural(nodes, run_edges, kind, columns, params, seed, device)
            scores = score(artifact, val_nodes, run_edges, device).loc[val_labelled]
            threshold = float(artifact["threshold"])

            metrics = compute_metrics(
                y_val, scores, threshold, eval_cfg["max_fpr"], eval_cfg["top_k"]
            )
            step_df = metrics_by_step(val_steps, y_val, scores, threshold)
            step_df.insert(0, "seed", seed)
            step_df.insert(0, "variant", variant)
            step_frames.append(step_df)

            run_params = {
                **params,
                "base": base_exp,
                "model": kind,
                "features": features,
                "n_features": len(columns),
                "edges": edge_mode or "original",
                "seed": seed,
                "threshold": threshold,
                "device": device,
            }
            run_metrics = {
                **metrics,
                "best_epoch": float(artifact["best_epoch"]),
                "epochs_run": float(artifact["epochs_run"]),
            }
            log_run(
                f"{variant}_seed{seed}",
                run_params,
                run_metrics,
                {"variant": variant, "split": "val"},
            )

            run_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    **metrics,
                    "best_epoch": int(artifact["best_epoch"]),
                    "epochs_run": int(artifact["epochs_run"]),
                }
            )
            print(
                f"{variant} seed={seed} AP={metrics['average_precision']:.12f} "
                f"F1={metrics['f1']:.12f} best_epoch={artifact['best_epoch']} "
                f"epochs_run={artifact['epochs_run']}"
            )

    runs_columns = ["variant", "seed", *METRIC_NAMES, "best_epoch", "epochs_run"]
    runs_df = pd.DataFrame(run_rows, columns=runs_columns)
    by_step_df = pd.concat(step_frames, ignore_index=True)
    summary_df = write_reports(
        runs_df, by_step_df, ["variant"], base_dir / "reports", "ablation_val"
    )
    print(f"Completed {len(runs_df)} runs in {perf_counter() - start:.1f}s")
    print(format_summary(summary_df, ["variant"]))


if __name__ == "__main__":
    main()
