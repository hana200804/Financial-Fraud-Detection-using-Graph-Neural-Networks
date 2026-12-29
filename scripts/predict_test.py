from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.metrics import compute_metrics
from finguard.evaluation.report import format_summary, write_reports
from finguard.evaluation.temporal import metrics_by_step

if __package__:
    from .evaluate import _load_and_score
else:
    from evaluate import _load_and_score

ROOT = Path(__file__).resolve().parents[1]
PREDICTION_COLUMNS = ["run", "seed", "tx_id", "time_step", "label", "score", "threshold"]


def _run_name(experiment: str, mode: str | None = None) -> str:
    return experiment if mode is None else f"{experiment}/{mode}"


def _model_files(base: Path) -> dict[tuple[str, int], tuple[str, Path]]:
    directory = base / "models"
    suites = [
        ("baseline", directory, ".joblib"),
        ("neural", directory, ".pt"),
        ("hybrid", directory / "hybrid", ".hybrid.joblib"),
    ]
    models = {}
    for suite, model_dir, suffix in suites:
        for path in sorted(model_dir.glob(f"*{suffix}")):
            prefix, _, seed = path.name.removesuffix(suffix).rpartition("_seed")
            if not prefix or not seed.isdecimal():
                raise ValueError(f"Invalid model filename: {path}")
            if suite == "hybrid":
                experiment, _, mode = prefix.partition("_")
                if not experiment or not mode:
                    raise ValueError(f"Hybrid model filename must include its mode: {path}")
                prefix = _run_name(experiment, mode)
            key = prefix, int(seed)
            if key in models:
                raise ValueError(f"Duplicate model for {prefix}, seed {seed}: {path}")
            models[key] = suite, path
    if not models:
        raise FileNotFoundError(f"No model files found in {directory}")
    return models


def _check_seeds(models: dict, expected: Sequence[int], selected: str) -> None:
    runs = sorted({run for run, _ in models} | {selected})
    missing = {run: [seed for seed in expected if (run, seed) not in models] for run in runs}
    problems = [f"{run}: {', '.join(map(str, seeds))}" for run, seeds in missing.items() if seeds]
    if problems:
        raise ValueError(f"Missing seeds for model runs: {'; '.join(problems)}")


def _read_nodes(processed: Path, bounds: Sequence[int]) -> pd.DataFrame:
    start, end = bounds
    return pd.read_parquet(
        processed / "nodes.parquet",
        filters=[("time_step", ">=", start), ("time_step", "<=", end)],
    )


def _induced_edges(edges: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    ids = nodes["tx_id"]
    return edges.loc[edges["src"].isin(ids) & edges["dst"].isin(ids)]


def _score_saved(
    suite: str,
    path: Path,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    labelled: pd.DataFrame,
    device: str,
) -> tuple[dict, np.ndarray]:
    if suite != "hybrid":
        return _load_and_score(suite, path, nodes, edges, labelled, device)

    from finguard.models.hybrid import score_hybrid

    artifact = joblib.load(path)
    scores = score_hybrid(artifact, nodes, edges, device).loc[labelled.index]
    return artifact, scores.to_numpy(dtype=np.float64)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Score saved FinGuard runs on the final split.")
    parser.add_argument("--unlock-test", action="store_true", help="Allow final test evaluation")
    args = parser.parse_args(argv)
    if not args.unlock_test:
        parser.error("The test split is locked. Pass --unlock-test after freezing the selection.")

    base = Path(root).resolve()
    configs = base / "configs"
    final = yaml.safe_load((configs / "final.yaml").read_text(encoding="utf-8")) or {}
    selected = final.get("selected")
    if selected is None:
        parser.error("configs/final.yaml must have a non-null selected model.")
    selected_run = _run_name(selected["experiment"], selected.get("mode"))

    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    models = _model_files(base)
    _check_seeds(models, evaluation["seeds"], selected_run)
    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    processed = base / data["processed_dir"]
    nodes = _read_nodes(processed, evaluation["split"]["test"])
    edges = _induced_edges(pd.read_parquet(processed / "edges.parquet"), nodes)
    labelled = nodes.loc[nodes["label"].isin([0, 1])]
    transactions = labelled[["tx_id", "time_step", "label"]].astype("int64")

    device = "cpu"
    if any(suite != "baseline" for suite, _ in models.values()):
        import torch

        if torch.cuda.is_available():
            device = "cuda"

    predictions, runs, by_step = [], [], []
    for (run, seed), (suite, path) in sorted(models.items()):
        metadata, scores = _score_saved(suite, path, nodes, edges, labelled, device)
        saved_run = _run_name(metadata["experiment"], metadata.get("mode"))
        if (saved_run, int(metadata["seed"])) != (run, seed):
            raise ValueError(f"Model metadata does not match {run}, seed {seed}: {path}")
        threshold = float(metadata["threshold"])
        metrics = compute_metrics(
            transactions["label"], scores, threshold, evaluation["max_fpr"], evaluation["top_k"]
        )
        predictions.append(
            transactions.assign(run=run, seed=np.int64(seed), score=scores, threshold=threshold)[
                PREDICTION_COLUMNS
            ]
        )
        runs.append({"run": run, "seed": seed, **metrics})
        per_step = metrics_by_step(
            transactions["time_step"], transactions["label"], scores, threshold
        )
        by_step.append(per_step.assign(run=run, seed=seed))

    destination = base / "data/predictions/test_scores.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging) / destination.name
        pd.concat(predictions, ignore_index=True).to_parquet(path, index=False)
        path.replace(destination)

    summary = write_reports(
        pd.DataFrame(runs),
        pd.concat(by_step, ignore_index=True),
        ["run"],
        base / "reports",
        "final_test",
    )
    print(f"Evaluated {len(runs)} saved models. Frozen selection: {selected_run}")
    print(format_summary(summary, ["run"]))


if __name__ == "__main__":
    main()
