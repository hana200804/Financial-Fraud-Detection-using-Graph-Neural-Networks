from __future__ import annotations

import argparse
import platform
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from finguard.models.baselines import load_model

if __package__:
    from .evaluate import _predict_positive_proba
    from .predict_test import _induced_edges, _model_files, _read_nodes
else:
    from evaluate import _predict_positive_proba
    from predict_test import _induced_edges, _model_files, _read_nodes

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def _cpu_name() -> str:
    try:
        description = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        description = ""
    for line in description.splitlines():
        key, _, name = line.partition(":")
        if key.strip() in {"model name", "Hardware"} and name.strip():
            return name.strip()
    return platform.processor() or platform.machine()


def _set_threads(model, threads: int) -> None:
    parallel = {
        key: threads for key in model.get_params() if key == "n_jobs" or key.endswith("__n_jobs")
    }
    if parallel:
        model.set_params(**parallel)
    if hasattr(model, "get_booster"):
        # A fitted booster keeps its own thread count.
        model.get_booster().set_param({"nthread": threads})


def _load_scorer(suite: str, path: Path, threads: int):
    if suite == "neural":
        import torch
        from finguard.models.neural import score

        artifact = torch.load(path, map_location="cpu", weights_only=True)
        return lambda nodes, edges: score(artifact, nodes, edges, device="cpu")

    artifact = load_model(path)
    model = artifact["model"]
    _set_threads(model, threads)
    if suite == "hybrid":
        from finguard.models.hybrid import score_hybrid

        return lambda nodes, edges: score_hybrid(artifact, nodes, edges, device="cpu")

    columns = artifact["columns"]
    return lambda nodes, _edges: _predict_positive_proba(model, nodes[columns])


def _snapshot_times(predict, nodes, edges, warmups: int, repeats: int) -> np.ndarray:
    for _ in range(warmups):
        predict(nodes, edges)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        predict(nodes, edges)
        times.append(perf_counter() - start)
    return np.asarray(times)


def main(
    argv: Sequence[str] | None = None, root: Path = ROOT, *, warmups: int = 3, repeats: int = 30
) -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU inference on a validation snapshot.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per model")
    args = parser.parse_args(argv)
    if args.threads < 1 or warmups < 0 or repeats < 1:
        parser.error("threads and repeats must be positive; warmups must be non-negative.")

    base = Path(root).resolve()
    models = _model_files(base)
    runs = sorted({run for run, _ in models})
    missing = [run for run in runs if (run, SEED) not in models]
    if missing:
        raise ValueError(f"Missing seed {SEED} for benchmark runs: {', '.join(missing)}")

    configs = base / "configs"
    data = yaml.safe_load((configs / "data.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    processed = base / data["processed_dir"]
    val = _read_nodes(processed, evaluation["split"]["val"])
    if val.empty:
        raise ValueError("Validation has no nodes to benchmark")
    step = val["time_step"].value_counts().sort_index().idxmax()
    snapshot = val.loc[val["time_step"].eq(step)]
    edges = _induced_edges(pd.read_parquet(processed / "edges.parquet"), snapshot)
    cpu = _cpu_name()

    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    results = []
    try:
        with threadpool_limits(limits=args.threads):
            for run in runs:
                suite, path = models[run, SEED]
                predict = _load_scorer(suite, path, args.threads)
                times = _snapshot_times(predict, snapshot, edges, warmups, repeats)
                median = float(np.median(times))
                results.append(
                    {
                        "run": run,
                        "snapshot_ms": median * 1000,
                        "snapshot_p95_ms": float(np.percentile(times, 95)) * 1000,
                        "transactions_per_second": len(snapshot) / median,
                        "model_mb": path.stat().st_size / 1_000_000,
                        "threads": args.threads,
                        "cpu": cpu,
                    }
                )
    finally:
        torch.set_num_threads(previous_threads)

    destination = base / "reports/inference_cost.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(destination, index=False)
    print(f"Benchmarked {len(results)} models on validation step {step} ({len(snapshot)} nodes)")


if __name__ == "__main__":
    main()
