"""Run the locked R4 event GNN experiment on the HI-Small replay."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from finguard.evaluation.queue import review_rank
from finguard.ibm.columns import TX_FEATURES
from finguard.replay.event_gnn import EventGNN, EventGraph, ScorePlan, build_neighbours

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
PILOT_PARAMS = ("hidden", "lr", "negatives")
MIB = 2**20
FEATURE_BATCH_ROWS = 65_536


def peak_ram_mib() -> float:
    try:
        import resource
    except ImportError:  # Windows, where only the tests run
        return 0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def write_result(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        if path.suffix == ".csv":
            frame.to_csv(temporary, index=False)
        else:
            frame.to_parquet(temporary, index=False)
        temporary.replace(path)


def check_settings(path: Path, settings: dict) -> None:
    """Save the settings of a run, or refuse to resume scores that were made with other ones."""
    text = json.dumps(settings, indent=2, sort_keys=True)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Saved scores were made with other settings. Delete {path.parent} to start again")


def read_features(data: Path, tx: pd.DataFrame, blocks, amount_fit) -> np.ndarray:
    keys = [tx[name].to_numpy() for name in KEYS]
    fit_rows = tx["time_step"].between(*amount_fit).to_numpy()
    if any(block != "tx" for block in blocks) and not fit_rows.any():
        raise ValueError(f"No transactions in amount_fit days {amount_fit}")

    # Read each block in batches into its final columns so even the wide graph uses one matrix.
    with ExitStack() as stack:
        files = [stack.enter_context(pq.ParquetFile(data / f"{block}.parquet")) for block in blocks]
        columns = [
            TX_FEATURES if block == "tx" else [name for name in file.schema_arrow.names if name not in KEYS]
            for block, file in zip(blocks, files, strict=True)
        ]
        values = np.empty((len(tx), sum(map(len, columns))), dtype=np.float32)
        offset = 0
        for block, file, names in zip(blocks, files, columns, strict=True):
            mismatch = f"{block}.parquet and transactions.parquet have different rows"
            if file.metadata.num_rows != len(tx) or not set(KEYS).issubset(file.schema_arrow.names):
                raise ValueError(mismatch)
            start = 0
            for batch in file.iter_batches(batch_size=FEATURE_BATCH_ROWS, columns=[*KEYS, *names]):
                stop = start + batch.num_rows
                if any(
                    not np.array_equal(batch[name].to_numpy(zero_copy_only=False), key[start:stop])
                    for name, key in zip(KEYS, keys, strict=True)
                ):
                    raise ValueError(mismatch)
                for index, name in enumerate(names, start=offset):
                    column = batch[name].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    if not np.isfinite(column).all():
                        raise ValueError(f"Non-finite values in {block}.parquet column {name}")
                    target = values[start:stop, index]
                    if block == "tx":
                        target[:] = column
                    else:
                        np.arcsinh(column, out=target)
                start = stop

            if block != "tx":
                view = values[:, offset:offset + len(names)]
                # Fit one column at a time to avoid copying all fit rows of the block.
                mean = np.empty(len(names), dtype=np.float64)
                scale = np.empty_like(mean)
                for index in range(len(names)):
                    sample = view[fit_rows, index].astype(np.float64)
                    mean[index] = sample.mean()
                    scale[index] = sample.std() or 1.0
                for start in range(0, len(tx), FEATURE_BATCH_ROWS):
                    batch = view[start:start + FEATURE_BATCH_ROWS]
                    normalized = batch - mean
                    normalized /= scale
                    with np.errstate(over="ignore"):
                        batch[:] = normalized
                    invalid = np.flatnonzero(~np.isfinite(batch).all(axis=0))
                    if invalid.size:
                        raise ValueError(f"Non-finite values in {block}.parquet column {names[invalid[0]]}")
            offset += len(names)
    return values


def load_graph(data, tx, options, window, device, *, blocks=("tx",), amount_fit=(1, 4)) -> EventGraph:
    values = read_features(data, tx, blocks, amount_fit)
    minute, src, dst = (tx[name].to_numpy(copy=True) for name in ("minute", "src", "dst"))
    neighbours = build_neighbours(minute, src, dst, tx["tx_id"], options["neighbours"], window)
    return EventGraph(values, minute, src, dst, neighbours, device)


def read_labels(data: Path, tx: pd.DataFrame, last_day: int, *, only_none=False) -> np.ndarray:
    filters = [("time_step", ">=", 1), ("time_step", "<=", last_day)]
    columns = [*KEYS, "label"]
    if only_none:
        columns.append("attempt")
    block = pd.read_parquet(data / "transactions.parquet", columns=columns, filters=filters)
    keep = tx["time_step"].between(1, last_day)
    if not block[KEYS].reset_index(drop=True).equals(tx.loc[keep, KEYS].reset_index(drop=True)):
        raise ValueError(f"Label rows do not match replay rows through day {last_day}")
    known = block["label"]
    if only_none:
        eligible = block["attempt"].isin(["", "NONE"])
        if not known[eligible].isin([0, 1]).all():
            raise ValueError("NONE training requires binary labels")
        known = known.where(eligible, -1)
    elif not known.isin([0, 1]).all():
        raise ValueError("R4 requires binary HI-Small labels")
    label = np.full(len(tx), -1, dtype=np.int8)
    label[keep.to_numpy()] = known.to_numpy()
    return label


class Fold(NamedTuple):
    positive: np.ndarray
    negative: np.ndarray
    validation: ScorePlan
    val_labels: np.ndarray


def make_fold(graph, days, labels, score_day, *, only_none=False) -> Fold:
    training = (days >= 1) & (days <= score_day - 2)
    pos = np.flatnonzero(training & (labels == 1))
    neg = np.flatnonzero(training & (labels == 0))
    validation = days == score_day - 1
    if only_none:
        validation &= labels >= 0
    val = np.flatnonzero(validation)
    if not len(pos) or not len(neg) or np.unique(labels[val]).tolist() != [0, 1]:
        raise ValueError(f"Fold {score_day} needs both classes in training and validation")
    return Fold(pos, neg, graph.plan(torch.as_tensor(val, device=graph.features.device)), labels[val])


def score(model, graph, plan, batch_size) -> np.ndarray:
    model.eval()
    with torch.autocast(graph.features.device.type, enabled=graph.features.is_cuda):
        return model.score(graph, plan, batch_size * 8).cpu().numpy()


def fit(graph: EventGraph, fold: Fold, options: dict, seed: int, name: str, target=None):
    started = perf_counter()
    device = graph.features.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EventGNN(graph.features.shape[1], options["hidden"], options["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)
    batch_size = options["batch_size"]
    n_neg = min(len(fold.negative), len(fold.positive) * options["negatives"])
    targets = torch.as_tensor(
        np.r_[np.ones(len(fold.positive), dtype=np.float32), np.zeros(n_neg, dtype=np.float32)], device=device
    )
    best_ap = -np.inf
    for epoch in range(1, options["max_epochs"] + 1):
        model.train()
        negative = rng.choice(fold.negative, size=n_neg, replace=False)
        rows = torch.as_tensor(np.r_[fold.positive, negative], device=device)
        order = torch.as_tensor(rng.permutation(len(rows)), device=device)
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                logits = model(graph, rows[batch])
                loss = F.binary_cross_entropy_with_logits(logits, targets[batch])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        ap = average_precision_score(fold.val_labels, score(model, graph, fold.validation, batch_size))
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            if target is not None:
                best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= options["patience"]:
            break

    predictions = None
    if target is not None:
        model.load_state_dict(best_state)
        predictions = score(model, graph, target, batch_size)
    seconds = perf_counter() - started
    ram = peak_ram_mib()
    gpu = torch.cuda.max_memory_reserved(device) / MIB if cuda else 0
    metrics = {"best_epoch": best_epoch, "val_ap": best_ap, "seconds": seconds,
               "peak_ram_mib": ram, "peak_gpu_mib": gpu}
    print(f"{name} epoch={best_epoch}/{epoch} val_ap={best_ap:.6f} time={seconds:.1f}s "
          f"peak_ram={ram:.0f} MiB peak_gpu={gpu:.0f} MiB", flush=True)
    return metrics, predictions


def run_pilot(options, tx, data, path, get_graph, *, only_none=False):
    pilot = options["pilot"]
    grid = list(product(*(pilot[key] for key in PILOT_PARAMS)))
    cutoff, seed = pilot["score_day"], pilot["seed"]
    records = []
    if path.exists():
        records = pd.read_csv(path, converters={"val_ap": float, "lr": float}).to_dict("records")
    recorded = [tuple(row[key] for key in PILOT_PARAMS) for row in records]
    if recorded != grid[:len(records)] or any(
        row["seed"] != seed or row["validation_day"] != cutoff - 1 or not np.isfinite(row["val_ap"])
        for row in records
    ):
        raise ValueError(f"Pilot CSV does not match the locked pilot: {path}")
    if len(records) == len(grid):
        print(f"Skip completed pilot ({len(grid)} trials)", flush=True)
    else:
        labels = read_labels(data, tx, cutoff - 1, only_none=only_none)
        graph = get_graph()
        fold = make_fold(graph, tx["time_step"].to_numpy(), labels, cutoff, only_none=only_none)
        for index, values in enumerate(grid[len(records):], start=len(records) + 1):
            params = dict(zip(PILOT_PARAMS, values, strict=True))
            stats, _ = fit(graph, fold, options | params, seed, f"pilot {index}/{len(grid)} {params}")
            records.append(params | {"seed": seed, "validation_day": cutoff - 1} | stats)
            write_result(pd.DataFrame(records), path)
    best = max(records, key=lambda row: row["val_ap"])
    return {key: best[key] for key in PILOT_PARAMS}


def check_scores(scores, keys, columns, path):
    if scores.columns.tolist() != [*KEYS, *columns] or not scores[KEYS].equals(keys.reset_index(drop=True)):
        raise ValueError(f"Prediction rows or columns do not match the replay: {path}")
    if not np.isfinite(scores[columns].to_numpy()).all():
        raise ValueError(f"Non-finite prediction scores: {path}")


def run_main(options, tx, data, destination, folder, days, seeds, get_graph, *, run="gnn", only_none=False):
    gnn_path = destination / f"{run}.parquet"
    columns = [f"seed_{seed}" for seed in seeds]
    scores = tx.loc[tx["time_step"].isin(days), KEYS].copy()
    if gnn_path.exists():
        result = pd.read_parquet(gnn_path)
        check_scores(result, scores, columns, gnn_path)
        print(f"Skip completed {run} ({len(days) * len(seeds)} runs)", flush=True)
        return result

    day_values = tx["time_step"].to_numpy()
    labels = None
    for column in columns:
        scores[column] = np.float32(np.nan)
    for day in days:
        subset = tx.loc[tx["time_step"] == day, KEYS]
        if subset.empty:
            raise ValueError(f"No transactions on score day {day}")
        fold = None
        for seed, column in zip(seeds, columns, strict=True):
            name = f"{run} day={day} seed={seed}"
            path = folder / f"day_{day}_{column}.parquet"
            if path.exists():
                part = pd.read_parquet(path)
                check_scores(part, subset, [column], path)
                predictions = part[column].to_numpy()
                print(f"Skip completed {name}", flush=True)
            else:
                if fold is None:
                    if only_none:
                        labels = read_labels(data, tx, day - 1, only_none=True)
                    elif labels is None:
                        labels = read_labels(data, tx, max(days) - 1)
                    graph = get_graph()
                    fold = make_fold(graph, day_values, labels, day, only_none=only_none)
                    target = graph.plan(torch.as_tensor(subset.index.to_numpy(copy=True), device=graph.features.device))
                _, predictions = fit(graph, fold, options, seed, name, target)
                write_result(subset.assign(**{column: predictions}), path)
            scores.loc[subset.index, column] = predictions

    scores = scores.reset_index(drop=True)
    check_scores(scores, tx.loc[tx["time_step"].isin(days), KEYS], columns, gnn_path)
    write_result(scores, gnn_path)
    return scores


def write_blend(gnn, destination):
    columns = gnn.columns[len(KEYS):].tolist()
    minute_path = destination / "minute.parquet"
    minute = pd.read_parquet(minute_path)
    check_scores(minute, gnn[KEYS], columns, minute_path)
    blend = gnn[KEYS].copy()
    period, tx_id = blend["time_step"], blend["tx_id"]
    for column in columns:
        blend[column] = -0.5 * (review_rank(period, tx_id, gnn[column]) + review_rank(period, tx_id, minute[column]))
    write_result(blend, destination / "blend.parquet")


def run_experiment(root, config, seeds, device, window, *, run="gnn", blocks=("tx",), only_none=False):
    options = config["gnn"]
    if options["layers"] != 2:
        raise ValueError("The event GNN uses two message-passing layers")
    days = config["folds"]["score_days"]
    replay = config["replay"]
    data = root / replay["processed_dir"]
    destination = root / "data/predictions/research"
    tx = pd.read_parquet(data / "transactions.parquet", columns=[*KEYS, "minute", "src", "dst"])
    tx = tx.reset_index(drop=True)
    graph = None

    def get_graph():
        nonlocal graph
        if graph is None:
            started = perf_counter()
            graph = load_graph(
                data, tx, options, window, device, blocks=blocks, amount_fit=replay.get("amount_fit", (1, 4)),
            )
            print(f"Built graph for {len(tx):,} transactions in {perf_counter() - started:.1f}s", flush=True)
        return graph

    pilot_name = "research_r4" if run == "gnn" else run
    pilot_path = root / f"reports/{pilot_name}_pilot.csv"
    folder = destination / (".r4_runs" if run == "gnn" else f".{run}_runs")
    check_settings(folder / "settings.json", {
        "blocks": list(blocks), "window": window, "only_none": only_none, "gnn": options,
        "days": days, "seeds": seeds, "amount_fit": list(replay.get("amount_fit", (1, 4))),
    })
    best = run_pilot(options, tx, data, pilot_path, get_graph, only_none=only_none)
    print(f"Selected {'R4' if run == 'gnn' else run} pilot configuration: {best}", flush=True)
    check_settings(folder / "best.json", best)
    return run_main(options | best, tx, data, destination, folder, days, seeds, get_graph, run=run, only_none=only_none)


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("R4 needs a CUDA GPU. Use --device cpu for small CPU runs.")
    device = torch.device(args.device)

    config = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    seeds = yaml.safe_load((root / "configs/evaluation.yaml").read_text(encoding="utf-8"))["seeds"]
    window = max(config["replay"]["windows"].values())
    destination = root / "data/predictions/research"
    if not (destination / "minute.parquet").exists():
        parser.error("Missing minute.parquet. Run research_train.py --views minute before R4.")
    gnn = run_experiment(root, config, seeds, device, window)
    write_blend(gnn, destination)


if __name__ == "__main__":
    main()
