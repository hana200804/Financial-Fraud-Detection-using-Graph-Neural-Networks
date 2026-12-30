import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from finguard.ibm.columns import feature_columns
from finguard.ibm.gnn import score_edges
from finguard.models import baselines

if __package__:
    from .ibm_train import ROOT, experiment_ids, model_path, read_inputs
else:
    from ibm_train import ROOT, experiment_ids, model_path, read_inputs

PREDICTION_SCHEMA = pa.schema([
    ("run", pa.string()),
    ("seed", pa.int64()),
    ("tx_id", pa.int64()),
    ("time_step", pa.int64()),
    ("label", pa.int64()),
    ("score", pa.float64()),
    ("threshold", pa.float64()),
])


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Score saved IBM AML runs.")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--experiments", nargs="+", metavar="ID", help="Experiment IDs to score")
    parser.add_argument("--unlock-test", action="store_true", help="Allow final test evaluation")
    args = parser.parse_args(argv)

    configs = root / "configs"
    if args.split == "test":
        if not args.unlock_test:
            parser.error("The test split is locked. Pass --unlock-test after freezing the selection.")
        final = yaml.safe_load((configs / "ibm_final.yaml").read_text(encoding="utf-8")) or {}
        if final.get("selected") is None:
            parser.error("configs/ibm_final.yaml must have a non-null selected model.")

    config = yaml.safe_load((configs / "ibm.yaml").read_text(encoding="utf-8"))
    evaluation = yaml.safe_load((configs / "evaluation.yaml").read_text(encoding="utf-8"))
    experiments = config["experiments"]
    selected = experiment_ids(parser, args.experiments, experiments)
    seeds = list(dict.fromkeys(evaluation["seeds"]))
    paths = {
        (run, seed): model_path(root, run, seed, experiments[run]["model"])
        for run in selected
        for seed in seeds
    }
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files for seeds: {', '.join(missing)}")

    first_day, last_day = config["split"][args.split]
    days = list(range(first_day, last_day + 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    destination = root / "data" / "predictions" / "ibm" / args.split
    destination.mkdir(parents=True, exist_ok=True)
    for run in selected:
        spec = experiments[run]
        kind = spec["model"]
        columns = feature_columns(spec["features"], spec.get("payment_format", True))
        graph = kind in {"gine", "gine_bi"}
        history_start = max(config["split"]["train"][0], first_day - config["window_days"] + 1)
        tx, features = read_inputs(
            root / config["processed_dir"], columns, history_start if graph else first_day, last_day,
            message_passing=graph,
        )
        scored = tx["time_step"].ge(first_day)
        if not scored.any() or not tx.loc[scored, "split"].eq(args.split).all():
            raise ValueError(f"Transactions for {args.split} do not match its configured days")
        transactions = tx.loc[scored, ["tx_id", "time_step", "label"]]
        with TemporaryDirectory(dir=destination) as staging:
            output = Path(staging) / f"{run}.parquet"
            with pq.ParquetWriter(output, PREDICTION_SCHEMA) as writer:
                for seed in seeds:
                    path = paths[run, seed]
                    if kind == "xgboost":
                        artifact = baselines.load_model(path)
                    else:
                        artifact = torch.load(path, map_location="cpu", weights_only=True)
                    if (
                        artifact["experiment"] != run
                        or artifact["seed"] != seed
                        or artifact["columns"] != columns
                        or (kind != "xgboost" and artifact["kind"] != kind)
                        or (kind != "xgboost" and artifact["window_days"] != config["window_days"])
                    ):
                        raise ValueError(f"Saved model does not match the configured run: {path}")
                    if kind == "xgboost":
                        model = artifact["model"]
                        model.set_params(device=device)
                        scores = model.predict_proba(features)[:, 1].astype(np.float64)
                    else:
                        scores = score_edges(artifact, tx, features, days, device).to_numpy()
                    predictions = transactions.assign(
                        run=run, seed=seed, score=scores, threshold=artifact["threshold"]
                    )
                    table = pa.Table.from_pandas(
                        predictions, schema=PREDICTION_SCHEMA, preserve_index=False
                    )
                    writer.write_table(table)
                    del artifact, scores, predictions, table
                    if kind == "xgboost":
                        del model
            output.replace(destination / output.name)
        del tx, features, transactions


if __name__ == "__main__":
    main()
