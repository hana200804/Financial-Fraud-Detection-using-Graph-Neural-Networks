"""How much can these columns tell about NONE at best? Models that learn from the scored days on purpose (N2)."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from finguard.evaluation.queue import review_rank
from finguard.models import baselines

if __package__:
    from .none_evaluate import KEYS, load_scored_days, none_ap
    from .research_train import read_block, xgboost_params
else:
    from none_evaluate import KEYS, load_scored_days, none_ap
    from research_train import read_block, xgboost_params

ROOT = Path(__file__).resolve().parents[1]
EXTRA = {"none": [], "none_life": ["lifetime"], "none_owner": ["owner"], "none_both": ["lifetime", "owner"]}


def cross_fit(features: pd.DataFrame, target: np.ndarray, options: dict, params: dict,
              others: pd.DataFrame | None = None) -> np.ndarray:
    """Score every row by a model that saw the other folds, whatever their day. Rows of others come last."""
    params = {**params, "n_estimators": options["trees"], "max_depth": options["max_depth"], "early_stopping_rounds": None}
    score = np.zeros(len(target))
    other_score = np.zeros(0 if others is None else len(others))
    folds = StratifiedKFold(options["folds"], shuffle=True, random_state=options["seed"])
    for train, test in folds.split(target, target):
        model = baselines.build_model("xgboost", params, options["seed"])
        model.fit(features.iloc[train], target[train], verbose=False)
        score[test] = model.predict_proba(features.iloc[test])[:, 1]
        if others is not None:
            other_score += model.predict_proba(others)[:, 1] / options["folds"]
    return np.concatenate([score, other_score])


def reached(tx: pd.DataFrame, score: np.ndarray, ks: list[int]) -> dict:
    rank = review_rank(tx["time_step"], tx["tx_id"], score)
    return {f"none_at_{k}": int((tx["attempt"].eq("NONE") & (rank <= k)).sum()) for k in ks}


def main(root: Path = ROOT) -> None:
    configs = root / "configs"
    config, options = (yaml.safe_load((configs / f"{name}.yaml").read_text(encoding="utf-8")) for name in ("research", "none"))
    params, ks = xgboost_params(configs), config["queue"]["k"]
    tx = load_scored_days(root, config, options["big_payer"])
    # Attempts stay out of training, as in the real runs, but they compete for the reviews.
    outside = tx["attempt"].isin(["", "NONE"]).to_numpy()
    order = np.concatenate([np.flatnonzero(outside), np.flatnonzero(~outside)])
    tx = tx.iloc[order].reset_index(drop=True)
    kept = tx[: outside.sum()]

    data = root / config["replay"]["processed_dir"]
    keys = pd.read_parquet(data / "transactions.parquet", columns=KEYS)
    rows = np.flatnonzero(keys["time_step"].isin(config["folds"]["score_days"]))[order]
    blocks = {name: read_block(data, name, keys).iloc[rows] for name in ("tx", "minute", "lifetime", "owner")}
    names = {name: list(block) for name, block in blocks.items()}
    features = pd.concat(blocks.values(), axis=1).reset_index(drop=True)
    del blocks
    target = kept["attempt"].eq("NONE").to_numpy(dtype=int)

    rows = []
    for run, extra in ((run, extra) for run, extra in EXTRA.items() if run in options["runs"]):
        columns = [column for name in ("tx", "minute", *extra) for column in names[name]]
        ceiling = cross_fit(
            features.loc[: len(kept) - 1, columns], target, options["ceiling"], params, features.loc[len(kept):, columns],
        )
        # The same seed of the real run, which only learned from earlier days.
        real = pd.read_parquet(root / f"data/predictions/research/{run}.parquet").iloc[order].reset_index(drop=True)
        if not real[KEYS].equals(tx[KEYS]):
            raise ValueError(f"Scores of {run} do not cover the scored days in order")
        real = real[f"seed_{options['ceiling']['seed']}"].to_numpy(dtype=np.float64)
        for model, score in (("ceiling", ceiling), ("past_only", real)):
            rows.append({
                "run": run, "model": model, "none_total": target.sum(), "none_ap": none_ap(tx, score),
                **reached(tx, score, ks),
            })
            print(rows[-1], flush=True)
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(reports / "none_ceiling.csv", index=False)

    rows, within = [], options["within"]
    for kind in ("big_payer", "one_off", "other"):
        inside = kept["kind"].eq(kind).to_numpy()
        part, real = features[: len(kept)][inside], target[inside]
        licit = len(real) - real.sum()
        if min(real.sum(), licit) < within["folds"]:
            print(f"{kind}: {real.sum()} NONE and {licit} licit, too few for {within['folds']} folds", flush=True)
            continue
        shuffled = [np.random.default_rng(within["seed"] + i).permutation(real) for i in range(within["shuffles"])]
        for i, label in enumerate([real, *shuffled]):
            score = cross_fit(part, label, within, params)
            rows.append({
                "kind": kind, "labels": f"shuffled_{i}" if i else "real", "rows": len(label), "none": label.sum(),
                "rate": label.mean(), "auc": roc_auc_score(label, score), "ap": average_precision_score(label, score),
            })
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(reports / "none_within.csv", index=False)


if __name__ == "__main__":
    main()
