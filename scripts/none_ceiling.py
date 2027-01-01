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
    from .research_blindspot import _load_scores
    from .research_train import read_block, xgboost_params
else:
    from none_evaluate import KEYS, load_scored_days, none_ap
    from research_blindspot import _load_scores
    from research_train import read_block, xgboost_params

ROOT = Path(__file__).resolve().parents[1]
EXTRA = {"none": [], "none_life": ["lifetime"], "none_owner": ["owner"], "none_both": ["lifetime", "owner"]}


def cross_fit(features: pd.DataFrame, target: np.ndarray, options: dict, params: dict) -> np.ndarray:
    """Score every row by a model that saw the other folds, whatever their day."""
    params = {**params, "n_estimators": options["trees"], "max_depth": options["max_depth"], "early_stopping_rounds": None}
    score = np.zeros(len(target))
    folds = StratifiedKFold(options["folds"], shuffle=True, random_state=options["seed"])
    for train, test in folds.split(target, target):
        model = baselines.build_model("xgboost", params, options["seed"])
        model.fit(features.iloc[train], target[train], verbose=False)
        score[test] = model.predict_proba(features.iloc[test])[:, 1]
    return score


def reached(tx: pd.DataFrame, score: np.ndarray, ks: list[int]) -> dict:
    rank = review_rank(tx["time_step"], tx["tx_id"], score)
    return {f"none_at_{k}": int((tx["attempt"].eq("NONE") & (rank <= k)).sum()) for k in ks}


def main(root: Path = ROOT) -> None:
    configs = root / "configs"
    config, options = (yaml.safe_load((configs / f"{name}.yaml").read_text(encoding="utf-8")) for name in ("research", "none"))
    params, ks = xgboost_params(configs), config["queue"]["k"]
    tx = load_scored_days(root, config, options["big_payer"])
    outside = tx["attempt"].isin(["", "NONE"])
    kept = tx[outside].reset_index(drop=True)

    data = root / config["replay"]["processed_dir"]
    keys = pd.read_parquet(data / "transactions.parquet", columns=KEYS)
    scored = keys["time_step"].isin(config["folds"]["score_days"]).to_numpy()
    blocks = {
        name: read_block(data, name, keys).loc[scored].loc[outside.to_numpy()].reset_index(drop=True)
        for name in ("tx", "minute", "lifetime", "owner")
    }
    features = pd.concat(blocks.values(), axis=1)
    target = kept["attempt"].eq("NONE").to_numpy(dtype=int)

    rows = []
    for run, extra in EXTRA.items():
        columns = [column for name in ("tx", "minute", *extra) for column in blocks[name]]
        ceiling = cross_fit(features[columns], target, options["ceiling"], params)
        real = _load_scores(root / f"data/predictions/research/{run}.parquet", run, tx[KEYS])
        # Same seed and the same rows, so the two lines differ only in what the model could learn from.
        real = real.loc[outside, f"seed_{options['ceiling']['seed']}"].to_numpy(dtype=np.float64)
        for model, score in (("ceiling", ceiling), ("past_only", real)):
            rows.append({"run": run, "model": model, "none_total": target.sum(), "none_ap": none_ap(kept, score), **reached(kept, score, ks)})
            print(rows[-1], flush=True)
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(reports / "none_ceiling.csv", index=False)

    rows, within = [], options["within"]
    for kind in ("big_payer", "one_off", "other"):
        inside = kept["kind"].eq(kind).to_numpy()
        part, real = features[inside], target[inside]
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
