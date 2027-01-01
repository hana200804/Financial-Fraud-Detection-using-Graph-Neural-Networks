"""Count the NONE transactions each run reaches, per kind, and split the reviews again (N4, N5)."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from finguard.evaluation.attempts import attempt_hits
from finguard.evaluation.queue import review_rank

if __package__:
    from .none_anatomy import transaction_kinds
    from .research_blindspot import _load_scores, compare_none_queues, split_budget
    from .research_new_attempts import count_new
else:
    from none_anatomy import transaction_kinds
    from research_blindspot import _load_scores, compare_none_queues, split_budget
    from research_new_attempts import count_new

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]


def load_scored_days(root: Path, config: dict, big_payer: int) -> pd.DataFrame:
    """Transactions of the scored days with their label, attempt, and kind."""
    data = root / config["replay"]["processed_dir"]
    tx = pd.read_parquet(data / "transactions.parquet", columns=[*KEYS, "label", "attempt"])
    extra = pd.read_parquet(data / "extra.parquet", columns=[*KEYS, "payment_format"])
    lifetime = pd.read_parquet(data / "lifetime.parquet", columns=[*KEYS, "src_out_n", "pair_n", "src_same_n"])
    if not extra[KEYS].equals(tx[KEYS]) or not lifetime[KEYS].equals(tx[KEYS]):
        raise ValueError("extra.parquet, lifetime.parquet and transactions.parquet have different rows")
    tx["kind"] = transaction_kinds(lifetime, extra["payment_format"], big_payer)
    return tx.loc[tx["time_step"].isin(config["folds"]["score_days"])].reset_index(drop=True)


def none_ap(tx: pd.DataFrame, score: pd.Series) -> float:
    """AP of NONE against licit transactions, averaged over the days. Attempts are left out."""
    rows = tx["attempt"].isin(["", "NONE"])
    days = pd.DataFrame({"day": tx["time_step"], "none": tx["attempt"].eq("NONE"), "score": score})[rows].groupby("day")
    return float(np.mean([average_precision_score(day["none"], day["score"]) for _, day in days]))


def count_runs(tx: pd.DataFrame, scores: dict[str, pd.DataFrame], ks: list[int]) -> tuple[pd.DataFrame, dict]:
    """One row per run, k, seed, and period, and the hits on every NONE transaction."""
    none = tx["attempt"].eq("NONE")
    periods = {"all": np.ones(len(tx), dtype=bool)}
    periods |= {f"day_{day}": tx["time_step"].eq(day).to_numpy() for day in sorted(tx["time_step"].unique())}
    rows, hits = [], {}
    for run, frame in scores.items():
        for column in frame.columns.drop(KEYS):
            score = frame[column].astype("float64")
            rank, ap = review_rank(tx["time_step"], tx["tx_id"], score), none_ap(tx, score)
            seed = int(column.removeprefix("seed_"))
            for k in ks:
                opened = rank <= k
                hits.setdefault((run, k), {})[seed] = opened[none.to_numpy()]
                for period, inside in periods.items():
                    reached = tx.loc[opened & inside & none, "kind"].value_counts()
                    rows.append({
                        "run": run, "k": k, "seed": seed, "period": period,
                        "attempts": int(attempt_hits(tx.loc[inside, "attempt"], opened[inside]).sum()),
                        "illicit": int(tx.loc[opened & inside, "label"].sum()),
                        "none": int(reached.sum()), "none_total": int((none & inside).sum()),
                        **{f"none_{kind}": int(reached.get(kind, 0)) for kind in ("one_off", "big_payer", "other")},
                        "none_ap": ap if period == "all" else np.nan,
                    })
    index = tx.index[none]
    return pd.DataFrame(rows), {key: pd.DataFrame(value, index=index) for key, value in hits.items()}


def main(root: Path = ROOT) -> None:
    config, options = (
        yaml.safe_load((root / f"configs/{name}.yaml").read_text(encoding="utf-8")) for name in ("research", "none")
    )
    tx = load_scored_days(root, config, options["big_payer"])
    scores = {
        run: _load_scores(root / f"data/predictions/research/{run}.parquet", run, tx[KEYS]) for run in options["runs"]
    }
    ks = config["queue"]["k"]
    runs, hits = count_runs(tx, scores, ks)
    kinds = tx.loc[tx["attempt"].eq("NONE"), "kind"]
    comparisons = pd.DataFrame([
        # Attempts are not the job of these models, so zeros switch that condition off.
        {**pair, "kind": kind, "k": k, **compare_none_queues(
            hits[pair["a"], k][rows], hits[pair["b"], k][rows], 0, 0, **config["bootstrap"])}
        for pair in options["comparisons"] for kind in ("all", "one_off", "big_payer", "other") for k in ks
        for rows in [kinds.eq(kind) if kind != "all" else kinds.notna()]
    ]).drop(columns=["attempts_a", "attempts_b"])
    # Here the attempts are the question, counted with and without those that began before the scored days.
    every_day = pd.read_parquet(root / config["replay"]["processed_dir"] / "transactions.parquet", columns=[*KEYS, "attempt"])
    pairs = [(pair["a"], pair["b"]) for pair in options["attempts"]]
    compared = {run: scores[run] for pair in pairs for run in pair}
    days = config["folds"]["score_days"]
    attempts = pd.concat([count_new(every_day, compared, days, k, config["bootstrap"], pairs) for k in ks])
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    runs.to_csv(reports / "none_runs.csv", index=False)
    comparisons.to_csv(reports / "none_comparisons.csv", index=False)
    attempts.to_csv(reports / "none_attempts.csv", index=False)
    table = runs.loc[runs["period"].eq("all")].groupby(["run", "k"], sort=False).mean(numeric_only=True).drop(columns="seed")
    print(table.round(4).to_string())
    print(comparisons.round(3).to_string(index=False))
    print(attempts.round(3).to_string(index=False))
    split_budget(root, config, options["blindspot"], "none_split")


if __name__ == "__main__":
    main()
