import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from finguard.evaluation.queue import review_rank
from scripts import none_ceiling, none_evaluate

DAYS = [6, 7, 8, 9]
RUNS = ["none", "none_life", "none_owner", "none_both", "minute", "minute_life", "minute_owner", "minute_both"]


@pytest.fixture
def workspace(tmp_path):
    """Nine days of 200 payments. Every NONE payment is known only to the columns of lifetime and owner."""
    rng = np.random.default_rng(5)
    n = 200 * 9
    day = np.repeat(np.arange(1, 10), 200)
    attempt = np.full(n, "", dtype=object)
    for d in range(1, 10):
        rows = rng.permutation(np.flatnonzero(day == d))
        attempt[rows[:4]] = f"{d}", f"{d}", f"{d + 20}", "99"
        attempt[rows[4:24]] = "NONE"
    none = attempt == "NONE"
    tx = pd.DataFrame({"tx_id": np.arange(n), "time_step": day, "label": (attempt != "").astype(int), "attempt": attempt})
    keys = tx[["tx_id", "time_step"]]
    big = rng.random(n) < 0.3
    blocks = {
        "transactions": tx,
        "extra": keys.assign(payment_format=np.where(big, "Cheque", "ACH")),
        "tx": keys.assign(amount_z=rng.normal(size=n)),
        "minute": keys.assign(src_out_tx_1h=rng.normal(size=n)),
        "lifetime": keys.assign(src_out_n=np.where(big, 5000, 0), pair_n=0, src_same_n=rng.integers(0, 2, n), hint=none & ~big),
        "owner": keys.assign(other_hint=none & ~big & (rng.random(n) < 0.9)),
    }
    data = tmp_path / "data/replay"
    data.mkdir(parents=True)
    for name, block in blocks.items():
        block.to_parquet(data / f"{name}.parquet", index=False)

    scored = keys[day >= 6].reset_index(drop=True)
    found = pd.Series(none[day >= 6])
    predictions = tmp_path / "data/predictions/research"
    predictions.mkdir(parents=True)
    for run in RUNS:
        noise = rng.random((len(scored), 2))
        helped = run.endswith(("_life", "_both"))
        scored.assign(
            seed_42=noise[:, 0] + helped * found, seed_123=noise[:, 1] + helped * found
        ).to_parquet(predictions / f"{run}.parquet", index=False)

    (tmp_path / "configs").mkdir()
    configs = {
        "research": {
            "queue": {"k": [5, 20], "primary_k": 20}, "folds": {"score_days": DAYS},
            "replay": {"processed_dir": "data/replay"}, "bootstrap": {"samples": 200, "seed": 42},
        },
        "none": {
            "big_payer": 1000, "runs": RUNS,
            "ceiling": {"seed": 42, "folds": 4, "trees": 3, "max_depth": 2},
            "within": {"seed": 42, "folds": 4, "trees": 3, "max_depth": 2, "shuffles": 2},
            "comparisons": [{"a": f"none_{name}", "b": "none"} for name in ("life", "owner", "both")],
            "attempts": [{"a": "minute_life", "b": "minute"}],
            "blindspot": {"primary": "minute", "secondary": "none_both", "shares": [0.25, 0.5], "select_days": [6, 7], "confirm_days": [8, 9]},
        },
        "ibm": {"params": {"xgboost": {"learning_rate": 0.1}}},
    }
    for name, value in configs.items():
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    return tmp_path


def test_none_ap_leaves_attempts_out_and_averages_the_days():
    tx = pd.DataFrame({"time_step": [6, 6, 6, 7, 7], "attempt": ["3", "NONE", "", "", "NONE"]})
    score = pd.Series([0.9, 0.8, 0.1, 0.9, 0.5])
    assert none_evaluate.none_ap(tx, score) == pytest.approx((1.0 + 0.5) / 2)


def test_counts_match_a_direct_count_and_only_the_helped_runs_win(workspace):
    none_evaluate.main(workspace)
    reports = workspace / "reports"
    runs = pd.read_csv(reports / "none_runs.csv")
    assert set(runs["run"]) == set(RUNS)
    assert (runs["none"] == runs[["none_one_off", "none_big_payer", "none_other"]].sum(axis=1)).all()

    tx = pd.read_parquet(workspace / "data/replay/transactions.parquet").query("time_step >= 6").reset_index(drop=True)
    lifetime = pd.read_parquet(workspace / "data/replay/lifetime.parquet").query("time_step >= 6").reset_index(drop=True)
    score = pd.read_parquet(workspace / "data/predictions/research/none.parquet")["seed_123"]
    opened = review_rank(tx["time_step"], tx["tx_id"], score) <= 20
    row = runs.query("run == 'none' and k == 20 and seed == 123 and period == 'all'").iloc[0]
    none = tx["attempt"].eq("NONE")
    big = lifetime["src_out_n"] > 1000
    assert row["none"] == (none & opened).sum() and row["none_big_payer"] == (none & opened & big).sum()
    assert row["none_one_off"] == (none & opened & ~big & (lifetime["src_same_n"] == 0)).sum()
    # One attempt spans every day and counts once over the whole period.
    assert row["attempts"] == tx.loc[opened & ~tx["attempt"].isin(["", "NONE"]), "attempt"].nunique()
    days = runs.query("run == 'none' and k == 20 and seed == 123 and period != 'all'")
    assert days["none"].sum() == row["none"] and len(days) == len(DAYS)

    verdict = pd.read_csv(reports / "none_comparisons.csv").query("k == 20 and kind == 'all'").set_index("a")["better"]
    assert verdict.to_dict() == {"none_life": True, "none_owner": False, "none_both": True}
    attempts = pd.read_csv(reports / "none_attempts.csv").query("k == 20").set_index("counted")
    mean = runs.query("k == 20 and period == 'all'").groupby("run")["attempts"].mean()
    assert attempts.loc["all", "attempts_a"] == mean["minute_life"] and attempts.loc["all", "attempts_b"] == mean["minute"]
    # Attempt 99 began on day 1, so it is the one that the stricter count drops.
    assert attempts.loc["started_later", "attempts_total"] == attempts.loc["all", "attempts_total"] - 1
    split = pd.read_csv(reports / "none_split_comparisons.csv")
    assert split["none_a"].gt(split["none_b"]).all()


def test_rows_in_another_order_are_rejected(workspace):
    path = workspace / "data/replay/lifetime.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="different rows"):
        none_evaluate.main(workspace)


def test_ceiling_never_scores_a_row_it_learned_from(workspace, monkeypatch):
    fits = []

    class Tree(DecisionTreeClassifier):
        def fit(self, features, target, verbose):
            fits.append(set(features.index))
            return super().fit(features, target)

        def predict_proba(self, features):
            assert not fits[-1] & set(features.index)
            return super().predict_proba(features)

    monkeypatch.setattr(none_ceiling.baselines, "build_model", lambda kind, params, seed: Tree(max_depth=params["max_depth"], random_state=seed))
    monkeypatch.setattr(none_ceiling, "xgboost_params", lambda configs: {})
    none_ceiling.main(workspace)

    ceiling = pd.read_csv(workspace / "reports/none_ceiling.csv").set_index(["run", "model"])
    assert len(ceiling) == 8
    # The hints sit in the new blocks only, so the old columns stay near chance.
    assert ceiling.loc[("none_both", "ceiling"), "none_ap"] > 2 * ceiling.loc[("none", "ceiling"), "none_ap"]
    tx = pd.read_parquet(workspace / "data/replay/transactions.parquet").query("time_step >= 6").reset_index(drop=True)
    score = pd.read_parquet(workspace / "data/predictions/research/none.parquet")["seed_42"]
    outside = tx["attempt"].isin(["", "NONE"])
    by_day = [average_precision_score(tx.loc[outside & tx["time_step"].eq(d), "attempt"].eq("NONE"), score[outside & tx["time_step"].eq(d)]) for d in DAYS]
    assert ceiling.loc[("none", "past_only"), "none_ap"] == pytest.approx(np.mean(by_day))
    # Attempts compete for the reviews, so this is the count that none_evaluate reports for the same seed.
    for k in (5, 20):
        found = tx["attempt"].eq("NONE") & (review_rank(tx["time_step"], tx["tx_id"], score) <= k)
        assert ceiling.loc[("none", "past_only"), f"none_at_{k}"] == found.sum()

    within = pd.read_csv(workspace / "reports/none_within.csv")
    assert within.groupby("kind")["labels"].apply(list).to_dict() == dict.fromkeys(["big_payer", "one_off", "other"], ["real", "shuffled_1", "shuffled_2"])
    real = within[within["labels"].eq("real")].set_index("kind")
    assert real.loc["one_off", "auc"] > 0.9 and real.loc["big_payer", "auc"] < 0.7
    assert within.groupby("kind")["none"].nunique().eq(1).all()


def test_a_kind_without_licit_transactions_is_skipped(workspace, monkeypatch, capsys):
    class Tree(DecisionTreeClassifier):
        def fit(self, features, target, verbose):
            return super().fit(features, target)

    monkeypatch.setattr(none_ceiling.baselines, "build_model", lambda kind, params, seed: Tree(max_depth=2, random_state=seed))
    monkeypatch.setattr(none_ceiling, "xgboost_params", lambda configs: {})
    data = workspace / "data/replay"
    lifetime, tx = pd.read_parquet(data / "lifetime.parquet"), pd.read_parquet(data / "transactions.parquet")
    lifetime.loc[tx["attempt"].ne("NONE"), "src_out_n"] = 0
    lifetime.to_parquet(data / "lifetime.parquet", index=False)
    none_ceiling.main(workspace)
    assert set(pd.read_csv(workspace / "reports/none_within.csv")["kind"]) == {"one_off", "other"}
    assert "NONE and 0 licit, too few" in capsys.readouterr().out
