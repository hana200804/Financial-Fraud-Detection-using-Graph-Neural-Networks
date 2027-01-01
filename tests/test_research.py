import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.attempts import attempt_hits, compare_queues
from scripts import research_evaluate, research_feedback, research_train

SEEDS = [42, 123]


def test_attempt_hits_counts_an_attempt_once_and_ignores_none():
    attempt = pd.Series(["7", "7", "12", "NONE", "", "9"])
    hits = attempt_hits(attempt, np.array([True, True, False, True, True, True]))
    assert hits.to_dict() == {"7": True, "12": False, "9": True}


def _hits(found, total=40):
    column = np.arange(total) < found
    return pd.DataFrame({seed: column for seed in SEEDS})


def test_compare_queues_applies_the_three_locked_conditions():
    options = {"samples": 500, "seed": 42}
    clear = compare_queues(_hits(30), _hits(10), 5, 5, **options)
    assert (clear["attempts_a"], clear["attempts_b"], clear["difference"]) == (30, 10, 20)
    assert 0 < clear["low"] < 20 < clear["high"] and clear["relative"] == pytest.approx(2.0)
    assert clear["better"]

    assert not compare_queues(_hits(30), _hits(10), 4, 5, **options)["better"]  # Loses 20% of NONE
    assert not compare_queues(_hits(11), _hits(10), 5, 5, **options)["better"]  # Interval reaches 0
    assert not compare_queues(_hits(10), _hits(30), 5, 5, **options)["better"]
    same = compare_queues(_hits(0), _hits(0), 0, 0, **options)
    assert same["difference"] == same["low"] == same["high"] == 0 and not same["better"]
    with pytest.raises(ValueError, match="same attempts"):
        compare_queues(_hits(3, total=5), _hits(3, total=6), 0, 0, **options)
    # The seeds may come in any order, but they have to be the same ones.
    assert compare_queues(_hits(30), _hits(10)[SEEDS[::-1]], 5, 5, **options) == clear
    with pytest.raises(ValueError, match="same seeds"):
        compare_queues(_hits(30), _hits(10)[SEEDS[:1]], 5, 5, **options)


def test_compare_queues_has_no_rounding_noise_at_the_two_thresholds():
    def over_five_seeds(hits):  # How many of the five seeds open each attempt
        return pd.DataFrame({seed: [seed < count for count in hits] for seed in range(5)})

    options = {"samples": 1000, "seed": 42}
    a, b = over_five_seeds([5, 5, 5, 4, 1, 0, 0]), over_five_seeds([0, 0, 0, 1, 3, 1, 0])
    touching = compare_queues(a, b, 0, 0, **options)
    assert touching["low"] == 0 and not touching["better"]  # Means over seeds gave 2e-16 and "better"

    five_percent = compare_queues(over_five_seeds([5] * 25 + [1]), over_five_seeds([5] * 24 + [0, 0]), 0, 0, **options)
    assert five_percent["relative"] == 0.05


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    values = {
        "research": {
            "queue": {"primary_k": 2},
            "feedback": {"history_days": [1, 4], "first_queue_day": 5, "random_reviews": 1},
            "folds": {"score_days": [6, 7]},
            "replay": {"processed_dir": "data/replay"},
        },
        "evaluation": {"seeds": SEEDS},
        "ibm": {"params": {"xgboost": {"max_depth": 2}}},
    }
    for name, value in values.items():
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")

    data = tmp_path / "data/replay"
    data.mkdir(parents=True)
    day = np.repeat(np.arange(1, 11), 4)
    keys = pd.DataFrame({"tx_id": np.arange(40), "time_step": day})
    keys.assign(label=np.tile([0, 1], 20), attempt=np.tile(["", "NONE", "", "7"], 10)).to_parquet(data / "transactions.parquet", index=False)
    # Features carry the day, so the fake model can record which days it was given.
    for name in ("tx", "minute", "day_end"):
        keys.assign(**{f"{name}_day": day.astype("float32")}).to_parquet(data / f"{name}.parquet", index=False)

    calls = []

    class Model:
        best_iteration = 4

        def predict_proba(self, features):
            calls[-1]["scored"] = sorted(features["tx_day"].unique().tolist())
            return np.column_stack([1 - features["tx_day"] / 100, features["tx_day"] / 100])

    def fake_train(nodes, kind, columns, params, seed):
        days = {split: sorted(rows["tx_day"].unique().tolist()) for split, rows in nodes.groupby("split")}
        calls.append({"columns": columns, "seed": seed, "rows": len(nodes), "illicit": nodes["label"].sum(), "labels": nodes["label"], **days})
        return {"model": Model()}

    def fake_train_seeds(features, label, train, val, target, params, seeds):
        for seed in seeds:
            split = np.select([train, val], ["train", "val"], "")
            nodes = features.assign(label=label, split=split)[train | val]
            model = fake_train(nodes, "xgboost", features.columns.tolist(), params, seed)["model"]
            yield seed, model.predict_proba(features[target])[:, 1], model.best_iteration + 1

    monkeypatch.setattr(research_train, "train_seeds", fake_train_seeds)
    monkeypatch.setattr(research_train.baselines, "train", fake_train)
    return calls


def test_each_day_is_scored_by_a_model_that_saw_only_earlier_days(tmp_path, workspace):
    research_train.main(["--views", "tx", "minute", "day_end"], root=tmp_path)

    assert len(workspace) == 3 * 2 * len(SEEDS)
    for call in workspace:
        (day,) = call["scored"]
        assert call["train"] == list(range(1, int(day) - 1))
        assert call["val"] == [day - 1]
    assert [call["columns"] for call in workspace[::4]] == [
        ["tx_day"], ["tx_day", "minute_day"], ["tx_day", "day_end_day"],
    ]

    scores = pd.read_parquet(tmp_path / "data/predictions/research/minute.parquet")
    assert scores.columns.tolist() == ["tx_id", "time_step", "seed_42", "seed_123"]
    assert scores["tx_id"].tolist() == list(range(20, 28))
    np.testing.assert_allclose(scores["seed_42"], scores["time_step"] / 100)


def test_sharing_the_data_between_seeds_gives_the_same_models():
    rng = np.random.default_rng(3)
    features = pd.DataFrame(rng.normal(size=(3000, 6)), columns=list("abcdef"), dtype="float32")
    label = pd.Series((features["a"] + features["b"] * features["c"] + rng.normal(size=3000) > 1.5).astype(int))
    part = np.repeat(["train", "val", "target"], 1000)
    params = {
        "n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.8,
        "eval_metric": "aucpr", "early_stopping_rounds": 10,
    }
    shared = research_train.train_seeds(features, label, part == "train", part == "val", part == "target", params, SEEDS)
    for seed, scores, trees in shared:
        alone = research_train.baselines.train(
            features.assign(label=label, split=part), "xgboost", list(features), params, seed,
        )["model"]
        assert trees == alone.best_iteration + 1 < 200
        np.testing.assert_array_equal(scores, alone.predict_proba(features[part == "target"])[:, 1])


def test_late_labels_push_training_and_early_stopping_back(tmp_path, workspace):
    research_train.main(["--views", "delay_1", "--seeds", "42"], root=tmp_path)
    assert [(call["train"], call["val"], call["scored"]) for call in workspace] == [
        ([1, 2, 3], [4], [6]), ([1, 2, 3, 4], [5], [7]),
    ]


def test_feedback_modes_learn_only_what_reviews_reveal(tmp_path, workspace):
    truth = pd.Series(np.tile([0, 1], 20))
    trained = {}
    for mode in research_feedback.MODES:
        workspace.clear()
        research_feedback.main(["--modes", mode], root=tmp_path)
        trained[mode] = [call for call in workspace if call["seed"] == 42]
        assert all(call["val"] == [4] for call in workspace)
        scores = pd.read_parquet(tmp_path / f"data/predictions/research/{mode}.parquet")
        assert scores["tx_id"].tolist() == list(range(20, 28))
    assert [call["train"] for call in trained["frozen"]] == [[1, 2, 3]]
    for mode in ("full", "reviewed", "reviewed_random"):
        assert [call["train"] for call in trained[mode]] == [[1, 2, 3], [1, 2, 3, 5], [1, 2, 3, 5, 6]]
    last = trained["full"][-1]["labels"]
    assert last.equals(truth[last.index].rename("label"))
    # Rows 16 to 23 are days 5 and 6. Scores tie within a day, so the two smallest tx_id are opened,
    # and the illicit row 19 stays licit in training because nobody opened it.
    assert trained["reviewed"][-1]["labels"].loc[16:23].tolist() == [0, 1, 0, 0, 0, 1, 0, 0]


def test_random_reviews_take_the_last_places_of_the_budget():
    tx_id, score = np.arange(50), np.linspace(1, 0, 50)
    changed = research_feedback.add_random_reviews(tx_id, score, 10, 3, np.random.default_rng(0))
    opened = np.argsort(-changed, kind="stable")[:10]
    assert opened[:7].tolist() == list(range(7)) and len(set(opened)) == 10
    assert (opened[7:] >= 7).all() and opened[7:].max() > 9
    rest = np.argsort(-changed, kind="stable")[10:]
    assert (np.diff(rest) > 0).all()


def test_none_model_never_trains_on_described_attempts(tmp_path, workspace):
    research_train.main(["--views", "none", "--seeds", "42"], root=tmp_path)
    # Four rows per day, one of them inside attempt 7. All four are still scored.
    assert [(call["rows"], call["illicit"]) for call in workspace] == [(5 * 3, 5), (6 * 3, 6)]
    assert len(pd.read_parquet(tmp_path / "data/predictions/research/none.parquet")) == 2 * 4


def test_none_both_uses_four_blocks_and_never_reads_extra(tmp_path, workspace, monkeypatch):
    data = tmp_path / "data/replay"
    keys = pd.read_parquet(data / "transactions.parquet", columns=["tx_id", "time_step"])
    keys.assign(amount_rel=np.float32(2.0)).to_parquet(data / "lifetime.parquet", index=False)
    keys.assign(from_kind=np.float32(3), to_kind=np.float32(5)).to_parquet(
        data / "owner.parquet", index=False,
    )
    keys.assign(amount_paid=50., payment_format="ACH", from_kind="Individual",
                to_kind="Sole Proprietorship", from_owner=11, to_owner=12).to_parquet(
        data / "extra.parquet", index=False,
    )
    read_parquet = pd.read_parquet

    def read_model_parquet(path, *args, **kwargs):
        assert path.name != "extra.parquet"
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_model_parquet)
    research_train.main(["--views", "none_both", "--seeds", "42"], root=tmp_path)

    for day, call in zip((6, 7), workspace, strict=True):
        assert call["columns"] == ["tx_day", "minute_day", "amount_rel", "from_kind", "to_kind"]
        assert call["labels"].index.tolist() == [
            i for i in range((day - 1) * 4) if i % 4 != 3
        ]
    assert len(pd.read_parquet(tmp_path / "data/predictions/research/none_both.parquet")) == 8


def test_rows_in_another_order_are_rejected(tmp_path, workspace):
    path = tmp_path / "data/replay/minute.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="different rows"):
        research_train.main(["--views", "minute"], root=tmp_path)


def test_evaluate_counts_an_attempt_once_across_days(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports").mkdir()
    config = {
        "queue": {"k": [1, 2], "primary_k": 1},
        "folds": {"score_days": [6, 7]},
        "replay": {"processed_dir": "data/replay"},
        "bootstrap": {"samples": 50, "seed": 42},
        "comparisons": {"r1": [{"a": "good", "b": "bad"}]},
    }
    (tmp_path / "configs/research.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    tx = pd.DataFrame({
        "tx_id": range(9),
        "time_step": [5, 6, 6, 6, 6, 7, 7, 7, 7],
        "label": [1, 1, 1, 0, 0, 1, 1, 0, 0],
        "attempt": ["3", "1", "NONE", "", "", "1", "2", "", ""],
    })
    (tmp_path / "data/replay").mkdir(parents=True)
    tx.to_parquet(tmp_path / "data/replay/transactions.parquet", index=False)
    predictions = tmp_path / "data/predictions/research"
    predictions.mkdir(parents=True)
    keys = tx.loc[tx["time_step"] >= 6, ["tx_id", "time_step"]]
    ranked = {"good": [0.9, 0.8, 0.1, 0.0, 0.9, 0.8, 0.1, 0.0], "bad": [0.0, 0.1, 0.8, 0.9] * 2}
    for run, scores in ranked.items():
        keys.assign(seed_42=scores, seed_123=scores).to_parquet(predictions / f"{run}.parquet", index=False)

    research_evaluate.main(["r1"], root=tmp_path)

    runs = pd.read_csv(tmp_path / "reports/research_r1_runs.csv").set_index(["run", "seed", "k"])
    good = runs.loc[("good", 42)]
    # With one review per day, attempt 1 leads both days and counts once. Day 5 is not scored.
    assert good["attempts"].tolist() == [1, 2] and good["attempts_total"].tolist() == [2, 2]
    assert good["illicit"].tolist() == [2, 4] and good["none"].tolist() == [0, 1]
    assert runs.loc[("bad", 42), "attempts"].tolist() == [0, 0]
    pairs = pd.read_csv(tmp_path / "reports/research_r1_comparisons.csv")
    assert pairs["difference"].tolist() == [1, 2]
    daily = pd.read_csv(tmp_path / "reports/research_r1_daily.csv")
    assert len(daily) == 2 * 2 * 2 * 2 and daily.loc[daily["run"].eq("good"), "average_precision"].eq(1).all()
