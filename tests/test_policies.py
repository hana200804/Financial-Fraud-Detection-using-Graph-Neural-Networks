import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.policies import POLICIES, DailyQueue
from scripts import research_policies


def opened(rows, policy, k, m=None, **options):
    tx_id, src, dst, score = np.asarray(rows).reshape(-1, 4).T
    queue = DailyQueue(tx_id.astype(int), src.astype(int), dst.astype(int), score)
    return set(tx_id[queue.select(policy, k, m, **options)].astype(int))


def test_transaction_breaks_score_ties_by_tx_id():
    rows = [(3, 1, 2, .8), (1, 3, 4, .8), (2, 5, 6, .8)]
    assert opened(rows, "transaction", 2) == {1, 2}


@pytest.mark.parametrize(("policy", "rows", "k", "m", "options", "expected"), [
    ("cap", [(1, 1, 2, .9), (2, 3, 1, .8), (3, 4, 5, .7)], 2, 1, {}, {1, 3}),
    ("cap_memory", [(1, 1, 2, .9), (2, 3, 4, .8), (3, 5, 6, .7)],
     2, 1, {"prior_counts": {1: 1}}, {2, 3}),
    ("account_max", [(1, 1, 2, .9), (2, 3, 4, .8), (3, 2, 5, .7)], 2, 1, {}, {1, 3}),
    ("account_top3", [(1, 1, 2, .95), (2, 3, 4, .9), (3, 5, 5, .7), (4, 5, 6, .69),
                      (5, 5, 7, .68)], 2, 2, {}, {3, 4}),
    ("component", [(1, 1, 2, .9), (2, 3, 4, .8), (3, 2, 3, .7), (4, 5, 6, .6)],
     2, 1, {"component_pool": 2}, {1, 4}),
])
def test_challengers_have_distinct_hand_calculated_queues(policy, rows, k, m, options, expected):
    assert opened(rows, policy, k, m, **options) == expected
    assert opened(rows, "transaction", k) != expected


def test_cap_counts_a_self_transfer_once_and_fills_from_skipped_transactions():
    rows = [(1, 1, 1, .9), (2, 1, 2, .8), (3, 1, 3, .7), (4, 4, 5, .6), (5, 1, 6, .5)]
    assert opened(rows, "cap", 3, 2) == {1, 2, 4}
    assert opened(rows, "cap", 4, 1) == {1, 2, 3, 4}


def test_account_max_breaks_account_ties_by_account_id():
    rows = [(1, 4, 5, .9), (2, 2, 3, .9), (3, 3, 6, .7)]
    assert opened(rows, "account_max", 2, 1) == {2, 3}


def test_account_top3_counts_a_self_transfer_only_once():
    rows = [(1, 1, 1, .9), (2, 2, 3, .7), (3, 2, 4, .65), (4, 2, 5, .6)]
    assert opened(rows, "account_top3", 2, 2) == {2, 3}


def test_component_limits_the_pool_and_breaks_component_ties_by_top_tx_id():
    rows = [(2, 1, 1, .9), (1, 2, 2, .9), (3, 2, 3, .8), (4, 1, 4, .7),
            (5, 1, 2, .6)]
    assert opened(rows, "component", 2, 2, component_pool=2) == {1, 3}
    assert opened(rows, "component", 2, 2, component_pool=1) == {1, 2}


@pytest.mark.parametrize("policy", POLICIES)
def test_budget_and_row_order_on_random_data(policy):
    rng = np.random.default_rng(42)
    for n in [0, 1, 200]:
        tx_id = rng.permutation(n)
        src = rng.integers(0, 20, n)
        dst = rng.integers(0, 20, n)
        score = rng.integers(0, 7, n) / 7
        permutation = rng.permutation(n)
        queue = DailyQueue(tx_id, src, dst, score)
        shuffled = DailyQueue(tx_id[permutation], src[permutation], dst[permutation], score[permutation])
        m = None if policy == "transaction" else 2
        options = {"prior_counts": {2: 1, 3: 2}} if policy == "cap_memory" else {}
        for k in [0, 10, n + 5]:
            mask = queue.select(policy, k, m, **options)
            assert mask.shape == (n,) and mask.dtype == bool
            assert np.unique(tx_id[mask]).size == mask.sum() == min(k, n)
            other = shuffled.select(policy, k, m, **options)
            assert set(tx_id[mask]) == set(tx_id[permutation][other])


def test_large_cap_matches_the_transaction_queue():
    rng = np.random.default_rng(53)
    queue = DailyQueue(np.arange(200), rng.integers(0, 8, 200),
                       rng.integers(0, 8, 200), rng.random(200))
    np.testing.assert_array_equal(queue.select("cap", 100, 200), queue.select("transaction", 100))


def config(k):
    return {
        "queue": {"k": [k, k + 1], "primary_k": k},
        "folds": {"score_days": [6, 7, 8, 9, 10]},
        "replay": {"processed_dir": "data/replay"},
        "bootstrap": {"samples": 1000, "seed": 42},
        "policies": {"score": "minute", "per_group": [2, 1], "memory_days": 3, "component_pool": 2,
                     "select_days": [6, 7, 8], "confirm_days": [9, 10]},
    }


def frames():
    tx = pd.DataFrame({
        "tx_id": range(15), "time_step": np.repeat(range(6, 11), 3),
        "src": np.tile([1, 1, 4], 5), "dst": np.tile([2, 3, 5], 5),
        "label": np.ones(15, dtype=int), "attempt": np.tile(["A", "A", "B"], 5),
    })
    scores = tx[["tx_id", "time_step"]].assign(
        seed_42=np.tile([.9, .8, .7], 5), seed_123=np.tile([.9, .8, .7], 5),
    )
    return tx, scores


def test_memory_expires_after_calendar_days_and_ignores_future_scores():
    tx, scores = frames()
    # Every day offers the same high-scoring account and unique alternatives.
    tx["src"] = np.where(tx["tx_id"] % 3 == 0, 1, tx["tx_id"] + 100)
    tx["dst"] = tx["tx_id"] + 200
    tx["attempt"] = np.where(tx["tx_id"] % 3 == 0, "A", "NONE")
    budget = 1
    _, metrics, _ = research_policies.evaluate(tx, scores, config(budget))
    daily = metrics.query("policy == 'cap_memory' and m == 1 and k == 1 and seed == 42")
    daily = daily[daily["period"].str.startswith("day_")]
    assert daily.set_index("period")["attempts"].to_dict() == {
        "day_6": 1, "day_7": 0, "day_8": 0, "day_9": 1, "day_10": 0,
    }

    future = scores.copy()
    future.loc[future["time_step"].eq(10), "seed_42"] = [.1, .2, .9]
    _, updated, _ = research_policies.evaluate(tx, future, config(budget))
    prior = metrics["period"].isin(["select", "day_6", "day_7", "day_8", "day_9"])
    pd.testing.assert_frame_equal(metrics.loc[prior], updated.loc[prior])


def test_memory_keeps_score_order_fill_across_the_selection_boundary():
    tx, scores = frames()
    # Day 8 shares account 20 on every row. At m=1, opening tx 7 is a fill.
    # On day 9, tx 9 stays below the cap only if the review of tx 7 was forgotten.
    tx["src"] = [*range(100, 106), 20, 20, 20, 22, 41, 43, 51, 53, 55]
    tx["dst"] = [*range(200, 206), 21, 22, 23, 40, 42, 44, 52, 54, 56]
    tx["attempt"] = [""] * 9 + ["day9_case", "", ""] + [""] * 3

    _, metrics, _ = research_policies.evaluate(tx, scores, config(2))
    confirmation = metrics.query("period == 'day_9' and m == 1 and k == 2 and seed == 42")
    assert confirmation.set_index("policy").loc["cap_memory", "attempts"] == 0
    assert confirmation.set_index("policy").loc["cap", "attempts"] == 1


def test_stage_selects_before_confirm_and_writes_both_reports(monkeypatch, capsys):
    tx, scores = frames()
    settings = config(2)
    reports = {}

    def read_parquet(path, columns=None):
        if path.name == "minute.parquet":
            return scores.copy()
        assert path.name == "transactions.parquet"
        return tx[columns].copy()

    def capture_csv(frame, path, *, index):
        assert index is False
        reports[path.name] = frame.copy()

    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    monkeypatch.setattr(pd.DataFrame, "to_csv", capture_csv)
    monkeypatch.setattr(research_policies.Path, "read_text", lambda *args, **kw: yaml.safe_dump(settings))

    def run():
        research_policies.main([])
        assert set(reports) == {"research_r2_policies.csv", "research_r2_comparisons.csv"}
        metrics = reports["research_r2_policies.csv"]
        comparisons = reports["research_r2_comparisons.csv"]
        output = capsys.readouterr().out
        assert "day_10" in output
        assert list(metrics) == [
            "policy", "m", "k", "seed", "period", "attempts", "attempts_total", "illicit", "none", "none_total",
        ]
        assert len(metrics) == (1 + 5 * 2) * 2 * 2 * 8
        assert set(metrics["period"]) == {"select", "confirm", "all", *[f"day_{d}" for d in range(6, 11)]}
        assert set(comparisons["period"]) == {"confirm", "all"}
        assert set(comparisons["k"]) == {2, 3}
        assert set(comparisons["b"]) == {"transaction"}
        assert list(comparisons) == [
            "a", "b", "k", "attempts_a", "attempts_b", "difference", "low", "high", "relative",
            "none_a", "none_b", "better", "period",
        ]
        return metrics, comparisons

    before, comparisons_before = run()
    assert comparisons_before["a"].unique().tolist() == ["cap:m=1"]
    confirm = comparisons_before.query("period == 'confirm' and k == 2").iloc[0]
    assert (confirm["attempts_a"], confirm["attempts_b"], confirm["difference"]) == (2, 1, 1)

    holdout = tx["time_step"].isin(settings["policies"]["confirm_days"])
    tx.loc[holdout, "attempt"] = ["NONE", "C", "", "D", "C", ""]
    tx.loc[holdout, "label"] = [1, 1, 0, 1, 1, 0]
    after, comparisons_after = run()
    pd.testing.assert_series_equal(comparisons_before["a"], comparisons_after["a"])
    pd.testing.assert_frame_equal(before.query("period == 'select'"), after.query("period == 'select'"))
    assert not before.query("period == 'confirm'").equals(after.query("period == 'confirm'"))
