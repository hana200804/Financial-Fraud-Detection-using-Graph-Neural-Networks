import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.queue import review_rank
from scripts import research_blindspot

SEEDS = [42, 123]


def _opened(period, tx_id, primary, secondary, k, share):
    """Rows the script opens, as a mask."""
    days = np.unique(period).tolist()
    top_primary, top_secondary = (
        research_blindspot._top_indices_by_day(period, review_rank(period, tx_id, score), days, k)
        for score in (primary, secondary)
    )
    mask = np.zeros(len(period), dtype=bool)
    for day in days:
        mask[research_blindspot._split_day(top_primary[day], top_secondary[day], k, share)] = True
    return mask


def _naive_allocate_day(tx_id, primary_score, secondary_score, k, share):
    n_sec = research_blindspot.secondary_budget(k, share)
    n_pri = k - n_sec
    pri_order = sorted(range(len(tx_id)), key=lambda i: (-float(primary_score[i]), tx_id[i]))
    sec_order = sorted(range(len(tx_id)), key=lambda i: (-float(secondary_score[i]), tx_id[i]))
    opened = []
    seen = set()
    for idx in pri_order[:n_pri]:
        opened.append(idx)
        seen.add(idx)
    for idx in sec_order:
        if len(opened) >= min(k, len(tx_id)):
            break
        if idx not in seen:
            opened.append(idx)
            seen.add(idx)
    mask = np.zeros(len(tx_id), dtype=bool)
    mask[opened] = True
    return mask


def test_hand_calculated_split_with_overlap_and_tie_breaking():
    # Six transactions on day 6.
    # Primary order (score desc, tx_id asc):
    #   tx 10 (0.95), tx 20 (0.80), tx 30 (0.80), tx 40 (0.50), tx 50 (0.30), tx 60 (0.10)
    # Secondary order (score desc, tx_id asc):
    #   tx 10 (0.99, overlaps primary #1), tx 50 (0.90), tx 20 (0.85, overlaps primary #2),
    #   tx 60 (0.85), tx 40 (0.20), tx 30 (0.10)
    period = np.array([6, 6, 6, 6, 6, 6])
    tx_id = np.array([30, 10, 60, 20, 50, 40])
    primary = np.array([0.80, 0.95, 0.10, 0.80, 0.30, 0.50])
    secondary = np.array([0.10, 0.99, 0.85, 0.85, 0.90, 0.20])

    # K=4, s=0.5 -> n=2 secondary, K-n=2 primary.
    # Primary opens {10, 20}. Secondary skips 10 (opened), takes 50, skips 20 (opened), takes 60.
    mask_half = _opened(period, tx_id, primary, secondary, k=4, share=0.5)
    assert set(tx_id[mask_half]) == {10, 20, 50, 60}

    # K=5, s=0.05 -> n=max(1, round(0.25))=1 secondary, K-n=4 primary.
    # Primary opens {10, 20, 30, 40}. Secondary skips 10 (opened), takes 50.
    mask_floor = _opened(period, tx_id, primary, secondary, k=5, share=0.05)
    assert set(tx_id[mask_floor]) == {10, 20, 30, 40, 50}

    # s=0 -> primary only {10, 20, 30, 40}; s=1 -> secondary only {10, 50, 20, 60}.
    mask_zero = _opened(period, tx_id, primary, secondary, k=4, share=0.0)
    assert set(tx_id[mask_zero]) == {10, 20, 30, 40}
    mask_one = _opened(period, tx_id, primary, secondary, k=4, share=1.0)
    assert set(tx_id[mask_one]) == {10, 50, 20, 60}


def test_random_split_invariants_and_zero_share_matches_primary():
    rng = np.random.default_rng(2026)
    # Include a small day (3 rows) so K > N is exercised alongside N > K.
    day_sizes = {6: 3, 7: 15, 8: 40}
    periods = np.concatenate([np.full(n, d) for d, n in day_sizes.items()])
    tx_id = np.arange(1, len(periods) + 1)
    rng.shuffle(tx_id)
    # Quantize scores to force ties.
    primary = np.round(rng.uniform(0.0, 1.0, size=len(periods)), 2)
    secondary = np.round(rng.uniform(0.0, 1.0, size=len(periods)), 2)

    perm = rng.permutation(len(periods))
    periods, tx_id, primary, secondary = periods[perm], tx_id[perm], primary[perm], secondary[perm]
    rank_pri = review_rank(periods, tx_id, primary)
    rank_sec = review_rank(periods, tx_id, secondary)

    for k in (1, 3, 10, 25):
        for share in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0):
            mask = _opened(periods, tx_id, primary, secondary, k=k, share=share)
            for day, size in day_sizes.items():
                dmask = periods == day
                assert int(mask[dmask].sum()) == min(k, size)
                expected = _naive_allocate_day(
                    tx_id[dmask], primary[dmask], secondary[dmask], k, share
                )
                np.testing.assert_array_equal(mask[dmask], expected)
            if share == 0.0:
                np.testing.assert_array_equal(mask, rank_pri <= k)
            if share == 1.0:
                np.testing.assert_array_equal(mask, rank_sec <= k)


def _none_hits(found: int, total: int = 40) -> pd.DataFrame:
    col = np.arange(total) < found
    return pd.DataFrame({seed: col for seed in SEEDS})


def test_compare_none_queues_each_condition_has_a_failing_case():
    opts = {"samples": 500, "seed": 42}

    # All three conditions pass: relative=2.0 >= 0.05, low > 0, attempts_a=19 >= 0.95*20.
    passed = research_blindspot.compare_none_queues(
        _none_hits(30), _none_hits(10), attempts_a=19.0, attempts_b=20.0, **opts
    )
    assert passed["relative"] == pytest.approx(2.0)
    assert 0 < passed["low"] < 20 < passed["high"]
    assert passed["better"]

    # Condition 1 fails (relative < 0.05), while low > 0 and attempts_a >= 0.95 * attempts_b hold.
    # 105 vs 100 out of 120 is +5%; 104 vs 100 out of 120 is +4% with 4 strictly positive gaps -> low > 0.
    # With 200 items, 100 base and 104 treatment (4 extra hits), use 2000 items? Even simpler:
    # 100 base hits + 4 extra hits out of 104 total NONEs: P(0 of 4 drawn in 104 draws) = (100/104)^104 ~= 0.017 < 0.025.
    fail_rel = research_blindspot.compare_none_queues(
        _none_hits(104, total=104), _none_hits(100, total=104), attempts_a=20.0, attempts_b=20.0, **opts
    )
    assert fail_rel["relative"] == pytest.approx(0.04)
    assert fail_rel["low"] > 0
    assert fail_rel["attempts_a"] >= 0.95 * fail_rel["attempts_b"]
    assert not fail_rel["better"]

    # Condition 2 fails (low <= 0), while relative >= 0.05 and attempts_a >= 0.95 * attempts_b hold.
    fail_ci = research_blindspot.compare_none_queues(
        _none_hits(11, total=40), _none_hits(10, total=40), attempts_a=20.0, attempts_b=20.0, **opts
    )
    assert fail_ci["relative"] == pytest.approx(0.10)
    assert fail_ci["low"] <= 0
    assert fail_ci["attempts_a"] >= 0.95 * fail_ci["attempts_b"]
    assert not fail_ci["better"]

    # Condition 3 fails (attempts_a < 0.95 * attempts_b), while relative >= 0.05 and low > 0 hold.
    fail_attempts = research_blindspot.compare_none_queues(
        _none_hits(30, total=40), _none_hits(10, total=40), attempts_a=18.9, attempts_b=20.0, **opts
    )
    assert fail_attempts["relative"] == pytest.approx(2.0)
    assert fail_attempts["low"] > 0
    assert fail_attempts["attempts_a"] < 0.95 * fail_attempts["attempts_b"]
    assert not fail_attempts["better"]

    # Empty NONE set does not crash and reports better=False.
    empty = pd.DataFrame({seed: pd.Series(dtype=bool) for seed in SEEDS})
    empty_res = research_blindspot.compare_none_queues(empty, empty, attempts_a=5.0, attempts_b=5.0, **opts)
    assert empty_res["difference"] == 0.0 and empty_res["low"] == 0.0 and not empty_res["better"]

    # Per-transaction hit value is the fraction of seeds that opened it (e.g., 1 of 2 seeds -> 0.5).
    partial_a = pd.DataFrame({42: [True, True, True, True], 123: [True, False, True, False]})
    partial_b = pd.DataFrame({42: [False, False, False, False], 123: [False, False, False, False]})
    partial_res = research_blindspot.compare_none_queues(
        partial_a, partial_b, attempts_a=10.0, attempts_b=10.0, **opts
    )
    assert partial_res["none_a"] == pytest.approx(3.0) and partial_res["none_b"] == pytest.approx(0.0)
    assert partial_res["difference"] == pytest.approx(3.0)
    assert partial_res["low"] >= 2.0 and partial_res["high"] <= 4.0 and partial_res["better"]


def test_select_share_tie_break_and_fallback_and_ignores_one():
    def _df(rows):
        return pd.DataFrame(rows, columns=["share", "k", "seed", "period", "attempts", "none"])

    # Tie in NONE among eligible shares -> pick smaller share (0.05 over 0.1).
    # Share 1.0 has higher NONE and attempts, but is outside candidate_shares.
    df_tie = _df([
        (0.0, 10, 42, "select", 20, 2),
        (0.05, 10, 42, "select", 19, 6),
        (0.1, 10, 42, "select", 20, 6),
        (0.2, 10, 42, "select", 18, 9),   # < 95% of 20 (19)
        (1.0, 10, 42, "select", 20, 15),  # not a candidate
    ])
    assert research_blindspot.select_share(df_tie, [0.05, 0.1, 0.2], primary_k=10) == 0.05

    # No candidate keeps 95% of baseline attempts -> pick smallest candidate share.
    df_fallback = _df([
        (0.0, 10, 42, "select", 20, 2),
        (0.05, 10, 42, "select", 18, 5),
        (0.1, 10, 42, "select", 17, 8),
        (0.2, 10, 42, "select", 15, 10),
    ])
    assert research_blindspot.select_share(df_fallback, [0.2, 0.05, 0.1], primary_k=10) == 0.05


def _build_small_workspace(tmp_path):
    (tmp_path / "configs").mkdir(exist_ok=True)
    config = {
        "queue": {"k": [2, 4], "primary_k": 4},
        "folds": {"score_days": [6, 7, 8, 9]},
        "replay": {"processed_dir": "data/replay"},
        "bootstrap": {"samples": 200, "seed": 42},
        "blindspot": {
            "primary": "minute",
            "secondary": "none",
            "shares": [0.25, 0.5],
            "select_days": [6, 7],
            "confirm_days": [8, 9],
        },
    }
    (tmp_path / "configs/research.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    # Day 5 is outside score_days and must be ignored.
    # Days 6-9 each have 6 transactions (tx_id 0..5 within day via unique global tx_id):
    # - Primary ranks named attempts at top, licit in middle, NONE at bottom.
    # - Secondary ranks NONE at top, licit/attempts at bottom.
    # Attempt "A1" appears on both day 6 and day 7 to test cross-day deduplication.
    # Attempt "A4" appears on both day 8 and day 9 to test confirm cross-day deduplication.
    rows = [
        {"tx_id": 0, "time_step": 5, "label": 1, "attempt": "OLD", "p": 0.99, "s": 0.99},
        # Day 6 (select)
        {"tx_id": 10, "time_step": 6, "label": 1, "attempt": "A1", "p": 0.95, "s": 0.90},
        {"tx_id": 11, "time_step": 6, "label": 1, "attempt": "A2", "p": 0.85, "s": 0.10},
        {"tx_id": 12, "time_step": 6, "label": 0, "attempt": "", "p": 0.75, "s": 0.20},
        {"tx_id": 13, "time_step": 6, "label": 0, "attempt": "", "p": 0.65, "s": 0.30},
        {"tx_id": 14, "time_step": 6, "label": 1, "attempt": "NONE", "p": 0.20, "s": 0.98},
        {"tx_id": 15, "time_step": 6, "label": 1, "attempt": "NONE", "p": 0.10, "s": 0.80},
        # Day 7 (select)
        {"tx_id": 20, "time_step": 7, "label": 1, "attempt": "A1", "p": 0.95, "s": 0.10},
        {"tx_id": 21, "time_step": 7, "label": 1, "attempt": "A3", "p": 0.85, "s": 0.20},
        {"tx_id": 22, "time_step": 7, "label": 0, "attempt": "", "p": 0.75, "s": 0.30},
        {"tx_id": 23, "time_step": 7, "label": 0, "attempt": "", "p": 0.65, "s": 0.40},
        {"tx_id": 24, "time_step": 7, "label": 1, "attempt": "NONE", "p": 0.20, "s": 0.95},
        {"tx_id": 25, "time_step": 7, "label": 1, "attempt": "NONE", "p": 0.10, "s": 0.85},
        # Day 8 (confirm)
        {"tx_id": 30, "time_step": 8, "label": 1, "attempt": "A4", "p": 0.95, "s": 0.15},
        {"tx_id": 31, "time_step": 8, "label": 1, "attempt": "A5", "p": 0.85, "s": 0.25},
        {"tx_id": 32, "time_step": 8, "label": 0, "attempt": "", "p": 0.75, "s": 0.35},
        {"tx_id": 33, "time_step": 8, "label": 0, "attempt": "", "p": 0.65, "s": 0.45},
        {"tx_id": 34, "time_step": 8, "label": 1, "attempt": "NONE", "p": 0.20, "s": 0.96},
        {"tx_id": 35, "time_step": 8, "label": 1, "attempt": "NONE", "p": 0.10, "s": 0.86},
        # Day 9 (confirm)
        {"tx_id": 40, "time_step": 9, "label": 1, "attempt": "A4", "p": 0.95, "s": 0.12},
        {"tx_id": 41, "time_step": 9, "label": 1, "attempt": "A6", "p": 0.85, "s": 0.22},
        {"tx_id": 42, "time_step": 9, "label": 0, "attempt": "", "p": 0.75, "s": 0.32},
        {"tx_id": 43, "time_step": 9, "label": 0, "attempt": "", "p": 0.65, "s": 0.42},
        {"tx_id": 44, "time_step": 9, "label": 1, "attempt": "NONE", "p": 0.20, "s": 0.97},
        {"tx_id": 45, "time_step": 9, "label": 1, "attempt": "NONE", "p": 0.10, "s": 0.87},
    ]
    full = pd.DataFrame(rows)
    replay = tmp_path / "data/replay"
    replay.mkdir(parents=True, exist_ok=True)
    full[["tx_id", "time_step", "label", "attempt"]].to_parquet(replay / "transactions.parquet", index=False)

    scored = full.loc[full["time_step"] >= 6].reset_index(drop=True)
    pred_dir = tmp_path / "data/predictions/research"
    pred_dir.mkdir(parents=True, exist_ok=True)
    scored[["tx_id", "time_step"]].assign(
        seed_42=scored["p"], seed_123=scored["p"]
    ).to_parquet(pred_dir / "minute.parquet", index=False)
    scored[["tx_id", "time_step"]].assign(
        seed_42=scored["s"], seed_123=scored["s"]
    ).to_parquet(pred_dir / "none.parquet", index=False)
    return full


def test_confirm_day_changes_do_not_affect_selected_share(tmp_path):
    full = _build_small_workspace(tmp_path)
    research_blindspot.main([], root=tmp_path)
    first_comp = pd.read_csv(tmp_path / "reports/research_r3_comparisons.csv")
    first_share = float(first_comp["share"].iloc[0])
    assert first_share == 0.5  # At K=4, both 0.25 and 0.5 keep 100% of attempts (3/3), 0.5 finds more NONE.

    # Drastically alter labels and attempts on confirm_days (8, 9) only.
    mutated = full[["tx_id", "time_step", "label", "attempt"]].copy()
    confirm_mask = mutated["time_step"].isin([8, 9])
    mutated.loc[confirm_mask, "label"] = 0
    mutated.loc[confirm_mask, "attempt"] = ""
    mutated.to_parquet(tmp_path / "data/replay/transactions.parquet", index=False)

    research_blindspot.main([], root=tmp_path)
    second_comp = pd.read_csv(tmp_path / "reports/research_r3_comparisons.csv")
    assert float(second_comp["share"].iloc[0]) == first_share
    assert second_comp.loc[second_comp["period"].eq("confirm"), "none_a"].eq(0.0).all()


def test_end_to_end_script_matches_direct_calculations_and_rejects_bad_order(tmp_path, capsys):
    _build_small_workspace(tmp_path)
    research_blindspot.main([], root=tmp_path)

    shares_df = pd.read_csv(tmp_path / "reports/research_r3_shares.csv")
    comp_df = pd.read_csv(tmp_path / "reports/research_r3_comparisons.csv")
    assert shares_df.columns.tolist() == research_blindspot.SHARES_COLUMNS
    assert comp_df.columns.tolist() == research_blindspot.COMPARISON_COLUMNS

    # 4 shares (0, 0.25, 0.5, 1) x 2 Ks x 2 seeds x 7 periods (select, confirm, all, day_6..day_9)
    assert len(shares_df) == 4 * 2 * 2 * 7
    assert len(comp_df) == 2 * 2

    indexed = shares_df.set_index(["share", "k", "seed", "period"])
    # Check day_6 at K=4, s=0.5 (n_pri=2 -> tx 10[A1], 11[A2]; n_sec=2 -> tx 14[NONE], skips 10, takes 15[NONE]):
    row_d6 = indexed.loc[(0.5, 4, 42, "day_6")]
    assert (row_d6["attempts"], row_d6["attempts_total"], row_d6["illicit"], row_d6["none"], row_d6["none_total"]) == (2, 2, 4, 2, 2)

    # Check select (days 6, 7) deduplication: A1 appears on both day 6 & 7 -> 3 unique attempts (A1, A2, A3), not 4.
    row_sel = indexed.loc[(0.5, 4, 42, "select")]
    assert (row_sel["attempts"], row_sel["attempts_total"], row_sel["illicit"], row_sel["none"], row_sel["none_total"]) == (3, 3, 8, 4, 4)

    # Check all (days 6-9) at K=4, s=0.0: primary picks 2 attempts + 2 licit per day -> 6 unique attempts, 0 NONE.
    row_all_zero = indexed.loc[(0.0, 4, 42, "all")]
    assert (row_all_zero["attempts"], row_all_zero["attempts_total"], row_all_zero["illicit"], row_all_zero["none"], row_all_zero["none_total"]) == (6, 6, 8, 0, 8)

    # Check all at K=2, s=0.5 (n_pri=1, n_sec=1):
    # Primary takes A1 (day 6), A1 (day 7), A4 (day 8), A4 (day 9) -> 2 unique attempts (A1, A4).
    # Secondary takes 1 NONE per day -> 4 NONE.
    row_all_k2 = indexed.loc[(0.5, 2, 42, "all")]
    assert (row_all_k2["attempts"], row_all_k2["attempts_total"], row_all_k2["illicit"], row_all_k2["none"], row_all_k2["none_total"]) == (2, 6, 8, 4, 8)

    # Check comparisons at confirm, K=4: share=0.5 finds all 4 NONE vs 0 for baseline, keeps 3/3 attempts.
    comp_confirm_k4 = comp_df.loc[comp_df["period"].eq("confirm") & comp_df["k"].eq(4)].iloc[0]
    assert comp_confirm_k4["share"] == 0.5
    assert (comp_confirm_k4["none_a"], comp_confirm_k4["none_b"], comp_confirm_k4["difference"]) == (4.0, 0.0, 4.0)
    assert (comp_confirm_k4["attempts_a"], comp_confirm_k4["attempts_b"]) == (3.0, 3.0)
    assert comp_confirm_k4["low"] == pytest.approx(4.0) and comp_confirm_k4["high"] == pytest.approx(4.0)
    assert bool(comp_confirm_k4["better"])

    stdout = capsys.readouterr().out
    assert "Selected share" in stdout and "day_6" in stdout and "confirm" in stdout

    # Reversed row order in secondary predictions must raise ValueError.
    none_path = tmp_path / "data/predictions/research/none.parquet"
    original_none = pd.read_parquet(none_path)
    original_none.iloc[::-1].to_parquet(none_path, index=False)
    with pytest.raises(ValueError, match="do not cover the scored days in order"):
        research_blindspot.main([], root=tmp_path)
    original_none.to_parquet(none_path, index=False)

    # Reversed row order in primary predictions must raise ValueError.
    minute_path = tmp_path / "data/predictions/research/minute.parquet"
    original_minute = pd.read_parquet(minute_path)
    original_minute.iloc[::-1].to_parquet(minute_path, index=False)
    with pytest.raises(ValueError, match="do not cover the scored days in order"):
        research_blindspot.main([], root=tmp_path)
    original_minute.to_parquet(minute_path, index=False)

    # Mismatched seed columns between primary and secondary must raise ValueError.
    original_none.drop(columns=["seed_123"]).to_parquet(none_path, index=False)
    with pytest.raises(ValueError, match="same seed columns"):
        research_blindspot.main([], root=tmp_path)
