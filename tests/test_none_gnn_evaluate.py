import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import none_gnn_evaluate

BASE_RUNS = ("none", "none_both", "none_gnn", "none_gnn_both")
ALL_RUNS = (*BASE_RUNS, "none_blend")


def _direct_daily_rank(days, tx_ids, scores):
    """Independent loop implementation of 1-based daily rank (higher score, then smaller tx_id)."""
    ranks = np.empty(len(scores), dtype=int)
    by_day = {}
    for idx, day in enumerate(days):
        by_day.setdefault(int(day), []).append(idx)
    for idxs in by_day.values():
        ordered = sorted(idxs, key=lambda i: (-float(scores[i]), int(tx_ids[i])))
        for pos, idx in enumerate(ordered, start=1):
            ranks[idx] = pos
    return ranks


def _direct_roc_auc(y_true, y_score):
    """Independent pairwise Mann-Whitney U calculation of ROC-AUC with exact tie handling."""
    pos = [float(s) for y, s in zip(y_true, y_score) if y == 1]
    neg = [float(s) for y, s in zip(y_true, y_score) if y == 0]
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _build_small_workspace(tmp_path: Path) -> Path:
    """Small dataset with ties, multi-day attempts, and days missing one label inside a kind."""
    # Day 1 is an unscored training day; days 6, 7, 8 are scored.
    # For each scored day:
    # - Day 6: big_payer has ONLY licit (missing NONE); one_off and other have both NONE & licit; plus attempts.
    # - Day 7: other has ONLY NONE + an attempt (missing licit); big_payer and one_off have both.
    # - Day 8: all three kinds have both NONE & licit, plus attempts.
    records = [
        # (tx_id, day, attempt, src_out_n, payment_format, pair_n, src_same_n)
        (1, 1, "", 0, "ACH", 0, 0),
        (2, 1, "99", 0, "ACH", 0, 0),
        # Day 6 (10 rows)
        (10, 6, "A1", 0, "ACH", 0, 0),         # attempt (one_off) - competes for rank, excluded from AUC
        (11, 6, "NONE", 0, "ACH", 0, 0),       # one_off NONE
        (12, 6, "NONE", 0, "ACH", 0, 0),       # one_off NONE
        (13, 6, "", 0, "ACH", 0, 0),           # one_off licit
        (14, 6, "", 0, "ACH", 0, 0),           # one_off licit
        (15, 6, "", 1500, "ACH", 0, 0),        # big_payer licit (only licit in big_payer on day 6)
        (16, 6, "", 2000, "Cheque", 0, 0),     # big_payer licit
        (17, 6, "NONE", 10, "Cheque", 0, 0),   # other NONE
        (18, 6, "", 10, "ACH", 1, 0),          # other licit (pair_n > 0)
        (19, 6, "A2", 1500, "Cheque", 0, 0),   # attempt inside big_payer
        # Day 7 (10 rows)
        (20, 7, "A1", 0, "ACH", 0, 0),         # same attempt A1 spanning day 6 and day 7
        (21, 7, "NONE", 0, "ACH", 0, 0),       # one_off NONE
        (22, 7, "", 0, "ACH", 0, 0),           # one_off licit
        (23, 7, "", 0, "ACH", 0, 0),           # one_off licit
        (24, 7, "NONE", 1200, "ACH", 0, 0),    # big_payer NONE
        (25, 7, "", 1200, "ACH", 0, 0),        # big_payer licit
        (26, 7, "", 1200, "Cheque", 0, 0),     # big_payer licit
        (27, 7, "NONE", 5, "ACH", 0, 2),       # other NONE (only NONE + attempt in other on day 7 -> no licit!)
        (28, 7, "NONE", 5, "Wire", 0, 0),      # other NONE
        (29, 7, "A3", 5, "Wire", 0, 0),        # attempt inside other (must NOT count as licit)
        # Day 8 (10 rows)
        (30, 8, "A4", 0, "ACH", 0, 0),         # attempt
        (31, 8, "NONE", 0, "ACH", 0, 0),       # one_off NONE
        (32, 8, "", 0, "ACH", 0, 0),           # one_off licit
        (33, 8, "NONE", 1100, "Wire", 0, 0),   # big_payer NONE
        (34, 8, "", 1100, "Wire", 0, 0),       # big_payer licit
        (35, 8, "NONE", 20, "Wire", 0, 0),     # other NONE
        (36, 8, "", 20, "Wire", 0, 0),         # other licit
        (37, 8, "", 20, "ACH", 0, 1),          # other licit
        (38, 8, "NONE", 0, "ACH", 0, 0),       # one_off NONE
        (39, 8, "", 0, "ACH", 0, 0),           # one_off licit
    ]
    df = pd.DataFrame(
        records, columns=["tx_id", "time_step", "attempt", "src_out_n", "payment_format", "pair_n", "src_same_n"]
    )
    df["label"] = (df["attempt"] != "").astype(int)
    keys = df[["tx_id", "time_step"]]

    data = tmp_path / "data/replay"
    data.mkdir(parents=True)
    df[["tx_id", "time_step", "label", "attempt"]].to_parquet(data / "transactions.parquet", index=False)
    keys.assign(payment_format=df["payment_format"]).to_parquet(data / "extra.parquet", index=False)
    keys.assign(
        src_out_n=df["src_out_n"].astype("float32"),
        pair_n=df["pair_n"].astype("float32"),
        src_same_n=df["src_same_n"].astype("float32"),
    ).to_parquet(data / "lifetime.parquet", index=False)

    scored = keys.loc[df["time_step"].isin([6, 7, 8])].reset_index(drop=True)
    # Scores carefully constructed with ties within runs and ties in the rank blend,
    # plus high scores on attempt rows so attempts occupy top ranks.
    score_vectors = {
        "none": {
            "seed_42": [
                0.90, 0.50, 0.50, 0.60, 0.20, 0.40, 0.10, 0.30, 0.30, 0.80,  # day 6 (ties: 0.50, 0.30)
                0.95, 0.40, 0.60, 0.60, 0.50, 0.50, 0.20, 0.70, 0.30, 0.85,  # day 7 (ties: 0.60, 0.50)
                0.88, 0.40, 0.70, 0.30, 0.30, 0.50, 0.60, 0.20, 0.10, 0.40,  # day 8 (ties: 0.40, 0.30)
            ],
            "seed_123": [
                0.85, 0.40, 0.60, 0.60, 0.20, 0.30, 0.10, 0.50, 0.50, 0.70,
                0.90, 0.30, 0.50, 0.70, 0.40, 0.60, 0.10, 0.80, 0.20, 0.75,
                0.92, 0.20, 0.60, 0.40, 0.40, 0.30, 0.50, 0.10, 0.30, 0.70,
            ],
        },
        "none_both": {
            "seed_42": [
                0.99, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.90,  # day 6: ranks 1..10
                0.95, 0.85, 0.50, 0.40, 0.60, 0.60, 0.20, 0.75, 0.30, 0.90,  # day 7: tie at 0.60
                0.95, 0.80, 0.50, 0.40, 0.40, 0.70, 0.30, 0.20, 0.60, 0.10,  # day 8: tie at 0.40
            ],
            "seed_123": [
                0.99, 0.75, 0.85, 0.55, 0.45, 0.35, 0.25, 0.65, 0.15, 0.95,
                0.96, 0.80, 0.40, 0.30, 0.50, 0.50, 0.10, 0.70, 0.60, 0.90,
                0.97, 0.82, 0.42, 0.50, 0.50, 0.62, 0.32, 0.22, 0.72, 0.12,
            ],
        },
        "none_gnn": {
            "seed_42": [
                0.95, 0.85, 0.85, 0.30, 0.20, 0.10, 0.05, 0.75, 0.15, 0.90,
                0.95, 0.90, 0.20, 0.10, 0.50, 0.50, 0.40, 0.80, 0.70, 0.85,
                0.95, 0.90, 0.20, 0.50, 0.50, 0.80, 0.30, 0.10, 0.85, 0.05,
            ],
            "seed_123": [
                0.94, 0.88, 0.82, 0.25, 0.15, 0.10, 0.05, 0.78, 0.12, 0.91,
                0.94, 0.89, 0.25, 0.15, 0.45, 0.55, 0.35, 0.82, 0.72, 0.86,
                0.94, 0.88, 0.25, 0.55, 0.45, 0.82, 0.35, 0.15, 0.84, 0.08,
            ],
        },
        "none_gnn_both": {
            "seed_42": [
                # Day 6: tx 11 gets rank 4, tx 12 gets rank 3 -> with none_both (ranks 3, 4), BOTH have blend rank mean 3.5 (exact tie!)
                0.99, 0.70, 0.80, 0.50, 0.60, 0.30, 0.40, 0.20, 0.10, 0.90,
                0.95, 0.88, 0.40, 0.30, 0.55, 0.55, 0.20, 0.78, 0.65, 0.90,
                0.95, 0.85, 0.45, 0.50, 0.50, 0.75, 0.35, 0.25, 0.65, 0.15,
            ],
            "seed_123": [
                0.99, 0.82, 0.78, 0.48, 0.52, 0.30, 0.20, 0.68, 0.10, 0.92,
                0.96, 0.86, 0.38, 0.28, 0.52, 0.48, 0.18, 0.76, 0.62, 0.91,
                0.97, 0.84, 0.44, 0.48, 0.52, 0.66, 0.34, 0.24, 0.74, 0.14,
            ],
        },
    }
    pred_dir = tmp_path / "data/predictions/research"
    pred_dir.mkdir(parents=True)
    for run, cols in score_vectors.items():
        scored.assign(**cols).to_parquet(pred_dir / f"{run}.parquet", index=False)

    (tmp_path / "configs").mkdir()
    configs = {
        "research": {
            "queue": {"k": [3, 5], "primary_k": 5},
            "folds": {"score_days": [6, 7, 8]},
            "replay": {"processed_dir": "data/replay"},
            "bootstrap": {"samples": 200, "seed": 42},
        },
        "none": {"big_payer": 1000},
        "evaluation": {"seeds": [42, 123]},
        "none_gnn": {
            "runs": {
                "none_gnn": {"blocks": ["tx"], "memory": 4320},
                "none_gnn_both": {"blocks": ["tx", "minute", "lifetime", "owner"], "memory": 14400},
            },
            "blends": {"none_blend": ["none_gnn_both", "none_both"]},
            "comparisons": [
                {"a": "none_gnn", "b": "none"},
                {"a": "none_gnn_both", "b": "none_both"},
                {"a": "none_blend", "b": "none_both"},
            ],
        },
    }
    for name, value in configs.items():
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump(value), encoding="utf-8")
    return tmp_path


def test_counts_kind_aucs_and_blend_match_direct_loop(tmp_path, capsys):
    root = _build_small_workspace(tmp_path)
    none_gnn_evaluate.main(root)
    stdout = capsys.readouterr().out

    runs_df = pd.read_csv(root / "reports/none_gnn_runs.csv")
    comp_df = pd.read_csv(root / "reports/none_gnn_comparisons.csv")

    expected_run_cols = [
        "run", "k", "seed", "period", "attempts", "illicit", "none", "none_total",
        "none_one_off", "none_big_payer", "none_other", "none_ap",
        "auc_one_off", "auc_big_payer", "auc_other",
    ]
    assert list(runs_df.columns) == expected_run_cols
    assert list(comp_df.columns) == [
        "a", "b", "kind", "k", "none_a", "none_b", "difference", "low", "high", "relative", "better"
    ]
    assert list(dict.fromkeys(runs_df["run"])) == list(ALL_RUNS)
    assert len(comp_df) == 3 * 4 * 2

    # Independent loop oracle over the scored days.
    tx = pd.read_parquet(root / "data/replay/transactions.parquet").query("time_step in [6, 7, 8]").reset_index(drop=True)
    extra = pd.read_parquet(root / "data/replay/extra.parquet").query("time_step in [6, 7, 8]").reset_index(drop=True)
    life = pd.read_parquet(root / "data/replay/lifetime.parquet").query("time_step in [6, 7, 8]").reset_index(drop=True)
    kinds = []
    for i in range(len(tx)):
        if life.loc[i, "src_out_n"] > 1000:
            kinds.append("big_payer")
        elif extra.loc[i, "payment_format"] == "ACH" and life.loc[i, "pair_n"] == 0 and life.loc[i, "src_same_n"] == 0:
            kinds.append("one_off")
        else:
            kinds.append("other")

    days = tx["time_step"].to_numpy()
    tx_ids = tx["tx_id"].to_numpy()
    attempts = tx["attempt"].to_numpy()
    labels = tx["label"].to_numpy()

    raw_scores = {
        run: pd.read_parquet(root / f"data/predictions/research/{run}.parquet")
        for run in BASE_RUNS
    }
    # Directly compute none_blend via independent rank loop over ALL transactions including attempts.
    blend_scores = {}
    for col in ("seed_42", "seed_123"):
        r1 = _direct_daily_rank(days, tx_ids, raw_scores["none_gnn_both"][col].to_numpy())
        r2 = _direct_daily_rank(days, tx_ids, raw_scores["none_both"][col].to_numpy())
        blend_scores[col] = -0.5 * (r1 + r2)
    # Confirm our deliberate blend tie on day 6 (tx_id 11 and 12 both have mean rank 3.5 -> score -3.5)
    assert blend_scores["seed_42"][1] == pytest.approx(-3.5)
    assert blend_scores["seed_42"][2] == pytest.approx(-3.5)
    # Confirm attempts took ranks 1 and 2 on day 6 in both models
    assert blend_scores["seed_42"][0] == pytest.approx(-1.0)
    assert blend_scores["seed_42"][9] == pytest.approx(-2.0)

    all_scores = {
        **{run: {col: raw_scores[run][col].to_numpy() for col in ("seed_42", "seed_123")} for run in BASE_RUNS},
        "none_blend": blend_scores,
    }

    indexed = runs_df.set_index(["run", "k", "seed", "period"])
    for run in ALL_RUNS:
        for seed in (42, 123):
            col = f"seed_{seed}"
            score = all_scores[run][col]
            ranks = _direct_daily_rank(days, tx_ids, score)

            # Direct loop for per-kind daily mean ROC-AUC, skipping days missing a class and excluding attempts.
            expected_auc = {}
            for kind in ("one_off", "big_payer", "other"):
                day_aucs = []
                for day in (6, 7, 8):
                    y_day, s_day = [], []
                    for i in range(len(tx)):
                        if days[i] == day and kinds[i] == kind and attempts[i] in ("", "NONE"):
                            y_day.append(1 if attempts[i] == "NONE" else 0)
                            s_day.append(score[i])
                    if 0 < sum(y_day) < len(y_day):
                        day_aucs.append(_direct_roc_auc(y_day, s_day))
                expected_auc[kind] = sum(day_aucs) / len(day_aucs)
            # Confirm day 6 was skipped for big_payer (2 days averaged) and day 7 skipped for other (2 days averaged)
            assert expected_auc["big_payer"] == pytest.approx(
                sum(
                    _direct_roc_auc(
                        [1 if attempts[i] == "NONE" else 0 for i in range(len(tx)) if days[i] == d and kinds[i] == "big_payer" and attempts[i] in ("", "NONE")],
                        [score[i] for i in range(len(tx)) if days[i] == d and kinds[i] == "big_payer" and attempts[i] in ("", "NONE")],
                    )
                    for d in (7, 8)
                ) / 2
            )

            for k in (3, 5):
                for period, day_filter in (("all", {6, 7, 8}), ("day_6", {6}), ("day_7", {7}), ("day_8", {8})):
                    row = indexed.loc[(run, k, seed, period)]
                    in_p = [i for i in range(len(tx)) if int(days[i]) in day_filter]
                    opened = [i for i in in_p if ranks[i] <= k]
                    named_attempts = {attempts[i] for i in opened if attempts[i] not in ("", "NONE")}
                    assert int(row["attempts"]) == len(named_attempts)
                    assert int(row["illicit"]) == sum(int(labels[i] == 1) for i in opened)
                    assert int(row["none"]) == sum(int(attempts[i] == "NONE") for i in opened)
                    assert int(row["none_total"]) == sum(int(attempts[i] == "NONE") for i in in_p)
                    for kind in ("one_off", "big_payer", "other"):
                        assert int(row[f"none_{kind}"]) == sum(
                            int(attempts[i] == "NONE" and kinds[i] == kind) for i in opened
                        )
                        if period == "all":
                            assert row[f"auc_{kind}"] == pytest.approx(expected_auc[kind])
                        else:
                            assert pd.isna(row[f"auc_{kind}"])

    # Check comparisons match seed means from runs_df.
    all_means = runs_df.query("period == 'all'").groupby(["run", "k"])[
        ["none", "none_one_off", "none_big_payer", "none_other"]
    ].mean()
    col_for_kind = {"all": "none", "one_off": "none_one_off", "big_payer": "none_big_payer", "other": "none_other"}
    for _, crow in comp_df.iterrows():
        metric = col_for_kind[crow["kind"]]
        assert crow["none_a"] == pytest.approx(all_means.loc[(crow["a"], crow["k"]), metric])
        assert crow["none_b"] == pytest.approx(all_means.loc[(crow["b"], crow["k"]), metric])
        assert crow["difference"] == pytest.approx(crow["none_a"] - crow["none_b"])

        # Redraw the NONE transactions 200 times and read the 2.5% and 97.5% points.
        rows = [i for i in range(len(tx)) if attempts[i] == "NONE" and crow["kind"] in ("all", kinds[i])]
        gaps = []
        for i in rows:
            opened = {
                run: sum(
                    _direct_daily_rank(days, tx_ids, all_scores[run][col])[i] <= crow["k"]
                    for col in ("seed_42", "seed_123")
                )
                for run in (crow["a"], crow["b"])
            }
            gaps.append(opened[crow["a"]] - opened[crow["b"]])
        draws = np.random.default_rng(42).integers(0, len(gaps), size=(200, len(gaps)))
        low, high = np.quantile([sum(gaps[j] for j in draw) / 2 for draw in draws], [0.025, 0.975])
        assert (crow["low"], crow["high"]) == (pytest.approx(low), pytest.approx(high))
        assert bool(crow["better"]) == (crow["relative"] >= 0.05 and low > 0)
    assert set(comp_df["better"]) == {True, False}

    # Check G1-G4 lines printed in stdout match README rules.
    primary_comp = comp_df.query("k == 5 and kind == 'all'").set_index(["a", "b"])
    for code, a, b in (("G1", "none_gnn", "none"), ("G2", "none_gnn_both", "none_both"), ("G3", "none_blend", "none_both")):
        expected_status = "đạt" if bool(primary_comp.loc[(a, b), "better"]) else "không đạt"
        matching = [line for line in stdout.splitlines() if line.startswith(f"{code} ")]
        assert len(matching) == 1
        row = primary_comp.loc[(a, b)]
        assert matching[0] == (
            f"{code} ({a} - {b}, K=5): {expected_status} | {row['none_a']:.1f} vs {row['none_b']:.1f}, "
            f"hiệu {row['difference']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}], {row['relative'] * 100:+.1f}%"
        )

    g4_auc = runs_df.query("run == 'none_gnn_both' and period == 'all' and k == 5")["auc_big_payer"].mean()
    g4_expected = "đạt" if 0.45 <= g4_auc <= 0.55 else "không đạt"
    g4_lines = [line for line in stdout.splitlines() if line.startswith("G4 ")]
    assert len(g4_lines) == 1
    assert f": {g4_expected} |" in g4_lines[0]
    assert f"{g4_auc:.3f}" in g4_lines[0]


@pytest.mark.parametrize("bad_run", BASE_RUNS)
def test_wrong_row_order_raises_with_filename(tmp_path, bad_run):
    root = _build_small_workspace(tmp_path)
    path = root / f"data/predictions/research/{bad_run}.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)

    with pytest.raises(ValueError, match=rf"{bad_run}\.parquet"):
        none_gnn_evaluate.main(root)


@pytest.mark.parametrize("bad_run", BASE_RUNS)
def test_missing_row_raises_with_filename(tmp_path, bad_run):
    root = _build_small_workspace(tmp_path)
    path = root / f"data/predictions/research/{bad_run}.parquet"
    pd.read_parquet(path).iloc[:-1].to_parquet(path, index=False)

    with pytest.raises(ValueError, match=rf"{bad_run}\.parquet"):
        none_gnn_evaluate.main(root)


@pytest.mark.parametrize("bad_run", BASE_RUNS)
def test_missing_seed_raises_with_filename(tmp_path, bad_run):
    root = _build_small_workspace(tmp_path)
    path = root / f"data/predictions/research/{bad_run}.parquet"
    pd.read_parquet(path).drop(columns=["seed_123"]).to_parquet(path, index=False)

    with pytest.raises(ValueError, match=rf"{bad_run}\.parquet"):
        none_gnn_evaluate.main(root)


def test_seed_missing_from_every_file_raises(tmp_path):
    root = _build_small_workspace(tmp_path)
    for run in BASE_RUNS:
        path = root / f"data/predictions/research/{run}.parquet"
        pd.read_parquet(path).drop(columns=["seed_123"]).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="seed_123"):
        none_gnn_evaluate.main(root)


def test_format_verdicts_boundaries():
    comparisons = pd.DataFrame([
        {"a": "none_gnn", "b": "none", "kind": "all", "k": 100, "none_a": 20.0, "none_b": 10.0, "difference": 10.0, "low": 2.0, "high": 18.0, "relative": 1.0, "better": True},
        {"a": "none_gnn_both", "b": "none_both", "kind": "all", "k": 100, "none_a": 36.0, "none_b": 35.0, "difference": 1.0, "low": -3.0, "high": 5.0, "relative": 0.028, "better": False},
        {"a": "none_blend", "b": "none_both", "kind": "all", "k": 100, "none_a": 5.0, "none_b": 0.0, "difference": 5.0, "low": 1.0, "high": 9.0, "relative": np.inf, "better": True},
    ])
    for auc, expected in ((0.45, "đạt"), (0.50, "đạt"), (0.55, "đạt"), (0.449, "không đạt"), (0.551, "không đạt"), (np.nan, "không đạt")):
        runs = pd.DataFrame([
            {"run": "none_gnn_both", "k": 100, "seed": 42, "period": "all", "auc_big_payer": auc},
        ])
        lines = none_gnn_evaluate.format_verdicts(runs, comparisons, 100)
        assert ": đạt |" in lines[0]
        assert ": không đạt |" in lines[1]
        assert ": đạt |" in lines[2] and "+inf" in lines[2]
        assert f": {expected} |" in lines[3]


def test_script_does_not_import_torch_or_xgboost():
    tree = ast.parse(Path(none_gnn_evaluate.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "xgboost" not in imported
