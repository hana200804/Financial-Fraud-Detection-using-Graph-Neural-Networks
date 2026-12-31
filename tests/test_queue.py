import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from finguard.evaluation.queue import ATTEMPT_COLUMNS, BASE_COLUMNS, queue_counts, review_rank
from finguard.evaluation.temporal import metrics_by_step
from scripts import queue_elliptic

SEEDS = [42, 123]
OUTPUT_COLUMNS = [
    "run",
    "seed",
    "policy",
    "time_step",
    "k",
    "reviewed",
    "illicit",
    "licit",
    "unknown",
    "illicit_total",
]


class SyntheticClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, column, bias=0.0):
        self.column = column
        self.bias = bias

    def predict_proba(self, features):
        value = features[self.column].to_numpy(dtype=np.float64)
        score = np.clip(0.5 + value / 20.0 + self.bias, 0.0, 1.0)
        return np.column_stack((1.0 - score, score))


def _naive_queue_counts(period, tx_id, label, score, ks, threshold=None, attempt=None):
    rows_by_period: dict[object, list[tuple]] = {}
    has_attempt = attempt is not None
    for i in range(len(period)):
        item = (
            float(score[i]),
            tx_id[i],
            int(label[i]),
            attempt[i] if has_attempt else None,
        )
        rows_by_period.setdefault(period[i], []).append(item)

    out = []
    for p in sorted(rows_by_period):
        ranked = sorted(rows_by_period[p], key=lambda item: (-item[0], item[1]))
        illicit_total = sum(1 for item in ranked if item[2] == 1)
        if has_attempt:
            attempts_total = len({item[3] for item in ranked if item[3] not in ("", "NONE")})
            none_total = sum(1 for item in ranked if item[3] == "NONE")
        eligible = (
            ranked
            if threshold is None
            else [item for item in ranked if item[0] >= float(threshold)]
        )
        for k in sorted(ks):
            picked = eligible[:k]
            row = {
                "period": p,
                "k": int(k),
                "reviewed": len(picked),
                "illicit": sum(1 for item in picked if item[2] == 1),
                "licit": sum(1 for item in picked if item[2] == 0),
                "unknown": sum(1 for item in picked if item[2] == -1),
                "illicit_total": illicit_total,
            }
            if has_attempt:
                row["attempts"] = len({item[3] for item in picked if item[3] not in ("", "NONE")})
                row["attempts_total"] = attempts_total
                row["none"] = sum(1 for item in picked if item[3] == "NONE")
                row["none_total"] = none_total
            out.append(row)
    cols = BASE_COLUMNS if not has_attempt else BASE_COLUMNS + ATTEMPT_COLUMNS
    return pd.DataFrame(out, columns=cols)


def test_hand_calculated_two_periods_with_ties_and_unknowns():
    # Period 1 ranked order:
    #   rank 1: tx 10, score 0.9, label -1, attempt ""
    #   rank 2: tx 20, score 0.8, label 1,  attempt "C1"  (wins tie against tx 30)
    #   rank 3: tx 30, score 0.8, label 0,  attempt ""
    #   rank 4: tx 40, score 0.2, label 1,  attempt "NONE"
    # Period 2 ranked order:
    #   rank 1: tx 5,  score 0.7, label 1,  attempt "C2"
    #   rank 2: tx 6,  score 0.6, label -1, attempt ""
    #   rank 3: tx 7,  score 0.5, label 1,  attempt "C2"
    period = [2, 1, 1, 1, 2, 1, 2]
    tx_id = [7, 30, 10, 40, 5, 20, 6]
    label = [1, 0, -1, 1, 1, 1, -1]
    score = [0.5, 0.8, 0.9, 0.2, 0.7, 0.8, 0.6]
    attempt = ["C2", "", "", "NONE", "C2", "C1", ""]

    ranks = review_rank(period, tx_id, score)
    np.testing.assert_array_equal(ranks, np.array([3, 3, 1, 4, 1, 2, 2], dtype=np.int64))

    no_att = queue_counts(period, tx_id, label, score, ks=[2, 3])
    assert no_att.columns.tolist() == BASE_COLUMNS
    expected_no_att = pd.DataFrame(
        [
            {"period": 1, "k": 2, "reviewed": 2, "illicit": 1, "licit": 0, "unknown": 1, "illicit_total": 2},
            {"period": 1, "k": 3, "reviewed": 3, "illicit": 1, "licit": 1, "unknown": 1, "illicit_total": 2},
            {"period": 2, "k": 2, "reviewed": 2, "illicit": 1, "licit": 0, "unknown": 1, "illicit_total": 2},
            {"period": 2, "k": 3, "reviewed": 3, "illicit": 2, "licit": 0, "unknown": 1, "illicit_total": 2},
        ]
    )
    pd.testing.assert_frame_equal(no_att, expected_no_att)

    with_att = queue_counts(period, tx_id, label, score, ks=[2, 4], threshold=0.6, attempt=attempt)
    assert with_att.columns.tolist() == BASE_COLUMNS + ATTEMPT_COLUMNS
    expected_with_att = pd.DataFrame(
        [
            {
                "period": 1, "k": 2, "reviewed": 2, "illicit": 1, "licit": 0, "unknown": 1,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 0, "none_total": 1,
            },
            {
                "period": 1, "k": 4, "reviewed": 3, "illicit": 1, "licit": 1, "unknown": 1,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 0, "none_total": 1,
            },
            {
                "period": 2, "k": 2, "reviewed": 2, "illicit": 1, "licit": 0, "unknown": 1,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 0, "none_total": 0,
            },
            {
                "period": 2, "k": 4, "reviewed": 2, "illicit": 1, "licit": 0, "unknown": 1,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 0, "none_total": 0,
            },
        ]
    )
    pd.testing.assert_frame_equal(with_att, expected_with_att)


def test_row_permutation_invariance():
    rng = np.random.default_rng(7)
    period = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3])
    tx_id = np.array([101, 102, 103, 104, 101, 202, 203, 301, 302])
    label = np.array([1, 0, -1, 1, 0, 1, -1, 1, 0])
    score = np.array([0.8, 0.8, 0.8, 0.1, 0.5, 0.5, 0.9, 0.4, 0.4])
    attempt = np.array(["A1", "", "", "NONE", "", "A2", "", "NONE", ""])

    perm = rng.permutation(len(period))
    base_ranks = review_rank(period, tx_id, score)
    perm_ranks = review_rank(period[perm], tx_id[perm], score[perm])
    np.testing.assert_array_equal(perm_ranks, base_ranks[perm])

    for thr in (None, 0.5):
        base_df = queue_counts(period, tx_id, label, score, ks=[1, 2, 5], threshold=thr, attempt=attempt)
        perm_df = queue_counts(
            period[perm], tx_id[perm], label[perm], score[perm],
            ks=[1, 2, 5], threshold=thr, attempt=attempt[perm],
        )
        pd.testing.assert_frame_equal(base_df, perm_df)


def test_k_larger_than_period_and_threshold_eliminating_whole_period():
    period = [10, 10, 20, 20, 20]
    tx_id = [1, 2, 3, 4, 5]
    label = [1, -1, 1, 0, 1]
    score = [0.2, 0.1, 0.9, 0.8, 0.7]
    attempt = ["C1", "", "C2", "", "NONE"]

    # K=10 exceeds both period sizes; threshold=0.5 eliminates all of period 10.
    result = queue_counts(period, tx_id, label, score, ks=[2, 10], threshold=0.5, attempt=attempt)
    expected = pd.DataFrame(
        [
            {
                "period": 10, "k": 2, "reviewed": 0, "illicit": 0, "licit": 0, "unknown": 0,
                "illicit_total": 1, "attempts": 0, "attempts_total": 1, "none": 0, "none_total": 0,
            },
            {
                "period": 10, "k": 10, "reviewed": 0, "illicit": 0, "licit": 0, "unknown": 0,
                "illicit_total": 1, "attempts": 0, "attempts_total": 1, "none": 0, "none_total": 0,
            },
            {
                "period": 20, "k": 2, "reviewed": 2, "illicit": 1, "licit": 1, "unknown": 0,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 0, "none_total": 1,
            },
            {
                "period": 20, "k": 10, "reviewed": 3, "illicit": 2, "licit": 1, "unknown": 0,
                "illicit_total": 2, "attempts": 1, "attempts_total": 1, "none": 1, "none_total": 1,
            },
        ]
    )
    pd.testing.assert_frame_equal(result, expected)


def test_random_data_invariants_match_direct_reference():
    rng = np.random.default_rng(1234)
    n = 300
    period = rng.integers(1, 6, size=n)
    tx_id = np.arange(1, n + 1, dtype=np.int64)
    rng.shuffle(tx_id)
    label = rng.choice([-1, 0, 1], size=n, p=[0.5, 0.3, 0.2])
    # Quantize scores to force ties.
    score = np.round(rng.uniform(0.0, 1.0, size=n), 2)
    case_pool = np.array(["CASE_A", "CASE_B", "CASE_C", "CASE_D", "NONE"])
    attempt = np.where(label == 1, rng.choice(case_pool, size=n), "")

    ks = [5, 20, 100]
    for thr in (None, 0.35, 0.99):
        actual = queue_counts(
            pd.Series(period),
            pd.Series(tx_id),
            pd.Series(label),
            pd.Series(score),
            ks=ks,
            threshold=thr,
            attempt=pd.Series(attempt),
        )
        assert (actual["illicit"] + actual["licit"] + actual["unknown"]).eq(actual["reviewed"]).all()
        expected = _naive_queue_counts(period, tx_id, label, score, ks, threshold=thr, attempt=attempt)
        pd.testing.assert_frame_equal(actual, expected)


def test_attempt_deduplication_and_none_not_counted_as_case():
    period = [1, 1, 1, 1, 1, 1]
    tx_id = [1, 2, 3, 4, 5, 6]
    label = [1, 1, 1, 1, 0, 1]
    score = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    attempt = ["V1", "V1", "NONE", "NONE", "", "V2"]

    res = queue_counts(period, tx_id, label, score, ks=[2, 4, 6], attempt=attempt)
    assert res["attempts"].tolist() == [1, 1, 2]
    assert res["attempts_total"].tolist() == [2, 2, 2]
    assert res["none"].tolist() == [0, 2, 2]
    assert res["none_total"].tolist() == [2, 2, 2]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            {"period": [1, 1], "tx_id": [1], "label": [1, 0], "score": [0.5, 0.4], "ks": [1]},
            "same length",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1], "score": [0.5, 0.4], "ks": [1]},
            "same length",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, np.nan], "ks": [1]},
            "finite",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, np.inf], "ks": [1]},
            "finite",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 2], "score": [0.5, 0.4], "ks": [1]},
            "-1, 0, or 1",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0.5], "score": [0.5, 0.4], "ks": [1]},
            "-1, 0, or 1",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [True, False], "score": [0.5, 0.4], "ks": [1]},
            "-1, 0, or 1",
        ),
        (
            {"period": [1, 1], "tx_id": [7, 7], "label": [1, 0], "score": [0.9, 0.1], "ks": [1]},
            "Duplicate tx_id",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": [0]},
            "positive integer",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": [-2]},
            "positive integer",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": [1.5]},
            "positive integer",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": [True]},
            "positive integer",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": []},
            "empty",
        ),
        (
            {"period": [1, 1], "tx_id": [1, 2], "label": [1, 0], "score": [0.5, 0.4], "ks": [2, 2]},
            "duplicate",
        ),
        (
            {
                "period": [1, 1], "tx_id": [1, 2], "label": [1, 0],
                "score": [0.5, 0.4], "ks": [1], "threshold": float("nan"),
            },
            "finite",
        ),
        (
            {
                "period": [1, 1], "tx_id": [1, 2], "label": [1, 0],
                "score": [0.5, 0.4], "ks": [1], "attempt": ["A1", None],
            },
            "string",
        ),
        (
            {
                "period": [1, 1], "tx_id": [1, 2], "label": [1, 0],
                "score": [0.5, 0.4], "ks": [1], "attempt": ["A1", 123],
            },
            "string",
        ),
        (
            {
                "period": [1, 1], "tx_id": [1, 2], "label": [1, 0],
                "score": [0.5, 0.4], "ks": [1], "attempt": pd.Series(["A1", 123], dtype=object),
            },
            "string",
        ),
        (
            {
                "period": [1, 1], "tx_id": [1, 2], "label": [1, 0],
                "score": [0.5, 0.4], "ks": [1], "attempt": ["A1"],
            },
            "same length",
        ),
    ],
)
def test_invalid_inputs_raise_clear_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        queue_counts(**kwargs)


def test_review_rank_rejects_duplicate_tx_and_non_finite_score():
    with pytest.raises(ValueError, match="Duplicate tx_id"):
        review_rank([1, 1], [5, 5], [0.9, 0.2])
    with pytest.raises(ValueError, match="finite"):
        review_rank([1, 2], [5, 6], [0.9, np.nan])


@pytest.fixture
def elliptic_workspace(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    values = {
        "data": {"processed_dir": "data/processed"},
        "evaluation": {
            "split": {"train": [1, 29], "val": [30, 34], "test": [35, 49]},
            "seeds": SEEDS,
            "max_fpr": 0.01,
            "top_k": 2,
        },
        "final": {"selected": {"experiment": "E05", "mode": None}, "drift_step": 43},
        "research": {"queue": {"k": [2, 4], "primary_k": 2}},
    }
    for name, cfg in values.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    nodes = pd.DataFrame(
        {
            "tx_id": [1, 2, 10, 11, 12, 13, 20, 21, 22, 23],
            "time_step": [34, 34, 35, 35, 35, 35, 43, 43, 43, 43],
            "label": [0, 1, 1, -1, 0, -1, -1, 0, 1, -1],
            "local_1": [-1.0, 2.0, 6.0, 8.0, -4.0, 2.0, 7.0, -2.0, 1.0, 5.0],
            "agg_1": [0.0, 1.0, 4.0, 2.0, -5.0, 3.0, 1.0, -4.0, 6.0, -1.0],
        }
    )
    nodes.to_parquet(processed / "nodes.parquet", index=False)

    test_nodes = nodes.loc[nodes["time_step"].between(35, 49)]
    labelled = test_nodes.loc[test_nodes["label"].isin([0, 1])]

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    ref_rows = []
    for run, col, thr in (("E02", "agg_1", 0.65), ("E05", "local_1", 0.70)):
        for seed in SEEDS:
            clf = SyntheticClassifier(col, bias=0.01 if seed == 123 else 0.0)
            joblib.dump(
                {
                    "experiment": run,
                    "seed": seed,
                    "columns": [col],
                    "model": clf,
                    "threshold": thr,
                },
                models_dir / f"{run}_seed{seed}.joblib",
            )
            scores = clf.predict_proba(labelled[[col]])[:, 1]
            step_df = metrics_by_step(labelled["time_step"], labelled["label"], scores, thr)
            ref_rows.append(step_df.assign(run=run, seed=seed))

    reports = tmp_path / "reports"
    reports.mkdir()
    pd.concat(ref_rows, ignore_index=True).to_csv(reports / "final_test_by_step.csv", index=False)
    return test_nodes


def test_script_requires_unlock_before_reading_any_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(queue_elliptic.Path, "read_text", lambda *_a, **_kw: pytest.fail("read_text"))
    monkeypatch.setattr(queue_elliptic.Path, "glob", lambda *_a, **_kw: pytest.fail("glob"))
    monkeypatch.setattr(pd, "read_parquet", lambda *_a, **_kw: pytest.fail("read_parquet"))
    monkeypatch.setattr(pd, "read_csv", lambda *_a, **_kw: pytest.fail("read_csv"))
    with pytest.raises(SystemExit) as exit_info:
        queue_elliptic.main([], root=tmp_path)
    assert exit_info.value.code != 0
    assert "--unlock-test" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_script_stops_without_writing_when_ap_diverges(tmp_path, elliptic_workspace):
    ref_path = tmp_path / "reports/final_test_by_step.csv"
    ref = pd.read_csv(ref_path)
    # Perturb E05 AP beyond 1e-4 tolerance.
    mask = ref["run"].eq("E05") & ref["seed"].eq(42) & ref["time_step"].eq(35)
    ref.loc[mask, "average_precision"] -= 2e-4
    ref.to_csv(ref_path, index=False)

    with pytest.raises(ValueError, match="E05 AP differs"):
        queue_elliptic.main(["--unlock-test"], root=tmp_path)
    assert not (tmp_path / "reports/queue_elliptic.csv").exists()

    # Restore E05, perturb E02 beyond 5e-3 tolerance.
    ref.loc[mask, "average_precision"] += 2e-4
    mask_e02 = ref["run"].eq("E02") & ref["seed"].eq(42) & ref["time_step"].eq(43)
    ref.loc[mask_e02, "average_precision"] -= 6e-3
    ref.to_csv(ref_path, index=False)

    with pytest.raises(ValueError, match="E02 AP differs"):
        queue_elliptic.main(["--unlock-test"], root=tmp_path)
    assert not (tmp_path / "reports/queue_elliptic.csv").exists()


def test_script_writes_expected_csv_and_summary_and_allows_e02_tolerance(
    tmp_path, elliptic_workspace, capsys
):
    test_nodes = elliptic_workspace
    labelled = test_nodes.loc[test_nodes["label"].isin([0, 1])]

    # Perturb E02 AP by 2e-3 (above E05's 1e-4, within E02's 5e-3).
    ref_path = tmp_path / "reports/final_test_by_step.csv"
    ref = pd.read_csv(ref_path)
    mask_e02 = ref["run"].eq("E02") & ref["seed"].eq(42) & ref["time_step"].eq(35)
    ref.loc[mask_e02, "average_precision"] -= 2e-3
    ref.to_csv(ref_path, index=False)

    queue_elliptic.main(["--unlock-test"], root=tmp_path)

    out_path = tmp_path / "reports/queue_elliptic.csv"
    assert out_path.is_file()
    result = pd.read_csv(out_path)
    assert result.columns.tolist() == OUTPUT_COLUMNS
    assert "precision" not in result.columns
    assert set(result["run"]) == {"E02", "E05"}
    assert set(result["seed"]) == set(SEEDS)
    assert set(result["policy"]) == {"rank", "threshold", "labelled_only"}
    assert set(result["time_step"]) == {35, 43}
    assert set(result["k"]) == {2, 4}

    # Verify all three policies against direct queue_counts calls for E05 seed 42.
    art = joblib.load(tmp_path / "models/E05_seed42.joblib")
    all_scores = art["model"].predict_proba(test_nodes[art["columns"]])[:, 1]
    lab_scores = art["model"].predict_proba(labelled[art["columns"]])[:, 1]
    for policy, expected in (
        ("rank", queue_counts(test_nodes["time_step"], test_nodes["tx_id"], test_nodes["label"], all_scores, [2, 4])),
        ("threshold", queue_counts(test_nodes["time_step"], test_nodes["tx_id"], test_nodes["label"], all_scores, [2, 4], threshold=art["threshold"])),
        ("labelled_only", queue_counts(labelled["time_step"], labelled["tx_id"], labelled["label"], lab_scores, [2, 4])),
    ):
        actual = (
            result.loc[result["run"].eq("E05") & result["seed"].eq(42) & result["policy"].eq(policy)]
            .drop(columns=["run", "seed", "policy"])
            .rename(columns={"time_step": "period"})
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(actual, expected)

    stdout = capsys.readouterr().out
    assert "before_43" in stdout
    assert "from_43" in stdout
    assert "illicit_rate_min" in stdout
    assert "illicit_rate_max" in stdout
    assert "precision" not in stdout.lower()
