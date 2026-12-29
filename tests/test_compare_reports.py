from __future__ import annotations

from pathlib import Path
import subprocess

import pandas as pd
import pytest

from scripts import compare_reports

SEEDS = (42, 123, 456, 789, 2025)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _write_fake_reports(reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"experiment": e, "seed": s, "average_precision": ap}
        for e, ap in [("E01", 0.570), ("E01T", 0.485), ("E05", 0.988), ("E05T", 0.991)]
        for s in SEEDS
    ]).to_csv(reports / "baseline_val_runs.csv", index=False)

    pd.DataFrame([
        {"experiment": e, "seed": s, "average_precision": ap}
        for e, ap in [("E07", 0.951), ("E10", 0.956)]
        for s in SEEDS
    ]).to_csv(reports / "neural_val_runs.csv", index=False)

    pd.DataFrame([
        {"experiment": e, "mode": m, "seed": s, "average_precision": ap}
        for e, m, ap in [("E03H", "holdout", 0.979), ("E04H", "holdout", 0.970), ("E15", "holdout", 0.976)]
        for s in SEEDS
    ]).to_csv(reports / "hybrid_val_runs.csv", index=False)

    pd.DataFrame([
        {"variant": v, "seed": s, "average_precision": ap}
        for v, ap in [("base", 0.956), ("no_edges", 0.948)]
        for s in SEEDS
    ]).to_csv(reports / "ablation_val_runs.csv", index=False)

    pd.DataFrame([
        {"run": r, "seed": s, "average_precision": ap}
        for r, ap in [
            ("E01", 0.196), ("E01T", 0.176), ("E05", 0.769), ("E05T", 0.780),
            ("E07", 0.586), ("E10", 0.528),
            ("E03H/holdout", 0.751), ("E04H/holdout", 0.760), ("E15/holdout", 0.745),
        ]
        for s in SEEDS
    ]).to_csv(reports / "final_test_runs.csv", index=False)

    pd.DataFrame([
        {"name": "GraphSAGE so với XGBoost (local)", "a": "E10", "b": "E05", "period": "all",
         "metric": "average_precision", "difference": -0.241, "low": -0.267, "high": -0.211},
        {"name": "GraphSAGE so với XGBoost (local)", "a": "E10", "b": "E05", "period": "all",
         "metric": "f1", "difference": -0.135, "low": -0.157, "high": -0.114},
        {"name": "GAT so với MLP (local)", "a": "E11", "b": "E07", "period": "all",
         "metric": "average_precision", "difference": 0.034, "low": 0.010, "high": 0.056},
        {"name": "XGBoost all so với local", "a": "E06", "b": "E05", "period": "all",
         "metric": "average_precision", "difference": 0.004, "low": -0.002, "high": 0.010},
    ]).to_csv(reports / "final_comparisons.csv", index=False, encoding="utf-8")


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test User")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _write_fake_reports(tmp_path / "reports")
    _git(tmp_path, "add", "reports")
    _git(tmp_path, "commit", "-m", "Add initial fake reports")
    return tmp_path


def test_identical_reports_pass(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert compare_reports.main(fake_repo) == 0
    out = capsys.readouterr().out
    assert "RESULT: PASS" in out and "Rows compared:" in out


@pytest.mark.parametrize(
    ("filename", "col"),
    [("baseline_val_runs.csv", "experiment"), ("final_test_runs.csv", "run")],
)
def test_e05_diff_2e_4_fails(
    fake_repo: Path, capsys: pytest.CaptureFixture[str], filename: str, col: str,
) -> None:
    path = fake_repo / "reports" / filename
    df = pd.read_csv(path)
    df.loc[(df[col] == "E05") & (df["seed"] == 42), "average_precision"] += 2e-4
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert "E05" in out and "RESULT: FAIL" in out and "Paired Comparisons" in out


def test_e01_diff_2e_3_passes(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for filename, col in (("baseline_val_runs.csv", "experiment"), ("final_test_runs.csv", "run")):
        path = fake_repo / "reports" / filename
        df = pd.read_csv(path)
        df.loc[(df[col] == "E01") & (df["seed"] == 42), "average_precision"] += 2e-3
        df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 0
    assert "RESULT: PASS" in capsys.readouterr().out


def test_e01_diff_5e_3_fails(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "baseline_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[(df["experiment"] == "E01") & (df["seed"] == 42), "average_precision"] += 5e-3
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert "E01" in out and "RESULT: FAIL" in out


def test_neural_diff_0_03_passes_and_prints_diff(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "neural_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[df["experiment"] == "E07", "average_precision"] += 0.03
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 0
    out = capsys.readouterr().out
    assert "E07" in out and "+0.030000" in out and "RESULT: PASS" in out


def test_e03h_and_e04h_are_in_hybrid_group(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "final_test_runs.csv"
    df = pd.read_csv(path)
    df.loc[df["run"].isin(["E03H/holdout", "E04H/holdout"]), "average_precision"] += 0.02
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 0
    out = capsys.readouterr().out
    assert "E03H/holdout" in out and "E04H/holdout" in out and "+0.020000" in out


def test_comparison_ci_excludes_zero_sign_flip_fails(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "final_comparisons.csv"
    df = pd.read_csv(path, encoding="utf-8")
    df.loc[(df["a"] == "E10") & (df["b"] == "E05") & (df["metric"] == "average_precision"), "difference"] = 0.05
    df.to_csv(path, index=False, encoding="utf-8")

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert "sign flipped" in out.lower() and "E10 vs E05" in out and "RESULT: FAIL" in out


def test_comparison_ci_includes_zero_sign_flip_passes(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "final_comparisons.csv"
    df = pd.read_csv(path, encoding="utf-8")
    df.loc[(df["a"] == "E06") & (df["b"] == "E05") & (df["metric"] == "average_precision"), "difference"] = -0.003
    df.to_csv(path, index=False, encoding="utf-8")

    assert compare_reports.main(fake_repo) == 0
    out = capsys.readouterr().out
    assert "SKIP (CI includes 0)" in out and "RESULT: PASS" in out


@pytest.mark.parametrize(
    ("filename", "col", "model"),
    [("baseline_val_runs.csv", "experiment", "E05"), ("neural_val_runs.csv", "experiment", "E10")],
)
def test_missing_seed_fails(
    fake_repo: Path, capsys: pytest.CaptureFixture[str], filename: str, col: str, model: str,
) -> None:
    path = fake_repo / "reports" / filename
    df = pd.read_csv(path)
    df = df.loc[~((df[col] == model) & (df["seed"] == 789))]
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert model in out and "789" in out and "missing in new" in out and "RESULT: FAIL" in out


def test_nan_on_one_side_fails(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "ablation_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[(df["variant"] == "base") & (df["seed"] == 42), "average_precision"] = float("nan")
    df.to_csv(path, index=False)

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert "NaN" in out and "base" in out and "RESULT: FAIL" in out


def test_missing_file_fails_and_prints_remaining_groups(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (fake_repo / "reports" / "hybrid_val_runs.csv").unlink()

    assert compare_reports.main(fake_repo) == 1
    out = capsys.readouterr().out
    assert "hybrid_val_runs.csv" in out and "Paired Comparisons" in out and "RESULT: FAIL" in out
