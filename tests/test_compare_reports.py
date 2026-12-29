from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess

import pandas as pd
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_reports.py"
SPEC = importlib.util.spec_from_file_location("compare_reports_script", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
compare_reports = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_reports)

SEEDS = (42, 123, 456, 789, 2024)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _write_fake_reports(reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {"experiment": exp, "seed": seed, "average_precision": ap}
            for exp, ap in [
                ("E01", 0.570),
                ("E01T", 0.485),
                ("E05", 0.988),
                ("E05T", 0.991),
            ]
            for seed in SEEDS
        ]
    ).to_csv(reports / "baseline_val_runs.csv", index=False)

    pd.DataFrame(
        [
            {"experiment": exp, "seed": seed, "average_precision": ap}
            for exp, ap in [("E07", 0.951), ("E10", 0.956)]
            for seed in SEEDS
        ]
    ).to_csv(reports / "neural_val_runs.csv", index=False)

    pd.DataFrame(
        [
            {"experiment": exp, "mode": mode, "seed": seed, "average_precision": ap}
            for exp, mode, ap in [
                ("E03H", "holdout", 0.979),
                ("E04H", "holdout", 0.970),
                ("E15", "holdout", 0.976),
            ]
            for seed in SEEDS
        ]
    ).to_csv(reports / "hybrid_val_runs.csv", index=False)

    pd.DataFrame(
        [
            {"variant": variant, "seed": seed, "average_precision": ap}
            for variant, ap in [("base", 0.956), ("no_edges", 0.948)]
            for seed in SEEDS
        ]
    ).to_csv(reports / "ablation_val_runs.csv", index=False)

    pd.DataFrame(
        [
            {"run": run, "seed": seed, "average_precision": ap}
            for run, ap in [
                ("E01", 0.196),
                ("E01T", 0.176),
                ("E05", 0.769),
                ("E05T", 0.780),
                ("E07", 0.586),
                ("E10", 0.528),
                ("E03H/holdout", 0.751),
                ("E04H/holdout", 0.760),
                ("E15/holdout", 0.745),
            ]
            for seed in SEEDS
        ]
    ).to_csv(reports / "final_test_runs.csv", index=False)

    pd.DataFrame(
        [
            # Committed CI excludes 0 (negative)
            {
                "name": "GraphSAGE so với XGBoost (local)",
                "a": "E10",
                "b": "E05",
                "period": "all",
                "metric": "average_precision",
                "difference": -0.241,
                "low": -0.267,
                "high": -0.211,
            },
            # Non-AP row should be ignored for AP sign check
            {
                "name": "GraphSAGE so với XGBoost (local)",
                "a": "E10",
                "b": "E05",
                "period": "all",
                "metric": "f1",
                "difference": -0.135,
                "low": -0.157,
                "high": -0.114,
            },
            # Committed CI excludes 0 (positive)
            {
                "name": "GAT so với MLP (local)",
                "a": "E11",
                "b": "E07",
                "period": "all",
                "metric": "average_precision",
                "difference": 0.034,
                "low": 0.010,
                "high": 0.056,
            },
            # Committed CI includes 0
            {
                "name": "XGBoost all so với local",
                "a": "E06",
                "b": "E05",
                "period": "all",
                "metric": "average_precision",
                "difference": 0.004,
                "low": -0.002,
                "high": 0.010,
            },
        ]
    ).to_csv(reports / "final_comparisons.csv", index=False, encoding="utf-8")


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
    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "RESULT: PASS" in out
    assert "Rows compared:" in out


@pytest.mark.parametrize(
    ("filename", "col"),
    [("baseline_val_runs.csv", "experiment"), ("final_test_runs.csv", "run")],
)
def test_e05_diff_2e_4_fails(
    fake_repo: Path,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    col: str,
) -> None:
    path = fake_repo / "reports" / filename
    df = pd.read_csv(path)
    df.loc[(df[col] == "E05") & (df["seed"] == 42), "average_precision"] += 2e-4
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "E05" in out
    assert "RESULT: FAIL" in out
    # Output prints all remaining sections before exiting.
    assert "Paired Comparisons" in out


def test_e01_diff_2e_3_passes(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for filename, col in (
        ("baseline_val_runs.csv", "experiment"),
        ("final_test_runs.csv", "run"),
    ):
        path = fake_repo / "reports" / filename
        df = pd.read_csv(path)
        df.loc[(df[col] == "E01") & (df["seed"] == 42), "average_precision"] += 2e-3
        df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "RESULT: PASS" in out


def test_e01_diff_5e_3_fails(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "baseline_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[(df["experiment"] == "E01") & (df["seed"] == 42), "average_precision"] += 5e-3
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "E01" in out
    assert "RESULT: FAIL" in out


def test_neural_diff_0_03_passes_and_prints_diff(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_repo / "reports" / "neural_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[df["experiment"] == "E07", "average_precision"] += 0.03
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "E07" in out
    assert "+0.030000" in out
    assert "RESULT: PASS" in out


def test_e03h_and_e04h_are_in_hybrid_group(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_repo / "reports" / "final_test_runs.csv"
    df = pd.read_csv(path)
    df.loc[df["run"].isin(["E03H/holdout", "E04H/holdout"]), "average_precision"] += 0.02
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "E03H/holdout" in out
    assert "E04H/holdout" in out
    assert "+0.020000" in out
    assert "RESULT: PASS" in out


def test_comparison_ci_excludes_zero_sign_flip_fails(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_repo / "reports" / "final_comparisons.csv"
    df = pd.read_csv(path, encoding="utf-8")
    mask = (df["a"] == "E10") & (df["b"] == "E05") & (df["metric"] == "average_precision")
    df.loc[mask, "difference"] = 0.05
    df.to_csv(path, index=False, encoding="utf-8")

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Sign flipped" in out
    assert "E10 vs E05" in out
    assert "RESULT: FAIL" in out


def test_comparison_ci_includes_zero_sign_flip_passes(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_repo / "reports" / "final_comparisons.csv"
    df = pd.read_csv(path, encoding="utf-8")
    mask = (df["a"] == "E06") & (df["b"] == "E05") & (df["metric"] == "average_precision")
    df.loc[mask, "difference"] = -0.003
    df.to_csv(path, index=False, encoding="utf-8")

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SKIP (CI includes 0)" in out
    assert "RESULT: PASS" in out


@pytest.mark.parametrize(
    ("filename", "col", "model"),
    [("baseline_val_runs.csv", "experiment", "E05"), ("neural_val_runs.csv", "experiment", "E10")],
)
def test_missing_seed_fails(
    fake_repo: Path,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    col: str,
    model: str,
) -> None:
    path = fake_repo / "reports" / filename
    df = pd.read_csv(path)
    df = df.loc[~((df[col] == model) & (df["seed"] == 789))]
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Missing seed" in out
    assert model in out
    assert "789" in out
    assert "RESULT: FAIL" in out


def test_nan_on_one_side_fails(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = fake_repo / "reports" / "ablation_val_runs.csv"
    df = pd.read_csv(path)
    df.loc[(df["variant"] == "base") & (df["seed"] == 42), "average_precision"] = float("nan")
    df.to_csv(path, index=False)

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "NaN" in out
    assert "base" in out
    assert "RESULT: FAIL" in out


def test_missing_file_fails_and_prints_remaining_groups(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (fake_repo / "reports" / "hybrid_val_runs.csv").unlink()

    rc = compare_reports.main(["--root", str(fake_repo)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "hybrid_val_runs.csv" in out
    assert "Paired Comparisons" in out
    assert "RESULT: FAIL" in out
