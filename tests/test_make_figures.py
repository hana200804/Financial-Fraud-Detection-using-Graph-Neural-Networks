import pandas as pd
import pytest

from scripts.make_figures import main


@pytest.fixture
def report_root(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    tables = {
        "baseline_val_summary": pd.DataFrame({
            "experiment": ["E03", "E04", "E05", "E05T"],
            "average_precision_mean": [0.90, 0.85, 0.95, 0.96],
        }),
        "neural_val_summary": pd.DataFrame({
            "experiment": ["E07", "E10"], "average_precision_mean": [0.82, 0.88],
        }),
        "hybrid_val_summary": pd.DataFrame({
            "experiment": ["E15", "E16", "E17", "E03H"],
            "mode": ["holdout", "holdout", "holdout", "holdout"],
            "average_precision_mean": [0.88, 0.87, 0.89, 0.93],
        }),
        "ablation_val_summary": pd.DataFrame({
            "variant": ["base", "no_edges", "random_edges", "degree_preserving"],
            "average_precision_mean": [0.95, 0.94, 0.92, 0.90],
        }),
        "final_test_summary": pd.DataFrame({
            "run": ["E03", "E04", "E05", "E05T", "E07", "E10", "E17/holdout"],
            "average_precision_mean": [0.70, 0.72, 0.75, 0.78, 0.61, 0.55, 0.71],
        }),
        "final_test_by_step": pd.DataFrame([
            {"run": run, "seed": seed, "time_step": step, "illicit": 4 if step < 43 else 1,
             "average_precision": score if step < 43 else 0.05}
            for run, score in [("E05", 0.75), ("E07", 0.61), ("E10", 0.55), ("E17/holdout", 0.71)]
            for step in range(35, 50)
            for seed in (42, 123)
        ]),
        "final_comparisons": pd.DataFrame([
            {"a": f"{run}/{mode}", "b": control, "metric": "average_precision", "period": "all",
             "difference": -0.03, "low": -0.07, "high": 0.02}
            for mode, controls in [
                ("in_sample", ["E03", "E03", "E04"]),
                ("holdout", ["E03H/holdout", "E03H/holdout", "E04H/holdout"]),
            ]
            for run, control in zip(["E15", "E16", "E17"], controls)
        ]),
        "ibm_val_summary": pd.DataFrame({
            "run": ["I01", "I01N", "I02", "I02N", "I03", "I04", "I05", "I05N"],
            "average_precision_mean": [0.07, 0.01, 0.56, 0.46, 0.05, 0.37, 0.45, 0.33],
        }),
        "ibm_test_summary": pd.DataFrame({
            "run": ["I01", "I01N", "I02", "I02N", "I03", "I04", "I05", "I05N"],
            "average_precision_mean": [0.07, 0.01, 0.50, 0.37, 0.05, 0.31, 0.39, 0.26],
        }),
        "ibm_test_patterns": pd.DataFrame([
            {"run": run, "pattern": pattern, "n": n, "recall": recall}
            for pattern, n, scores in [
                ("FAN-OUT", 65, {"I01": 0.38, "I02": 0.91, "I05": 0.83}),
                ("CYCLE", 55, {"I01": 0.32, "I02": 0.57, "I05": 0.38}),
                ("NONE", 371, {"I01": 0.005, "I02": 0.015, "I05": 0.011}),
            ]
            for run, recall in scores.items()
        ]),
        "rolling_by_step": pd.DataFrame([
            {
                "run": run,
                "seed": seed,
                "time_step": step,
                "illicit": 20 if step < 48 else 40,
                "recall": 0.05 if run == "E05" else (0.05 if step < 48 else 0.75),
            }
            for run in ("E05", "E05/retrain", "E05/refit")
            for step in range(35, 50)
            for seed in (42, 123)
        ]),
    }
    for name, rows in tables.items():
        rows.to_csv(reports / f"{name}.csv", index=False)
    return tmp_path


def test_make_figures_writes_seven_pngs(report_root):
    main(root=report_root)

    pngs = {path.name: path for path in (report_root / "docs/figures").glob("*.png")}
    assert pngs.keys() == {
        "test_ap.png",
        "drift.png",
        "hybrid_leakage.png",
        "edge_ablation.png",
        "ibm_ap.png",
        "ibm_patterns.png",
        "rolling.png",
    }
    for path in pngs.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    "filename",
    [
        "final_comparisons.csv",
        "ibm_val_summary.csv",
        "ibm_test_summary.csv",
        "ibm_test_patterns.csv",
        "rolling_by_step.csv",
    ],
)
def test_make_figures_names_missing_csv(report_root, filename):
    missing = report_root / "reports" / filename
    missing.unlink()

    with pytest.raises(FileNotFoundError, match=filename.replace(".", r"\.")):
        main(root=report_root)
    assert not (report_root / "docs/figures").exists()
