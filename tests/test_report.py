import numpy as np
import pandas as pd
import pytest

from finguard.evaluation.report import METRIC_NAMES, format_summary, write_reports


def test_write_reports_groups_by_every_key_and_uses_sample_std(tmp_path):
    runs = pd.DataFrame(
        [
            {"experiment": "E15", "mode": mode, "seed": seed, **dict.fromkeys(METRIC_NAMES, value)}
            for mode, seed, value in [("b", 2, 0.4), ("b", 1, 0.2), ("a", 1, 0.9)]
        ]
    )
    by_step = runs[["experiment", "mode", "seed"]].assign(time_step=30, f1=0.5)

    summary = write_reports(runs, by_step, ["experiment", "mode"], tmp_path / "reports", "hybrid_val")

    assert summary["mode"].tolist() == ["a", "b"]
    assert summary.loc[1, "f1_mean"] == pytest.approx(0.3)
    assert summary.loc[1, "f1_std"] == pytest.approx(np.std([0.4, 0.2], ddof=1))
    saved = pd.read_csv(tmp_path / "reports/hybrid_val_runs.csv")
    assert list(zip(saved["mode"], saved["seed"])) == [("a", 1), ("b", 1), ("b", 2)]
    for kind in ("summary", "by_step"):
        assert (tmp_path / f"reports/hybrid_val_{kind}.csv").exists()
    text = format_summary(summary, ["experiment", "mode"])
    assert "0.3000 ± 0.1414" in text and "nan" not in text
