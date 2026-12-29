from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_final.py"
SPEC = importlib.util.spec_from_file_location("analyze_final_script", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
analyze_final = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyze_final)


def _write_final_workspace(root: Path, selected: dict | None) -> None:
    (root / "configs").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "data/predictions").mkdir(parents=True)

    (root / "configs/data.yaml").write_text(
        yaml.safe_dump({"raw_dir": "data/raw", "processed_dir": "data/processed"}),
        encoding="utf-8",
    )
    (root / "configs/evaluation.yaml").write_text(
        yaml.safe_dump(
            {
                "split": {"train": [1, 2], "val": [3, 4], "test": [35, 44]},
                "seeds": [42, 123],
                "max_fpr": 0.01,
                "top_k": 5,
            }
        ),
        encoding="utf-8",
    )
    (root / "configs/final.yaml").write_text(
        yaml.safe_dump(
            {
                "selected": selected,
                "comparisons": [{"name": "a_vs_b", "a": "E09", "b": "E07"}],
                "drift_step": 43,
                "bootstrap": {"samples": 40, "seed": 42},
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(1)
    # 10 train rows (step 1), 6 val rows (step 3), 24 test rows (12 at step 35, 12 at step 43).
    steps = np.array([1] * 10 + [3] * 6 + [35] * 12 + [43] * 12, dtype=np.int64)
    n_nodes = steps.size
    node_data: dict[str, object] = {
        "tx_id": np.arange(1, n_nodes + 1, dtype=np.int64),
        "time_step": steps,
    }
    for i in range(1, 94):
        node_data[f"local_{i}"] = rng.standard_normal(n_nodes).astype(np.float32)
    for i in range(1, 73):
        node_data[f"agg_{i}"] = rng.standard_normal(n_nodes).astype(np.float32)
    node_data["label"] = np.tile([1, 0], n_nodes // 2).astype(np.int64)
    pd.DataFrame(node_data).to_parquet(root / "data/processed/nodes.parquet", index=False)
    pd.DataFrame({"src": [1, 17], "dst": [2, 18]}).to_parquet(
        root / "data/processed/edges.parquet", index=False
    )

    # Test scores for steps 35 (< 43) and 43 (>= 43) with 50% illicit in each period.
    test_tx = np.arange(17, n_nodes + 1, dtype=np.int64)
    test_steps = steps[16:]
    test_labels = np.tile([1, 0], test_tx.size // 2)
    score_rows = []
    for seed in (42, 123):
        for tx_id, step, lbl in zip(test_tx, test_steps, test_labels):
            score_rows.append(
                {
                    "run": "E09",
                    "seed": seed,
                    "tx_id": int(tx_id),
                    "time_step": int(step),
                    "label": int(lbl),
                    "score": 0.9 if lbl == 1 else 0.1,
                    "threshold": 0.5,
                }
            )
            score_rows.append(
                {
                    "run": "E07",
                    "seed": seed,
                    "tx_id": int(tx_id),
                    "time_step": int(step),
                    "label": int(lbl),
                    "score": float(rng.uniform(0.0, 1.0)),
                    "threshold": 0.5,
                }
            )
    pd.DataFrame(score_rows).to_parquet(
        root / "data/predictions/test_scores.parquet", index=False
    )


def test_analyze_final_locked_without_flag_before_reading_files(tmp_path: Path) -> None:
    # Empty directory proves the lock triggers before touching configs or data.
    with pytest.raises(SystemExit) as exc:
        analyze_final.main([], root=tmp_path)
    assert exc.value.code != 0
    assert not (tmp_path / "reports").exists()


def test_analyze_final_refuses_when_selected_is_null(tmp_path: Path) -> None:
    _write_final_workspace(tmp_path, selected=None)

    with pytest.raises(ValueError, match="selected=null"):
        analyze_final.main(["--unlock-test"], root=tmp_path)
    assert not (tmp_path / "reports").exists()


def test_analyze_final_writes_drift_and_three_period_comparisons(tmp_path: Path) -> None:
    _write_final_workspace(tmp_path, selected={"experiment": "E09", "mode": None})

    analyze_final.main(["--unlock-test"], root=tmp_path)

    drift = pd.read_csv(tmp_path / "reports/final_drift.csv")
    comps = pd.read_csv(tmp_path / "reports/final_comparisons.csv")

    assert drift.columns.tolist() == ["feature", "time_step", "psi"]
    assert drift["feature"].nunique() == 165
    assert set(drift["time_step"].unique().tolist()) == {1, 3, 35, 43}

    assert comps.columns.tolist() == [
        "name",
        "a",
        "b",
        "period",
        "metric",
        "difference",
        "low",
        "high",
    ]
    assert set(comps["period"].unique().tolist()) == {"all", "before_43", "from_43"}
    assert len(comps) == 6
    for period in ("all", "before_43", "from_43"):
        sub = comps[comps["period"] == period]
        assert set(sub["metric"].tolist()) == {"average_precision", "f1"}
        assert (sub["low"] <= sub["difference"]).all()
        assert (sub["difference"] <= sub["high"]).all()
