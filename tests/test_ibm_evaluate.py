from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 456, 789, 2025]


@pytest.fixture(scope="module")
def evaluate():
    spec = importlib.util.spec_from_file_location("ibm_evaluate", ROOT / "scripts/ibm_evaluate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def write_workspace(root: Path, split: str) -> Path:
    configs = root / "configs"
    configs.mkdir()
    ibm = yaml.safe_load((ROOT / "configs/ibm.yaml").read_text(encoding="utf-8"))
    ibm.update(top_k=2, max_fpr=0.34)
    (configs / "ibm.yaml").write_text(yaml.safe_dump(ibm), encoding="utf-8")
    (configs / "evaluation.yaml").write_text(yaml.safe_dump({"seeds": SEEDS}), encoding="utf-8")
    final = yaml.safe_load((ROOT / "configs/ibm_final.yaml").read_text(encoding="utf-8"))
    final.update(selected={"experiment": "I02"}, bootstrap={"samples": 5, "seed": 42})
    (configs / "ibm_final.yaml").write_text(yaml.safe_dump(final), encoding="utf-8")

    first, last = ibm["split"][split]
    transactions = pd.DataFrame(
        {
            "tx_id": [30, 2, 10, 8, 5, 27, 11, 21],
            "time_step": [first] * 4 + [last] * 4,
            "label": [1, 1, 1, 0, 1, 0, 1, 0],
            "pattern": ["FAN-OUT", "FAN-OUT", "NONE", "", "CYCLE", "", "CYCLE", ""],
            "split": split,
        }
    )
    processed = root / ibm["processed_dir"]
    processed.mkdir(parents=True)
    other_split = transactions.assign(
        tx_id=transactions["tx_id"] + 100,
        split="test" if split == "val" else "val",
        time_step=9 if split == "val" else 8,
    )
    pd.concat([other_split, transactions]).to_parquet(processed / "transactions.parquet", index=False)

    predictions = root / "data/predictions/ibm" / split
    predictions.mkdir(parents=True)
    scores = transactions[["tx_id", "time_step", "label"]]
    for run in ibm["experiments"]:
        rows = []
        for seed in SEEDS:
            if run == "I02":
                values = [0.9, 0.4 if seed == SEEDS[0] else 0.5, 0.5, 0.5, 0.3, 0.2, 0.1, 0.0]
            elif run == "I05N":
                values = scores["label"] * 0.8 + 0.1
            else:
                values = [0.1, 0.0, 0.3, 0.95, 0.2, 0.9, 0.4, 0.8]
            rows.append(scores.assign(run=run, seed=seed, score=values, threshold=0.5))
        pd.concat(rows).sample(frac=1, random_state=3).to_parquet(predictions / f"{run}.parquet", index=False)
    return predictions


@pytest.mark.parametrize("unlock", [False, True])
def test_test_split_lock(evaluate, tmp_path, monkeypatch, capsys, unlock):
    read_paths = []

    def read_config(path, *args, **kwargs):
        read_paths.append(path.relative_to(tmp_path).as_posix())
        return "selected: null\n"

    def forbidden(*args, **kwargs):
        pytest.fail("Locked test must not read data or write reports")

    monkeypatch.setattr(Path, "read_text", read_config)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(pd.DataFrame, "to_csv", forbidden)
    args = ["--split", "test"]
    if unlock:
        with pytest.raises(ValueError, match="selected=null"):
            evaluate([*args, "--unlock-test"], root=tmp_path)
        assert read_paths == ["configs/ibm_final.yaml"]
    else:
        with pytest.raises(SystemExit) as err:
            evaluate(args, root=tmp_path)
        assert err.value.code != 0
        assert "--unlock-test" in capsys.readouterr().err
        assert read_paths == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing_run", r"Missing.*I02"),
        ("extra_run", r"Unexpected.*I00"),
        ("missing_seed", r"I02.*missing.*42"),
        ("extra_seed", r"I02.*unexpected.*99"),
        ("duplicate", r"I02.*duplicate.*\(seed, tx_id\)"),
        ("missing_tx", r"I02.*tx_id.*missing"),
        ("extra_tx", r"I02.*tx_id.*unexpected"),
        ("label", r"I02.*label"),
        ("time_step", r"I02.*time_step"),
    ],
)
def test_rejects_inconsistent_predictions(evaluate, tmp_path, damage, message):
    predictions = write_workspace(tmp_path, "val")
    path = predictions / "I02.parquet"
    frame = pd.read_parquet(path)
    if damage == "missing_run":
        path.unlink()
    elif damage == "extra_run":
        frame.to_parquet(predictions / "I00.parquet", index=False)
    else:
        if damage == "missing_seed":
            frame = frame.loc[frame["seed"] != 42]
        elif damage == "extra_seed":
            frame = pd.concat([frame, frame.loc[frame["seed"] == 42].assign(seed=99)])
        elif damage == "duplicate":
            frame = pd.concat([frame, frame.iloc[:1]])
        elif damage == "missing_tx":
            frame = frame.loc[frame["tx_id"] != 30]
        elif damage == "extra_tx":
            frame.loc[0, "tx_id"] = 999
        elif damage == "label":
            frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
        elif damage == "time_step":
            frame.loc[0, "time_step"] = 10
        frame.to_parquet(path, index=False)

    with pytest.raises((FileNotFoundError, ValueError), match=message):
        evaluate(["--split", "val"], root=tmp_path)
    assert not (tmp_path / "reports").exists()


def test_val_reports_and_pattern_recall(evaluate, tmp_path, capsys):
    write_workspace(tmp_path, "val")
    (tmp_path / "configs/ibm_final.yaml").unlink()
    evaluate(["--split", "val"], root=tmp_path)

    reports = tmp_path / "reports"
    assert {p.name for p in reports.iterdir()} == {
        f"ibm_val_{name}.csv" for name in ("runs", "summary", "by_step", "patterns")
    }
    runs = pd.read_csv(reports / "ibm_val_runs.csv")
    assert runs.shape[0] == 40
    assert set(runs["seed"]) == set(SEEDS)
    i02 = runs.loc[runs["run"].eq("I02")]
    assert i02["precision_at_k"].tolist() == pytest.approx([0.75] + [5 / 6] * 4)
    assert i02["recall_at_fpr"].tolist() == pytest.approx([0.8] * 5)

    by_step = pd.read_csv(reports / "ibm_val_by_step.csv")
    assert len(by_step) == 80
    assert set(by_step["time_step"]) == {7, 8}
    assert set(by_step["n"]) == {4}

    patterns = pd.read_csv(reports / "ibm_val_patterns.csv")
    assert patterns.columns.tolist() == ["run", "pattern", "n", "recall", "recall_at_k"]
    assert len(patterns) == 24
    i02_patterns = patterns.loc[patterns["run"].eq("I02")].set_index("pattern")
    assert i02_patterns["n"].to_dict() == {"CYCLE": 2, "FAN-OUT": 2, "NONE": 1}
    assert i02_patterns["recall"].to_dict() == pytest.approx({"CYCLE": 0, "FAN-OUT": 0.9, "NONE": 1})
    assert i02_patterns["recall_at_k"].to_dict() == pytest.approx(
        {"CYCLE": 0, "FAN-OUT": 19 / 30, "NONE": 11 / 30}
    )

    summary = pd.read_csv(reports / "ibm_val_summary.csv").set_index("run")
    assert summary["average_precision_mean"].idxmax() == "I05N"
    assert "I02" in capsys.readouterr().out.splitlines()[-1]


def test_test_comparisons_match_summary_and_are_reproducible(evaluate, tmp_path):
    write_workspace(tmp_path, "test")
    config = tmp_path / "configs/ibm_final.yaml"
    original_config = config.read_bytes()
    args = ["--split", "test", "--unlock-test"]
    evaluate(args, root=tmp_path)

    reports = tmp_path / "reports"
    summary = pd.read_csv(reports / "ibm_test_summary.csv").set_index("run")
    comparisons = pd.read_csv(reports / "ibm_test_comparisons.csv")
    assert comparisons.columns.tolist() == ["name", "a", "b", "metric", "difference", "low", "high"]
    expected = yaml.safe_load(original_config)["comparisons"]
    assert comparisons[["name", "a", "b"]].drop_duplicates().to_dict("records") == expected
    assert len(comparisons) == 12
    assert set(comparisons["metric"]) == {"average_precision", "f1"}
    for row in comparisons.itertuples():
        metric = summary[f"{row.metric}_mean"]
        assert row.difference == pytest.approx(metric[row.a] - metric[row.b])
        assert row.low <= row.high
    ap = comparisons.loc[comparisons["metric"].eq("average_precision")]
    assert ap.loc[ap["a"].eq("I02"), "difference"].item() > 0
    assert ap.loc[ap["a"].eq("I05"), "difference"].min() < 0

    first = {p.name: p.read_bytes() for p in reports.iterdir()}
    evaluate(args, root=tmp_path)
    assert {p.name: p.read_bytes() for p in reports.iterdir()} == first
    assert config.read_bytes() == original_config
