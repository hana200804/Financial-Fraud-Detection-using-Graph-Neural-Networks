import pandas as pd
import pytest

from finguard.data.preprocessing import feature_columns, labelled, load_processed


@pytest.fixture
def processed_dir(tmp_path):
    nodes = pd.DataFrame(
        {
            "tx_id": range(1, 51),
            "time_step": [*range(1, 50), 29],
            "local_1": [float(step) for step in range(1, 51)],
            "label": [step % 2 for step in range(1, 50)] + [-1],
        }
    )
    nodes.to_parquet(tmp_path / "nodes.parquet", index=False)
    pd.DataFrame({"src": [29], "dst": [50]}).to_parquet(tmp_path / "edges.parquet", index=False)
    return tmp_path


@pytest.mark.parametrize(("feature_set", "count"), [("local", 93), ("all", 165)])
def test_time_step_is_only_included_when_requested(feature_set, count):
    columns = feature_columns(feature_set)
    assert len(columns) == count
    assert not {"tx_id", "time_step", "label", "split"}.intersection(columns)
    assert feature_columns(feature_set, with_time_step=True) == ["time_step", *columns]


def test_feature_columns_rejects_unknown_set():
    with pytest.raises(ValueError, match="Unknown feature set"):
        feature_columns("other")


def test_labelled_train_contains_only_known_labels_and_train_steps(processed_dir, ranges):
    nodes, _ = load_processed(processed_dir, ranges)
    x, y = labelled(nodes, "train", ["time_step", "local_1"])

    assert x["time_step"].tolist() == list(range(1, 30))
    assert set(y) == {0, 1}
    assert x.index.equals(y.index)


def test_load_processed_applies_current_ranges_without_writing_split(processed_dir, ranges):
    nodes, edges = load_processed(processed_dir, ranges)
    assert nodes.loc[nodes["time_step"].eq(29), "split"].eq("train").all()
    pd.testing.assert_frame_equal(edges, pd.DataFrame({"src": [29], "dst": [50]}))

    ranges.update(train=[1, 28], val=[29, 34])
    nodes, _ = load_processed(processed_dir, ranges)
    assert nodes.loc[nodes["time_step"].eq(29), "split"].eq("val").all()
    assert "split" not in pd.read_parquet(processed_dir / "nodes.parquet")


def test_changing_test_rows_leaves_training_data_intact(processed_dir, ranges):
    nodes, _ = load_processed(processed_dir, ranges)
    original_x, original_y = labelled(nodes, "train", ["local_1"])

    raw = pd.read_parquet(processed_dir / "nodes.parquet")
    test_rows = raw["time_step"].ge(35)
    raw.loc[test_rows, "local_1"] = 1000.0
    raw.loc[test_rows, "label"] = -1
    raw.to_parquet(processed_dir / "nodes.parquet", index=False)

    nodes, _ = load_processed(processed_dir, ranges)
    new_x, new_y = labelled(nodes, "train", ["local_1"])
    pd.testing.assert_frame_equal(original_x, new_x)
    pd.testing.assert_series_equal(original_y, new_y)
