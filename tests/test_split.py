import pandas as pd
import pytest

from finguard.data.split import assign_split


def test_assign_split_includes_both_ends_and_preserves_index(ranges):
    steps = pd.Series([1, 29, 30, 34, 35, 49], index=[8, 6, 4, 2, 0, -2])

    result = assign_split(steps, ranges)

    assert result.tolist() == ["train", "train", "val", "val", "test", "test"]
    assert result.index.equals(steps.index)


def test_assign_split_rejects_overlaps_even_without_matching_rows(ranges):
    ranges["val"] = [29, 34]
    with pytest.raises(ValueError, match="overlap"):
        assign_split(pd.Series([1, 49]), ranges)


def test_assign_split_rejects_unassigned_steps(ranges):
    ranges["val"] = [31, 34]
    with pytest.raises(ValueError, match="outside.*30"):
        assign_split(pd.Series([29, 30, 31]), ranges)


def test_assign_split_rejects_reversed_ranges(ranges):
    ranges["val"] = [34, 30]
    with pytest.raises(ValueError, match="start.*end"):
        assign_split(pd.Series([1, 49]), ranges)
