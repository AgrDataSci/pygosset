"""Port of tests/testthat/test-rank_numeric.R."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import GroupedRankings
from pygosset import rank_numeric

DF = pd.DataFrame({"id": np.repeat([1, 2], 3), "items": ["B", "A", "C"] * 2,
                   "input": [2.5, 1.2, 3.1, 0.4, 2.2, 1.9]})


def test_long_data_give_dense_rankings_highest_value_first():
    R = rank_numeric(DF, items=2, input=3, id=1)
    assert R.items == ["A", "B", "C"]
    assert list(R.matrix[0]) == [3, 2, 1]
    assert list(R.matrix[1]) == [1, 3, 2]


def test_ascending_reverses_the_order():
    R = rank_numeric(DF, items=2, input=3, id=1, ascending=True)
    assert list(R.matrix[0]) == [1, 2, 3]
    assert list(R.matrix[1]) == [3, 1, 2]


def test_wide_data_give_the_same_rankings_as_long_data():
    wide = pd.DataFrame({"item_1": ["B", "B"], "item_2": ["A", "A"], "item_3": ["C", "C"],
                         "val_1": [2.5, 0.4], "val_2": [1.2, 2.2], "val_3": [3.1, 1.9]})
    Rw = rank_numeric(wide, items=[1, 2, 3], input=[4, 5, 6])
    Rl = rank_numeric(DF, items=2, input=3, id=1)
    assert np.array_equal(Rw.matrix, Rl.matrix)


def test_missing_items_in_wide_data_are_left_as_not_ranked():
    wide = pd.DataFrame({"item_1": ["A", "A"], "item_2": ["B", "C"], "item_3": ["C", None],
                         "val_1": [1, 2], "val_2": [2, 1], "val_3": [3, np.nan]})
    R = rank_numeric(wide, items=[1, 2, 3], input=[4, 5, 6])
    assert R.items == ["A", "B", "C"]
    assert R.matrix[1, 1] == 0


def test_group_true_returns_grouped_rankings():
    assert isinstance(rank_numeric(DF, items=2, input=3, id=1, group=True), GroupedRankings)


def test_duplicated_items_for_one_id_are_rejected():
    with pytest.raises(ValueError):
        rank_numeric(pd.concat([DF, DF.iloc[:1]]), items=2, input=3, id=1)
