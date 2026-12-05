"""Port of tests/testthat/test-rank_tricot2.R."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import Rankings
from pygosset import rank_tricot, rank_tricot2

TRICOT = pd.DataFrame({"id": np.repeat(["P1", "P2"], 3), "item": ["A", "B", "C"] * 2,
                       "rank": [1, 2, 3, 3, 2, 1]})


def test_valid_tricot_data_give_the_expected_rankings():
    r = rank_tricot2(TRICOT, id="id", items="item", input="rank")
    assert isinstance(r, Rankings)
    assert r.matrix.shape == (2, 3)
    assert list(r.matrix[0]) == [1, 2, 3]
    assert list(r.matrix[1]) == [3, 2, 1]


def test_numeric_and_character_column_selectors_agree():
    r1 = rank_tricot2(TRICOT, id="id", items="item", input="rank")
    r2 = rank_tricot2(TRICOT, id=1, items=2, input=3)
    assert r1 == r2


def test_factor_ranks_are_read_as_their_values():
    f = TRICOT.copy()
    f["rank"] = pd.Categorical(f["rank"].astype(str), categories=["3", "2", "1"])
    r = rank_tricot2(f, id="id", items="item", input="rank")
    assert list(r.matrix[0]) == [1, 2, 3]


def test_strict_mode_is_off_by_default_and_keeps_legacy_warnings():
    dup = pd.concat([TRICOT, TRICOT.iloc[:1]])
    with pytest.warns(UserWarning, match="duplicate"):
        rank_tricot2(dup, "id", "item", "rank")
    miss = TRICOT.copy()
    miss.loc[0, "rank"] = np.nan
    with pytest.warns(UserWarning, match="NA"):
        rank_tricot2(miss, "id", "item", "rank")


def test_strict_mode_rejects_malformed_records():
    with pytest.raises(ValueError):
        rank_tricot2(pd.concat([TRICOT, TRICOT.iloc[:1]]), "id", "item", "rank", strict=True)
    miss = TRICOT.copy()
    miss.loc[0, "rank"] = np.nan
    with pytest.raises(ValueError):
        rank_tricot2(miss, "id", "item", "rank", strict=True)
    tie = TRICOT.copy()
    tie.loc[1, "rank"] = 1
    with pytest.raises(ValueError, match="Tied"):
        rank_tricot2(tie, "id", "item", "rank", strict=True)
    gap = TRICOT.copy()
    gap.loc[2, "rank"] = 7
    with pytest.raises(ValueError, match="consecutive"):
        rank_tricot2(gap, "id", "item", "rank", strict=True)
    zero = TRICOT.copy()
    zero.loc[2, "rank"] = 0
    with pytest.raises(ValueError):
        rank_tricot2(zero, "id", "item", "rank", strict=True)


def test_bad_arguments_are_rejected():
    with pytest.raises(TypeError):
        rank_tricot2(TRICOT.to_numpy(), "id", "item", "rank")
    with pytest.raises(ValueError):
        rank_tricot2(TRICOT, "id", "item", "rank", strict=None)
    with pytest.raises(ValueError):
        rank_tricot2(TRICOT, "id", "nope", "rank")
    with pytest.raises(ValueError):
        rank_tricot2(TRICOT, 1, 9, 3)
    with pytest.raises(ValueError):
        rank_tricot2(TRICOT.iloc[:0], "id", "item", "rank")


def test_rank_tricot_warns_when_an_item_appears_twice_in_a_row():
    import warnings

    d = pd.DataFrame({"item_A": ["x", "x"], "item_B": ["y", "x"], "item_C": ["z", "z"],
                      "best": ["A", "A"], "worst": ["C", "C"]})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rank_tricot(d, items=[1, 2, 3], input=[4, 5])
    assert any("more than once" in str(x.message) for x in w)
