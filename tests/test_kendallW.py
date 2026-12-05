"""Port of tests/testthat/test-kendallW.R."""
import numpy as np
import pytest
from scipy import stats

from pygosset import kendallW


def test_perfect_agreement_gives_1_and_reversed_ranks_give_0():
    pred = np.array([[1, 2, 3], [3, 1, 2]])
    assert kendallW(pred, pred) == 1
    assert kendallW([[1, 2, 3]], [[3, 2, 1]]) == 0


def test_ties_are_corrected():
    assert kendallW([[1, 2, 3]], [[1, 1, 2]]) == pytest.approx(13 / 14)


def test_items_not_ranked_are_dropped():
    pred = np.array([[1, 2, 3, 4], [4, 1, 2, 3]])
    obs = np.array([[1, 2, 3, 0], [0, 1, 2, 3]])
    assert kendallW(pred, obs) == 1


def test_rows_with_fewer_than_two_ranked_items_are_skipped():
    pred = np.array([[1, 2, 3], [1, 2, 3]])
    obs = np.array([[1, 0, 0], [1, 2, 3]])
    assert kendallW(pred, obs) == 1
    assert np.isnan(kendallW(pred[:1], obs[:1]))


def test_two_raters_without_ties_give_w_equal_to_half_one_plus_spearman():
    rng = np.random.default_rng(1)
    pred = np.array([rng.permutation(5) + 1 for _ in range(20)])
    obs = np.array([rng.permutation(5) + 1 for _ in range(20)])
    rho = [stats.spearmanr(a, b).statistic for a, b in zip(pred, obs)]
    assert kendallW(pred, obs) == pytest.approx(np.mean((1 + np.array(rho)) / 2))


def test_x_and_y_must_have_the_same_dimensions():
    with pytest.raises(ValueError):
        kendallW(np.ones((2, 3)), np.ones((2, 2)))
