"""Port of tests/testthat/test-kendallTau_permute.R."""
import numpy as np
import pytest

from pygosset import kendallTau_permute


def test_kendallTau_permute_tests_every_pair_of_groups():
    rng = np.random.default_rng(42)
    x = rng.normal(size=90)
    y = x + rng.normal(size=90)
    split = np.resize(["A", "B", "C"], 90)
    res = kendallTau_permute(x, y, split, n_permutations=20, seed=1)
    assert len(res) == 3
    assert list(res.columns) == ["group1", "group2", "observed_diff", "p_value"]
    assert ((res.p_value >= 0) & (res.p_value <= 1)).all()
    assert (res.observed_diff >= 0).all()


def test_kendallTau_permute_with_two_groups():
    rng = np.random.default_rng(1)
    res = kendallTau_permute(rng.normal(size=40), rng.normal(size=40), np.repeat(["A", "B"], 20),
                             n_permutations=10)
    assert len(res) == 1


def test_kendallTau_permute_checks_its_input():
    with pytest.raises(ValueError, match="at least two groups"):
        kendallTau_permute(np.arange(10), np.arange(10), ["A"] * 10)
    with pytest.raises(ValueError, match="same length"):
        kendallTau_permute(np.arange(10), np.arange(9), ["A", "B"] * 5)
