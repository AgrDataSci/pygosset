"""Port of tests/testthat/test-compare.R."""
import matplotlib

matplotlib.use("Agg")
import numpy as np

from pygosset import compare


def test_compare_returns_a_plot():
    rng = np.random.default_rng(1)
    ax = compare(rng.uniform(size=10), rng.uniform(size=10))
    assert ax.get_xlabel() == "Average"
