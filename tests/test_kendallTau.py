"""Port of tests/testthat/test-kendallTau.R."""
import numpy as np
import pytest
from scipy import stats

from pygosset import kendallTau, kendallTau_bootstrap


def test_single_comparison_matches_cor():
    x, y = [1, 2, 3, 4], [1, 3, 2, 4]
    kt = kendallTau(x, y)
    assert kt["kendallTau"].iloc[0] == pytest.approx(stats.kendalltau(x, y).statistic)
    assert kt["N_effective"].iloc[0] == 4


def test_rows_are_weighted_by_the_number_of_pairs_they_compare():
    x = np.array([[1, 2, 3, 4], [1, 2, 0, 0]])
    y = np.array([[1, 2, 4, 3], [2, 1, 0, 0]])
    kt = kendallTau(x, y)
    tau1 = stats.kendalltau(x[0], y[0]).statistic
    assert kt["kendallTau"].iloc[0] == pytest.approx((tau1 * 6 - 1) / 7)
    n = kt["N_effective"].iloc[0]
    assert n * (n - 1) / 2 == pytest.approx(7)


def test_triads_give_the_mean_tau():
    x = np.array([[1, 2, 3], [2, 1, 3], [3, 1, 2]])
    y = np.array([[1, 3, 2], [2, 1, 3], [1, 2, 3]])
    taus = [stats.kendalltau(a, b).statistic for a, b in zip(x, y)]
    assert kendallTau(x, y)["kendallTau"].iloc[0] == pytest.approx(np.mean(taus))


def test_p_values_follow_the_chosen_alternative():
    x, y = [1, 2, 3, 4, 5, 6], [2, 1, 3, 5, 4, 6]
    two = kendallTau(x, y)
    z = two["Zvalue"].iloc[0]
    assert two["Pr(>|z|)"].iloc[0] == pytest.approx(2 * stats.norm.cdf(-abs(z)))
    assert kendallTau(x, y, alternative="greater")["Pr(>|z|)"].iloc[0] == pytest.approx(
        stats.norm.sf(z))
    assert kendallTau(x, y, alternative="less")["Pr(>|z|)"].iloc[0] == pytest.approx(
        stats.norm.cdf(z))


def test_matrix_z_uses_the_null_variance_of_the_weighted_mean_tau():
    x = np.array([[1, 2, 3, 4], [1, 2, 0, 0], [3, 1, 2, 0]])
    y = np.array([[1, 2, 4, 3], [2, 1, 0, 0], [3, 2, 1, 0]])
    kt = kendallTau(x, y)
    n = np.array([4, 2, 3])
    pairs = n * (n - 1) / 2
    taus = []
    for a, b in zip(x, y):
        k = (a != 0) & (b != 0)
        taus.append(stats.kendalltau(a[k], b[k]).statistic)
    w = pairs / pairs.sum()
    v = np.sum(w ** 2 * 2 * (2 * n + 5) / (9 * n * (n - 1)))
    assert kt["Zvalue"].iloc[0] == pytest.approx(np.sum(w * np.array(taus)) / np.sqrt(v))


def test_z_is_calibrated_under_no_association():
    rng = np.random.default_rng(123)
    z = []
    for _ in range(200):
        x = np.array([rng.permutation([1, 2, 3]) for _ in range(150)])
        y = np.array([rng.permutation([1, 2, 3]) for _ in range(150)])
        z.append(kendallTau(x, y)["Zvalue"].iloc[0])
    z = np.array(z)
    assert 0.85 < z.std(ddof=1) < 1.15
    assert np.mean(np.abs(z) > 1.96) < 0.10


def test_kendallTau_bootstrap_resamples_participants():
    rng = np.random.default_rng(21)
    n = 500
    x = np.array([rng.permutation([1, 2, 3]) for _ in range(n)])
    y = np.array([rng.permutation([1, 2, 3]) for _ in range(n)])
    b = kendallTau_bootstrap(x, y, nboot=400, seed=3)
    assert len(b) == 400 and np.all((b >= -1) & (b <= 1))
    assert abs(b.mean() - kendallTau(x, y)["kendallTau"].iloc[0]) < 0.01
    se = np.sqrt(2 * 11 / (9 * 3 * 2) / n)
    assert 0.8 < b.std(ddof=1) / se < 1.2


def test_kendallTau_bootstrap_is_reproducible():
    rng = np.random.default_rng(5)
    x = np.array([rng.permutation([1, 2, 3]) for _ in range(50)])
    y = np.array([rng.permutation([1, 2, 3]) for _ in range(50)])
    assert np.array_equal(kendallTau_bootstrap(x, y, nboot=20, seed=9),
                          kendallTau_bootstrap(x, y, nboot=20, seed=9))


def test_kendallTau_bootstrap_needs_at_least_two_rankings():
    with pytest.raises(ValueError, match="at least two"):
        kendallTau_bootstrap(np.array([[1, 2, 3]]), np.array([[3, 2, 1]]))
