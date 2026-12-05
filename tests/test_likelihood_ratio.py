"""Port of tests/testthat/test-likelihood_ratio.R."""
import numpy as np
import pytest
from scipy import stats

from pyplackettluce import PlackettLuce, as_rankings, group
from pygosset import likelihood_ratio
from conftest import same

R = as_rankings(np.array([[1, 2, 3], [2, 1, 3], [1, 3, 2], [3, 1, 2],
                          [2, 3, 1], [1, 2, 3], [3, 2, 1], [2, 1, 3]]), items=list("ABC"))


def test_invalid_split_vectors_are_rejected():
    with pytest.raises(ValueError):
        likelihood_ratio(R, split=["a"] * 7)
    with pytest.raises(ValueError):
        likelihood_ratio(R, split=["a"] * 7 + [None])
    with pytest.raises(ValueError):
        likelihood_ratio(R, split=["a"] * 8)


def test_the_statistic_matches_separately_fitted_models(ref):
    split = np.repeat(["g1", "g2"], 4)
    lr = likelihood_ratio(R, split=split)
    a, g1, g2 = PlackettLuce(R), PlackettLuce(R[:4]), PlackettLuce(R[4:])
    dev = -2 * (a.loglik - (g1.loglik + g2.loglik))
    df = (g1.rank + g2.rank) - a.rank
    assert lr["deviance"].iloc[0] == pytest.approx(dev, rel=1e-8)
    assert lr["DF_delta"].iloc[0] == df
    assert lr["Pr(>Chisq)"].iloc[0] == pytest.approx(stats.chi2.sf(dev, df))
    same(lr, ref["likelihood_ratio"], atol=1e-6)


def test_grouped_rankings_are_accepted():
    G = group(R, np.repeat([1, 2, 3, 4], 2))
    likelihood_ratio(G, split=[True, True, False, False])


def test_df_are_the_difference_in_ranks_when_groups_differ_in_ties():
    Rt = as_rankings(np.array([[1, 1, 2], [2, 1, 1], [1, 2, 2], [1, 2, 3],
                               [1, 2, 3], [2, 1, 3], [3, 1, 2], [2, 3, 1]]), items=list("ABC"))
    lr = likelihood_ratio(Rt, split=np.repeat(["g1", "g2"], 4))
    a, g1, g2 = PlackettLuce(Rt), PlackettLuce(Rt[:4]), PlackettLuce(Rt[4:])
    df_rank = (g1.rank + g2.rank) - a.rank
    assert df_rank != a.df_residual - (g1.df_residual + g2.df_residual)
    assert lr["DF_delta"].iloc[0] == df_rank
