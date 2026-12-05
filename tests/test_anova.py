"""Port of tests/testthat/test-anova.R."""
import numpy as np
from scipy import stats

from pyplackettluce import PlackettLuce, as_rankings
from pygosset import anova


def test_anova_statistic_and_p_value_are_unrounded_and_upper_tail():
    R = as_rankings(np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3], [1, 2, 3]]), items=list("ABC"))
    mod = PlackettLuce(R)
    a = anova(mod)
    stat = 2 * (mod.loglik - mod.null_loglik)
    df = mod.df_null - mod.df_residual
    assert np.isclose(a["Statistic"].iloc[1], stat)
    assert np.isclose(a["Pr(>Chisq)"].iloc[1], stats.chi2.sf(stat, df))
