"""Port of tests/testthat/test-crossvalidation.R."""
import numpy as np
import pandas as pd
import pytest

from pygosset import crossvalidation, kendallTau, rank_tricot
from pyplackettluce import GroupedRankings
from pyplackettluce.datasets import beans
from conftest import FIX, same

sm = pytest.importorskip("statsmodels.api")


def airquality():
    return pd.read_csv(FIX / "airquality.csv")


def test_folds_stay_aligned_with_rows_when_missing_values_are_dropped():
    d = airquality()
    complete = d[["Temp", "Wind", "Solar.R"]].notna().all(axis=1).to_numpy()
    d = d.rename(columns={"Solar.R": "Solar"})
    folds = np.resize([1, 2, 3], len(d))
    cv = crossvalidation("Temp ~ Wind + Solar", data=d, k=3, folds=folds,
                         family=sm.families.Poisson())
    assert np.array_equal(cv["raw"]["folds"], folds[complete])
    assert len(cv["raw"]["data"]) == complete.sum()


def test_a_seed_gives_reproducible_folds():
    d = airquality().dropna()
    cv1 = crossvalidation("Temp ~ Wind", data=d, k=3, seed=7, family=sm.families.Poisson())
    cv2 = crossvalidation("Temp ~ Wind", data=d, k=3, seed=7, family=sm.families.Poisson())
    assert np.array_equal(cv1["raw"]["folds"], cv2["raw"]["folds"])


def test_folds_given_as_a_list_of_training_rows_are_supported():
    d = airquality().dropna().reset_index(drop=True)
    idx = np.resize([1, 2, 3], len(d))
    folds = [np.flatnonzero(idx != i) for i in (1, 2, 3)]
    cv = crossvalidation("Temp ~ Wind", data=d, folds=folds, family=sm.families.Poisson())
    assert len(cv["raw"]["estimators"]) == 3


def test_invalid_k_and_folds_are_rejected():
    d = airquality().dropna()
    with pytest.raises(ValueError):
        crossvalidation("Temp ~ Wind", data=d, k=1)
    with pytest.raises(ValueError):
        crossvalidation("Temp ~ Wind", data=d, k=3, folds=np.resize([1, 2], len(d)))


def test_glm_estimates_match_r(ref):
    d = airquality().dropna().reset_index(drop=True)
    idx = np.resize([1, 2, 3], len(d))
    cv = crossvalidation("Temp ~ Wind", data=d, k=3, folds=idx, family=sm.families.Poisson())
    # gosset 2.0.1 refits the GLM on each test fold (.refit_glm misspells
    # `constrain`); the port evaluates the training fit on the test fold, as
    # computed in R with glm() and dpois() in cv_gnm_fixed
    same(cv["raw"]["estimators"], ref["cv_gnm_fixed"], atol=1e-6)


def test_held_out_glm_log_likelihood_uses_the_training_fit():
    d = airquality().dropna().reset_index(drop=True)
    idx = np.resize([1, 2, 3], len(d))
    cv = crossvalidation("Temp ~ Wind", data=d, k=3, folds=idx, family=sm.families.Poisson())
    m = cv["raw"]["models"][0]
    test = d[idx == 1]
    mu = np.exp(m.res.params["Intercept"] + m.res.params["Wind"] * test["Wind"])
    from scipy.stats import poisson
    assert m.loglik(test) == pytest.approx(poisson.logpmf(test["Temp"], mu).sum())
    # refitting on the test fold would give a higher log-likelihood
    refit = type(m)("Temp ~ Wind", test.reset_index(drop=True), family=sm.families.Poisson())
    assert refit.loglik() > m.loglik(test)


@pytest.fixture(scope="module")
def beans_cv():
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], additional_rank=b.iloc[:, 5:8], group=True)
    d = b.assign(G=list(G))
    folds = pd.Categorical(d["season"]).codes + 1
    cv = crossvalidation("G ~ maxTN", data=d, k=int(folds.max()), folds=folds, minsize=100)
    return d, folds, cv


def test_kendalls_tau_is_computed_on_held_out_data(beans_cv):
    d, folds, cv = beans_cv
    kt = cv["raw"]["estimators"]["kendallTau"]
    assert len(kt) == folds.max()
    assert np.all(np.isfinite(kt)) and np.all((kt >= -1) & (kt <= 1))


def test_tree_estimates_match_r(beans_cv, ref):
    d, folds, cv = beans_cv
    # AIC and the log-likelihood of each test fold agree with gosset
    same(cv["raw"]["estimators"], ref["cv_beans"], atol=1e-4,
         cols=["AIC", "deviance", "logLik"])
    # the null log-likelihood is that of the test fold, not of the training
    # data as in gosset 2.0.1, so the pseudo R-squared follow cv_beans_fixed
    cols = ["AIC", "deviance", "logLik", "logLikNull", "MaxLik", "CraggUhler", "McFadden"]
    same(cv["raw"]["estimators"], ref["cv_beans_fixed"], atol=1e-4, cols=cols)


def test_kendalls_tau_pairs_each_ranking_with_its_own_prediction(beans_cv):
    # gosset 2.0.1 stacks the predictions in blocks while the observed
    # rankings come group by group, so R compares rankings with the
    # predictions of other participants. The port pairs them correctly.
    d, folds, cv = beans_cv
    m = cv["raw"]["models"][0]
    test = cv["raw"]["data"][folds == 1].reset_index(drop=True)
    G = GroupedRankings.from_column(test["G"])
    pred = m.predict(newdata=test).to_numpy()
    obs, rows = [], []
    for g in range(1, G.n_groups + 1):
        for r in np.flatnonzero(G.index == g):
            obs.append(G.rankings.matrix[r])
            rows.append(pred[g - 1])
    expected = kendallTau(np.array(obs, float), np.array(rows))["kendallTau"].iloc[0]
    assert cv["raw"]["estimators"]["kendallTau"].iloc[0] == pytest.approx(expected)
