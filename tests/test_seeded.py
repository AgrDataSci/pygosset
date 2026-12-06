"""Functions that draw random numbers with a seed use R's generator
(pygosset/_rrng.py), so they reproduce gosset draw for draw. Reference
values from gosset in R (tests/fixtures/make_fixtures.R, `seeded`)."""
import numpy as np
import pandas as pd
import pytest

from pygosset import (btpermute, crossvalidation, kendallTau_bootstrap, kendallTau_permute,
                      pseudo_rank, rank_tricot, resample)
from pygosset._rrng import RRNG
from pygosset.datasets import breadwheat, kenyachoice
from pyplackettluce import PlackettLuce, as_rankings, coef
from conftest import same


@pytest.fixture(scope="module")
def S(ref):
    return ref["seeded"]


def test_r_generator_reproduces_set_seed_and_sample():
    # sample(10, 3) and sample(1:5) after set.seed(42) in R
    assert RRNG(42).sample(10, 3) == [1, 5, 10]
    assert RRNG(1).sample(list("abcde")) == ["a", "d", "c", "e", "b"]


def test_pseudo_rank_picks_the_same_rankings_as_r(S):
    R = np.array([[1, 2, 0, 0], [4, 1, 0, 3], [2, 1, 0, 3], [1, 2, 0, 0], [2, 1, 0, 0],
                  [1, 0, 0, 2]])
    P = pseudo_rank(as_rankings(R, items=["apple", "banana", "orange", "pear"]))
    # R keeps the raw values (4 1 5 3), the same ranking as the dense 3 1 4 2
    r = as_rankings(np.array(S["pseudo_rank"]["matrix"]), items=P.items)
    assert np.array_equal(P.matrix, r.matrix)
    assert np.allclose(coef(PlackettLuce(P)), S["pseudo_rank"]["coef"], atol=1e-6)


def bw_rankings(trait):
    b = breadwheat()
    return rank_tricot(b, items=[f"variety_{c}" for c in "abc"],
                       input=[f"{trait}_best", f"{trait}_worst"], validate_rankings=True)


def test_kendallTau_bootstrap_matches_r(S):
    b = kendallTau_bootstrap(bw_rankings("yield"), bw_rankings("overall"), nboot=25, seed=77)
    assert np.allclose(b, S["kendall_bootstrap"], atol=1e-12)


def test_kendallTau_permute_matches_set_seed_before_the_call(S):
    k = S["kendall_permute"]
    res = kendallTau_permute(np.array(k["x"]), np.array(k["y"]), np.array(k["split"]),
                             n_permutations=40, seed=7)
    same(res, k["result"], atol=1e-12, cols=["group1", "group2", "observed_diff"])
    # the permutations are R's; for Group1 vs Group2 two permuted differences
    # equal the observed 12/95 exactly and count, where R's rounding drops
    # them (0.675); the other pairs agree
    assert res["p_value"].tolist() == [0.725, 1.0, 0.625]
    assert [r["p_value"] for r in k["result"]] == [0.675, 1.0, 0.625]


def test_resample_folds_match_r(S):
    b = breadwheat()
    G = rank_tricot(b, items=["variety_a", "variety_b", "variety_c"],
                    input=["overall_best", "overall_worst"], group=False)
    same(resample(PlackettLuce(G), log=False, seed=1526), S["resample"], atol=1e-6)


def test_crossvalidation_random_folds_match_r(S):
    from pyplackettluce.datasets import beans
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], additional_rank=b.iloc[:, 5:8],
                    group=True)
    cv = crossvalidation("G ~ maxTN", data=b.assign(G=list(G)), k=3, seed=1, minsize=100)
    assert np.array_equal(cv["raw"]["folds"], S["cv_folds"])
    same(cv["raw"]["estimators"], S["cv_estimators"], atol=1e-4)


def test_btpermute_selection_matches_r(S):
    k = kenyachoice()
    mod = btpermute(contests=k["contests"], predictors=k["predictors"], n_iterations=3, seed=1)
    assert mod["selected"] == S["btpermute"]["selected"]
    assert np.allclose(mod["model"].coefficients, S["btpermute"]["coef"], atol=1e-6)


def test_btpermute_without_selection_matches_r(S):
    # gosset since #49: a permuted variable first means no selection, and the
    # result is the Bradley-Terry model without covariates
    k = kenyachoice()
    r = S["btpermute_noise"]
    noise = pd.DataFrame(r["noise"])
    mod = btpermute(contests=k["contests"], predictors=noise, n_iterations=5, seed=2)
    assert mod["selected"] == r["selected"] == []
    assert mod["formula"] == "~.."
    assert np.allclose(mod["model"].coefficients, r["coef"], atol=1e-6)
