"""Port of tests/testthat/test-btpermute.R."""
import numpy as np
import pytest

from pygosset import btpermute
from pygosset.datasets import kenyachoice
from pygosset.models import _bt_fit


def test_btpermute_runs(ref):
    k = kenyachoice()
    mod = btpermute(contests=k["contests"], predictors=k["predictors"], n_iterations=2, seed=1)
    assert set(mod) == {"model", "formula", "selected", "seeds", "deviances"}
    # the deviances of the real variables in the first step do not depend on
    # the random permutations; they match BradleyTerry2::BTm in R
    dev = [mod["deviances"][0][f"Var{k + 1}"] for k in range(9)]
    assert np.allclose(dev, ref["btpermute_dev1"], atol=1e-5)


def test_bradley_terry_model_matches_btm(ref):
    k = kenyachoice()
    co = k["contests"].copy()
    co.columns = ["ObsID", "Item1", "Item2", "Win1", "Win2"]
    items = list(co["Item1"].cat.categories)
    m = _bt_fit(co, k["predictors"], [], items, items[0])
    r = ref["bt_items_only"]
    assert np.allclose(m.coefficients.to_numpy(), r["coef"], atol=1e-6)
    assert m.deviance == pytest.approx(r["deviance"], rel=1e-9)
    assert m.aic == pytest.approx(r["aic"], rel=1e-9)
    assert m.null_deviance == pytest.approx(r["null"], rel=1e-9)

