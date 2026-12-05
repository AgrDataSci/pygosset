"""Reference values computed with the R package gosset 2.0.1
(tests/fixtures/make_fixtures.R)."""
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

FIX = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def ref():
    with open(FIX / "r_reference.json") as f:
        return json.load(f)


def same(py, r, atol=1e-6, cols=None):
    r = pd.DataFrame(r)
    py = py.reset_index(drop=True)
    cols = cols or list(r.columns)
    for c in cols:
        a, b = py[c], r[c]
        if b.dtype == object or pd.api.types.is_string_dtype(b):
            assert [str(v) for v in a] == [str(v) for v in b], c
        else:
            assert np.allclose(a.astype(float), b.astype(float), atol=atol, equal_nan=True), c


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield
