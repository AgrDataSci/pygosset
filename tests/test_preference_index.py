"""Port of tests/testthat/test-preference_index.R."""
from itertools import permutations

import numpy as np
import pytest

from pyplackettluce import PlackettLuce, as_rankings
from pygosset import preference_index
from conftest import same

TRIADS = np.array([[1, 2, 3, 0], [3, 1, 2, 0], [0, 1, 3, 2], [2, 0, 1, 3], [1, 3, 0, 2],
                   [2, 3, 1, 0]])
R = as_rankings(TRIADS, items=list("ABCD"))


def pl_top(w, i, others):
    return w[i] / (w[i] + sum(w[o] for o in others))


def pl_bottom_enum(w, i, others):
    total = 0.0
    for order in permutations(others):
        denom = w[i] + sum(w[o] for o in order)
        p = 1.0
        for j in order:
            p *= w[j] / denom
            denom -= w[j]
        total += p
    return total


def test_n_counts_the_sets_each_item_appears_in():
    p = preference_index(R).set_index("item")
    assert list(p.loc[list("ABCD"), "n"]) == list((TRIADS > 0).sum(axis=0))


def test_top_and_bottom_probabilities_match_exact_enumeration(ref):
    p = preference_index(R).set_index("item")
    w = PlackettLuce(R).coef(log=False, type="worth")
    w = (w / w.sum()).to_dict()
    for it in "ABCD":
        sets = [r for r in TRIADS if r[list("ABCD").index(it)] > 0]
        others = [[n for n, v in zip("ABCD", r) if v > 0 and n != it] for r in sets]
        top = np.mean([pl_top(w, it, o) for o in others])
        bottom = np.mean([pl_bottom_enum(w, it, o) for o in others])
        assert p.loc[it, "top"] / 100 == pytest.approx(top, abs=1e-10)
        assert p.loc[it, "bottom"] / 100 == pytest.approx(bottom, abs=1e-10)
    # B and C have the same net winning up to R's convergence, so compare by item
    import pandas as pd
    py = preference_index(R).sort_values("item")
    r = pd.DataFrame(ref["preference_index"]).sort_values("item")
    same(py, r, atol=1e-6)


def test_the_recursion_agrees_with_enumeration_for_larger_sets():
    rng = np.random.default_rng(1)
    full = np.array([rng.permutation(6) + 1 for _ in range(30)])
    Rf = as_rankings(full, items=list("ABCDEF"))
    p = preference_index(Rf).set_index("item")
    w = PlackettLuce(Rf).coef(log=False, type="worth")
    w = (w / w.sum()).to_dict()
    for it in w:
        others = [o for o in w if o != it]
        assert p.loc[it, "bottom"] / 100 == pytest.approx(pl_bottom_enum(w, it, others), abs=1e-10)


def test_each_complete_set_sums_to_one_at_the_top_and_at_the_bottom():
    same3 = as_rankings(np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1], [1, 3, 2]]), items=list("ABC"))
    p = preference_index(same3)
    assert p["top"].sum() == pytest.approx(100)
    assert p["bottom"].sum() == pytest.approx(100)
