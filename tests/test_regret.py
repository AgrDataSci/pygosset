"""Port of tests/testthat/test-regret.R."""
import numpy as np
import pandas as pd
import pytest

from pygosset import regret

COEFFS = pd.DataFrame({"items": ["C", "A", "B"] * 2,
                       "estimate": [0.5, 0.3, 0.2, 0.1, 0.6, 0.3],
                       "node": np.repeat([3, 10], 3)})


def r(**kw):
    return regret(COEFFS, values="estimate", items="items", group="node", bootstrap=False,
                  normalize=False, **kw).set_index("items")


def test_regret_is_computed_within_each_node_and_stays_with_its_item():
    x = r()
    assert x.loc["C", "worst_regret"] == pytest.approx(0.5)
    assert x.loc["A", "worst_regret"] == pytest.approx(0.2)
    assert x.loc["B", "worst_regret"] == pytest.approx(0.3)
    assert x.loc["B", "regret"] == pytest.approx(0.3 ** 2 + 0.3 ** 2)
    assert x.loc["C", "worth"] == pytest.approx(np.mean([0.5, 0.1]))


def test_standard_errors_belong_to_the_right_item():
    x = r()

    def se(v):
        return np.std(v, ddof=1) / np.sqrt(len(v))

    assert x.loc["C", "worthSE"] == pytest.approx(se([0.5, 0.1]))
    assert x.loc["A", "worthSE"] == pytest.approx(se([0.3, 0.6]))


def test_equal_node_weights_reproduce_the_unweighted_results():
    pd.testing.assert_frame_equal(r(), r(node_weights={3: 0.5, 10: 0.5}))


def test_node_weights_shift_worth_and_regret_towards_the_larger_node():
    x = r(node_weights={3: 0.9, 10: 0.1})
    assert x.loc["C", "worth"] == pytest.approx(0.9 * 0.5 + 0.1 * 0.1)
    assert x.loc["C", "regret"] == pytest.approx(2 * (0.1 * 0.5 ** 2))
    assert x.loc["C", "worst_regret"] == pytest.approx(0.5)


def test_invalid_node_weights_are_rejected():
    with pytest.raises(ValueError):
        regret(COEFFS, values="estimate", items="items", group="node",
               node_weights=[0.5, 0.5], bootstrap=False)
    with pytest.raises(ValueError):
        regret(COEFFS, values="estimate", items="items", group="node",
               node_weights={3: -1, 10: 1}, bootstrap=False)


def test_bootstrap_gives_estimates_near_the_inputs():
    x = regret(COEFFS, values="estimate", items="items", group="node", seed=1,
               normalize=False).set_index("items")
    assert x.loc["C", "worth"] == pytest.approx(0.3, abs=0.01)


def test_regret_of_a_tree_without_bootstrap_matches_r(ref):
    # stopped with an error in gosset 2.0.1, fixed in #49
    from pyplackettluce import pltree
    from pyplackettluce.datasets import beans
    from pygosset import rank_tricot
    from conftest import same
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], additional_rank=b.iloc[:, 5:8],
                    group=True)
    tree = pltree("G ~ maxTN", data=b.assign(G=list(G)), minsize=100)
    same(regret(tree, bootstrap=False), ref["regret_nobootstrap"], atol=1e-6)
