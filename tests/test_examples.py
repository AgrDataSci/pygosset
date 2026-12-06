"""Examples of the gosset help pages, compared with the output of R."""
import numpy as np
import pandas as pd

from pyplackettluce import PlackettLuce, as_rankings, pltree
from pyplackettluce.datasets import beans
from pygosset import (akaike_weights, pairwise_probs, pseudoR2, rank_tricot, set_binomialfreq,
                      set_paircomp)
from conftest import same

RP = as_rankings(np.array([[1, 2, 3, 0], [2, 1, 0, 3], [1, 0, 2, 3], [3, 1, 2, 0]]),
                 items=list("ABCD"))


def test_rank_tricot_with_the_local_check(ref):
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], additional_rank=b.iloc[:, 5:8], group=True)
    assert G.items == ref["beans_items"]
    assert np.array_equal(G.rankings.matrix[:10], ref["beans_rankings_head"])
    assert list(G.index[:10]) == ref["beans_index_head"]


def test_set_binomialfreq(ref):
    same(set_binomialfreq(RP), ref["binomialfreq"])
    dis = set_binomialfreq(RP, disaggregate=True)
    r = pd.DataFrame(ref["binomialfreq_dis"]).sort_values(["id", "player2", "player1"])
    d = dis.sort_values(["id", "player2", "player1"])
    same(d, r)


def test_set_paircomp_summary():
    s = set_paircomp(RP).summary()
    assert list(s[">"]) == [1, 2, 2, 2, 1, 1]
    assert list(s["<"]) == [2, 1, 0, 0, 0, 0]


def test_pairwise_probs(ref):
    m = PlackettLuce(RP)
    p = pairwise_probs(m.coef(log=False, type="worth"))
    assert list(p.index) == ref["pairwise_names"]
    assert np.allclose(p.to_numpy(), np.array(ref["pairwise_probs"], dtype=float), equal_nan=True)


def test_akaike_weights(ref):
    same(akaike_weights([100, 102, 98.5, 110]), ref["akaike"], atol=1e-12)


def test_pseudoR2_of_a_tree(ref):
    b = beans()
    G = rank_tricot(b, items=[1, 2, 3], input=[4, 5], additional_rank=b.iloc[:, 5:8], group=True)
    tree = pltree("G ~ maxTN", data=b.assign(G=list(G)), minsize=100)
    same(pseudoR2(tree), ref["pseudoR2_beans"], atol=1e-6)


def test_rowbind_keeps_column_types_as_r():
    # rowbind(data.frame(a = 1:2, b = c("x", "y")), data.frame(b = "z", c = TRUE))
    # gives a integer (1, 2, NA), b character and c logical (NA, NA, TRUE)
    import pandas as pd
    from pygosset import rowbind
    x = rowbind(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}),
                pd.DataFrame({"b": ["z"], "c": [True]}))
    assert list(x.columns) == ["a", "b", "c"]
    assert x["a"].dtype == "Int64" and x["a"].tolist()[:2] == [1, 2] and pd.isna(x["a"].iloc[2])
    assert x["b"].tolist() == ["x", "y", "z"]
    assert x["c"].dtype == "boolean" and x["c"].iloc[2] and x["c"].isna().tolist() == [True, True, False]
    assert list(x.index) == [1, 2, 3]
    # a list of data frames
    assert rowbind([pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]})])["a"].tolist() == [1, 2]
