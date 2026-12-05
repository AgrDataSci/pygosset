"""The two vignettes of gosset, compared with the output of R."""
import numpy as np
import pandas as pd
import pytest

from pyclimatrends import rainfall
from pyplackettluce import PlackettLuce, group, pltree
from pygosset import (anova, kendallTau, node_labels, node_rules, pseudoR2, rank_tricot,
                      rank_tricot2, regret, reliability, top_items)
from pygosset.datasets import cassava, nicabean, nicabean_chirps
from conftest import same


@pytest.fixture(scope="module")
def v1():
    nb = nicabean()
    dat, covar = nb["trial"], nb["covar"]
    traits = list(dict.fromkeys(dat["trait"]))
    R = [rank_tricot2(dat[dat.trait == t], items="item", input="rank", id="id") for t in traits]
    rain = rainfall(nicabean_chirps(),
                    day_one=covar["planting_date"].dt.strftime("%Y-%m-%d").tolist(), span=45)
    y = traits.index("Yield")
    G = group(R[y], np.arange(1, len(R[y]) + 1))
    pld = rain.reset_index(drop=True).assign(G=list(G))
    tree = pltree("G ~ Rtotal", data=pld, alpha=0.1)
    return traits, R, rain, tree


def test_v1_kendall_correlations(v1, ref):
    traits, R, _, _ = v1
    base = traits.index("OverallAppreciation")
    k = pd.concat([kendallTau(R[i], R[base]) for i in range(len(traits)) if i != base])
    k["trait"] = [t for t in traits if t != "OverallAppreciation"]
    same(k, ref["v1_kendall"], atol=1e-8)


def test_v1_models(v1, ref):
    _, R, _, _ = v1
    for r, cf in zip(R, ref["v1_coef"]):
        assert np.allclose(PlackettLuce(r).coef(), cf, atol=1e-6)


def test_v1_rainfall(v1, ref):
    same(v1[2], ref["v1_rain"], atol=1e-6)


def test_v1_tree(v1, ref):
    *_, tree = v1
    assert np.allclose(tree.coef(), ref["v1_tree_coef"], atol=1e-6)
    assert node_labels(tree) == list(np.atleast_1d(ref["v1_node_labels"]))
    same(node_rules(tree), ref["v1_node_rules"])
    same(top_items(tree, top=3), ref["v1_top_items"])
    same(reliability(tree, ref="Amadeus 77"), ref["v1_reliability"], atol=1e-6)
    same(pseudoR2(tree), ref["v1_pseudoR2"], atol=1e-6)


def test_v1_regret_without_bootstrap(v1):
    *_, tree = v1
    r = regret(tree, bootstrap=False)
    assert list(r["items"][:2]) == ["SX 14825-7-1", "Amadeus 77"]
    assert r["regret"].sum() == pytest.approx(1)


def test_v1_anova(v1, ref):
    traits, R, _, _ = v1
    a = anova(PlackettLuce(R[traits.index("OverallAppreciation")]))
    same(a, ref["v1_anova"], atol=1e-6)


@pytest.fixture(scope="module")
def v2():
    dat = cassava()
    pack = ["option_a", "option_b", "option_c"]
    traits, R = {}, {}
    for m in ["Nigeria", "Cameroon"]:
        dm = dat[dat.country == m].reset_index(drop=True)
        tr = [c[:-4] for c in dm.columns if c.endswith("_pos")]
        tr = [t for t in tr if dm[f"{t}_pos"].notna().sum() > 0]
        traits[m] = tr
        R[m] = {t: rank_tricot(dm, items=pack, input=[f"{t}_pos", f"{t}_neg"],
                               validate_rankings=True) for t in tr}
    mod = {m: {t: PlackettLuce(r) for t, r in R[m].items()} for m in R}
    return dat, traits, R, mod


def test_v2_traits_and_rankings(v2, ref):
    _, traits, R, _ = v2
    assert traits == ref["v2_traits"]
    assert R["Nigeria"]["overall"].items == ref["v2_items_nigeria"]
    assert np.array_equal(R["Nigeria"]["overall"].matrix, ref["v2_rankings_nigeria_overall"])


def test_v2_models(v2, ref):
    *_, mod = v2
    for m in mod:
        for (t, model), cf in zip(mod[m].items(), ref["v2_coef"][m].values()):
            assert np.allclose(model.coef(), cf, atol=1e-6), (m, t)


def test_v2_reliability_against_the_check(v2, ref):
    *_, mod = v2
    rel = []
    for m in ["Nigeria", "Cameroon"]:
        r = reliability(mod[m]["overall"], ref="Obasanjo-2")
        r["market"] = m
        rel.append(r)
    same(pd.concat(rel), ref["v2_reliability"], atol=1e-6)


def test_v2_kendall(v2, ref):
    _, traits, R, _ = v2
    rows = []
    for m in ["Nigeria", "Cameroon"]:
        for t in traits[m]:
            if t == "overall":
                continue
            k = kendallTau(R[m][t], R[m]["overall"])
            k["trait"], k["market"] = t, m
            rows.append(k)
    same(pd.concat(rows), ref["v2_kendall"], atol=1e-8)


def test_v2_tree(v2, ref):
    dat = v2[0]
    nga = dat[dat.country == "Nigeria"].reset_index(drop=True)
    G = rank_tricot(nga, items=["option_a", "option_b", "option_c"],
                    input=["overall_pos", "overall_neg"], group=True, validate_rankings=True)
    covar = nga[["gender", "age", "marital_status", "occupation"]].copy()
    pld = covar.assign(G=list(G))
    tree = pltree("G ~ gender + age + marital_status + occupation", data=pld, alpha=0.05,
                  minsize=50)
    assert len(tree) == 1
    assert np.allclose(tree.coef(), ref["v2_tree_coef"], atol=1e-6)
    assert float(tree.logLik()) == pytest.approx(ref["v2_tree_loglik"], rel=1e-9)
    assert np.allclose(tree.node(1).info["test"].loc["p.value"], ref["v2_tree_pvalues"],
                       atol=1e-6)
