# Consumer testing of gari and eba

This vignette follows vignette 2 of the R package gosset and runs each step
in Python. Consumers in Nigeria and Cameroon tasted gari and eba made from
cassava genotypes and ranked three samples each for several traits, with the
check Obasanjo-2 among them. The analysis compares the genotypes with the
check in each market, finds the traits behind overall acceptance and looks
for consumer segments. The numbers match the R output.

## Data and rankings

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pyplackettluce import PlackettLuce, pltree
from pygosset import kendallTau, node_rules, rank_tricot, reliability, worth_map
from pygosset.datasets import cassava

dat = cassava()
pack = ["option_a", "option_b", "option_c"]
check = "Obasanjo-2"
markets = ["Nigeria", "Cameroon"]

design = pd.crosstab(pd.concat([dat[p] for p in pack]).to_numpy(),
                     pd.concat([dat["country"]] * len(pack)).to_numpy())
shared = list(design.index[(design > 0).sum(axis=1) == 2])

traits, R = {}, {}
for m in markets:
    dm = dat[dat.country == m].reset_index(drop=True)
    tr = [c[:-4] for c in dm.columns if c.endswith("_pos")]
    traits[m] = [t for t in tr if dm[f"{t}_pos"].notna().sum() > 0]
    R[m] = {t: rank_tricot(dm, items=pack, input=[f"{t}_pos", f"{t}_neg"],
                           validate_rankings=True) for t in traits[m]}

mod = {m: {t: PlackettLuce(r) for t, r in R[m].items()} for m in markets}
```

## Genotypes against the check

The probability that each genotype is preferred over Obasanjo-2.

```python
rel = []
for m in markets:
    r = reliability(mod[m]["overall"], ref=check)
    r["market"] = m
    rel.append(r)
rel = pd.concat(rel)
rel = rel[rel["item"] != check]

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, m in zip(axes, markets):
    r = rel[rel.market == m].sort_values("reliability")
    ax.axvline(0.5, color="0.4")
    ax.errorbar(r["reliability"], r["item"], xerr=r["reliabilitySE"], fmt="o",
                color="#2166ac", ecolor="0.4")
    ax.set_title(m)
    ax.set_xlabel("Probability of being preferred over Obasanjo-2")
fig.tight_layout()
```

Genotypes tested in both markets show whether the markets agree.

```python
rel[rel["item"].isin(shared)].pivot(index="item", columns="market", values="reliability")
```

## Traits behind overall acceptance

```python
rows = []
for m in markets:
    for t in traits[m]:
        if t == "overall":
            continue
        k = kendallTau(R[m][t], R[m]["overall"])
        k["trait"], k["market"] = t, m
        rows.append(k)
kendall = pd.concat(rows)
kendall.sort_values(["market", "kendallTau"], ascending=[True, False])
```

```python
fig, axes = plt.subplots(2, 1, figsize=(8, 8))
for ax, m in zip(axes, markets):
    worth_map(list(mod[m].values()), labels=traits[m], ax=ax)
    ax.set_title(m)
fig.tight_layout()
```

## Consumer segments

A Plackett-Luce tree of the overall rankings in Nigeria, with the gender,
age, marital status and occupation of the consumers.

```python
nga = dat[dat.country == "Nigeria"].reset_index(drop=True)
G = rank_tricot(nga, items=pack, input=["overall_pos", "overall_neg"], group=True,
                validate_rankings=True)
covar = nga[["gender", "age", "marital_status", "occupation"]].copy()
pld = covar.assign(G=list(G))
tree = pltree("G ~ gender + age + marital_status + occupation", data=pld,
              alpha=0.05, minsize=50)
tree
```

The tree finds no split at the 0.05 level. Nigerian consumers rank the
genotypes alike across gender, age, marital status and occupation, so one
recommendation serves the whole market.
