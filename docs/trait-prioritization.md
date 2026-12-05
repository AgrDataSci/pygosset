# Trait prioritization and crop performance

This vignette follows vignette 1 of the R package gosset and runs each step
in Python. Smallholder farmers in Nicaragua tested ten common bean varieties
with the tricot approach. Each farmer ranked three varieties for nine traits.
The analysis finds the traits that drive overall appreciation, estimates the
performance of each variety and splits the farms by rainfall with a
Plackett-Luce tree. The numbers match the R output.

## Data and rankings

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyclimatrends import rainfall
from pyplackettluce import PlackettLuce, group, pltree
from pygosset import (compare, kendallTau, kendallTau_bootstrap, node_labels, node_rules,
                      plot_tree, rank_tricot2, regret, reliability, top_items, worth_map)
from pygosset.datasets import nicabean, nicabean_chirps

nb = nicabean()
dat, covar = nb["trial"], nb["covar"]
traits = list(dict.fromkeys(dat["trait"]))

R = [rank_tricot2(dat[dat.trait == t], items="item", input="rank", id="id") for t in traits]
```

## Trait prioritization

Kendall tau between the rankings of each trait and the overall appreciation.

```python
baseline = traits.index("OverallAppreciation")
kendall = pd.concat([kendallTau(R[i], R[baseline]) for i in range(len(traits)) if i != baseline])
kendall["trait"] = [t for i, t in enumerate(traits) if i != baseline]
kendall.sort_values("kendallTau")
```

Bootstrap the correlations to see their spread, with the median and the
95% interval of 50 resamples.

```python
boot = {t: kendallTau_bootstrap(R[i], R[baseline], nboot=50, seed=1206)
        for i, t in enumerate(traits) if i != baseline}
lvls = sorted(boot, key=lambda t: np.median(boot[t]))
fig, ax = plt.subplots(figsize=(6, 4))
lo, mid, hi = np.array([np.percentile(np.ravel(boot[t]), [2.5, 50, 97.5]) for t in lvls]).T
ax.errorbar(mid, lvls, xerr=[mid - lo, hi - mid], fmt="o", color="#2166ac", ecolor="0.4")
ax.set_xlabel("Correlation with the overall appreciation")
fig.tight_layout()
```

## Performance of the varieties

One Plackett-Luce model per trait, shown as log-worths in a heatmap with the
RdBu palette.

```python
mod = [PlackettLuce(r) for r in R]
ax = worth_map(mod, labels=traits, labels_order=traits[::-1])
ax.set_xlabel("Variety")
ax.set_ylabel("Trait")
ax.figure.tight_layout()
```

## Rainfall and yield

Total rainfall in the 45 days after planting, from CHIRPS, explains the
yield rankings. The Plackett-Luce tree splits the farms by it. For a new
trial, fetch rainfall for each plot from its planting date with
[environment-data](https://github.com/AgrDataSci/environment-data), the
environment layer of maniva, and read it with
`pyclimatrends.from_environment_data()`.

```python
rain = rainfall(nicabean_chirps(),
                day_one=covar["planting_date"].dt.strftime("%Y-%m-%d").tolist(), span=45)

yield_ = traits.index("Yield")
G = group(R[yield_], index=np.arange(1, len(R[yield_]) + 1))
pldG = rain.reset_index(drop=True).assign(G=list(G))
tree = pltree("G ~ Rtotal", data=pldG, alpha=0.1)
tree
```

```python
node_labels(tree)
node_rules(tree)
top_items(tree, top=3)
plot_tree(tree, ref="Amadeus 77")
```

The probability that each variety outperforms the local check Amadeus 77,
in each node.

```python
rel = reliability(tree, ref="Amadeus 77")
rel[rel["reliability"] >= 0.5]
```

Regret shows the risk of each variety across nodes. A variety with low
regret is a safe choice where the rainfall is unknown.

```python
reg = regret(tree, seed=1206)
reg.head()
```

## Overall appreciation against yield

A Bland-Altman plot compares the log-worths of the two traits. Varieties far
from the mean line are valued for more than yield, or for less.

```python
Overall = PlackettLuce(R[baseline])
Yield = PlackettLuce(R[yield_])
ax = compare(Overall, Yield)
ax.set_xlabel("Average log(worth)")
ax.set_ylabel("Difference (Overall appreciation - Yield)")
```
