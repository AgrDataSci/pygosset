# pygosset

<!-- badges: start -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25199923.svg)](https://doi.org/10.5281/zenodo.25199923)
[![tests](https://github.com/AgrDataSci/pygosset/actions/workflows/tests.yml/badge.svg)](https://github.com/AgrDataSci/pygosset/actions/workflows/tests.yml)
[![Project Status: WIP](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#wip)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
<!-- badges: end -->

Tools for data analysis in experimental agriculture in Python. pygosset turns tricot data into rankings, finds the traits that drive farmer and consumer choice, and summarises Plackett-Luce models and trees into reliability, regret and other indicators for variety recommendation.

## A port of the R package gosset

pygosset mirrors the R package [gosset](https://github.com/AgrDataSci/gosset) version 2.0.1 with the fixes merged after it in [#49](https://github.com/AgrDataSci/gosset/pull/49) (commit f1b1520). Functions, arguments, defaults and results follow the R package, so R code translates line by line. The tests are those of the R package and its two vignettes, run against values computed in R. [docs/compatibility.md](docs/compatibility.md) gives the status of each function.

gosset is the work of **Kauê de Sousa, Jacob van Etten, David Brown, Jonathan Steinke and Joost van Heerwaarden**, with contributions by **Sam Dumble**. Please cite it when you use this package.

> de Sousa, K., Brown, D., Steinke, J. and van Etten, J. (2023). gosset: An R package for analysis and synthesis of ranking data in agricultural experimentation. *SoftwareX*, 22, 101402. <https://doi.org/10.1016/j.softx.2023.101402>

Models and trees come from [pyPlackettLuce](https://github.com/AgrDataSci/pyPlackettLuce), the port of PlackettLuce by Heather Turner, Ioannis Kosmidis, David Firth and Jacob van Etten. Climate covariates come from [pyclimatrends](https://github.com/AgrDataSci/pyclimatrends).

pygosset is part of the analysis layer of [maniva](https://github.com/AgrDataSci/maniva), an open commons for agricultural research. It runs the tricot analyses of maniva in Python, for people and AI agents that cannot run R.

Cite this port as

> de Sousa, K. (2026). pygosset. Tools for data analysis in experimental agriculture in Python. Version 2.0.1.0. Zenodo. <https://doi.org/10.5281/zenodo.25199923>

## Install

```bash
pip install "pygosset[plot] @ git+https://github.com/AgrDataSci/pygosset"
```

This installs pyPlackettLuce too. Add pyclimatrends for climate covariates and statsmodels (`pygosset[glm]`) for cross-validation of linear models.

## Use

```python
from pyplackettluce import PlackettLuce
from pygosset import rank_tricot, reliability, worth_map
from pygosset.datasets import cassava

dat = cassava()
nga = dat[dat.country == "Nigeria"]
R = rank_tricot(nga, items=["option_a", "option_b", "option_c"],
                input=["overall_pos", "overall_neg"], validate_rankings=True)
mod = PlackettLuce(R)
reliability(mod, ref="Obasanjo-2")
```

Two vignettes run the full analyses of the R vignettes.

- [Trait prioritization and crop performance](docs/trait-prioritization.md), common bean in Nicaragua, with Kendall tau, worth maps, a Plackett-Luce tree on rainfall, reliability and regret.
- [Consumer testing of gari and eba](docs/consumer-testing.md), cassava in Nigeria and Cameroon, with reliability against a check, trait correlations and consumer segments.

[docs/r-to-python.md](docs/r-to-python.md) lists each R function with its Python counterpart.

## What is ported

| Area | Functions |
|---|---|
| Rankings | `rank_tricot`, `rank_tricot2`, `rank_numeric`, `set_paircomp`, `set_binomialfreq`, `pseudo_rank` |
| Trait correlation | `kendallTau`, `kendallTau_bootstrap`, `kendallTau_permute`, `kendallW` |
| Model assessment | `anova`, `likelihood_ratio`, `pseudoR2`, `AIC` and `deviance` on new data, `akaike_weights`, `crossvalidation`, `btpermute`, `resample` |
| Indicators | `reliability`, `regret`, `pairwise_probs`, `preference_index`, `top_items`, `node_labels`, `node_rules`, `rowbind` |
| Plots | `worth_map`, `worth_bar`, `compare`, `plot_tree`, `plot_model` |
| Data | `nicabean`, `cassava`, `breadwheat`, `kenyachoice` |

All 27 exported functions of gosset 2.0.1 are ported.

## How it differs from R

- Plots use matplotlib, with RdBu for log-worths, instead of ggplot2.
- With a seed, `pseudo_rank`, `crossvalidation` folds, `btpermute`, `kendallTau_bootstrap`, `kendallTau_permute` and `resample` folds draw from R's generator and reproduce R exactly. Without a seed, and for the Bayesian bootstraps of `regret` and `resample`, draws come from NumPy.
- Generalised linear models in `crossvalidation` use statsmodels instead of gnm.
- Held-out log-likelihoods of gaussian, Gamma and inverse gaussian GLMs keep the dispersion of the training fit, and `kendallTau_permute` counts permuted differences that equal the observed one. Both follow gosset after [AgrDataSci/gosset#51](https://github.com/AgrDataSci/gosset/pull/51), which fixed them; the reference commit of the fixtures predates it (see [docs/compatibility.md](docs/compatibility.md)).

## Validation

`tests/` holds a Python file for each file of `tests/testthat` in the R package, plus both vignettes. The expected values come from R (`tests/fixtures/make_fixtures.R`, run with the path to a clone of gosset).

```bash
pip install -e ".[test]"
pytest
```

## Licence

MIT, as the R package gosset. Copyright International Plant Genetic Resources Institute (IPGRI) and Kauê de Sousa.


