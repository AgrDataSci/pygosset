# Compatibility with R gosset

pygosset is a native Python port. It needs no R at run time. R is used only to generate the reference values in `tests/fixtures/` with `tests/fixtures/make_fixtures.R`, which records the gosset commit in `meta`.

## Reference

| | Version | Source |
|---|---|---|
| gosset | 2.0.1 plus the fixes of #49 | AgrDataSci/gosset `master` at f1b1520. The release tag v2.0.1 (97a2e36) has the six bugs of [#48](https://github.com/AgrDataSci/gosset/issues/48) |
| PlackettLuce | 0.4.5 | CRAN, through pyPlackettLuce |
| R | 4.5.3 | conda-forge |

Compared with the v2.0.1 release, results change where #49 changed them in R: held-out estimators of `crossvalidation()`, `btpermute()` selections, and `regret(tree, bootstrap = FALSE)`, which errored.

## Status of each R export

**Verified** means a test compares the Python result with R values in the fixtures, or with R values taken from the R tests, at the tolerance given.

| R | Status | Notes |
|---|---|---|
| `rank_tricot()` | Verified, exact | best and worst, `additional.rank`, `group`, `validate.rankings` |
| `rank_tricot2()` | Verified, exact | long format, repeated IDs |
| `rank_numeric()` | Verified, exact | values from the R tests |
| `set_paircomp()`, `set_binomialfreq()` | Verified, exact | |
| `pseudo_rank()` | Verified, exact | same rankings as R, by R's generator with gosset's fixed seed |
| `kendallTau()`, `kendallW()` | Verified, 1e-6 | |
| `kendallTau_bootstrap()` | Verified, 1e-12 with `seed` | R's generator |
| `kendallTau_permute()` | Verified with `seed`, one deliberate difference | `seed` gives the permutations of `set.seed(seed)` before the call in R; see below |
| `likelihood_ratio()`, `anova()` | Verified, 1e-6 | |
| `pseudoR2()`, `akaike_weights()` | Verified, 1e-6 | in-sample and on new data |
| `crossvalidation()` | Verified, 1e-4 | given folds, and random folds with `seed`; trees and Poisson GLMs; see below for gaussian |
| `btpermute()` | Verified, 1e-6 with `seed` | same permutations, selection and final model as R |
| `resample()` | Verified, 1e-6 with `seed` | folds; the Bayesian bootstrap draws from NumPy |
| `reliability()`, `regret()`, `pairwise_probs()`, `preference_index()` | Verified, 1e-6 | `regret()` with and without bootstrap; the bootstrap draws from NumPy |
| `top_items()`, `node_labels()`, `node_rules()` | Verified, exact | |
| `rowbind()` | Verified, exact | missing columns filled with NA; integer and logical columns keep their type, as R |
| `worth_map()`, `worth_bar()`, `compare()` | Ported, run in the vignette tests | matplotlib instead of ggplot2, so the pictures differ; `compare()` values are verified |
| `AIC()`, `deviance()`, `pseudoR2()` for `bttree` | Not ported | psychotree's `bttree` has no Python port; use `pltree()` |

## Deliberate differences

| Case | gosset | pygosset | Why |
|---|---|---|---|
| Held-out log-likelihood of gaussian, Gamma and inverse gaussian GLMs | dispersion re-estimated from the residuals of the new data | dispersion of the training fit | a held-out likelihood evaluates the fitted model, dispersion included; re-estimating it on the test fold is optimistic. Poisson and binomial agree. With `Temp ~ Wind` on airquality, AIC per fold differs by 1 to 2.5 |
| `kendallTau_permute()` when a permuted difference equals the observed one | dropped if it rounds below the observed value | counted, with a tolerance of 1e-12 | the test is `>=`; tau takes discrete values, so exact ties are common |

Both are reported in [AgrDataSci/gosset#50](https://github.com/AgrDataSci/gosset/issues/50), with a bug that stops `btpermute()` in R when `predictors` has one column. pygosset handles one column.

## Random numbers

Functions that take or fix a seed draw from R's generator (`pygosset/_rrng.py`, Mersenne Twister with R's seeding and rejection sampling), so `set.seed(s)` followed by the R function gives the same draws as the Python function with `seed=s`. Without a seed, and for the Bayesian bootstrap (`rexp()` in R), draws come from NumPy and agree with R only in distribution.

## Tolerances

Exact for rankings, labels, folds, selections and tree rules. 1e-12 for draws of R's generator. 1e-6 for estimates from models, set by the convergence tolerance of R. 1e-4 for cross-validation of trees, which refit a tree per fold.
