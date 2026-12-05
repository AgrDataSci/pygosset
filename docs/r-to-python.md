# From R to Python

Each exported function of gosset has a counterpart with the same name.
Dots in argument names become underscores (`validate.rankings` becomes
`validate_rankings`). Models and trees come from pyPlackettLuce.

| R | Python |
|---|---|
| `rank_tricot(data, items, input, group, validate.rankings)` | `rank_tricot(data, items, input, group=, validate_rankings=)` |
| `rank_tricot2(data, id, items, input)` | `rank_tricot2(data, id=, items=, input=)` |
| `rank_numeric()` | `rank_numeric()` |
| `set_paircomp()`, `set_binomialfreq()`, `pseudo_rank()` | the same |
| `kendallTau()`, `kendallTau_bootstrap()`, `kendallTau_permute()`, `kendallW()` | the same |
| `anova(mod)`, `likelihood_ratio()`, `pseudoR2()`, `AIC(tree, newdata)` | the same |
| `akaike_weights()`, `crossvalidation(G ~ x, data, k)` | `akaike_weights()`, `crossvalidation("G ~ x", data, k=)` |
| `btpermute()`, `resample()` | the same |
| `reliability()`, `regret()`, `pairwise_probs()`, `preference_index()` | the same |
| `top_items()`, `node_labels()`, `node_rules()`, `rowbind()` | the same |
| `worth_map()`, `worth_bar()`, `compare()` | the same, as matplotlib axes |
| `plot(tree)`, `plot(mod)` | `plot_tree(tree)`, `plot_model(mod)` |
| `cbind(G, covar)` | `covar.assign(G=list(G))` |
| `set.seed(1); regret(tree)` | `regret(tree, seed=1)` |
| `data("nicabean")`, `data("cassava")`, `data("breadwheat")`, `data("kenyachoice")` | `datasets.nicabean()` and so on |

Plots use matplotlib with ColorBrewer palettes, RdBu for log-worths in
`worth_map`. Each plot function returns the matplotlib axes or figure, so
labels and titles change as in any matplotlib plot.

Random draws use NumPy, so bootstraps and permutations differ from R for
the same seed. Their summaries agree within sampling error.
