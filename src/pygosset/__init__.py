"""pygosset: tools for data analysis in experimental agriculture.

A Python port of the R package gosset by Kauê de Sousa, Jacob van Etten,
David Brown, Jonathan Steinke and Joost van Heerwaarden, with
contributions by Sam Dumble.
"""
from .rankings import (PairComp, pseudo_rank, rank_numeric, rank_tricot, rank_tricot2,
                       set_binomialfreq, set_paircomp)
from .kendall import kendallTau, kendallTau_bootstrap, kendallTau_permute, kendallW
from .models import (AIC, BTModel, akaike_weights, anova, bayes_boot, btpermute,
                     crossvalidation, deviance, likelihood_ratio, pseudoR2, resample)
from .summaries import (node_labels, node_rules, pairwise_probs, preference_index, regret,
                        reliability, rowbind, top_items)
from .plots import (build_tree_branches, build_tree_nodes, compare, plot_model, plot_tree,
                    worth_bar, worth_map)
from . import datasets

__version__ = "2.0.1.0"
