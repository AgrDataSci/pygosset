"""Kendall's tau and W between rankings (gosset ``kendallTau``,
``kendallTau_bootstrap``, ``kendallTau_permute`` and ``kendallW``)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from pyplackettluce import GroupedRankings, Rankings

from .rankings import PairComp, _rank_decimal, _rows_by_group

__all__ = ["kendallTau", "kendallTau_bootstrap", "kendallTau_permute", "kendallW"]


def _null_var(n):
    n = np.asarray(n, dtype=float)
    return 2 * (2 * n + 5) / (9 * n * (n - 1))


def _pvalue(z, alternative="two.sided"):
    if alternative == "two.sided":
        return 2 * stats.norm.cdf(-abs(z))
    if alternative == "greater":
        return stats.norm.sf(z)
    if alternative == "less":
        return stats.norm.cdf(z)
    raise ValueError("alternative must be 'two.sided', 'greater' or 'less'")


def _is_decimal(x):
    x = np.asarray(x, dtype=float)
    return np.any(x % 1 != 0)


def _as_matrix(x):
    if isinstance(x, GroupedRankings):
        return _rows_by_group(x)
    if isinstance(x, Rankings):
        return x.matrix.astype(float)
    if isinstance(x, PairComp):
        return _rows_by_group(x._as_grouped_rankings())
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float)
    return np.asarray(x, dtype=float)


def _tau_one(x, y, null_rm=True, alternative="two.sided"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~np.isnan(x) & ~np.isnan(y)
    if null_rm:
        keep &= (x != 0) & (y != 0)
    x, y = x[keep], y[keep]
    if _is_decimal(x):
        x = _rank_decimal(x)
    if _is_decimal(y):
        y = _rank_decimal(y)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        tau = np.nan
    else:
        tau = stats.kendalltau(x, y, variant="b").statistic
    n = len(x)
    N = n * (n - 1) / 2
    neff = 0.5 + np.sqrt(0.25 + 2 * N)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = tau / np.sqrt(_null_var(neff))
    p = _pvalue(z, alternative)
    return tau, neff, z, p


def _frame(vals):
    return pd.DataFrame([vals], columns=["kendallTau", "N_effective", "Zvalue", "Pr(>|z|)"],
                        index=[1])


def kendallTau(x, y, null_rm=True, average=True, na_omit=False, alternative="two.sided"):
    """Kendall's tau between two sets of rankings (``kendallTau`` in gosset).

    With vectors, the tau-b of the two rankings. With matrices, rankings
    or grouped rankings, the tau of each row, and by default their mean
    weighted by the number of pairs each row compares. Decimal values are
    first turned into ranks, the highest value first.

    Returns a data frame with kendallTau, N_effective (the number of items
    that gives the same number of pairs), Zvalue and the p-value.
    """
    X = _as_matrix(x)
    Y = _as_matrix(y)
    if X.ndim == 1:
        return _frame(_tau_one(X, Y, null_rm, alternative))
    rows = [_tau_one(a, b, null_rm, alternative) for a, b in zip(X, Y)]
    kt = pd.DataFrame(rows, columns=["kendallTau", "N_effective", "Zvalue", "Pr(>|z|)"])
    if not average:
        kt.index = np.arange(1, len(kt) + 1)
        return kt
    if na_omit:
        kt = kt[kt["kendallTau"].notna()]
    tau = kt["kendallTau"].to_numpy()
    n_items = kt["N_effective"].to_numpy()
    N = n_items * (n_items - 1) / 2
    ok_tau = ~np.isnan(tau)
    tau_average = np.nansum(tau * N) / N[ok_tau].sum()
    ok = ok_tau & (n_items >= 2)
    neff = 0.5 + np.sqrt(0.25 + 2 * N[ok].sum())
    w = N[ok] / N[ok].sum()
    var = np.sum(w ** 2 * _null_var(n_items[ok]))
    z = tau_average / np.sqrt(var)
    return _frame((tau_average, neff, z, _pvalue(z, alternative)))


def kendallTau_bootstrap(x, y, nboot=100, seed=None, **kwargs):
    """Bootstrap of the weighted mean Kendall's tau, resampling rankers
    (``kendallTau_bootstrap`` in gosset). Returns ``nboot`` values.

    With ``seed``, the resamples come from R's generator, so they equal
    those of R for the same seed. Without it they come from NumPy.
    """
    kt = kendallTau(x, y, average=False, **kwargs)
    tau = kt["kendallTau"].to_numpy()
    n_items = kt["N_effective"].to_numpy()
    ok = ~np.isnan(tau) & ~np.isnan(n_items) & (n_items >= 2)
    tau = tau[ok]
    N = n_items[ok] * (n_items[ok] - 1) / 2
    m = len(tau)
    if m < 2:
        raise ValueError("kendallTau_bootstrap() needs at least two rankings with two or more "
                         "items each")
    if seed is not None:
        from ._rrng import RRNG
        g = RRNG(seed)
        draw = lambda: np.array(g.sample_int(m, m, replace=True)) - 1  # noqa: E731
    else:
        rng = np.random.default_rng()
        draw = lambda: rng.integers(0, m, m)  # noqa: E731
    out = np.empty(nboot)
    for b in range(nboot):
        i = draw()
        out[b] = np.sum(tau[i] * N[i]) / np.sum(N[i])
    return out


def kendallTau_permute(x, y, split, n_permutations=500, seed=None):
    """Permutation test of differences in Kendall's tau between groups
    (``kendallTau_permute`` in gosset).

    Returns, for each pair of groups, the observed absolute difference in
    tau and the share of permutations with a difference at least as large.
    ``seed`` gives the permutations of ``set.seed(seed)`` before the call
    in R, which has no seed argument. Without it they come from NumPy.

    Notes
    -----
    Kendall's tau takes discrete values, so permuted differences often
    equal the observed one exactly. They count towards the p-value
    (``>=``) up to a tolerance of 1e-12. gosset compares the floating
    point values directly, so ties that round below the observed value
    drop out and its p-values can be slightly smaller.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    split = np.asarray(split)
    if len(x) != len(y) or len(x) != len(split):
        raise ValueError("x, y, and split must have the same length.")
    groups = list(dict.fromkeys(split.tolist()))
    if len(groups) < 2:
        raise ValueError("The 'split' vector must divide data into at least two groups.")

    def tau(sel):
        return kendallTau(x[sel], y[sel])["kendallTau"].iloc[0]

    taus = {g: tau(split == g) for g in groups}
    if seed is not None:
        from ._rrng import RRNG
        g = RRNG(seed)
        perms = [np.array(g.sample(list(split))) for _ in range(n_permutations)]
    else:
        rng = np.random.default_rng()
        perms = [rng.permutation(split) for _ in range(n_permutations)]
    rows = []
    for g1, g2 in combinations(groups, 2):
        obs = abs(taus[g1] - taus[g2])
        diffs = np.array([abs(tau(p == g1) - tau(p == g2)) for p in perms])
        rows.append((g1, g2, obs, float(np.mean(diffs >= obs - 1e-12))))
    out = pd.DataFrame(rows, columns=["group1", "group2", "observed_diff", "p_value"])
    out.index = np.arange(1, len(out) + 1)
    return out


def _kendall_w(ratings):
    n, m = ratings.shape
    ranks = np.column_stack([stats.rankdata(ratings[:, k]) for k in range(m)])
    S = np.sum((ranks.sum(axis=1) - m * (n + 1) / 2) ** 2)
    ties = 0
    for k in range(m):
        _, t = np.unique(ratings[:, k], return_counts=True)
        ties += np.sum(t ** 3 - t)
    denom = m ** 2 * (n ** 3 - n) - m * ties
    if denom <= 0:
        return np.nan
    return 12 * S / denom


def kendallW(x, y=None, newdata=None):
    """Kendall's W between predicted and observed ranks (``kendallW``).

    For each row, items with an observed rank of 0 are dropped, and W is
    computed with the tie correction. Returns the mean over rows. With a
    Plackett-Luce tree, compares its predicted ranks with the observed
    rankings.
    """
    from pyplackettluce import PLTree

    if isinstance(x, PLTree):
        obs = _rows_by_group(x.G)
        pred = x.predict(newdata=newdata, type="rank").to_numpy(float)
        return kendallW(pred, obs)
    pred = np.atleast_2d(np.asarray(x, dtype=float))
    obs = np.atleast_2d(np.asarray(y, dtype=float))
    if pred.shape != obs.shape:
        raise ValueError("x and y must have the same dimensions")
    kw = []
    for p, o in zip(pred, obs):
        keep = ~np.isnan(p) & ~np.isnan(o) & (o != 0)
        if keep.sum() < 2:
            kw.append(np.nan)
            continue
        kw.append(_kendall_w(np.column_stack([p[keep], o[keep]])))
    kw = np.array(kw)
    if np.all(np.isnan(kw)):
        return np.nan
    return float(np.nanmean(kw))
