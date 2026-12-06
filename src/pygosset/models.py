"""Model assessment: anova, likelihood ratio, pseudo R-squared, Akaike
weights, cross-validation, permutation-based variable selection for
Bradley-Terry models and resampling (gosset)."""
from __future__ import annotations

import math
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from pyplackettluce import (GroupedRankings, PLTree, PlackettLuce, PlackettLuceModel, Rankings,
                            pltree)

from .kendall import kendallTau
from .rankings import PairComp, _rows_by_group

__all__ = ["anova", "likelihood_ratio", "pseudoR2", "akaike_weights", "crossvalidation",
           "btpermute", "BTModel", "resample", "bayes_boot", "deviance", "AIC"]


def _message(text):
    print(text, file=sys.stderr)


def _stars(p):
    if p is None or np.isnan(p):
        return ""
    for cut, s in ((0.001, "***"), (0.01, "**"), (0.05, "*"), (0.1, ".")):
        if p <= cut:
            return s
    return " "


# ---------------------------------------------------------------------------
# anova and likelihood ratio
# ---------------------------------------------------------------------------
def anova(object):
    """Analysis of deviance of a Plackett-Luce model against the null model
    (``anova.PlackettLuce`` in gosset)."""
    m = object
    LLs = [m.null_loglik, m.loglik]
    dfs = [m.df_null, m.df_residual]
    df_diff = -(dfs[1] - dfs[0])
    df_LL = -(LLs[1] - LLs[0])
    stat = -2 * df_LL
    p = stats.chi2.sf(stat, df_diff)
    return pd.DataFrame({"": ["NULL", "Model"], "logLik": LLs, "DF": dfs,
                         "Statistic": [np.nan, stat], "Pr(>Chisq)": [np.nan, p],
                         " ": ["", _stars(p)]}, index=[1, 2])


def _split_rankings(x, split):
    split = np.asarray(split)
    groups = list(dict.fromkeys(sorted(split.tolist(), key=str)))
    out = []
    for g in groups:
        sel = np.flatnonzero(split == g)
        out.append(x[sel])
    return out


def likelihood_ratio(x, split, **kwargs):
    """Likelihood ratio test of splitting rankings into groups
    (``likelihood_ratio`` in gosset).

    Fits one model to all rankings and one per group. The degrees of
    freedom are the extra parameters of the group models.
    """
    split = np.asarray(split, dtype=object)
    if len(split) != len(x) or pd.isna(pd.Series(split)).any():
        raise ValueError("split must have one non-missing value per ranking observation")
    if len(set(split.tolist())) < 2:
        raise ValueError("split must define at least two non-empty groups")
    all_ = PlackettLuce(x, **kwargs)
    LL_sum = 0.0
    rank_sum = 0
    for part in _split_rankings(x, split):
        m = PlackettLuce(part, **kwargs)
        LL_sum += m.loglik
        rank_sum += m.rank
    DF = rank_sum - all_.rank
    dev = -2 * (all_.loglik - LL_sum)
    if not np.isfinite(dev) or not np.isfinite(DF) or DF <= 0:
        raise ValueError("Likelihood-ratio comparison has invalid deviance or degrees of freedom")
    p = stats.chi2.sf(dev, DF)
    return pd.DataFrame({"deviance": [dev], "DF_delta": [DF], "Pr(>Chisq)": [p],
                         " ": [_stars(p)]}, index=[1])


# ---------------------------------------------------------------------------
# pseudo R-squared
# ---------------------------------------------------------------------------
def _getpseudoR2(LLNull, LL, n):
    g2 = (LLNull - LL) * -2
    maxlike = 1 - math.exp(-g2 / n)
    maxlike_max = 1 - math.exp(LLNull * 2 / n)
    return pd.DataFrame({"logLik": [LL], "logLikNull": [LLNull], "MaxLik": [maxlike],
                         "CraggUhler": [maxlike / maxlike_max],
                         "McFadden": [1 - LL / LLNull]}, index=[1])


def deviance(object, newdata=None, **kwargs):
    """Deviance, also on new data for trees and GLMs (gosset methods)."""
    if isinstance(object, PLTree):
        if newdata is None:
            return object.deviance()
        return object.AIC(newdata=newdata) - 2 * object.logLik().df
    if isinstance(object, _GLMWrapper):
        return object.deviance(newdata)
    return object.deviance()


def AIC(object, newdata=None, **kwargs):
    """AIC, also on new data for trees and GLMs (gosset methods)."""
    if isinstance(object, PLTree):
        return object.AIC(newdata=newdata)
    if isinstance(object, _GLMWrapper):
        return object.AIC(newdata)
    return object.AIC()


def pseudoR2(object, newdata=None):
    """Pseudo R-squared of a model (``pseudoR2`` in gosset).

    Returns logLik, logLikNull, MaxLik, CraggUhler and McFadden. With
    ``newdata`` both log-likelihoods are those of the new data: the fitted
    model and the null model (equal worths) evaluated on it.

    Notes
    -----
    gosset 2.0.1 took the null log-likelihood of a tree from the training
    data also when ``newdata`` was given, which mixed two samples. Both
    gosset (since #49) and this port use the null log-likelihood of
    ``newdata``.
    """
    if isinstance(object, PLTree):
        if newdata is None:
            n = len(object.data)
            LL = object.deviance() / -2
            LLNull = object.model(1).null_loglik
        else:
            n = len(newdata)
            LL = deviance(object, newdata=newdata) / -2
            LLNull = _null_loglik(object, newdata)
        return _getpseudoR2(LLNull, LL, n)
    if isinstance(object, _GLMWrapper):
        null = object.null()
        if newdata is None:
            LLNull = null.res.deviance / -2
            LL = object.res.deviance / -2
            n = object.nobs
        else:
            LLNull = null.deviance(newdata) / -2
            LL = object.deviance(newdata) / -2
            n = len(object.prepare(newdata))
        return _getpseudoR2(LLNull, LL, n)
    if isinstance(object, PlackettLuceModel):
        return _getpseudoR2(object.null_loglik, object.loglik, len(object.rankings))
    raise TypeError("unsupported model")


def _null_loglik(tree, newdata):
    """Log-likelihood of the rankings in ``newdata`` with equal worths."""
    from pyplackettluce import PlackettLuce
    from pyplackettluce.pltree import _parse_formula

    nd = newdata[0] if isinstance(newdata, (list, tuple)) else newdata
    lhs, _ = _parse_formula(tree.formula, nd)
    G = GroupedRankings.from_column(nd[lhs].reset_index(drop=True))
    # null.loglik does not depend on the fit; suppress the warning due to
    # fixing maxit, as gosset does
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(PlackettLuce(G, npseudo=0, maxit=0, na_action="omit").null_loglik)


def akaike_weights(object):
    """Akaike weights of a set of information criteria (``akaike_weights``)."""
    x = np.asarray(object, dtype=float)
    delta = x - np.nanmin(x)
    rel = np.exp(-0.5 * delta)
    return pd.DataFrame({"delta": delta, "relative_logLik": rel,
                         "akaike_weights": rel / np.nansum(rel)},
                        index=np.arange(1, len(x) + 1))


# ---------------------------------------------------------------------------
# generalised linear models for crossvalidation (gnm in R)
# ---------------------------------------------------------------------------
class _GLMWrapper:
    """A GLM fitted with statsmodels, standing in for gnm in R."""

    def __init__(self, formula, data, family=None, **kwargs):
        try:
            import statsmodels.api as sm
            import statsmodels.formula.api as smf
        except ImportError as e:  # pragma: no cover
            raise ImportError("crossvalidation of generalised linear models needs statsmodels; "
                              "install it with pip install statsmodels") from e
        self.formula = formula
        self.family = family if family is not None else sm.families.Gaussian()
        self.kwargs = kwargs
        self.res = smf.glm(formula, data=data, family=self.family, **kwargs).fit()
        self.nobs = int(self.res.nobs)

    def prepare(self, data):
        cols = re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", self.formula)
        cols = [c for c in cols if c in data.columns]
        return data.dropna(subset=cols)

    @property
    def df(self):
        """Number of parameters, as ``attr(logLik(model), "df")`` in R."""
        return int(self.res.df_model) + 1 + (1 if self._has_scale() else 0)

    def loglik(self, newdata=None):
        """Log-likelihood of the training data, or of ``newdata`` under the
        fitted model with its coefficients and dispersion held fixed."""
        if newdata is None:
            return float(self.res.llf)
        from patsy import dmatrices

        d = self.prepare(newdata)
        y = dmatrices(self.formula, d, return_type="dataframe")[0].to_numpy(float)
        y = y[:, 0] if y.shape[1] == 1 else y
        mu = np.asarray(self.res.predict(d), float)
        # dispersion as in R's logLik.glm: deviance / n of the training fit
        scale = self.res.deviance / self.nobs if self._has_scale() else 1.0
        return float(self.family.loglike(y, mu, scale=scale))

    def AIC(self, newdata=None):
        """AIC of the training fit, or -2 log-likelihood of ``newdata`` under
        the fitted model plus twice its number of parameters.

        gosset 2.0.1 refitted the model on the new data, because it
        misspelled ``constrain``. gosset (since #49) and this port evaluate
        the fitted model on the new data. For families with a dispersion
        parameter (gaussian, Gamma, inverse gaussian) this port keeps the
        dispersion of the training fit, a held-out predictive likelihood,
        while gosset estimates it from the residuals of the new data.
        """
        if newdata is None:
            return float(self.res.aic)
        return -2 * self.loglik(newdata) + 2 * self.df

    def deviance(self, newdata=None):
        """Deviance of the training fit, or -2 log-likelihood of ``newdata``
        under the fitted model (AIC minus twice the parameters, as gosset)."""
        if newdata is None:
            return float(self.res.deviance)
        return -2 * self.loglik(newdata)

    def _has_scale(self):
        name = type(self.family).__name__
        return name in ("Gaussian", "Gamma", "InverseGaussian")

    def null(self):
        lhs = self.formula.split("~")[0]
        return _GLMWrapper(f"{lhs}~ 1", self.res.model.data.frame, self.family, **self.kwargs)


# ---------------------------------------------------------------------------
# cross-validation
# ---------------------------------------------------------------------------
def _response(formula, data):
    lhs, rhs = [s.strip() for s in formula.split("~", 1)]
    terms = [t.strip() for t in rhs.split("+")]
    if "." in terms:
        terms = [c for c in data.columns if c != lhs]
    return lhs, [t for t in terms if t and t != "1"]


def crossvalidation(formula, data, k=10, folds=None, seed=None, **kwargs):
    """k-fold cross-validation of a model (``crossvalidation`` in gosset).

    The model follows the response: grouped rankings give a Plackett-Luce
    tree, paired comparisons a Bradley-Terry tree, anything else a
    generalised linear model (statsmodels, with ``family``).

    Parameters
    ----------
    formula : str
        As in R, for example ``"G ~ maxTN"``.
    data : DataFrame
    k : int
        Number of folds.
    folds : array or list, optional
        Fold of each row of ``data`` (1 to k), or a list of the training
        rows (0-based) of each fold.
    seed : int, optional
        Seed for random folds. The folds come from R's generator, so they
        equal those of R for the same seed.

    Returns
    -------
    dict with ``coeffs`` (the fold estimates averaged with weights by fold
    size; AIC, deviance and log-likelihoods are summed) and ``raw``
    (estimators per fold, folds, models and data).

    Notes
    -----
    Each observed ranking is paired with its own prediction for Kendall
    tau. Held-out AIC, deviance and pseudo R-squared evaluate the model
    fitted on the training folds on the test fold, with the null
    log-likelihood of the test fold. gosset 2.0.1 misaligned the rankings,
    refitted GLMs on the test fold and took the null log-likelihood of trees
    from the training data; gosset fixed all three in #49.
    """
    data = data.reset_index(drop=True)
    n_input = len(data)
    lhs, terms = _response(formula, data)
    cols = [lhs] + terms
    resp = data[lhs]
    first = resp.iloc[0] if len(resp) else None
    from pyplackettluce.rankings import _GroupRef

    grouped = isinstance(first, _GroupRef)
    paircomp = isinstance(first, PairComp)
    miss = np.array(data[terms].isna().any(axis=1).to_numpy(), dtype=bool)
    if grouped:
        miss |= GroupedRankings.from_column(resp).is_na()
    else:
        miss |= resp.isna().to_numpy()
    keep = np.flatnonzero(~miss)
    d = data.iloc[keep].reset_index(drop=True)
    n = len(d)
    if isinstance(folds, list) and folds and not np.isscalar(folds[0]):
        k = len(folds)
    if not isinstance(k, (int, np.integer)) or k < 2 or k > n:
        raise ValueError("k must be an integer between 2 and the number of complete observations")
    if folds is None:
        base = np.resize(np.arange(1, k + 1), n)
        if seed is not None:
            from ._rrng import RRNG
            folds = np.array(RRNG(seed).sample(list(base)))
        else:
            folds = np.random.default_rng().permutation(base)
        fold_list = None
    elif isinstance(folds, list) and folds and not np.isscalar(folds[0]):
        fold_list = []
        pos = {r: i for i, r in enumerate(keep)}
        for f in folds:
            f = np.asarray(f)
            if np.any((f < 0) | (f >= n_input)):
                raise ValueError("each element of folds must hold row positions of data")
            fold_list.append(np.array([pos[v] for v in f if v in pos]))
    else:
        folds = np.asarray(folds)
        if len(folds) != n_input or pd.isna(folds).any() or set(folds) != set(range(1, k + 1)):
            raise ValueError("folds must assign every row of data to one of the k folds, numbered "
                             "1 to k")
        folds = folds[keep]
        fold_list = None
    if fold_list is None:
        train = [d[folds != i] for i in range(1, k + 1)]
        test = [d[folds == i] for i in range(1, k + 1)]
    else:
        train = [d.iloc[f] for f in fold_list]
        test = [d.drop(index=d.index[f]) for f in fold_list]
    if any(len(t) == 0 for t in train) or any(len(t) == 0 for t in test):
        raise ValueError("All cross-validation training and test folds must be non-empty")
    if grouped:
        model = "pltree"
        _message("Using Plackett-Luce model\n")
    elif paircomp:
        model = "bttree"
        _message("Using Bradley-Terry model\n")
    else:
        model = "gnm"

    def fit(X):
        if model == "gnm":
            return _GLMWrapper(formula, X, **kwargs)
        if model == "bttree":
            X = X.copy()
            X[lhs] = list(_paircomp_groups(X[lhs]))
            return pltree(formula, X, npseudo=0, **kwargs)
        return pltree(formula, X, **kwargs)

    mods = []
    for i, X in enumerate(train):
        try:
            mods.append(fit(X.reset_index(drop=True)))
        except Exception as e:
            raise RuntimeError(f"Model fitting failed in fold(s): {i + 1}") from e
    rows = []
    for m, Y in zip(mods, test):
        Y = Y.reset_index(drop=True)
        if model == "bttree":
            Y = Y.copy()
            Y[lhs] = list(_paircomp_groups(Y[lhs]))
        p = pseudoR2(m, newdata=Y)
        rows.append([AIC(m, newdata=Y), deviance(m, newdata=Y)] + list(p.iloc[0]))
    est = pd.DataFrame(rows, columns=["AIC", "deviance", "logLik", "logLikNull", "MaxLik",
                                      "CraggUhler", "McFadden"])
    if model == "pltree":
        KT = []
        for m, Y in zip(mods, test):
            Y = Y.reset_index(drop=True)
            G = GroupedRankings.from_column(Y[lhs])
            obs = _rows_by_group(G)
            pred = m.predict(newdata=Y).to_numpy()
            # one prediction per ranking of each group
            per_group = np.bincount(G.index - 1, minlength=G.n_groups)
            pred_rows = np.repeat(pred, per_group, axis=0)
            try:
                KT.append(kendallTau(obs, pred_rows)["kendallTau"].iloc[0])
            except Exception:
                KT.append(np.nan)
        est["kendallTau"] = KT
    N = len(d)
    foldsize = np.array([len(t) for t in test])
    wfold = np.sqrt(foldsize / N)
    wfold = wfold / wfold.sum()
    means = {c: float(np.nansum(est[c].to_numpy() * wfold)) for c in est.columns}
    for c in ("AIC", "deviance", "logLik", "logLikNull"):
        means[c] = float(est[c].sum())
    means = pd.DataFrame(means, index=[1])
    est.index = np.arange(1, len(est) + 1)
    return {"coeffs": means,
            "raw": {"call": formula, "estimators": est, "k": k,
                    "folds": folds if fold_list is None else fold_list, "models": mods,
                    "data": d}}


def _paircomp_groups(col):
    """Grouped rankings from a column of PairComp rows (one subject each)."""
    vals = list(col)
    labels = vals[0].labels
    mat = np.vstack([v.values for v in vals])
    pc = PairComp(mat, labels)
    return pc._as_grouped_rankings()


# ---------------------------------------------------------------------------
# Bradley-Terry models with covariates (BradleyTerry2::BTm) and btpermute
# ---------------------------------------------------------------------------
class BTModel:
    """A Bradley-Terry logistic model fitted by iteratively reweighted
    least squares, as ``BradleyTerry2::BTm`` with binomial outcomes."""

    def __init__(self, X, win1, win2, names):
        self.names = names
        y = np.asarray(win1, float)
        m = np.asarray(win1, float) + np.asarray(win2, float)
        keep = m > 0
        X, y, m = X[keep], y[keep], m[keep]
        # drop aliased columns, as R reports them as NA
        Q, Rm, piv = _qr_pivot(X)
        tol = 1e-7 * abs(Rm[0, 0]) if Rm.size else 0
        rank = int(np.sum(np.abs(np.diag(Rm)) > tol))
        cols = np.sort(piv[:rank])
        Xr = X[:, cols]
        beta = np.zeros(Xr.shape[1])
        for _ in range(100):
            eta = Xr @ beta
            p = 1 / (1 + np.exp(-eta))
            W = m * p * (1 - p)
            z = eta + (y - m * p) / np.where(W > 0, W, 1)
            new = np.linalg.lstsq(Xr * np.sqrt(W)[:, None], z * np.sqrt(W), rcond=None)[0]
            if np.max(np.abs(new - beta)) < 1e-10:
                beta = new
                break
            beta = new
        eta = Xr @ beta
        p = 1 / (1 + np.exp(-eta))
        coef = np.full(X.shape[1], np.nan)
        coef[cols] = beta
        self.coefficients = pd.Series(coef, index=names)
        with np.errstate(divide="ignore", invalid="ignore"):
            ll_sat = stats.binom.logpmf(y, m, np.where(m > 0, y / m, 0))
            ll = stats.binom.logpmf(y, m, p)
        self.deviance = float(2 * np.sum(ll_sat - ll))
        self.null_deviance = float(2 * np.sum(ll_sat - stats.binom.logpmf(y, m, 0.5)))
        self.rank = rank
        self.df_residual = int(len(y) - rank)
        self.df_null = int(len(y))
        self.aic = float(-2 * np.sum(ll) + 2 * rank)
        self.loglik = float(np.sum(ll))

    def __repr__(self):
        return (f"Bradley-Terry model\n\nCoefficients:\n{self.coefficients.dropna().to_string()}\n\n"
                f"Residual deviance: {self.deviance:.4f} on {self.df_residual} df\nAIC: {self.aic:.4f}")


def _qr_pivot(X):
    from scipy.linalg import qr

    if X.shape[1] == 0:
        return None, np.zeros((0, 0)), np.array([], dtype=int)
    Q, R, piv = qr(X, mode="economic", pivoting=True)
    return Q, R, piv


def _expand(series, name):
    """Model matrix columns of one predictor: numeric as is, factor and
    logical as treatment dummies."""
    s = series
    if s.dtype == bool:
        return pd.DataFrame({f"{name}TRUE": s.astype(float).to_numpy()})
    if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or \
            pd.api.types.is_string_dtype(s.dtype):
        cat = s if isinstance(s.dtype, pd.CategoricalDtype) else pd.Categorical(s)
        cat = pd.Categorical(cat)
        levels = list(cat.categories)
        return pd.DataFrame({f"{name}{l}": (np.asarray(cat) == l).astype(float)
                             for l in levels[1:]})
    return pd.DataFrame({name: s.astype(float).to_numpy()})


def _bt_design(contests, predictors, variables, items, ref):
    """Design matrix for abilities lambda_i + sum_v gamma_iv x_v(obs)."""
    i1 = contests["Item1"].astype(str).to_numpy()
    i2 = contests["Item2"].astype(str).to_numpy()
    obs = contests["ObsID"].to_numpy().astype(int) - 1
    K = len(items)
    D = np.zeros((len(contests), K))
    pos = {it: k for k, it in enumerate(items)}
    for r, (a, b) in enumerate(zip(i1, i2)):
        D[r, pos[a]] += 1
        D[r, pos[b]] -= 1
    cols = [D[:, k] for k in range(K) if items[k] != ref]
    names = [f"..{items[k]}" for k in range(K) if items[k] != ref]
    for v in variables:
        X = _expand(predictors[v], v)
        for c in X.columns:
            x = X[c].to_numpy()[obs]
            for k in range(K):
                cols.append(x * D[:, k])
                names.append(f"{c}[ObsID]:items[..]{items[k]}")
    return np.column_stack(cols) if cols else np.zeros((len(contests), 0)), names


def _bt_fit(contests, predictors, variables, items, ref):
    X, names = _bt_design(contests, predictors, variables, items, ref)
    rows = np.ones(len(contests), dtype=bool)
    if variables:
        obs = contests["ObsID"].to_numpy().astype(int) - 1
        na = predictors[variables].isna().any(axis=1).to_numpy()
        rows = ~na[obs]
    return BTModel(X[rows], contests["Win1"].to_numpy()[rows], contests["Win2"].to_numpy()[rows],
                   names)


def btpermute(contests, predictors, n_iterations=15, seed=None):
    """Forward selection of covariates for a Bradley-Terry model, with
    permuted variables as the stopping rule (``btpermute`` in gosset).

    At each step every remaining real variable and its permuted copy is
    added to the model; a variable enters when it reduces the deviance
    most in the majority of permutations, and selection stops when a
    permuted variable wins.

    Parameters
    ----------
    contests : DataFrame
        Five columns: id of the observation (row of ``predictors``),
        player1, player2, win1 and win2. Players must be categoricals with
        the same categories.
    predictors : DataFrame
        One row per observation.

    Notes
    -----
    gosset 2.0.1 took the items from the first player only and indexed
    them by code, which dropped contests and items that never play first.
    gosset (since #49) and this port index items by the factor levels.
    n_iterations : int
        Permutations per step.
    seed : int, optional
        The seeds of the iterations and the permutations come from R's
        generator, so they equal those of R for the same seed, and so does
        the selection.
    """
    if contests.shape[1] != 5:
        raise ValueError("'contests' should be a data.frame with 5 columns with these variables:\n"
                         "        c('id','player1','player2','win1','win2')\n")
    contests = contests.copy()
    contests.columns = ["ObsID", "Item1", "Item2", "Win1", "Win2"]
    for c in ("Item1", "Item2"):
        if not isinstance(contests[c].dtype, pd.CategoricalDtype):
            raise ValueError("'player1' and 'player2' should be factors with the same levels\n")
    if list(contests["Item1"].cat.categories) != list(contests["Item2"].cat.categories):
        raise ValueError("'player1' and 'player2' should be factors with the same levels\n")
    items = [str(c) for c in contests["Item1"].cat.categories]
    ref = items[0]
    from ._rrng import RRNG
    if seed is None:
        seed = np.random.default_rng().uniform(1, 99999)
    # set.seed(seed); seeds = as.integer(runif(n.iterations, 1, 99999))
    g = RRNG(int(seed))
    seeds = (1 + 99998 * g.runif(n_iterations)).astype(int)
    predictors = predictors.reset_index(drop=True)
    nvar = predictors.shape[1]
    orig = list(predictors.columns)
    V = [f"Var{k + 1}" for k in range(nvar)]
    PV = [f"PV{k + 1}" for k in range(nvar)]
    dat = predictors.copy()
    dat.columns = V
    covariates = []
    deviances = []
    for l in range(nvar):
        remaining = [v for v in V if v not in covariates]
        devl = {}
        for v in remaining:
            devl[v] = _bt_fit(contests, dat, [v] + covariates, items, ref).deviance
        deviances.append(dict(devl))
        _message(f"Selecting variable #{l + 1}...\n")
        winners = []
        for j in range(n_iterations):
            # set.seed(seeds[j]); sample(rownames(predictors))
            order = np.array(RRNG(int(seeds[j])).sample_int(len(dat)), dtype=int) - 1
            perm = dat.iloc[order].reset_index(drop=True)
            perm.columns = PV
            datp = pd.concat([dat, perm], axis=1)
            devs = dict(devl)
            for v in remaining:
                pv = "PV" + v[3:]
                devs[pv] = _bt_fit(contests, datp, [pv] + covariates, items, ref).deviance
            winners.append(min(devs, key=devs.get))
        counts = pd.Series(winners).value_counts()
        best = sorted(counts.index[counts == counts.max()])[0]
        if best.startswith("PV"):
            break
        covariates.append(best)
        if len(covariates) == nvar:
            break
    selected = [orig[V.index(c)] for c in covariates]
    if selected:
        _message("Selected " + ", ".join(selected) + "\n")
        formula = " + ".join(f"~.. + {s}[ObsID] * items[..]" for s in selected)
    else:
        # a permuted variable came first: the model without covariates
        _message("No variable selected, a permuted variable came first\n")
        formula = "~.."
    final = _bt_fit(contests, predictors, selected, items, ref)
    return {"model": final, "formula": formula, "selected": selected, "seeds": list(seeds),
            "deviances": deviances}


# ---------------------------------------------------------------------------
# resampling
# ---------------------------------------------------------------------------
def bayes_boot(data, statistic=np.mean, n1=1000, n2=1000, seed=None, rng=None):
    """Bayesian bootstrap (``bayes_boot`` in gosset): ``n1`` draws of the
    statistic on resamples of size ``n2`` with Dirichlet weights."""
    rng = np.random.default_rng(seed) if rng is None else rng
    data = np.asarray(data, dtype=float)
    w = rng.exponential(1, size=(n1, len(data)))
    w = w / w.sum(axis=1, keepdims=True)
    return np.array([statistic(rng.choice(data, size=n2, replace=True, p=wi)) for wi in w])


def resample(object, k=5, bootstrap=False, seed=None, **kwargs):
    """Item estimates from models refitted on k subsets of the rankings
    (``resample`` in gosset). With ``bootstrap``, Bayesian bootstrap of
    the estimates of each item. With ``seed``, the folds come from R's
    generator and equal those of R; the Bayesian bootstrap draws from NumPy
    and differs from R."""
    rng = np.random.default_rng(seed)
    R = object.rankings
    n = len(R)
    base = np.resize(np.arange(1, k + 1), n)
    if seed is not None:
        from ._rrng import RRNG
        folds = np.array(RRNG(seed).sample(list(base)))
    else:
        folds = rng.permutation(base)
    rows = []
    for i in range(1, k + 1):
        m = PlackettLuce(R[np.flatnonzero(folds != i)])
        cf = m.coef(**{a: kwargs[a] for a in ("ref", "log", "type") if a in kwargs})
        rows.extend(zip(cf.index, cf.to_numpy()))
    e = pd.DataFrame(rows, columns=["item", "estimate"])
    if bootstrap:
        parts = []
        for it, g in e.groupby("item", sort=True):
            z = bayes_boot(g["estimate"].to_numpy(), rng=rng)
            parts.append(pd.DataFrame({"item": it, "estimate": z}))
        e = pd.concat(parts)
    e.index = np.arange(1, len(e) + 1)
    return e[["item", "estimate"]]
