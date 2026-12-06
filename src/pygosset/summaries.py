"""Summaries of fitted models: reliability, regret, pairwise
probabilities, preference index, top items and node rules (gosset)."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from pyplackettluce import PLTree, PlackettLuce, PlackettLuceModel, Rankings, qvcalc_default

from .models import bayes_boot
from .rankings import pseudo_rank

__all__ = ["reliability", "regret", "pairwise_probs", "preference_index", "top_items",
           "node_labels", "node_rules", "rowbind"]


# ---------------------------------------------------------------------------
# reliability
# ---------------------------------------------------------------------------
def _reliability_model(x, ref):
    qv = x.qvcalc(ref=ref).qvframe
    items = list(qv.index)
    whichref = [k for k, it in enumerate(items) if it == ref or (isinstance(ref, int) and k == ref - 1)]
    est = qv["estimate"].to_numpy()
    worth = np.exp(est) / np.exp(est).sum()
    wr = worth[whichref[0]]
    rel = worth / (wr + worth)
    qse = qv["quasiSE"].to_numpy()
    rel_lower = np.exp(np.log(worth) - qse) / (wr + np.exp(np.log(worth) - qse))
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = est / qv["SE"].to_numpy()
    Z = np.where(qv["SE"].to_numpy() == 0, np.nan, Z)
    p = 2 * stats.norm.cdf(-np.abs(Z))
    out = pd.DataFrame({"item": items, "reliability": rel, "reliabilitySE": rel - rel_lower,
                        "worth": worth, "Zvalue": Z, "Pr(>|z|)": p})
    out.index = np.arange(1, len(out) + 1)
    return out


def reliability(x, y=None, ref=None):
    """Probability that each item outperforms a reference item
    (``reliability`` in gosset).

    Parameters
    ----------
    x : PlackettLuceModel, PLTree or array of worths
    y : array, optional
        Worth of the reference, for worths given directly.
    ref : str or int
        The reference item, typically the local check.

    Returns
    -------
    For a model, a data frame with item, reliability, reliabilitySE,
    worth, Zvalue and the p-value. For a tree, the same per terminal node.
    """
    if isinstance(x, PlackettLuceModel):
        return _reliability_model(x, ref)
    if isinstance(x, PLTree):
        parts = []
        for i in x.nodeids(terminal=True):
            r = _reliability_model(x.model(i), ref)
            r.insert(0, "node", i)
            parts.append(r)
        out = pd.concat(parts, ignore_index=True)
        out.index = np.arange(1, len(out) + 1)
        return out
    worth = pd.Series(x) if not isinstance(x, pd.Series) else x
    ref_worth = y if ref is None else worth[ref]
    return worth / (ref_worth + worth)


# ---------------------------------------------------------------------------
# regret
# ---------------------------------------------------------------------------
def _regret_frame(coeffs, node_weights, bootstrap, normalize, rng, **kwargs):
    coeffs = coeffs.copy()
    items = list(dict.fromkeys(coeffs["items"].tolist()))
    if bootstrap:
        rows = []
        for (node, item), g in coeffs.groupby(["node", "items"], sort=True):
            boots = bayes_boot(g["estimate"].to_numpy(), np.mean, rng=rng, **kwargs)
            rows.append((boots.mean(), node, item))
        coeffs = pd.DataFrame(rows, columns=["estimate", "node", "items"])
    coeffs["regret"] = coeffs.groupby("node")["estimate"].transform(lambda v: v.max() - v)
    if node_weights is None:
        coeffs["w"] = 1.0
    else:
        if not hasattr(node_weights, "keys"):
            raise ValueError("node.weights must be named by node and cover every node in object")
        nw = {str(k): float(v) for k, v in dict(node_weights).items()}
        nodes = [str(v) for v in coeffs["node"].unique()]
        if not all(n in nw for n in nodes):
            raise ValueError("node.weights must be named by node and cover every node in object")
        vals = np.array(list(nw.values()))
        if np.any(~np.isfinite(vals)) or np.any(vals < 0) or vals.sum() == 0:
            raise ValueError("node.weights must be finite, non-negative and not all zero")
        coeffs["w"] = [nw[str(v)] for v in coeffs["node"]]

    def wmean(x, w):
        return np.sum(w * x) / np.sum(w)

    def wse(x, w):
        n = len(x)
        if n < 2:
            return np.nan
        w = w / w.sum()
        m = np.sum(w * x)
        return np.sqrt(n / (n - 1) * np.sum(w ** 2 * (x - m) ** 2))

    out = []
    for it in items:
        d = coeffs[coeffs["items"] == it]
        r, w, e = d["regret"].to_numpy(), d["w"].to_numpy(), d["estimate"].to_numpy()
        out.append((it, wmean(e, w), r.max(), len(d) * wmean(r ** 2, w), wse(e, w),
                    wse(r ** 2, w)))
    res = pd.DataFrame(out, columns=["items", "worth", "worst_regret", "regret", "worthSE",
                                     "regretSE"])
    res = res.sort_values("regret", kind="stable")
    if normalize:
        for c in ("worth", "worst_regret", "regret"):
            res[c] = res[c] / res[c].sum()
    res.index = np.arange(1, len(res) + 1)
    return res


def _qv_worth(model):
    ip = model.itempar(log=False)
    qv = qvcalc_default(ip.vcov, estimates=ip.to_numpy()).qvframe
    qv["items"] = list(qv.index)
    return qv


def regret(object, values=None, items=None, group=None, node_weights=None, bootstrap=True,
           normalize=True, seed=None, **kwargs):
    """Expected regret of choosing each item across scenarios
    (``regret`` in gosset).

    Regret is the loss in worth against the best item of each scenario
    (node or model). Returns worth, worst regret, the squared regret summed
    over scenarios (weighted by ``node_weights``), and their standard
    errors, ordered by regret.

    Parameters
    ----------
    object : DataFrame, PLTree or list of PlackettLuceModel
        A data frame with the columns named by ``values``, ``items`` and
        ``group``; a tree, whose terminal nodes are the scenarios weighted
        by their number of observations; or a list of models weighted by
        their number of rankings.
    bootstrap : bool
        Bayesian bootstrap of the estimates (with the bounds of their
        confidence intervals). NumPy and R draw different samples.
    normalize : bool
        Rescale worth, worst regret and regret to sum to one.

    Notes
    -----
    In gosset 2.0.1 ``bootstrap=False`` with a tree stopped with an error.
    gosset (since #49) and this port return the point estimates.
    """
    rng = np.random.default_rng(seed)
    if isinstance(object, pd.DataFrame):
        c = object[[items, values, group]].copy()
        c.columns = ["items", "estimate", "node"]
        return _regret_frame(c, node_weights, bootstrap, normalize, rng, **kwargs)
    if isinstance(object, PLTree):
        nodes = object.nodeids(terminal=True)
        nobs = np.array([object.node(i).info["nobs"] for i in nodes], dtype=float)
        probs = nobs / nobs.sum()
        z = stats.norm.ppf(1 - object.control["alpha"] / 2)
        frames = []
        for i in nodes:
            qv = _qv_worth(object.model(i))
            if bootstrap:
                up, lo = qv.copy(), qv.copy()
                up["estimate"] = qv["estimate"] + z * qv["quasiSE"]
                lo["estimate"] = qv["estimate"] - z * qv["quasiSE"]
                qv = pd.concat([qv, up, lo])
            qv["node"] = i
            frames.append(qv)
        c = pd.concat(frames)[["items", "estimate", "node"]]
        return _regret_frame(c, dict(zip(nodes, probs)), bootstrap, normalize, rng, **kwargs)
    if isinstance(object, (list, tuple)):
        if not all(isinstance(m, PlackettLuceModel) for m in object):
            raise TypeError("Only objects of class 'PlackettLuce' are accepted for this method \n")
        z = stats.norm.ppf(0.975)
        frames = []
        for k, m in enumerate(object, start=1):
            r = pseudo_rank(m.rankings)
            m2 = PlackettLuce(r, weights=None if len(r) != len(m.weights) else m.weights,
                              npseudo=m.npseudo)
            qv = _qv_worth(m2)
            qv["quasiSE"] = qv["quasiSE"].fillna(qv["quasiSE"].min())
            if bootstrap:
                up, lo = qv.copy(), qv.copy()
                up["estimate"] = qv["estimate"] + z * qv["quasiSE"]
                lo["estimate"] = qv["estimate"] - z * qv["quasiSE"]
                qv = pd.concat([qv, up, lo])
            qv["node"] = k
            frames.append(qv)
        nobs = np.array([len(m.rankings) for m in object], dtype=float)
        c = pd.concat(frames)[["items", "estimate", "node"]]
        return _regret_frame(c, dict(zip(range(1, len(object) + 1), nobs / nobs.sum())),
                             bootstrap, normalize, rng, **kwargs)
    raise TypeError("unsupported object")


# ---------------------------------------------------------------------------
# pairwise probabilities and the preference index
# ---------------------------------------------------------------------------
def pairwise_probs(object, relative_probs=True):
    """Probability that the row item beats the column item
    (``pairwise_probs`` in gosset), from a named vector of worths.

    Probabilities are rounded to two decimals and, with
    ``relative_probs``, shown as differences from 0.5.
    """
    w = pd.Series(object)
    lv = list(w.index)[::-1]
    M = pd.DataFrame(np.nan, index=lv, columns=lv)
    for ci in lv:
        for rj in lv:
            if ci == rj:
                continue
            M.loc[rj, ci] = np.round(w[ci] / (w[ci] + w[rj]), 2)
    if relative_probs:
        M = M - 0.5
    return M.round(3).T


def preference_index(object):
    """Mean probability that each item is ranked first and last in the
    sets it appeared in (``preference_index`` in gosset).

    Returns item, n (sets), top and bottom (percent), net_winning
    (top - bottom) and worth, ordered by net winning.
    """
    R = object if isinstance(object, Rankings) else __import__("pyplackettluce").as_rankings(object)
    names = list(R.items)
    worth = PlackettLuce(R).coef(log=False, type="worth").to_numpy()
    worth = worth / worth.sum()
    widx = {n: k for k, n in enumerate(names)}

    def p_top(i, others):
        return worth[i] / (worth[i] + worth[others].sum())

    def p_bottom(i, others):
        if not others:
            return 1.0
        wi = worth[i]
        w = worth[others]

        @lru_cache(maxsize=None)
        def last(remaining):
            if not remaining:
                return 1.0
            denom = wi + sum(w[r] for r in remaining)
            return sum(w[sel] / denom * last(tuple(r for r in remaining if r != sel))
                       for sel in remaining)

        return last(tuple(range(len(others))))

    recs = []
    for row in R.matrix:
        present = [k for k in range(len(names)) if row[k] > 0]
        if len(present) < 2:
            continue
        for it in present:
            others = [k for k in present if k != it]
            recs.append((names[it], p_top(it, others), p_bottom(it, others)))
    if not recs:
        raise ValueError("object must contain at least one set with two or more ranked items")
    df = pd.DataFrame(recs, columns=["item", "P_top", "P_bottom"])
    agg = df.groupby("item", sort=False).agg(n=("item", "size"), P_top=("P_top", "mean"),
                                             P_bottom=("P_bottom", "mean")).reset_index()
    out = pd.DataFrame({"item": agg["item"], "n": agg["n"], "top": 100 * agg["P_top"],
                        "bottom": 100 * agg["P_bottom"]})
    out["net_winning"] = out["top"] - out["bottom"]
    out["worth"] = [worth[widx[i]] for i in out["item"]]
    out = out.sort_values("net_winning", ascending=False, kind="stable")
    out.index = np.arange(1, len(out) + 1)
    return out


# ---------------------------------------------------------------------------
# trees: top items, labels and rules
# ---------------------------------------------------------------------------
def _top(values, names, top):
    order = np.argsort(values, kind="stable")[::-1]
    return [names[k] for k in order[:top]]


def top_items(x, top=5):
    """The best items of each terminal node (``top_items`` in gosset)."""
    if isinstance(x, PLTree):
        cf = x.coef(log=False, drop=False)
        if len(x) > 1:
            return pd.DataFrame({f"Node{i}": _top(cf.loc[i].to_numpy(), list(cf.columns), top)
                                 for i in cf.index})
        return _top(cf.iloc[0].to_numpy(), list(cf.columns), top)
    cf = x.coef(log=False)
    return _top(cf.to_numpy(), list(cf.index), top)


def _format_num(v):
    """As as.character() of a double in R: up to 15 significant digits."""
    s = f"{v:.15g}"
    return s


def _raw_rules(tree):
    """Rules as partykit's .list.rules.party writes them."""
    out = {}

    def rec(nd, rule):
        if nd.terminal:
            out[nd.id] = " & ".join(rule)
            return
        sp = nd.split
        col = tree.data.columns[sp.varid]
        z = tree.data[col]
        for k, kid in enumerate(nd.kids, start=1):
            if isinstance(z.dtype, pd.CategoricalDtype):
                lv = [str(l) for l, v in sp.index.items() if v == k] if sp.index is not None else []
                r = f'{col} %in% c("' + '", "'.join(lv) + '")'
            else:
                b = _format_num(sp.breaks)
                r = f"{col} <= {b}" if k == 1 else f"{col} > {b}"
            rec(kid, rule + [r])

    rec(tree.root, [])
    return out


def node_rules(x):
    """Rule that defines each terminal node (``node_rules`` in gosset)."""
    raw = _raw_rules(x)
    rows = []
    for node in x.nodeids(terminal=True):
        rule = raw[node]
        rule = rule.replace("%in%", "@")
        rule = re.sub(r"[(]|[)]| c", "", rule)
        rule = rule.replace("  ", " ")
        rule = rule.replace('"NA",', "").replace(', "NA"', "")
        rule = rule.replace(",", "COMMA").replace(".", "DOT").replace("@", "EQUAL")
        rule = rule.replace("&", " AND ").replace("<=", " LOWEQUAL ").replace("=>", " HIGHEQUAL ")
        rule = rule.replace("<", " LOW ").replace(">", " HIGH ")
        rule = re.sub(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""", "", rule)
        rule = rule.replace("  ", " ")
        rule = rule.replace("LOWEQUAL", "<=").replace("HIGHEQUAL", "=>")
        rule = rule.replace("LOW", "<").replace("HIGH", ">")
        rule = rule.replace("EQUAL", "= ").replace("AND", "&").replace("COMMA", ",")
        rule = rule.replace("DOT", ".").replace(", NA", "").replace("NA,", "")
        rows.append((node, rule))
    out = pd.DataFrame(rows, columns=["node", "rules"])
    out.index = np.arange(1, len(out) + 1)
    return out


def node_labels(x):
    """Variables used in the splits of a tree (``node_labels`` in gosset)."""
    rules = "  ".join(_raw_rules(x).values())
    names = [x.response] + list(x.data.columns)
    return [v for v in names if v in rules]


def rowbind(x, y=None):
    """Bind data frames by rows, filling missing columns with NaN
    (``rowbind`` in gosset)."""
    frames = list(x) if y is None else [x, y]
    cols = []
    for f in frames:
        for c in f.columns:
            if c not in cols:
                cols.append(c)
    out = pd.concat(frames, ignore_index=True, sort=False)[cols]
    # keep the type of each column where a missing column adds NA, as R
    # keeps integer and logical columns with NA
    for c in cols:
        kinds = {f[c].dtype.kind for f in frames if c in f.columns}
        if kinds == {"b"}:
            out[c] = out[c].astype("boolean")
        elif kinds <= {"i", "u"} and kinds:
            out[c] = out[c].astype("Int64")
    out.index = np.arange(1, len(out) + 1)
    return out
