"""Plots of fitted models (gosset ``worth_map``, ``worth_bar``,
``compare`` and the ``plot`` methods), drawn with matplotlib.

The R package draws with ggplot2. These functions return matplotlib
figures with the same content. Diverging colours use the ColorBrewer
palette RdBu.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pyplackettluce import PLTree, PlackettLuceModel, qvcalc_default

__all__ = ["worth_map", "worth_bar", "compare", "plot_tree", "plot_model", "build_tree_nodes",
           "build_tree_branches"]


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _combine_coeffs(models, na_replace=True, rescale=True, ref=None):
    if ref is not None:
        rescale = False
    cfs = [m.coef(ref=ref) for m in models]
    items = []
    for c in cfs:
        for i in c.index:
            if i not in items:
                items.append(i)
    r = pd.DataFrame(np.nan, index=items, columns=range(len(cfs)))
    for k, c in enumerate(cfs):
        r.loc[c.index, k] = c.to_numpy()
    if na_replace:
        r = r.fillna(0)
    if rescale:
        r = (r - r.mean()) / r.std(ddof=1)
    return r


def worth_map(object, labels=None, labels_order=None, items_order=None, palette="RdBu", ax=None,
              **kwargs):
    """Heatmap of log-worths of several models or of the nodes of a tree
    (``worth_map`` in gosset). Values are standardised per model unless
    ``ref`` is given."""
    plt = _plt()
    if isinstance(object, PLTree):
        ids = object.nodeids(terminal=True)
        models = [object.model(i) for i in ids]
        labels = [f"Node {i}" for i in ids]
    else:
        models = list(object)
    lvls = labels if labels_order is None else labels_order
    wp = _combine_coeffs(models, **kwargs)
    wp.columns = labels
    if items_order is None:
        order = list(wp.index[np.argsort(np.exp(wp[lvls[0]].to_numpy()), kind="stable")])
    else:
        order = list(items_order)
    mat = wp.loc[order, list(lvls)[::-1]].T.to_numpy()
    lim = np.nanmax(np.abs(mat))
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.6 * len(order) + 2, 0.45 * len(lvls) + 1.5))
    im = ax.imshow(mat, cmap=palette, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=40, ha="right")
    ax.set_yticks(range(len(lvls)))
    ax.set_yticklabels(list(lvls)[::-1])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.figure.colorbar(im, ax=ax)
    return ax


def worth_bar(object, ax=None):
    """Bar chart of the worth of each item (``worth_bar`` in gosset)."""
    plt = _plt()
    w = object.coef(log=False, type="worth").sort_values()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 0.35 * len(w) + 1))
    colors = plt.get_cmap("YlGnBu")(np.linspace(0.3, 0.9, len(w)))
    ax.barh(w.index, w.to_numpy(), color=colors, edgecolor="white")
    maxv = 0.05 * np.round((w.max() + 0.02) / 0.05)
    ax.set_xlim(0, max(maxv, w.max()))
    return ax


def compare(x, y, labels=None, ax=None):
    """Bland-Altman plot of the agreement of two sets of estimates
    (``compare`` in gosset). With two Plackett-Luce models, compares their
    log-worths."""
    plt = _plt()
    if isinstance(x, PlackettLuceModel):
        X = np.log(x.coef(log=False, type="worth"))
        Y = np.log(y.coef(log=False, type="worth"))
        labels = list(X.index)
        x, y = X.to_numpy(), Y.to_numpy()
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if labels is None:
        labels = [chr(65 + k) for k in range(len(x))]
    diff = x - y
    aver = (x + y) / 2
    d, s = diff.mean(), diff.std(ddof=1)
    if ax is None:
        fig, ax = plt.subplots()
    ax.axhline(d - 2 * s, ls="--", color="0.3")
    ax.axhline(d + 2 * s, ls="--", color="0.3")
    ax.axhline(d, color="#b2182b")
    ax.scatter(aver, diff, color="black")
    for a, b, l in zip(aver, diff, labels):
        ax.annotate(l, (a, b), textcoords="offset points", xytext=(3, 3), fontsize=8)
    ax.set_xlabel("Average")
    ax.set_ylabel("Difference (x - y)")
    return ax


def build_tree_nodes(models, log=True, ref=None, ci_level=0.95, node_ids=None, n_obs=None,
                     levels=None, axes=None):
    """Panels of item estimates with quasi-SE intervals, one per model."""
    plt = _plt()
    if not log:
        ref = None
    node_ids = node_ids or list(range(1, len(models) + 1))
    z = stats.norm.ppf(1 - (1 - ci_level) / 2)
    frames = []
    for m in models:
        ip = m.itempar(log=log, ref=ref)
        qv = qvcalc_default(ip.vcov, estimates=ip.to_numpy()).qvframe
        qv["bmax"] = qv["estimate"] + z * qv["quasiSE"]
        qv["bmin"] = qv["estimate"] - z * qv["quasiSE"]
        if not log:
            qv["bmin"] = qv["bmin"].clip(lower=0)
            qv["bmax"] = qv["bmax"].clip(upper=1)
        frames.append(qv)
    items = list(frames[0].index)
    levels = levels or sorted(items)[::-1]
    if axes is None:
        fig, axes = plt.subplots(1, len(models), sharey=True,
                                 figsize=(3 * len(models) + 1, 0.35 * len(items) + 1.5))
    axes = np.atleast_1d(axes)
    for a, qv, i, n in zip(axes, frames, node_ids, n_obs or [None] * len(models)):
        y = [levels.index(it) for it in qv.index]
        a.axvline(1 / len(items) if not log else 0, color="#E5E7E9", lw=2)
        a.errorbar(qv["estimate"], y, xerr=[qv["estimate"] - qv["bmin"],
                                            qv["bmax"] - qv["estimate"]],
                   fmt="o", color="black", ms=4, capsize=2)
        a.set_yticks(range(len(levels)))
        a.set_yticklabels(levels)
        a.set_title(f"Node {i} (n={n})" if n is not None else "")
    return axes


def build_tree_branches(tree, ax=None):
    """Tree structure with the splitting variables, p-values and split
    labels (``build_tree_branches`` in gosset). Returns the axes and the
    node and edge tables."""
    plt = _plt()
    term = tree.nodeids(terminal=True)
    nodes, edges = [], []
    counter = [0]

    def walk(nd, level):
        if nd.terminal:
            counter[0] += 1
            nodes.append(dict(id=nd.id, level=level, terminal=True,
                              x=(counter[0] - 0.5) / len(term), splitvar=None, p=None))
            return
        labels = tree._split_labels(nd)
        for kid, lab in zip(nd.kids, labels):
            edges.append(dict(frm=nd.id, to=kid.id, label=lab.split(" ", 1)[1]))
            walk(kid, level + 1)
        xs = [n["x"] for n in nodes if n["id"] in [k.id for k in nd.kids]]
        nodes.append(dict(id=nd.id, level=level, terminal=False, x=float(np.mean(xs)),
                          splitvar=tree.data.columns[nd.split.varid], p=nd.info["p_value"]))

    walk(tree.root, 0)
    nodes = pd.DataFrame(nodes)
    edges = pd.DataFrame(edges)
    depth = nodes.loc[~nodes.terminal, "level"].max() + 1
    nodes["y"] = np.where(nodes.terminal, 0, 1 - nodes.level / depth)
    pos = nodes.set_index("id")
    if ax is None:
        fig, ax = plt.subplots(figsize=(3 * len(term) + 1, 3))
    for _, e in edges.iterrows():
        x0, y0 = pos.loc[e.frm, "x"], pos.loc[e.frm, "y"]
        x1, y1 = pos.loc[e.to, "x"], pos.loc[e.to, "y"]
        ax.plot([x0, x1], [y0, y1], color="0.3")
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, e.label, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.5"))
    for _, nd in nodes[~nodes.terminal].iterrows():
        ax.text(nd.x, nd.y, f"{nd.splitvar}\np = {nd.p:.1e}\n{nd.id}", ha="center", va="center",
                fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.3"))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.15)
    ax.axis("off")
    return ax, nodes, edges


def plot_tree(tree, log=True, ref=None, **kwargs):
    """Tree with the estimates of each terminal node (``plot.pltree`` in
    gosset)."""
    plt = _plt()
    ids = tree.nodeids(terminal=True)
    if len(ids) == 1:
        return plot_model(tree.model(ids[0]), log=log, ref=ref, **kwargs)
    n_items = len(tree.G.items)
    fig = plt.figure(figsize=(3.2 * len(ids) + 1, 0.35 * n_items + 5))
    gs = fig.add_gridspec(2, len(ids), height_ratios=[1, 1.6])
    build_tree_branches(tree, ax=fig.add_subplot(gs[0, :]))
    axes = [fig.add_subplot(gs[1, k]) for k in range(len(ids))]
    build_tree_nodes([tree.model(i) for i in ids], log=log, ref=ref, node_ids=ids,
                     n_obs=[int(tree.node(i).info["nobs"]) for i in ids], axes=axes, **kwargs)
    fig.tight_layout()
    return fig


def plot_model(model, log=True, ref=None, **kwargs):
    """Estimates of a Plackett-Luce model with quasi-SE intervals
    (``plot.PlackettLuce`` in gosset)."""
    axes = build_tree_nodes([model], log=log, ref=ref, **kwargs)
    axes[0].set_title("")
    return axes[0].figure
