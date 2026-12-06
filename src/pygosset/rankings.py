"""Build rankings from tricot and other experimental data.

Ports of ``rank_tricot``, ``rank_tricot2``, ``rank_numeric``,
``set_paircomp``, ``set_binomialfreq`` and ``pseudo_rank`` from gosset.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from pyplackettluce import GroupedRankings, Rankings, as_rankings, group, rbind

__all__ = ["rank_tricot", "rank_tricot2", "rank_numeric", "set_paircomp", "set_binomialfreq",
           "pseudo_rank", "PairComp"]

_DEPRECATED = set()


def _cols(data, sel):
    """Select columns by name or 1-based position, as R does."""
    if isinstance(sel, (str, int, np.integer)):
        sel = [sel]
    out = []
    for s in sel:
        if isinstance(s, str):
            out.append(s)
        else:
            out.append(data.columns[int(s) - 1])
    return out


def _combn2(x):
    """Pairs of items in psychotools order: (1,2), (1,3), (2,3), (1,4), ..."""
    x = list(x)
    return [(x[i], x[j]) for j in range(1, len(x)) for i in range(j)]


def _rank_matrix(object):
    if isinstance(object, GroupedRankings):
        return object.rankings.matrix.astype(float), list(object.items), object
    if isinstance(object, Rankings):
        return object.matrix.astype(float), list(object.items), object
    if isinstance(object, pd.DataFrame):
        return object.to_numpy(float), [str(c) for c in object.columns], object
    arr = np.asarray(object, dtype=float)
    return arr, [str(k + 1) for k in range(arr.shape[1])], object


def _rows_by_group(G):
    """Rankings of grouped rankings in group order (``G[1:length(G), , as.grouped_rankings = FALSE]``)."""
    order = []
    for g in range(1, G.n_groups + 1):
        order.extend(np.flatnonzero(G.index == g).tolist())
    return G.rankings.matrix[order].astype(float)


# ---------------------------------------------------------------------------
# tricot
# ---------------------------------------------------------------------------
def _validate_rankings(x):
    keep = []
    for row in x:
        vals = list(row)
        abc = all(v in ("A", "B", "C") for v in vals)
        nona = all(not pd.isna(v) for v in vals)
        nodup = len(set(vals)) == len(vals)
        keep.append(abc and nona and nodup)
    return np.array(keep)


def _setorder(x):
    s = np.array([2, 2, 2])
    L = ["A", "B", "C"]
    worst = set(str(x[1])) if not pd.isna(x[1]) else set()
    best = set(str(x[0])) if not pd.isna(x[0]) else set()
    for k, l in enumerate(L):
        if l in worst:
            s[k] = 3
    for k, l in enumerate(L):
        if l in best:
            s[k] = 1
    return s


def _additional_rankings(items, R, add):
    add = add.astype(str).to_numpy() if isinstance(add, pd.DataFrame) else np.asarray(add, str)
    code = np.where((add == "Better") | (add == "1"), 1,
                    np.where((add == "Worse") | (add == "2"), 2, 0))
    itemnames = ["Local"] + [i for i in R.items if i != "Local"]
    paired = []
    items = np.asarray(items, dtype=object)
    for p in range(items.shape[1]):
        worse = code[:, p] == 2
        orders = []
        for k in range(len(items)):
            if worse[k]:
                orders.append(["Local", items[k, p]])
            else:
                orders.append([items[k, p], "Local"])
        paired.append(as_rankings(orders, input="orderings", items=itemnames))
    return rbind(R, *paired)


def rank_tricot(data, items, input, group=False, validate_rankings=False, additional_rank=None,
                full_output=False):
    """Rankings from tricot data (``rank_tricot`` in gosset).

    Parameters
    ----------
    data : DataFrame
        One row per participant.
    items : list
        Columns (names or 1-based positions) with the three items given to
        each participant, in the order of the codes A, B and C.
    input : list
        Columns with the best and the worst item, coded "A", "B" or "C".
    group : bool
        Return grouped rankings, one group per participant.
    validate_rankings : bool
        Set rankings with ties, missing values or codes other than A, B and
        C to missing, keeping their place.
    additional_rank : DataFrame, optional
        Comparisons of each item with a local check, "Better" or "Worse"
        (or 1 and 2), one column per item. They are added as rankings
        against the item "Local".
    full_output : bool
        Also return the plain rankings, the grouped rankings and the
        orderings, as a dict.
    """
    data = data.reset_index(drop=True)
    items = data[_cols(data, items)].copy()
    inp = data[_cols(data, input)]
    n = len(data)
    mi = items.isna().sum(axis=1).to_numpy()
    if np.any(mi > 1):
        raise ValueError("Cannot handle more than 2 NAs per row in 'items', more than 2 NAs "
                         "where found in rows " + ", ".join(map(str, np.flatnonzero(mi > 1) + 1)))
    if np.any(mi == 1):
        items = items.fillna("pseudoitem")
    im = items.astype(str).to_numpy()
    dup = [len(set(r[r != "pseudoitem"])) < (r != "pseudoitem").sum() for r in im]
    if any(dup):
        warnings.warn("The same item appears more than once in rows "
                      + ", ".join(str(k + 1) for k, d in enumerate(dup) if d)
                      + ". Only one ranking is kept for that item in these rows\n")
    keep = _validate_rankings(inp.to_numpy(dtype=object))
    out = np.flatnonzero(~keep)
    # unique items in column order, as unique(as.vector(im)) in R
    itemnames = list(dict.fromkeys(im.T.ravel().tolist()))
    pos = {it: k for k, it in enumerate(itemnames)}
    r = np.zeros((n, len(itemnames)))
    iv = inp.to_numpy(dtype=object)
    for j in range(n):
        s = _setorder(iv[j])
        for k in range(3):
            r[j, pos[im[j, k]]] = s[k]
    R = as_rankings(r, items=itemnames, verbose=False)
    if validate_rankings:
        mat = R.matrix.copy()
        mat[~keep] = 0
        R = Rankings(mat, R.items)
    if len(out):
        msg = ("Ties, NA's or letters different than A, B, C, were identified in rows "
               + ", ".join(str(k + 1) for k in out) + "\n")
        if not validate_rankings:
            msg += " Use validate.rankings = TRUE to ignore these entries\n"
        warnings.warn(msg)
    myrank = None
    if full_output:
        myrank = []
        for j in range(n):
            vals = {itemnames[k]: r[j, k] for k in range(len(itemnames)) if r[j, k] > 0}
            srt = sorted(vals.items(), key=lambda kv: kv[1])
            names = [k for k, _ in srt]
            twos = [k for k, v in srt if v == 2]
            if len(twos) > 1:
                names = [", ".join(twos) if v == 2 else k for k, v in srt]
            myrank.append(names[:3])
        myrank = pd.DataFrame(myrank, columns=["best", "middle", "worst"])
    pseudo = [it for it in itemnames if "pseudoitem" in it]
    if pseudo:
        R = R[:, [k for k, it in enumerate(R.items) if "pseudoitem" not in it]]
    if additional_rank is not None:
        R = _additional_rankings(items.to_numpy(dtype=object), R, additional_rank)
    gi = np.tile(np.arange(1, n + 1), len(R) // n)
    G = globals()["_group"](R, gi)
    if full_output:
        R = {"PLranking": R, "PLgrouped": G, "myrank": myrank}
    if group:
        return G
    return R


_group = group


def rank_tricot2(data, id, items, input, strict=False):
    """Rankings from tricot data in long format (``rank_tricot2`` in gosset).

    One row per participant and item, with the rank in ``input``. Ids and
    items keep their order of first appearance.

    Parameters
    ----------
    strict : bool
        Stop on missing values, duplicated (id, item) pairs, ties or ranks
        that are not consecutive from 1, instead of warning.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a data.frame")
    if not isinstance(strict, bool):
        raise ValueError("strict must be TRUE or FALSE")

    def resolve(col):
        if isinstance(col, (int, np.integer)) and not isinstance(col, bool):
            if col < 1 or col > data.shape[1]:
                raise ValueError("Column index out of range")
            return data.columns[col - 1]
        if not isinstance(col, str) or col not in data.columns:
            raise ValueError("Unknown column name")
        return col

    id, items, input = resolve(id), resolve(items), resolve(input)
    if len(data) == 0:
        raise ValueError("data must contain at least one row")
    vals = data[input]
    if isinstance(vals.dtype, pd.CategoricalDtype):
        vals = vals.astype(str)
    num = pd.to_numeric(vals, errors="coerce")
    ids = list(dict.fromkeys(data[id].dropna().tolist()))
    its = list(dict.fromkeys(data[items].dropna().tolist()))
    bad = data[id].isna() | data[items].isna() | num.isna()
    if bad.any():
        msg = f"Found {int(bad.sum())} rows with NA in id/item/value."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg + " Skipping these rows.")
    key = list(zip(data[id], data[items]))
    s = pd.Series(key)
    dupes = s.duplicated(keep=False) & ~bad.to_numpy()
    if dupes.any():
        msg = f"Found {int(dupes.sum())} duplicate (id, item) pairs."
        if strict:
            raise ValueError(msg)
        warnings.warn(msg + " Last value wins.")
    if strict:
        v = num.to_numpy()
        if not np.all(np.isfinite(v) & (v > 0) & (v == np.floor(v))):
            raise ValueError("Ranks must be finite positive integers in strict mode")
        for _, g in pd.DataFrame({"id": data[id], "v": v}).groupby("id"):
            z = g["v"].to_numpy()
            if len(set(z)) < len(z):
                raise ValueError("Tied ranks within an id are not permitted in strict mode")
            if set(z) != set(range(1, len(z) + 1)):
                raise ValueError("Each id must have consecutive ranks from 1 to its number of items")
    m = np.zeros((len(ids), len(its)))
    pi = {v: k for k, v in enumerate(ids)}
    pj = {v: k for k, v in enumerate(its)}
    for a, b, v, bd in zip(data[id], data[items], num, bad):
        if not bd:
            m[pi[a], pj[b]] = v
    return as_rankings(pd.DataFrame(m, columns=[str(i) for i in its],
                                    index=[str(i) for i in ids]), verbose=False)


def _rank_decimal(x):
    """Descending ranks with highest values first, truncated to integers
    as ``as.integer(rank(-(x - 1)))`` in R."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    out[ok] = stats.rankdata(-(x[ok] - 1), method="average")
    return np.trunc(out)


def rank_numeric(data, items, input, id=None, group=False, ascending=False):
    """Rankings from numeric values, the highest value ranked first
    (``rank_numeric`` in gosset, deprecated in favour of rank_tricot2)."""
    if "rank_numeric" not in _DEPRECATED:
        _DEPRECATED.add("rank_numeric")
        warnings.warn("rank_numeric() was deprecated in gosset 1.5.1 for tricot data. Use "
                      "rank_tricot2(), which handles tricot block and item order and sparse inputs.")
    data = pd.DataFrame(data).reset_index(drop=True)
    it = data[_cols(data, items)]
    r = data[_cols(data, input)].apply(pd.to_numeric, errors="coerce")
    if id is None:
        idv = np.arange(1, len(data) + 1)
    else:
        idv = data[_cols(data, id)[0]].to_numpy()
        if not np.issubdtype(np.asarray(idv).dtype, np.integer):
            idv = pd.factorize(pd.Categorical(idv), sort=True)[0] + 1
    nrank = r.shape[1]
    if nrank > 1:
        it = it.copy()
        for p in range(nrank):
            it.iloc[:, p] = it.iloc[:, p].where(it.iloc[:, p].notna(), f"pseudoitem{p + 1}")
        r = r.fillna(0)
        long = pd.DataFrame({"id": np.tile(idv, nrank),
                             "item": np.concatenate([it.iloc[:, p].astype(str).to_numpy()
                                                     for p in range(nrank)]),
                             "rank": np.concatenate([r.iloc[:, p].to_numpy() for p in range(nrank)])})
        long = long[~long["item"].isin([f"pseudoitem{p + 1}" for p in range(nrank)])]
    else:
        long = pd.DataFrame({"id": idv, "item": it.iloc[:, 0].astype(str), "rank": r.iloc[:, 0]})
    if np.any(long["rank"].to_numpy() % 1 != 0):
        parts = []
        for _, g in long.groupby("id", sort=True):
            g = g.copy()
            g["rank"] = _rank_decimal(g["rank"].to_numpy())
            if ascending:
                g["rank"] = stats.rankdata(-g["rank"].to_numpy(), method="average")
            parts.append(g)
        long = pd.concat(parts)
    long = long[long["item"].notna()]
    if long.duplicated(["id", "item"]).any():
        raise ValueError("each id must have only one value per item")
    ids = sorted(long["id"].unique())
    its = sorted(long["item"].unique())
    m = np.zeros((len(ids), len(its)))
    for a, b, v in zip(long["id"], long["item"], long["rank"]):
        m[ids.index(a), its.index(b)] = 0 if pd.isna(v) else v
    R = as_rankings(m, items=its, verbose=False)
    if group:
        return _group(R, np.arange(1, len(R) + 1))
    return R


# ---------------------------------------------------------------------------
# paired comparisons
# ---------------------------------------------------------------------------
class PairComp:
    """Paired comparisons (class ``paircomp`` of psychotools).

    ``values`` has one row per subject and one column per pair of items, in
    the order (1, 2), (1, 3), (2, 3), (1, 4), ...: 1 when the first item
    wins, -1 when the second wins, 0 for a tie and NaN when not compared.
    """

    def __init__(self, values, labels):
        self.values = np.asarray(values, dtype=float)
        self.labels = list(labels)
        self.pairs = _combn2(self.labels)
        if self.values.shape[1] != len(self.pairs):
            raise ValueError("the number of columns does not match the number of pairs")

    def __len__(self):
        return self.values.shape[0]

    def summary(self):
        """Wins of the first item, wins of the second and missing, per pair."""
        v = self.values
        return pd.DataFrame({">": np.nansum(v == 1, axis=0).astype(int),
                             "<": np.nansum(v == -1, axis=0).astype(int),
                             "NA's": np.isnan(v).sum(axis=0)},
                            index=[f"{a} : {b}" for a, b in self.pairs])

    def to_frame(self):
        return pd.DataFrame(self.values, columns=[f"{a}:{b}" for a, b in self.pairs])

    def _as_grouped_rankings(self):
        from pyplackettluce import as_grouped_rankings

        return as_grouped_rankings(self.values, labels=self.labels)

    def __repr__(self):
        return repr(self.summary())


def set_paircomp(object):
    """Paired comparisons from rankings (``set_paircomp`` in gosset).

    Ties and pairs not compared are missing.
    """
    if isinstance(object, GroupedRankings):
        R = _rows_by_group(object)
        items = object.items
    else:
        R, items, _ = _rank_matrix(object)
    R = R.copy()
    R[R == 0] = np.nan
    out = []
    for a, b in _combn2(items):
        i, j = items.index(a), items.index(b)
        p = np.where(R[:, i] < R[:, j], 1.0, np.where(R[:, i] > R[:, j], -1.0, np.nan))
        out.append(p)
    return PairComp(np.column_stack(out), items)


def set_binomialfreq(object, drop_null=False, disaggregate=False):
    """Paired comparisons as binomial counts (``set_binomialfreq``).

    Returns player1, player2, win1 and win2, as categoricals for the
    players. With ``disaggregate`` one row per ranking and pair, with ids.
    """
    if not disaggregate:
        if isinstance(object, (Rankings, GroupedRankings)):
            object = set_paircomp(object)
        s = object.summary()
        p = object.pairs
        df = pd.DataFrame({"player1": [a for a, _ in p], "player2": [b for _, b in p],
                           "win1": s[">"].to_numpy(), "win2": s["<"].to_numpy()})
        df.index = np.arange(1, len(df) + 1)
        if drop_null:
            df = df[~((df.win1 == 0) & (df.win2 == 0))]
    else:
        if isinstance(object, GroupedRankings):
            R = _rows_by_group(object)
            players = object.items
        else:
            R, players, _ = _rank_matrix(object)
        R = R.copy()
        R[R == 0] = np.nan
        cc = _combn2(players)
        rows = []
        for k in range(len(R)):
            for a, b in cc:
                x, y = R[k, players.index(a)], R[k, players.index(b)]
                if np.isnan(x) or np.isnan(y) or x == y:
                    continue
                w1 = 1 if x < y else 0
                rows.append((k + 1, a, b, w1, 1 - w1))
        df = pd.DataFrame(rows, columns=["id", "player1", "player2", "win1", "win2"])
    players = sorted(set(df["player1"]).union(df["player2"]))
    df["player1"] = pd.Categorical(df["player1"], categories=players)
    df["player2"] = pd.Categorical(df["player2"], categories=players)
    return df


def pseudo_rank(object, seed=21014422):
    """Add pseudo-rankings for items never tested, as last place
    (``pseudo_rank`` in gosset).

    Items that never appear get a last place in a random sample of
    rankings, of the size of the mean number of times the other items
    were tested. The sample uses R's generator with the seed gosset fixes,
    21014422, so it picks the same rankings as in R.
    """
    is_rankings = isinstance(object, Rankings)
    if is_rankings:
        mat = object.matrix.astype(float).copy()
        items = object.items
    else:
        mat, items, _ = _rank_matrix(object)
        mat = mat.copy()
    miss = np.flatnonzero(mat.sum(axis=0) == 0)
    if len(miss) == 0:
        return object
    tested = (mat != 0).sum(axis=0)
    tested = int(np.floor(np.mean(np.delete(tested, miss))))
    from ._rrng import RRNG
    s = np.sort(np.array(RRNG(seed).sample(mat.shape[0], tested), dtype=int) - 1)
    for m in miss:
        for r in s:
            mat[r, m] = mat[r].max() + 1
    if is_rankings:
        return as_rankings(mat, items=items, verbose=False)
    return mat
