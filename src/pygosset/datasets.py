"""Example data sets of the R package gosset.

* ``nicabean``: tricot trials of common bean in Nicaragua, nine traits, as
  a dict of ``trial`` (long rankings) and ``covar`` (one row per plot)
* ``nicabean_chirps``: CHIRPS daily rainfall at the nicabean plots, used in
  the vignette (dates as columns)
* ``cassava``: gari-eba consumer testing in Nigeria and Cameroon, CC0 1.0
  from the tricot data publication
* ``breadwheat``: tricot trials of bread wheat in India
* ``kenyachoice``: paired comparisons of farm practices in Kenya, as a dict
  of ``contests`` and ``predictors``

Each function returns a new copy.
"""
from __future__ import annotations

from importlib import resources

import pandas as pd

__all__ = ["nicabean", "nicabean_chirps", "cassava", "breadwheat", "kenyachoice"]


def _read(name, **kw):
    with resources.files("pygosset").joinpath("data", name).open("rb") as f:
        return pd.read_csv(f, **kw)


def nicabean():
    """Tricot trials of common bean in Nicaragua (van Etten et al. 2019)."""
    trial = _read("nicabean_trial.csv")
    covar = _read("nicabean_covar.csv")
    covar["planting_date"] = pd.to_datetime(covar["planting_date"])
    return {"trial": trial, "covar": covar}


def nicabean_chirps():
    """CHIRPS rainfall (mm) at each nicabean plot (rows) and day (columns),
    from 2015-09-10, as used in the gosset vignette."""
    df = _read("nicabean_chirps.csv.gz", index_col=0, compression="gzip")
    df.columns = [c.replace("chirps-v2.0.", "").replace(".", "-") for c in df.columns]
    return df


def cassava():
    """Gari-eba consumer testing with cassava varieties (1000 consumers)."""
    return _read("cassava.csv")


def breadwheat():
    """Tricot trials of bread wheat varieties in India."""
    df = _read("breadwheat.csv")
    df["planting_date"] = pd.to_datetime(df["planting_date"])
    return df


def kenyachoice():
    """Choices between farm practices in Kenya, for ``btpermute``."""
    contests = _read("kenyachoice_contests.csv")
    levels = ["B", "D", "G", "J", "M", "O", "R", "T", "Z"]
    contests["Item1"] = pd.Categorical(contests["Item1"], categories=levels)
    contests["Item2"] = pd.Categorical(contests["Item2"], categories=levels)
    pred = _read("kenyachoice_predictors.csv")
    pred["Gender"] = pd.Categorical(pred["Gender"], categories=["F", "M"])
    pred["InputChanges"] = pd.Categorical(pred["InputChanges"], categories=["less", "same", "more"])
    pred["LabourHiring"] = pd.Categorical(pred["LabourHiring"].astype(str).str.upper(),
                                          categories=["FALSE", "TRUE"])
    return {"contests": contests, "predictors": pred}
