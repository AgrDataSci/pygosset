# AGENTS.md

Guidance for AI agents working in this repository.

## What this is

pygosset is the Python port of the R package gosset by Kauê de Sousa, Jacob
van Etten, David Brown, Jonathan Steinke and Joost van Heerwaarden, with
contributions by Sam Dumble. It is part of the analysis layer of maniva
(https://github.com/AgrDataSci/maniva), so agents that cannot run R can
analyse tricot data in Python. Models and trees come from pyPlackettLuce,
climate covariates from pyclimatrends.

## Rules

- The R package is the reference implementation. Every function mirrors
  an R function, with dots in names turned into underscores.
- A change in behaviour needs a matching value from R. Add it to
  `tests/fixtures/make_fixtures.R`, rerun it with the path to a clone of
  gosset, and test against `tests/fixtures/r_reference.json`. Never edit
  the JSON by hand.
- Where the R function has a bug, fix it in Python, test the fixed result
  against a correct R computation and say so in the docstring.
- Tests mirror `tests/testthat` of the R package, one Python file per R
  file. Keep the test names close to the R ones.
- The code is MIT, as the R package. The copyright line names the
  International Plant Genetic Resources Institute (IPGRI) and Kauê de
  Sousa. Keep it in LICENSE and the README.
- Charts use ColorBrewer palettes, RdBu for diverging, YlGnBu for
  sequential and Set1 for qualitative.
- Write maniva and tricot in lowercase, always, also at the start of a
  sentence. tricot stands for triadic comparison of technology options.
- Maps use the Equal Earth projection (EPSG:8857).
- Work on the branch `claude-<github username>` and open a pull request.
  Do not merge it.
