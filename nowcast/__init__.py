"""Macro-Nowcast — a point-in-time, backtestable macro/news signal.

Public API:

    from nowcast.data import make_synthetic, load_fred_releases
    from nowcast.ingest import build_feature_frame
    from nowcast.model import walk_forward
    from nowcast.attribution import explain_latest

The guiding rule of the whole package: a feature available at prediction time
`t` may use *only* information time-stamped at or before `t`. Everything else is
hindsight, and hindsight is what makes a macro signal look good and trade badly.
"""

from __future__ import annotations

__all__ = [
    "make_synthetic",
    "load_fred_releases",
    "build_feature_frame",
    "walk_forward",
    "explain_latest",
]

from nowcast.attribution import explain_latest
from nowcast.data import load_fred_releases, make_synthetic
from nowcast.ingest import build_feature_frame
from nowcast.model import walk_forward
