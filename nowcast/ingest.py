"""Assemble the point-in-time feature matrix the model trains on.

This is where the no-hindsight rule is enforced for real. For each trading day we
fix a prediction timestamp ``asof`` (the close), then gather:

* macro **surprises** known by ``asof`` (from :mod:`nowcast.surprises`), and
* a decayed aggregate of **news stance** over a trailing window ending at ``asof``
  (scored by :mod:`nowcast.extract`).

The target is the *next* day's close-to-close return — strictly in the future of
every feature. Raw, unscaled features come out here; the model standardises them
using training-fold statistics only, so scaling never leaks either.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nowcast.data import MacroData
from nowcast.extract import score_news_frame
from nowcast.surprises import surprise_features

FEATURE_COLUMNS = ["surp_combined", "news_stance", "news_flow"]


def build_feature_frame(data: MacroData, asof_hour: float = 16.0,
                        news_window_days: int = 5, news_halflife: float = 3.0,
                        use_finbert: bool = False) -> pd.DataFrame:
    """Return a frame indexed by date with feature columns + ``y`` + ``ret_next``.

    Columns: per-indicator ``surp_*``, ``surp_combined``, ``news_stance``,
    ``news_flow``, then ``ret_next`` (target return) and ``y`` (its sign).
    """
    prices = data.prices.sort_index()
    dates = prices.index
    asof = pd.Series(dates + pd.Timedelta(hours=asof_hour), index=dates)

    # --- macro surprises (point-in-time) ----------------------------------- #
    surp = surprise_features(data.releases, asof)
    surp.index = dates                       # realign to trading dates

    # --- news stance, trailing decayed window ------------------------------ #
    scored = score_news_frame(data.news, use_finbert=use_finbert)
    stance, flow = _aggregate_news(scored, asof.to_numpy(),
                                   news_window_days, news_halflife)
    surp["news_stance"] = stance
    surp["news_flow"] = flow

    # --- target: next-day close-to-close return ---------------------------- #
    ret_next = prices["close"].pct_change().shift(-1)
    surp["ret_next"] = ret_next.to_numpy()
    surp["y"] = np.sign(surp["ret_next"]).replace(0, np.nan)

    surp = surp.dropna(subset=["ret_next", "y"])
    return surp


def _aggregate_news(scored: pd.DataFrame, asof: np.ndarray,
                    window_days: int, halflife: float) -> tuple[np.ndarray, np.ndarray]:
    """Severity-weighted, recency-decayed news stance + flow for each ``asof``."""
    n = len(asof)
    stance_out = np.zeros(n)
    flow_out = np.zeros(n)
    if scored.empty:
        return stance_out, flow_out

    scored = scored.sort_values("ts")
    ts = scored["ts"].to_numpy()
    st = scored["stance"].to_numpy()
    sev = scored["severity"].to_numpy()
    window = np.timedelta64(window_days, "D")

    for i, now in enumerate(asof):
        lo = np.searchsorted(ts, now - window, side="left")
        hi = np.searchsorted(ts, now, side="right")
        if hi <= lo:
            continue
        age = (now - ts[lo:hi]) / np.timedelta64(1, "D")
        w = (sev[lo:hi] + 0.1) * np.power(0.5, age / halflife)
        wsum = w.sum()
        stance_out[i] = float((st[lo:hi] * w).sum() / wsum) if wsum > 0 else 0.0
        flow_out[i] = hi - lo
    return stance_out, flow_out
