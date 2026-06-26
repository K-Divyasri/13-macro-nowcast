"""Scoring: classification quality, trading quality, and an event study.

Three questions, three groups of metrics:

* *Is the direction right?* — directional accuracy and AUC.
* *Does acting on it pay?* — strategy Sharpe, max drawdown, CAGR of trading the
  sign of the nowcast.
* *Do markets actually react to surprises?* — an event study of cumulative
  abnormal returns around releases, split by surprise sign.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nowcast.data import RISK_SIGN

TRADING_DAYS = 252


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of days the predicted sign matches the realised sign."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def auc(y_true: np.ndarray, prob_up: np.ndarray) -> float:
    """ROC-AUC of P(up) vs the realised up/down label. NaN if one-class."""
    from sklearn.metrics import roc_auc_score

    label = (np.asarray(y_true) > 0).astype(int)
    if label.min() == label.max():
        return float("nan")
    return float(roc_auc_score(label, prob_up))


def strategy_stats(position: np.ndarray, ret_next: np.ndarray) -> dict[str, float]:
    """Stats for trading ``position`` (∈ {−1,0,+1}) into next-day returns."""
    position, ret_next = np.asarray(position), np.asarray(ret_next)
    strat = position * ret_next
    equity = np.cumprod(1.0 + strat)
    sharpe = (strat.mean() / strat.std() * np.sqrt(TRADING_DAYS)
              if strat.std() > 0 else 0.0)
    peak = np.maximum.accumulate(equity)
    max_dd = float((equity / peak - 1.0).min())
    years = len(strat) / TRADING_DAYS
    cagr = float(equity[-1] ** (1 / years) - 1.0) if years > 0 else 0.0
    return {"sharpe": float(sharpe), "max_drawdown": max_dd,
            "cagr": cagr, "final_equity": float(equity[-1]),
            "hit_rate": float((strat > 0).mean())}


def event_study(prices: pd.DataFrame, releases: pd.DataFrame,
                indicator: str, window: int = 5) -> pd.DataFrame:
    """Average cumulative return around an indicator's releases, by surprise sign.

    Returns a frame indexed by event-relative offset (−window … +window) with
    ``risk_on`` and ``risk_off`` columns: the mean cumulative close-to-close
    return for releases whose risk-aligned surprise was positive vs negative.
    """
    ret = prices["close"].pct_change()
    dates = prices.index
    rel = releases[releases["indicator"] == indicator]

    on, off = [], []
    for _, row in rel.iterrows():
        # Index of the first trading day on or after the release.
        pos = dates.searchsorted(pd.Timestamp(row["ts"]).normalize())
        if pos - window < 0 or pos + window + 1 > len(dates):
            continue
        seg = ret.iloc[pos - window: pos + window + 1].to_numpy()
        car = np.cumsum(np.nan_to_num(seg))
        risk_aligned = RISK_SIGN[indicator] * row["surprise_z"]
        (on if risk_aligned >= 0 else off).append(car)

    offsets = list(range(-window, window + 1))
    out = pd.DataFrame(index=offsets)
    out.index.name = "days_from_release"
    out["risk_on"] = np.mean(on, axis=0) if on else np.nan
    out["risk_off"] = np.mean(off, axis=0) if off else np.nan
    out["n_risk_on"] = len(on)
    out["n_risk_off"] = len(off)
    return out
