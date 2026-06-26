"""The combined nowcast model and its walk-forward evaluation.

A logistic regression maps the point-in-time feature row (macro surprises + news
stance + news flow) to **P(next day up)**; the position is the sign of that
probability around 0.5. Linear-on-purpose: the whole pitch of this project is an
*honest, auditable* macro signal, and a linear model lets the attribution panel
read off exactly which driver moved today's call.

Evaluation is expanding-window walk-forward. The scaler and model are fit only on
data strictly *before* each prediction and refit every ``retrain_every`` bars, so
nothing — not even feature scaling — uses the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nowcast import metrics


def default_features(frame: pd.DataFrame) -> list[str]:
    """Per-indicator surprises + news features (skip the collinear combined col)."""
    surp = [c for c in frame.columns
            if c.startswith("surp_") and c != "surp_combined"]
    return surp + ["news_stance", "news_flow"]


def _fit(X: np.ndarray, label: np.ndarray) -> tuple[StandardScaler, object]:
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    if label.min() == label.max():           # one class in this window
        return scaler, float(label.mean())   # degenerate "model": constant prob
    model = LogisticRegression(C=1.0, max_iter=1000).fit(Xs, label)
    return scaler, model


def _prob_up(scaler: StandardScaler, model, x_row: np.ndarray) -> float:
    xs = scaler.transform(x_row.reshape(1, -1))
    if isinstance(model, float):
        return model
    return float(model.predict_proba(xs)[0, 1])


def walk_forward(frame: pd.DataFrame, features: list[str] | None = None,
                 train_frac: float = 0.5, retrain_every: int = 10) -> dict:
    """Run the expanding-window walk-forward; return predictions + metrics.

    Keys: ``test_index, prob_up, position, actual_ret, y_true, features,
    metrics, explainer``.
    """
    features = features or default_features(frame)
    X = frame[features].to_numpy(dtype=float)
    label = (frame["y"].to_numpy() > 0).astype(int)
    ret_next = frame["ret_next"].to_numpy(dtype=float)
    dates = frame.index

    n = len(frame)
    start = int(train_frac * n)
    if start < 30 or n - start < 10:
        raise ValueError("Not enough data for a walk-forward; add more history.")

    scaler, model = _fit(X[:start], label[:start])
    prob_up = np.zeros(n - start)
    for k, i in enumerate(range(start, n)):
        if k > 0 and k % retrain_every == 0:
            scaler, model = _fit(X[:i], label[:i])
        prob_up[k] = _prob_up(scaler, model, X[i])

    position = np.where(prob_up >= 0.5, 1.0, -1.0)
    actual_ret = ret_next[start:]
    y_true = np.sign(actual_ret)
    test_index = dates[start:]

    stats = metrics.strategy_stats(position, actual_ret)
    result = {
        "test_index": test_index,
        "prob_up": prob_up,
        "position": position,
        "actual_ret": actual_ret,
        "y_true": y_true,
        "features": features,
        "metrics": {
            "directional_accuracy": metrics.directional_accuracy(y_true, position),
            "auc": metrics.auc(actual_ret, prob_up),
            **stats,
        },
        "explainer": _build_explainer(X, label, features, dates),
    }
    return result


def _build_explainer(X: np.ndarray, label: np.ndarray, features: list[str],
                     dates: pd.Index) -> dict:
    """Fit one model on all available history to explain the *latest* call.

    This is explicitly in-sample and used only for attribution of today's bias —
    never for scoring. Contributions are ``coef × standardised feature``, the
    additive pieces of the logit.
    """
    scaler, model = _fit(X, label)
    latest_raw = X[-1]
    if isinstance(model, float):
        return {"available": False, "date": dates[-1]}

    coef = model.coef_[0]
    xs = scaler.transform(latest_raw.reshape(1, -1))[0]
    contributions = coef * xs
    prob = float(model.predict_proba(xs.reshape(1, -1))[0, 1])
    return {
        "available": True,
        "date": dates[-1],
        "prob_up": prob,
        "intercept": float(model.intercept_[0]),
        "contributions": pd.Series(contributions, index=features),
        "raw_features": pd.Series(latest_raw, index=features),
    }
