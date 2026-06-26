"""Explain *today's* nowcast in plain language.

Because the model is linear, the logit behind ``P(up)`` is just a sum of
``coefficient × standardised feature`` terms. Each term has a readable name and a
sign, so the latest call decomposes into a sentence like:

    Bias: risk-on (P(up)=0.58) — dovish Fed +0.41, soft CPI +0.22, news tone
    +0.18, offset by hot jobs −0.12.

Click-through to the headlines behind it lives in the app; here we just turn the
explainer numbers into the attribution table and that sentence.
"""

from __future__ import annotations

import pandas as pd

_LABELS = {
    "surp_CPI": "CPI surprise",
    "surp_NFP": "jobs (NFP) surprise",
    "surp_PMI": "PMI surprise",
    "surp_FOMC": "Fed policy surprise",
    "surp_RETAIL": "retail-sales surprise",
    "news_stance": "news tone",
    "news_flow": "news flow",
}


def _readable(name: str) -> str:
    return _LABELS.get(name, name)


def explain_latest(result: dict, top: int = 5) -> dict:
    """Build the attribution table + one-line summary from a walk-forward result."""
    ex = result.get("explainer", {})
    if not ex.get("available"):
        return {"available": False,
                "sentence": "Attribution unavailable (degenerate final fit)."}

    contrib = ex["contributions"].copy()
    raw = ex["raw_features"]
    table = pd.DataFrame({
        "driver": [_readable(i) for i in contrib.index],
        "contribution": contrib.values,
        "feature_value": raw.values,
        "direction": ["risk-on" if c >= 0 else "risk-off" for c in contrib.values],
    }).sort_values("contribution", key=lambda s: s.abs(), ascending=False)

    prob = ex["prob_up"]
    bias = "risk-on" if prob >= 0.5 else "risk-off"
    sentence = _sentence(bias, prob, table.head(top))
    return {"available": True, "date": ex["date"], "prob_up": prob,
            "bias": bias, "table": table.reset_index(drop=True),
            "sentence": sentence}


def _sentence(bias: str, prob: float, top: pd.DataFrame) -> str:
    parts = []
    for _, r in top.iterrows():
        sign = "+" if r["contribution"] >= 0 else "-"
        parts.append(f"{r['driver']} {sign}{abs(r['contribution']):.2f}")
    drivers = ", ".join(parts) if parts else "no active drivers"
    return f"Bias: {bias} (P(up)={prob:.2f}) — {drivers}."
