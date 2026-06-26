"""Streamlit UI for the Macro-Nowcast.

    streamlit run app.py

Reads a stream of macro releases and news, turns them into a point-in-time
directional bias for an index, and shows the walk-forward scorecard, the event
study, and a click-through attribution of today's call.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nowcast.attribution import explain_latest
from nowcast.data import RISK_SIGN, load_fred_releases, make_synthetic
from nowcast.ingest import build_feature_frame
from nowcast.metrics import event_study
from nowcast.model import walk_forward

st.set_page_config(page_title="Macro-Nowcast", page_icon="🧭", layout="wide")
st.title("🧭 Macro-Nowcast — a point-in-time signal from macro & news")
st.caption(
    "Read the live macro/news stream, score it without hindsight, and output a "
    "near-term directional bias with cited drivers. Educational, not advice."
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Demo (synthetic)", "FRED (real macro)"], index=0)
    if source == "Demo (synthetic)":
        seed = st.number_input("Random seed", 0, 9999, 7)
        n_days = st.slider("Trading days", 400, 1500, 750, step=50)
        beta = st.slider("Signal strength (β)", 0.0, 0.6, 0.20, step=0.02,
                         help="How strongly macro leaks into next-day returns. "
                              "Low = realistic and humble; high = obvious signal.")
    else:
        st.caption("Needs a free FRED key. FRED has no consensus, so a rolling "
                   "proxy stands in (see README). No news feed on this path.")
        fred_key = st.text_input("FRED API key",
                                 value=os.environ.get("FRED_API_KEY", ""),
                                 type="password")
        ticker = st.text_input("Price ticker", "SPY").strip().upper()

    st.header("Features")
    news_window = st.slider("News window (days)", 1, 15, 5)
    news_halflife = st.slider("News half-life (days)", 1.0, 7.0, 3.0, step=0.5)

    st.header("Walk-forward")
    train_frac = st.slider("Initial train fraction", 0.3, 0.7, 0.5, step=0.05)
    retrain_every = st.slider("Retrain every N bars", 1, 25, 10)

    run = st.button("▶ Run the nowcast", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _load(source, **kw):
    if source == "Demo (synthetic)":
        return make_synthetic(n_days=kw["n_days"], seed=kw["seed"], beta=kw["beta"])
    return load_fred_releases(api_key=kw["fred_key"], price_ticker=kw["ticker"])


if not run:
    st.info("Pick a data source in the sidebar, then click **Run the nowcast**. "
            "Demo (synthetic) runs instantly with no keys.")
    st.stop()

try:
    if source == "Demo (synthetic)":
        data = _load(source, n_days=n_days, seed=seed, beta=beta)
        label = "SYNTH"
    else:
        if not fred_key:
            st.error("Enter a FRED API key (free at fredstlouisfed.org).")
            st.stop()
        data = _load(source, fred_key=fred_key, ticker=ticker)
        label = ticker
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load data: {exc}")
    st.stop()

with st.spinner("Building point-in-time features and running walk-forward…"):
    frame = build_feature_frame(data, news_window_days=news_window,
                                news_halflife=news_halflife)
    out = walk_forward(frame, train_frac=train_frac, retrain_every=retrain_every)

m = out["metrics"]
test_index = out["test_index"]

# --------------------------------------------------------------------------- #
# Today's call
# --------------------------------------------------------------------------- #
expl = explain_latest(out)
st.subheader("📌 Latest nowcast")
if expl["available"]:
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Bias", expl["bias"].upper())
    c2.metric("P(next day up)", f"{expl['prob_up']:.0%}")
    c3.metric("As of", pd.Timestamp(expl["date"]).date().isoformat())
    st.info(expl["sentence"])
else:
    st.warning(expl["sentence"])

# --------------------------------------------------------------------------- #
# Walk-forward scorecard
# --------------------------------------------------------------------------- #
st.subheader("🎯 Walk-forward scorecard")
st.caption(
    "Expanding-window, no-hindsight. Directional accuracy near 50% and a modest "
    "Sharpe is the *honest* result — single-day macro prediction is mostly noise; "
    "the value is in being able to prove the small edge is real, not invented."
)
g = st.columns(5)
g[0].metric("Directional accuracy", f"{m['directional_accuracy']:.1%}")
g[1].metric("AUC", f"{m['auc']:.3f}")
g[2].metric("Strategy Sharpe", f"{m['sharpe']:.2f}")
g[3].metric("Max drawdown", f"{m['max_drawdown']:.1%}")
g[4].metric("Test bars", f"{len(test_index)}")

# Strategy vs buy & hold
strat_equity = np.cumprod(1.0 + out["position"] * out["actual_ret"])
bh_equity = np.cumprod(1.0 + out["actual_ret"])
fig = go.Figure()
fig.add_trace(go.Scatter(x=test_index, y=strat_equity, name="Nowcast strategy",
                         line=dict(color="#2E86DE", width=2)))
fig.add_trace(go.Scatter(x=test_index, y=bh_equity, name="Buy & hold",
                         line=dict(color="#999", dash="dash")))
fig.update_layout(height=380, yaxis_title="Equity (×, $1 start)",
                  legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Attribution table + the headlines behind it
# --------------------------------------------------------------------------- #
if expl["available"]:
    st.subheader("🧩 What's driving today's bias")
    st.caption("Each driver is a coefficient × standardised-feature piece of the "
               "logit. Positive = risk-on, negative = risk-off.")
    tbl = expl["table"].copy()
    tbl["contribution"] = tbl["contribution"].round(3)
    tbl["feature_value"] = tbl["feature_value"].round(3)
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    if not data.news.empty:
        st.markdown("**Recent headlines behind the news-tone driver** "
                    f"(last {news_window} days):")
        asof = pd.Timestamp(expl["date"]) + pd.Timedelta(hours=16)
        recent = data.news[(data.news["ts"] <= asof) &
                           (data.news["ts"] >= asof - pd.Timedelta(days=news_window))]
        recent = recent.sort_values("ts", ascending=False)
        for _, r in recent.head(8).iterrows():
            st.markdown(f"- `{pd.Timestamp(r['ts']):%Y-%m-%d %H:%M}` "
                        f"*({r['source']})* {r['headline']}")

# --------------------------------------------------------------------------- #
# Event study
# --------------------------------------------------------------------------- #
st.subheader("📈 Event study — do markets actually react to surprises?")
st.caption(
    "Cumulative return around each release, split by risk-aligned surprise sign. "
    "Clean separation here (risk-on prints drift up, risk-off down) is the real, "
    "aggregate signal — even when single-day prediction looks like a coin flip.")
indicator = st.selectbox("Indicator", list(RISK_SIGN.keys()))
es = event_study(data.prices, data.releases, indicator, window=5)
ev = go.Figure()
ev.add_trace(go.Scatter(x=es.index, y=es["risk_on"], name="risk-on surprise",
                        line=dict(color="#27AE60", width=2)))
ev.add_trace(go.Scatter(x=es.index, y=es["risk_off"], name="risk-off surprise",
                        line=dict(color="#E74C3C", width=2)))
ev.add_vline(x=0, line=dict(color="#888", dash="dot"))
ev.update_layout(height=360, xaxis_title="trading days from release",
                 yaxis_title="cumulative return", legend=dict(orientation="h"))
st.plotly_chart(ev, use_container_width=True)
st.caption(f"Sample: {int(es['n_risk_on'].iloc[0])} risk-on vs "
           f"{int(es['n_risk_off'].iloc[0])} risk-off {indicator} releases.")

st.divider()
st.caption(
    "Point-in-time features (no release or headline is read before its timestamp), "
    "scaler + model refit on past data only, lexicon-based structured extraction "
    "(FinBERT/LLM optional). Spec: ../project-specs/13-macro-nowcast.md.")
