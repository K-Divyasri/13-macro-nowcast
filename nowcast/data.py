"""Data sources for the nowcast.

Two ways to get the three streams the model needs — a price series, a table of
macro **releases** (actual vs consensus), and a stream of timestamped **news
headlines**:

* ``make_synthetic`` — a fully offline, reproducible world. Releases and news are
  noisy observations of a hidden "risk environment" that *weakly* drives the next
  day's return, so a correct point-in-time model can recover a faint, honest edge
  and a leaky one will look spectacular (which is the trap this project teaches).

* ``load_fred_releases`` — real macro actuals from FRED (free API key). FRED has
  no analyst consensus, so we stand in a transparent rolling-forecast proxy and
  label it as such; swap in an economic-calendar feed for the real thing.

Every record carries an explicit timestamp. Nothing in this package is allowed to
peek past it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nowcast.extract import DOVISH_TERMS, HAWKISH_TERMS

# How each indicator's *surprise* (actual − consensus) maps to risk assets.
# +1: a beat is risk-on (growth).  −1: a beat is risk-off (hawkish/inflationary).
RISK_SIGN: dict[str, int] = {
    "CPI": -1,      # hotter inflation than expected → hawkish → risk-off
    "NFP": +1,      # stronger jobs than expected → growth → risk-on
    "PMI": +1,      # stronger activity → risk-on
    "FOMC": -1,     # higher policy rate than expected → hawkish → risk-off
    "RETAIL": +1,   # stronger consumer → risk-on
}

# Roughly how often each indicator prints (in business days) and its release hour.
_SCHEDULE = {
    "CPI": (21, 8.5),
    "NFP": (21, 8.5),
    "PMI": (21, 10.0),
    "FOMC": (42, 14.0),
    "RETAIL": (21, 8.5),
}


@dataclass
class MacroData:
    """The three point-in-time streams, plus the hidden state (synthetic only)."""

    prices: pd.DataFrame          # index: date, column: close
    releases: pd.DataFrame        # ts, indicator, actual, consensus, surprise_z
    news: pd.DataFrame            # ts, headline, source
    truth: pd.Series | None = None  # latent risk env, for diagnostics only


# --------------------------------------------------------------------------- #
# Synthetic world
# --------------------------------------------------------------------------- #
def make_synthetic(n_days: int = 750, seed: int = 7,
                   start: str = "2021-01-04",
                   beta: float = 0.20, news_per_day: int = 3) -> MacroData:
    """Generate a reproducible, point-in-time-clean macro world.

    ``beta`` controls how strongly yesterday's hidden risk environment leaks into
    today's return. It is deliberately small: real macro predictability is faint,
    so the demo should land near low-50s directional accuracy, not a fantasy edge.
    A bigger ``beta`` makes the signal obvious — useful for sanity checks, honest
    only as a teaching dial.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)

    # --- release schedule -------------------------------------------------- #
    rel_rows = []
    risk_impulse = pd.Series(0.0, index=dates)   # per-day risk shock from releases
    for indicator, (every, hour) in _SCHEDULE.items():
        offset = rng.integers(0, every)          # de-synchronise the calendars
        for i in range(offset, n_days, every):
            day = dates[i]
            # Standardised surprise; risk-aligned via RISK_SIGN.
            surprise_z = float(rng.normal(0, 1))
            risk_aligned = RISK_SIGN[indicator] * surprise_z
            risk_impulse.iloc[i] += risk_aligned
            # Reconstruct a plausible actual/consensus pair from the z-score.
            consensus, scale = _NOMINAL[indicator]
            actual = consensus + surprise_z * scale
            rel_rows.append({
                "ts": day + pd.Timedelta(hours=hour),
                "indicator": indicator,
                "actual": round(actual, 2),
                "consensus": round(consensus, 2),
                "surprise_z": round(surprise_z, 3),
            })
    releases = pd.DataFrame(rel_rows).sort_values("ts").reset_index(drop=True)

    # --- hidden risk environment (AR(1) driven by release shocks) ---------- #
    phi = 0.92
    env = np.zeros(n_days)
    shock = risk_impulse.to_numpy()
    for t in range(1, n_days):
        env[t] = phi * env[t - 1] + 0.5 * shock[t] + rng.normal(0, 0.4)
    env = pd.Series(env, index=dates, name="risk_env")
    env = (env - env.mean()) / env.std()

    # --- prices: yesterday's env weakly predicts today's return ------------ #
    dt = 1.0 / 252.0
    mu, sigma = 0.06, 0.16
    base = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.normal(0, 1, n_days)
    rets = base.copy()
    rets[1:] += beta * sigma * np.sqrt(dt) * env.to_numpy()[:-1]
    close = 100.0 * np.exp(np.cumsum(rets))
    prices = pd.DataFrame({"close": close}, index=dates)
    prices.index.name = "datetime"

    # --- news: headlines whose tone tracks the risk environment ------------ #
    news_rows = []
    for i, day in enumerate(dates):
        for _ in range(news_per_day):
            stance = float(np.tanh(env.iloc[i] + rng.normal(0, 0.8)))
            hour = float(rng.uniform(7.0, 16.0))
            news_rows.append({
                "ts": day + pd.Timedelta(hours=hour),
                "headline": _make_headline(stance, rng),
                "source": rng.choice(["Reuters", "Bloomberg", "WSJ", "AP"]),
            })
    news = pd.DataFrame(news_rows).sort_values("ts").reset_index(drop=True)

    return MacroData(prices=prices, releases=releases, news=news, truth=env)


# Nominal (consensus, surprise-scale) for reconstructing readable actuals.
_NOMINAL = {
    "CPI": (3.2, 0.2),      # YoY %
    "NFP": (180.0, 60.0),   # thousands of jobs
    "PMI": (51.0, 1.5),     # index
    "FOMC": (4.50, 0.10),   # policy rate %
    "RETAIL": (0.4, 0.3),   # MoM %
}

# Headline templates, chosen so the lexicon in extract.py can actually parse them.
_HAWK_TMPL = [
    "Fed officials signal further {w} as inflation runs hot",
    "Strong jobs report fuels {w} expectations",
    "Policymakers strike {w} tone, markets price more {w2}",
    "Inflation surprise keeps {w} bets alive",
]
_DOVE_TMPL = [
    "Cooling prices open the door to a rate {w}",
    "Soft data lifts hopes for policy {w} and {w2}",
    "Officials hint at {w} as growth slows",
    "Disinflation builds the case for {w}",
]
_NEUTRAL = [
    "Markets steady ahead of key economic data",
    "Investors weigh mixed signals from the economy",
    "Stocks little changed as traders await guidance",
]


def _make_headline(stance: float, rng: np.random.Generator) -> str:
    # Convention used throughout the package: positive risk environment = risk-on
    # = dovish narrative; negative = risk-off = hawkish.
    if stance > 0.25:
        t = rng.choice(_DOVE_TMPL)
        return t.format(w=rng.choice(DOVISH_TERMS), w2=rng.choice(DOVISH_TERMS))
    if stance < -0.25:
        t = rng.choice(_HAWK_TMPL)
        return t.format(w=rng.choice(HAWKISH_TERMS), w2=rng.choice(HAWKISH_TERMS))
    return str(rng.choice(_NEUTRAL))


# --------------------------------------------------------------------------- #
# Real data (optional, free FRED key)
# --------------------------------------------------------------------------- #
def load_fred_releases(api_key: str, start: str = "2015-01-01",
                       price_ticker: str = "SPY") -> MacroData:
    """Pull real macro actuals from FRED and a price series from Yahoo.

    FRED publishes *actuals*, not analyst consensus. We stand in a transparent
    proxy — the trailing 6-print rolling forecast — so ``surprise = actual −
    proxy``. This is honest but weaker than a true economic-calendar consensus;
    the README explains how to swap one in. There is no news feed here, so
    ``news`` comes back empty and the model runs surprise-only.
    """
    from fredapi import Fred  # imported lazily; only needed for the real path

    fred = Fred(api_key=api_key)
    series = {"CPI": "CPIAUCSL", "NFP": "PAYEMS", "PMI": "MANEMP",
              "FOMC": "FEDFUNDS", "RETAIL": "RSAFS"}

    rel_rows = []
    for indicator, code in series.items():
        s = fred.get_series(code, observation_start=start).dropna()
        if indicator in ("CPI", "RETAIL"):
            s = s.pct_change() * 100.0          # to growth rates
        s = s.dropna()
        proxy = s.shift(1).rolling(6, min_periods=2).mean()  # consensus stand-in
        z = (s - proxy)
        z = (z - z.mean()) / (z.std() + 1e-9)
        for ts, actual in s.items():
            if pd.isna(proxy.loc[ts]) or pd.isna(z.loc[ts]):
                continue
            rel_rows.append({
                "ts": pd.Timestamp(ts) + pd.Timedelta(hours=8.5),
                "indicator": indicator,
                "actual": round(float(actual), 2),
                "consensus": round(float(proxy.loc[ts]), 2),
                "surprise_z": round(float(z.loc[ts]), 3),
            })
    releases = pd.DataFrame(rel_rows).sort_values("ts").reset_index(drop=True)

    import yfinance as yf
    raw = yf.download(price_ticker, start=start, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError(f"No price data for {price_ticker!r}.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    prices = raw.rename(columns=str.lower)[["close"]].dropna()
    prices.index.name = "datetime"

    news = pd.DataFrame(columns=["ts", "headline", "source"])
    return MacroData(prices=prices, releases=releases, news=news, truth=None)
