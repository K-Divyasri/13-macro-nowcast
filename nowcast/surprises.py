"""Macro **surprise** features — the structured half of the signal.

A surprise is ``actual − consensus`` (already z-scored upstream). What matters is
not just the latest number but how *fresh* it is, so each indicator's surprise is
decayed by its age at the moment of prediction. We also flip every surprise into
**risk-aligned** units via :data:`RISK_SIGN`, so a positive value always means
"risk-on" regardless of indicator — which is what makes the attribution panel
readable ("soft CPI +0.3, dovish Fed +0.4").

Point-in-time guarantee: each row uses ``merge_asof(direction="backward")``, so a
prediction stamped at ``asof`` can only ever see a release printed at or before
``asof``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nowcast.data import RISK_SIGN


def surprise_features(releases: pd.DataFrame, asof: pd.Series,
                      halflife_days: float = 10.0) -> pd.DataFrame:
    """Risk-aligned, age-decayed surprise per indicator at each ``asof`` time.

    ``asof`` is a Series of prediction timestamps (one per trading day). Returns a
    frame indexed like ``asof`` with one ``surp_<IND>`` column per indicator plus
    ``surp_combined`` (their sum).
    """
    asof_df = pd.DataFrame({"ts": pd.to_datetime(asof.to_numpy())})
    asof_df = asof_df.sort_values("ts").reset_index(drop=True)
    out = pd.DataFrame(index=range(len(asof_df)))

    for indicator in RISK_SIGN:
        rel = (releases[releases["indicator"] == indicator]
               [["ts", "surprise_z"]].sort_values("ts").reset_index(drop=True))
        if rel.empty:
            out[f"surp_{indicator}"] = 0.0
            continue
        merged = pd.merge_asof(asof_df, rel, on="ts", direction="backward")
        # Age is measured from the release date, so a stale print decays away.
        last_ts = pd.merge_asof(asof_df, rel.rename(columns={"ts": "rel_ts"}),
                                left_on="ts", right_on="rel_ts",
                                direction="backward")["rel_ts"]
        age = (asof_df["ts"] - last_ts).dt.total_seconds() / 86400.0
        decay = np.power(0.5, age / halflife_days)
        val = RISK_SIGN[indicator] * merged["surprise_z"].fillna(0.0) * decay.fillna(0.0)
        out[f"surp_{indicator}"] = val.to_numpy()

    out["surp_combined"] = out[[c for c in out.columns
                                if c.startswith("surp_")]].sum(axis=1)
    out.index = asof_df["ts"].to_numpy()
    return out
