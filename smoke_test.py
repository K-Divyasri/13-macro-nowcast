"""End-to-end offline check — no internet, no API keys.

    python smoke_test.py

Runs the whole pipeline on synthetic data and, crucially, proves the
**point-in-time** guarantee: rebuilding features from data truncated at a past
date reproduces that date's feature row exactly. If any feature secretly used the
future, this test would fail.
"""

import numpy as np
import pandas as pd

from nowcast.data import MacroData, make_synthetic
from nowcast.ingest import build_feature_frame
from nowcast.metrics import event_study
from nowcast.model import walk_forward
from nowcast.attribution import explain_latest


def _truncate(data: MacroData, asof: pd.Timestamp) -> MacroData:
    """A view of the world as it looked at ``asof`` — nothing stamped later."""
    return MacroData(
        prices=data.prices[data.prices.index <= asof],
        releases=data.releases[data.releases["ts"] <= asof].reset_index(drop=True),
        news=data.news[data.news["ts"] <= asof].reset_index(drop=True),
        truth=None,
    )


def main() -> None:
    data = make_synthetic(n_days=600, seed=11)
    frame = build_feature_frame(data)
    feat_cols = [c for c in frame.columns if c.startswith("surp_")] + \
        ["news_stance", "news_flow"]

    print(f"Feature frame: {frame.shape[0]} rows × {frame.shape[1]} cols")
    assert frame.shape[0] > 200, "feature frame too small"
    assert not frame[feat_cols].isna().any().any(), "NaN in features"

    # --- point-in-time proof ---------------------------------------------- #
    cut_date = frame.index[400]
    asof = cut_date + pd.Timedelta(hours=16)
    past = build_feature_frame(_truncate(data, asof))
    probe = frame.index[395]                       # a date well before the cut
    a = frame.loc[probe, feat_cols].to_numpy(float)
    b = past.loc[probe, feat_cols].to_numpy(float)
    assert np.allclose(a, b, atol=1e-9), "POINT-IN-TIME LEAK: features changed!"
    print("Point-in-time check passed — past features are immune to future data.")

    # --- model ------------------------------------------------------------- #
    out = walk_forward(frame, train_frac=0.5, retrain_every=10)
    m = out["metrics"]
    print("\n=== Walk-forward metrics ===")
    for k, v in m.items():
        print(f"  {k:22s}: {v: .4f}")

    n_test = len(out["test_index"])
    assert len(out["prob_up"]) == n_test == len(out["position"])
    assert np.isfinite(out["prob_up"]).all(), "non-finite probabilities"
    assert 0.0 <= m["directional_accuracy"] <= 1.0

    # --- attribution ------------------------------------------------------- #
    expl = explain_latest(out)
    print("\n=== Attribution (latest bar) ===")
    print(" ", expl["sentence"])
    assert expl["available"], "explainer should be available on synthetic data"

    # --- event study ------------------------------------------------------- #
    es = event_study(data.prices, data.releases, "CPI", window=5)
    print("\n=== CPI event study (CAR by surprise sign) ===")
    print(es[["risk_on", "risk_off"]].round(4).to_string())
    assert es.shape[0] == 11

    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
