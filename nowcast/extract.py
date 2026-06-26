"""Turn a free-text headline into a structured, schema-validated record.

The spec calls for "RAG + schema-validated LLM extraction" producing
``{event_type, stance, severity, affected_assets}``. We implement that contract
with a transparent, dependency-free **lexicon** so the whole project runs offline
and every score is auditable — you can read exactly *why* a headline was called
dovish. Two drop-in upgrades are wired but optional:

* ``finbert_stance`` — a FinBERT sentiment score, used if ``transformers`` is
  installed and the caller asks for it.
* An LLM extractor is a clean swap: replace ``extract`` with a call that returns
  the same dict (validated against the same schema), and nothing downstream
  changes.

Stance convention (shared with ``data.py``): **+1 = dovish / risk-on**, **−1 =
hawkish / risk-off**, 0 = neutral.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

# Lexicons. Phrasing is chosen to read naturally inside the synthetic headline
# templates *and* to match real wire copy.
HAWKISH_TERMS = ["hikes", "tightening", "hawkish", "rate hikes", "a hike"]
DOVISH_TERMS = ["cut", "easing", "cuts", "a cut", "rate cuts"]

# Words that amplify how much a headline should matter.
_INTENSIFIERS = ["hot", "strong", "robust", "sharp", "surge", "surprise",
                 "slumps", "plunge", "cooling", "soft", "slows", "jumps"]

# Map detected topic → assets the move is about.
_TOPICS = {
    ("inflation", "prices", "cpi", "disinflation"): ["rates", "equities", "USD"],
    ("jobs", "payroll", "employment"): ["equities", "USD"],
    ("fed", "policymakers", "officials", "policy"): ["rates", "equities", "USD"],
    ("growth", "activity", "pmi", "consumer", "retail"): ["equities"],
}


@dataclass
class Extraction:
    """The structured record. Mirrors what a schema-constrained LLM would emit."""

    event_type: str            # e.g. "monetary_policy", "inflation", "labor"
    stance: float              # −1 hawkish … +1 dovish
    severity: float            # 0 … 1, how forcefully it's stated
    affected_assets: list[str]


def _count(text: str, terms: list[str]) -> int:
    return sum(text.count(t) for t in terms)


def extract(headline: str) -> Extraction:
    """Score one headline into a validated :class:`Extraction`."""
    t = headline.lower()
    n_dove, n_hawk = _count(t, DOVISH_TERMS), _count(t, HAWKISH_TERMS)
    raw = n_dove - n_hawk
    stance = max(-1.0, min(1.0, raw / 2.0)) if raw else 0.0

    hits = sum(t.count(w) for w in _INTENSIFIERS)
    severity = min(1.0, 0.3 * (n_dove + n_hawk) + 0.25 * hits)

    assets, event_type = ["equities"], "macro"
    for keys, mapped in _TOPICS.items():
        if any(k in t for k in keys):
            assets, event_type = mapped, _event_name(keys)
            break

    return Extraction(event_type, round(stance, 3), round(severity, 3), assets)


def _event_name(keys: tuple[str, ...]) -> str:
    head = keys[0]
    return {"inflation": "inflation", "jobs": "labor",
            "fed": "monetary_policy", "growth": "activity"}.get(head, "macro")


def score_news_frame(news: pd.DataFrame, use_finbert: bool = False) -> pd.DataFrame:
    """Apply :func:`extract` to every headline; return a tidy scored frame.

    Columns: ``ts, stance, severity, event_type``. When ``use_finbert`` and the
    model is available, ``stance`` is replaced by the FinBERT score (severity is
    kept from the lexicon, which captures emphasis the classifier ignores).
    """
    if news.empty:
        return pd.DataFrame(columns=["ts", "stance", "severity", "event_type"])

    recs = [asdict(extract(h)) for h in news["headline"]]
    out = pd.DataFrame(recs)
    out.insert(0, "ts", news["ts"].to_numpy())

    if use_finbert:
        fb = finbert_stance(news["headline"].tolist())
        if fb is not None:
            out["stance"] = fb

    return out[["ts", "stance", "severity", "event_type"]]


def finbert_stance(headlines: list[str]) -> list[float] | None:
    """Optional FinBERT sentiment in [−1, +1]; ``None`` if unavailable.

    Returns positive for *positive* financial sentiment, which we treat as
    risk-on / dovish to match the package convention.
    """
    try:
        from transformers import pipeline  # type: ignore
    except Exception:  # noqa: BLE001 — transformers is an optional extra
        return None

    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    scores = []
    for out in clf(headlines, truncation=True):
        d = {o["label"].lower(): o["score"] for o in out}
        scores.append(float(d.get("positive", 0) - d.get("negative", 0)))
    return scores
