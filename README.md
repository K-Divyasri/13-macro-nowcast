# 🧭 Macro-Nowcast — a point-in-time signal from macro & news

Markets move on macro narrative — Fed, CPI, jobs, geopolitics — but that narrative
arrives as unstructured text and numbers scattered through the day. This project
turns the live news + economic-release stream into a **structured, backtestable,
near-term directional bias** for an index, and does it **without hindsight**: a
prediction stamped at time *t* is allowed to read only what was published at or
before *t*.

> ⚠️ **Educational project, not financial advice.**

---

## The honest result, up front

On realistic data you'll see **directional accuracy in the low 50s**, an AUC just
above 0.5, and a **modest Sharpe**. That's the truth about single-day macro
prediction — it's mostly noise. What *is* real and worth showing is the **event
study**: cumulative returns clearly separate by surprise sign around releases
(risk-on prints drift up, risk-off down) even when day-to-day calls look like a
coin flip. The hard, hireable part isn't a big number — it's *proving the small
edge is real and not an artifact of leakage.*

---

## How it stays honest

- **Point-in-time, enforced.** Every feature is built with
  `merge_asof(direction="backward")` and trailing windows that end at the
  prediction timestamp. `smoke_test.py` proves it: it rebuilds features from data
  truncated at a past date and checks the old feature row is byte-for-byte
  unchanged — if anything leaked the future, the test fails.
- **No scaling leak either.** The standardiser and model are refit on data
  strictly *before* each prediction, on an expanding walk-forward window.
- **Structured, auditable extraction.** Each headline becomes
  `{event_type, stance, severity, affected_assets}` via a transparent **lexicon**
  you can read — not a black box. FinBERT and an LLM extractor are wired as
  optional drop-ins behind the same schema.
- **Surprises, not vibes.** Signals are built from `actual − consensus`, flipped
  into risk-aligned units so the attribution panel reads in plain English.
- **It explains itself.** The latest call decomposes into named drivers
  ("dovish Fed +0.41, soft CPI +0.22, news tone +0.18") and links to the actual
  headlines behind the news driver.

---

## What's in it

- **Macro surprises** — per-indicator `actual − consensus`, z-scored, decayed by
  age, and risk-aligned (CPI, NFP, PMI, FOMC, retail sales).
- **News stance** — lexicon-scored hawkish/dovish tone over a trailing,
  severity-weighted, recency-decayed window.
- **Combined model** — logistic regression → P(next-day up) → position, evaluated
  walk-forward. Linear on purpose, so it stays explainable.
- **Event study** — cumulative abnormal returns around releases, split by surprise
  sign, with sample counts.
- **Attribution** — additive logit decomposition into readable drivers.

---

## Project structure

```
13-macro-nowcast/
├── app.py                # Streamlit UI: latest call, scorecard, event study, attribution
├── requirements.txt
├── smoke_test.py         # offline end-to-end + point-in-time leak test
├── Dockerfile
├── .env.example
└── nowcast/
    ├── data.py           # synthetic world (offline) + optional FRED real data
    ├── ingest.py         # assembles the point-in-time feature matrix
    ├── extract.py        # schema-validated headline extraction (lexicon; FinBERT optional)
    ├── surprises.py      # risk-aligned, age-decayed macro surprise features
    ├── model.py          # logistic nowcast + walk-forward evaluation
    ├── attribution.py    # decompose today's bias into named drivers
    └── metrics.py        # directional accuracy, AUC, strategy stats, event study
```

---

## Run it locally

```bash
cd 13-macro-nowcast

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

python smoke_test.py            # offline check + point-in-time proof
streamlit run app.py            # UI at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed, key-free first run.

---

## Use it from code

```python
from nowcast.data import make_synthetic
from nowcast.ingest import build_feature_frame
from nowcast.model import walk_forward
from nowcast.attribution import explain_latest

data = make_synthetic(n_days=750, seed=7)      # or load_fred_releases(api_key=...)
frame = build_feature_frame(data)
out = walk_forward(frame, train_frac=0.5, retrain_every=10)

print(out["metrics"])                          # dir. accuracy, AUC, Sharpe, drawdown
print(explain_latest(out)["sentence"])         # plain-English attribution of today
```

---

## Real data (optional)

The demo is fully synthetic and needs no keys. To run on real macro actuals:

1. Get a free FRED API key: <https://fred.stlouisfed.org/docs/api/api_key.html>
2. Put it in `.env` (copy `.env.example`) or paste it in the sidebar.

**Caveat, stated plainly:** FRED publishes *actuals*, not analyst consensus, so the
real-data path stands in a trailing rolling-forecast proxy for consensus and the
`surprise` is weaker than the genuine article. For production-grade surprises, plug
a real economic-calendar feed into `load_fred_releases` — the rest of the pipeline
doesn't change. The FRED path also has no news stream, so it runs surprise-only.

---

## Deploy it free

- **Streamlit Community Cloud** — free, no card. Point it at `app.py`; if the repo
  holds the whole `learning` folder, set the main file to
  `13-macro-nowcast/app.py` and copy `requirements.txt` to the repo root.
- **Hugging Face Spaces** (Streamlit SDK) — free, no card.
- **Docker** (`Dockerfile` included) on Render/Fly — reads `$PORT`.

The synthetic demo uses no paid APIs; the only free-tier cost is idle cold-start.

---

## Honest limitations

- Single index, single horizon (next-day). Multi-asset / multi-horizon is a clean
  extension — the feature frame already carries `affected_assets`.
- The lexicon scorer is deliberately simple; FinBERT/LLM extraction is the obvious
  upgrade and is already wired behind the same schema.
- Synthetic news is template-generated to exercise the pipeline end-to-end; on the
  FRED path there's no news, so swap in a real headline feed for the full signal.
- Past performance doesn't predict the future — especially at the low-50s edge this
  is honest about.

## Relationship to the rest of the repo

This is project **#13** in `../project-specs/`. It fuses the RAG/sentiment ideas
from `financial-doc-analyser` + `options-sentinel` with the anti-overfit discipline
of the **#08 backtesting framework**, and its features can feed the **#11 Algo Zoo**
model comparison.

## License
MIT — do whatever you like, no warranty.
