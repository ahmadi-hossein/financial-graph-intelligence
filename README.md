# Financial Graph Intelligence Platform — MVP Foundation

سامانه هوشمند کشف ریسک‌های مالی، تحلیل شبکه‌های مالکیت و ردیابی جریان وجوه

A B2B decision-support platform for banks, financial institutions, audit
firms, holdings and compliance units. It combines **graph analytics**,
**machine learning** and (in a later phase) **document intelligence** to:

1. map corporate ownership / relationship networks,
2. detect anomalous financial behaviour,
3. produce an **explainable per-case risk report** for a human analyst.

> **Standing rule (from the product proposal):** the output is an
> analytical alert for a human analyst — never an accusation. Every risk
> score ships with human-readable reasons, the underlying evidence, and
> a data-confidence note. All data in this repository is **synthetic**.

See **TECHNICAL_BLUEPRINT.md** for the full architecture, data models,
algorithms, API design, security model and roadmap.

## Live demos and code

| Where | Link |
|---|---|
| GitHub repository | _to be filled after deployment_ |
| Hugging Face Space | _to be filled after deployment_ |
| Streamlit web app | _to be filled after deployment_ |
| Kaggle notebook | _to be filled after deployment_ |

The same `app.py` + `requirements.txt` at the repository root power both
the Hugging Face Space (Streamlit SDK) and the Streamlit Community Cloud
app. The Kaggle notebook (`kaggle/financial-graph-intelligence-demo.ipynb`)
is a self-contained version of the same pipeline - it inlines the code
instead of importing the package, and ships with its outputs executed.

## Run the web app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app generates the synthetic dataset in-memory (fixed seed), builds
the relationship graph, runs the detectors, and lets you browse every
company's explainable risk report and relationship network.

## What is implemented (MVP foundation)

| Engine | Status |
|---|---|
| 1. Corporate Relationship Intelligence (NetworkX graph) | ✅ implemented |
| 2. Financial Anomaly Detection (Isolation Forest + rule detectors) | ✅ implemented |
| 3. Document Intelligence (OCR / LLM / RAG) | ⏸ deferred by design (blueprint only) |
| 4. Risk Intelligence & Explainability (case scoring) | ✅ implemented |

Plus: a deterministic synthetic-data generator with **planted risk
scenarios** (hidden indirect ownership + shared director, duplicate
payments, invoice/payment amount mismatches, abnormal settlement
delays, rapid management changes, a circular ownership structure,
duplicate person records) and an evaluation script that measures the
detectors against those planted ground-truth labels.

## Quick start

```bash
cd ~/workspace/projects/financial-graph-intelligence
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

# 1. generate the synthetic dataset into data/
PYTHONPATH=src .venv/bin/python -m fgi.generate data

# 2. evaluate detectors + graph engine against the planted ground truth
PYTHONPATH=src .venv/bin/python scripts/evaluate.py data

# 3. run the API
PYTHONPATH=src FGI_DATA_DIR=data .venv/bin/uvicorn fgi.api:app --port 8000
#    -> http://127.0.0.1:8000/docs   (interactive OpenAPI)

# 4. run the tests
.venv/bin/python -m pytest -q
```

## API (summary)

| Endpoint | Returns |
|---|---|
| `GET /companies` | all companies with risk score/band |
| `GET /companies/{id}` | one company with risk summary |
| `GET /companies/{id}/network?depth=2` | ego network nodes/edges for visualisation |
| `GET /companies/{id}/risk` | full explainable risk report (score, reasons, evidence, actions, data confidence) |
| `GET /cases?min_score=15` | ranked review-case summaries |
| `GET /cases/{case_id}` | one full case, e.g. `CASE-0048` |

## Layout

```
TECHNICAL_BLUEPRINT.md   architecture, models, algorithms, roadmap
app.py                   Streamlit web app (HF Spaces / Streamlit Cloud)
requirements.txt         web-app dependencies
kaggle/                  self-contained demo notebook (executed outputs)
src/fgi/generate.py      synthetic data generator + planted scenarios
src/fgi/graph_engine.py  Engine 1: relationship graph analytics
src/fgi/anomaly.py       Engine 2: Isolation Forest + rule detectors
src/fgi/risk.py          Engine 4: explainable case scoring
src/fgi/store.py         loads data, builds graph, runs detectors
src/fgi/api.py           FastAPI app
scripts/evaluate.py      precision/recall vs planted ground truth
tests/                   pytest suite (generator, graph, detectors, API)
data/                    generated CSVs + ground_truth.json
```
