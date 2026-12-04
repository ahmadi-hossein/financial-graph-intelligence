"""FastAPI surface for the Financial Graph Intelligence MVP.

Run:  uvicorn fgi.api:app --reload        (after `python -m fgi.generate`)
or:   python -m fgi.api                   (uses FGI_DATA_DIR, default ./data)

Endpoints:
  GET /companies                    all companies with their risk summary
  GET /companies/{id}               one company with its risk summary
  GET /companies/{id}/network       ego network (nodes/edges) around a company
  GET /companies/{id}/risk          full explainable risk report for a company
  GET /cases                        review cases (score >= threshold), ranked
  GET /cases/{case_id}              one full case (e.g. CASE-0048)

Every risk payload carries the standing disclaimer: an analytical alert
for a human analyst, never an accusation.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query

from .store import Store, get_store

app = FastAPI(
    title="Financial Graph Intelligence Platform",
    version="0.1.0",
    description="Graph + ML financial risk intelligence (synthetic data MVP). "
                "Outputs are analytical alerts for human analysts.",
)


def store() -> Store:
    return get_store(os.environ.get("FGI_DATA_DIR", "data"))


@app.get("/health")
def health() -> dict:
    s = store()
    return {"status": "ok", "companies": len(s.data["companies"]),
            "payments": len(s.data["payments"])}


@app.get("/companies")
def list_companies() -> list[dict]:
    return store().companies()


@app.get("/companies/{company_id}")
def get_company(company_id: int) -> dict:
    rec = store().company(company_id)
    if rec is None:
        raise HTTPException(404, f"company {company_id} not found")
    return rec


@app.get("/companies/{company_id}/network")
def get_network(company_id: int, depth: int = Query(2, ge=1, le=3)) -> dict:
    s = store()
    if s.company(company_id) is None:
        raise HTTPException(404, f"company {company_id} not found")
    return s.network(company_id, depth=depth)


@app.get("/companies/{company_id}/risk")
def get_company_risk(company_id: int) -> dict:
    report = store().company_risk(company_id)
    if report is None:
        raise HTTPException(404, f"company {company_id} not found")
    return report


@app.get("/cases")
def list_cases(min_score: int = Query(15, ge=0, le=100)) -> list[dict]:
    return [{k: c[k] for k in ("case_id", "company_id", "company_name",
                               "score", "band", "data_confidence")}
            for c in store().cases(min_score=min_score)]


@app.get("/cases/{case_id}")
def get_case(case_id: str) -> dict:
    case = store().case(case_id)
    if case is None:
        raise HTTPException(404, f"case {case_id} not found")
    return case


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
