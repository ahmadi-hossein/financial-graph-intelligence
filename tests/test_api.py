"""API tests using FastAPI's TestClient against a generated dataset."""

import pytest
from fastapi.testclient import TestClient

from fgi import api
from fgi.generate import generate
from fgi.store import Store


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("apidata")
    generate(data_dir)
    store = Store(data_dir)
    import fgi.store as store_mod
    store_mod._store = store  # seed the cache used by the API's get_store
    return TestClient(api.app)


@pytest.fixture(scope="module")
def gt(tmp_path_factory):
    import json
    from pathlib import Path
    # regenerate deterministically to read the same ground truth
    d = tmp_path_factory.mktemp("gt")
    return generate(d)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_companies_listed_with_risk(client):
    r = client.get("/companies")
    assert r.status_code == 200
    body = r.json()
    assert len(body) >= 50
    assert all("risk_score" in c for c in body)


def test_company_network(client, gt):
    cid = gt["hidden_link"]["company_a"]
    r = client.get(f"/companies/{cid}/network")
    assert r.status_code == 200
    body = r.json()
    ids = {n["id"] for n in body["nodes"]}
    assert f"company:{cid}" in ids
    assert f"company:{gt['hidden_link']['holding_company']}" in ids
    assert any(e["rel"] == "OWNS" for e in body["edges"])


def test_company_risk_endpoint(client, gt):
    cid = gt["hidden_link"]["company_b"]
    r = client.get(f"/companies/{cid}/risk")
    assert r.status_code == 200
    body = r.json()
    assert body["company_id"] == cid
    assert "COMMON_INDIRECT_OWNER" in [x["code"] for x in body["reasons"]]


def test_cases_endpoints(client, gt):
    r = client.get("/cases", params={"min_score": 25})
    assert r.status_code == 200
    cases = r.json()
    assert cases and cases[0]["score"] >= cases[-1]["score"]
    case_id = next(c["case_id"] for c in cases
                   if c["company_id"] == gt["hidden_link"]["company_a"])
    r2 = client.get(f"/cases/{case_id}")
    assert r2.status_code == 200
    assert r2.json()["case_id"] == case_id
    assert r2.json()["reasons"] and r2.json()["recommended_actions"]


def test_missing_company_404(client):
    assert client.get("/companies/99999").status_code == 404
    assert client.get("/cases/CASE-9999").status_code == 404
