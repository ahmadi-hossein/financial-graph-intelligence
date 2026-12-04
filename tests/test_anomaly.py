"""Detector and risk-engine tests."""

import pytest

from fgi import anomaly
from fgi.generate import Generator
from fgi.store import Store


@pytest.fixture(scope="module")
def frames():
    return Generator().run().frames()


def _ids(detections):
    return {d["payment_id"] for d in detections}


def test_duplicate_detector_recovers_planted(frames, tmp_path_factory):
    gt = Generator().run().ground_truth
    found = _ids(anomaly.detect_duplicate_payments(frames["payments"]))
    assert set(gt["duplicate_payments"]["payment_ids"]) <= found


def test_mismatch_detector_recovers_planted(frames):
    gt = Generator().run().ground_truth
    found = _ids(anomaly.detect_amount_mismatches(frames["payments"],
                                                  frames["invoices"]))
    assert set(gt["amount_mismatches"]["payment_ids"]) <= found


def test_delay_detector_recovers_planted(frames):
    gt = Generator().run().ground_truth
    found = _ids(anomaly.detect_settlement_delays(frames["payments"]))
    assert set(gt["settlement_delays"]["payment_ids"]) <= found


def test_detections_carry_evidence(frames):
    for det in anomaly.detect_duplicate_payments(frames["payments"]):
        assert det["detector"] == "duplicate_payment"
        assert det["evidence"] and det["severity"] in ("high", "medium", "low")


def test_isolation_forest_output_shape(frames):
    scores = anomaly.isolation_forest_scores(frames["payments"],
                                             frames["invoices"])
    assert len(scores) == len(frames["payments"])
    assert scores["anomaly_score"].between(0, 1).all()


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from fgi.generate import generate
    data_dir = tmp_path_factory.mktemp("data")
    generate(data_dir)
    return Store(data_dir)


def test_risk_report_for_hidden_link_company(store):
    gt = store.ground_truth["hidden_link"]
    report = store.company_risk(gt["company_a"])
    codes = [r["code"] for r in report["reasons"]]
    assert "COMMON_INDIRECT_OWNER" in codes
    assert "SHARED_DIRECTOR" in codes
    assert report["score"] >= 35
    assert report["recommended_actions"]
    assert 0.0 <= report["data_confidence"] <= 1.0
    assert "not an accusation" in report["disclaimer"]


def test_risk_report_for_churn_company(store):
    cid = store.ground_truth["management_churn"]["company_id"]
    report = store.company_risk(cid)
    codes = [r["code"] for r in report["reasons"]]
    assert codes == ["RAPID_MANAGEMENT_CHANGE"]


def test_cases_ranked_and_complete(store):
    cases = store.cases(min_score=25)
    scores = [c["score"] for c in cases]
    assert scores == sorted(scores, reverse=True)
    planted = {store.ground_truth["hidden_link"]["company_a"],
               store.ground_truth["hidden_link"]["company_b"],
               store.ground_truth["management_churn"]["company_id"],
               *store.ground_truth["ownership_cycle"]["companies"]}
    assert planted <= {c["company_id"] for c in cases}
