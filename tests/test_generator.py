"""Generator tests: the planted scenarios must exist in the data and in
the ground truth, and generation must be deterministic."""

import json
from pathlib import Path

import pandas as pd
import pytest

from fgi.generate import Generator, generate


@pytest.fixture(scope="module")
def gen():
    return Generator().run()


def test_deterministic(tmp_path):
    gt1 = generate(tmp_path / "a")
    gt2 = generate(tmp_path / "b")
    assert gt1 == gt2
    for name in ("companies", "payments", "ownership"):
        d1 = pd.read_csv(Path(tmp_path) / "a" / f"{name}.csv")
        d2 = pd.read_csv(Path(tmp_path) / "b" / f"{name}.csv")
        pd.testing.assert_frame_equal(d1, d2)


def test_ground_truth_has_all_scenarios(gen):
    gt = gen.ground_truth
    for key in ("hidden_link", "ownership_cycle", "duplicate_payments",
                "amount_mismatches", "settlement_delays", "management_churn",
                "duplicate_persons"):
        assert key in gt, key
    assert len(gt["duplicate_payments"]["payment_ids"]) == 6
    assert len(gt["amount_mismatches"]["payment_ids"]) == 6
    assert len(gt["settlement_delays"]["payment_ids"]) == 6


def test_hidden_link_structure(gen):
    """(a) alpha and beta share NO direct owner; the link runs through
    the holding company, and they share a director."""
    gt = gen.ground_truth["hidden_link"]
    own = pd.DataFrame(gen.ownership)
    for comp in (gt["company_a"], gt["company_b"]):
        owners = own[own["company_id"] == comp]
        corp = owners[owners["owner_type"] == "company"]
        assert list(corp["owner_id"]) == [gt["holding_company"]]
    dirs = pd.DataFrame(gen.directorships)
    a_dirs = set(dirs[dirs["company_id"] == gt["company_a"]]["person_id"])
    b_dirs = set(dirs[dirs["company_id"] == gt["company_b"]]["person_id"])
    assert gt["shared_director_person"] in a_dirs & b_dirs


def test_duplicate_payments_really_duplicate(gen):
    """(b) each planted duplicate id points at a payment whose invoice
    already has an earlier payment."""
    gt = gen.ground_truth["duplicate_payments"]["payment_ids"]
    pay = pd.DataFrame(gen.payments).set_index("payment_id")
    for pid in gt:
        invoice_id = pay.loc[pid, "invoice_id"]
        siblings = pay[pay["invoice_id"] == invoice_id]
        assert len(siblings) >= 2


def test_amount_mismatches_really_mismatch(gen):
    """(c) planted mismatch payments differ from their invoice by >5%."""
    gt = gen.ground_truth["amount_mismatches"]["payment_ids"]
    pay = pd.DataFrame(gen.payments).set_index("payment_id")
    inv = pd.DataFrame(gen.invoices).set_index("invoice_id")
    for pid in gt:
        invoiced = inv.loc[pay.loc[pid, "invoice_id"], "amount"]
        assert abs(pay.loc[pid, "amount"] - invoiced) / invoiced > 0.05


def test_settlement_delays_are_extreme(gen):
    """(d) planted delays are far above the population median."""
    gt = gen.ground_truth["settlement_delays"]["payment_ids"]
    pay = pd.DataFrame(gen.payments)
    median = pay["settlement_delay_days"].median()
    planted = pay[pay["payment_id"].isin(gt)]["settlement_delay_days"]
    assert planted.min() >= 45 and planted.min() > 5 * median


def test_management_churn_planted(gen):
    """(e) the churn company has 5 CEO appointments inside 60 days."""
    gt = gen.ground_truth["management_churn"]
    dirs = pd.DataFrame(gen.directorships)
    rows = dirs[(dirs["company_id"] == gt["company_id"]) & (dirs["role"] == "CEO")]
    assert len(rows) == 5
    starts = pd.to_datetime(rows["start_date"])
    assert (starts.max() - starts.min()).days <= 60
