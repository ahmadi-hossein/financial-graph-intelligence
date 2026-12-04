"""Engine 2 - Financial Anomaly Detection.

Two complementary layers:

  1. Transparent RULE detectors - each mirrors a named risk scenario from
     the proposal and returns structured evidence an analyst can verify:
       * duplicate payments (same invoice paid more than once, or an
         identical payer/payee/amount payment within a few days)
       * contract/invoice vs payment amount mismatch
       * settlement-delay outliers (robust threshold from the data itself)
  2. Isolation Forest over per-payment features - catches unusual
     combinations the rules do not name. Its output is a score, never a
     verdict; the risk engine combines it with the rule evidence.

Every detection is a dict: {detector, payment_id(s), companies, severity,
evidence{...}}. Nothing here accuses anyone - these are review signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MISMATCH_RATIO = 0.05        # >5% difference invoice vs paid = mismatch
DUPLICATE_WINDOW_DAYS = 7    # identical repeat payment inside this window


# --------------------------------------------------------------------- rules
def detect_duplicate_payments(payments: pd.DataFrame) -> list[dict]:
    """Flag repeat payments: (i) more than one payment for the same
    invoice; (ii) identical payer/payee/amount on different invoices
    within DUPLICATE_WINDOW_DAYS."""
    detections: list[dict] = []
    df = payments.copy()
    df["payment_date"] = pd.to_datetime(df["payment_date"])

    for invoice_id, grp in df.groupby("invoice_id"):
        if len(grp) > 1:
            ids = sorted(int(x) for x in grp["payment_id"])
            for dup_id in ids[1:]:
                row = grp.loc[grp["payment_id"] == dup_id].iloc[0]
                detections.append({
                    "detector": "duplicate_payment",
                    "payment_id": dup_id,
                    "related_payment_ids": ids,
                    "payer_id": int(row["payer_id"]),
                    "payee_id": int(row["payee_id"]),
                    "severity": "high",
                    "evidence": {
                        "invoice_id": int(invoice_id),
                        "payments_for_invoice": len(grp),
                        "amount": int(row["amount"]),
                        "reason": "same invoice paid more than once",
                    },
                })
    seen_pairs: set[tuple[int, int]] = set()
    df_sorted = df.sort_values("payment_date")
    for (payer, payee, amount), grp in df_sorted.groupby(
            ["payer_id", "payee_id", "amount"]):
        if len(grp) < 2:
            continue
        rows = list(grp.itertuples())
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                gap = (rows[j].payment_date - rows[i].payment_date).days
                pair = (int(rows[i].payment_id), int(rows[j].payment_id))
                if 0 <= gap <= DUPLICATE_WINDOW_DAYS and pair not in seen_pairs:
                    # skip if already explained by the same-invoice rule
                    if rows[i].invoice_id == rows[j].invoice_id:
                        continue
                    seen_pairs.add(pair)
                    detections.append({
                        "detector": "duplicate_payment",
                        "payment_id": pair[1],
                        "related_payment_ids": list(pair),
                        "payer_id": int(payer), "payee_id": int(payee),
                        "severity": "medium",
                        "evidence": {
                            "amount": int(amount), "gap_days": int(gap),
                            "reason": "identical payer/payee/amount repeated "
                                      "within a few days on different invoices",
                        },
                    })
    return detections


def detect_amount_mismatches(payments: pd.DataFrame,
                             invoices: pd.DataFrame) -> list[dict]:
    """Paid amount differs from the invoice amount by more than
    MISMATCH_RATIO (relative)."""
    inv = invoices.set_index("invoice_id")["amount"].to_dict()
    detections = []
    for _, p in payments.iterrows():
        invoiced = inv.get(int(p["invoice_id"]))
        if invoiced is None or invoiced == 0:
            continue
        ratio = abs(int(p["amount"]) - int(invoiced)) / int(invoiced)
        if ratio > MISMATCH_RATIO:
            detections.append({
                "detector": "amount_mismatch",
                "payment_id": int(p["payment_id"]),
                "payer_id": int(p["payer_id"]), "payee_id": int(p["payee_id"]),
                "severity": "high" if ratio > 0.2 else "medium",
                "evidence": {
                    "invoice_id": int(p["invoice_id"]),
                    "invoiced_amount": int(invoiced),
                    "paid_amount": int(p["amount"]),
                    "difference_ratio": round(float(ratio), 3),
                },
            })
    return detections


def settlement_delay_threshold(payments: pd.DataFrame) -> float:
    """Robust outlier threshold for settlement delay:
    median + 6 * MAD (scaled), with a floor of 21 days."""
    delays = payments["settlement_delay_days"].astype(float)
    median = float(delays.median())
    mad = float((delays - median).abs().median()) or 1.0
    return max(21.0, median + 6 * 1.4826 * mad)


def detect_settlement_delays(payments: pd.DataFrame) -> list[dict]:
    threshold = settlement_delay_threshold(payments)
    detections = []
    for _, p in payments.iterrows():
        delay = int(p["settlement_delay_days"])
        if delay > threshold:
            detections.append({
                "detector": "settlement_delay",
                "payment_id": int(p["payment_id"]),
                "payer_id": int(p["payer_id"]), "payee_id": int(p["payee_id"]),
                "severity": "high" if delay > 2 * threshold else "medium",
                "evidence": {
                    "settlement_delay_days": delay,
                    "threshold_days": round(threshold, 1),
                    "due_date": p["due_date"],
                    "settlement_date": p["settlement_date"],
                },
            })
    return detections


# ------------------------------------------------------- isolation forest
def payment_features(payments: pd.DataFrame,
                     invoices: pd.DataFrame) -> pd.DataFrame:
    """Per-payment feature matrix for the Isolation Forest."""
    inv = invoices.set_index("invoice_id")["amount"].to_dict()
    df = payments.copy()
    df["amount_ratio"] = df.apply(
        lambda r: int(r["amount"]) / max(1, inv.get(int(r["invoice_id"]), int(r["amount"]))),
        axis=1)
    payer_median = df.groupby("payer_id")["amount"].transform("median")
    payer_mad = (df["amount"] - payer_median).abs().groupby(
        df["payer_id"]).transform("median").replace(0, np.nan)
    df["payer_amount_z"] = ((df["amount"] - payer_median) / payer_mad).fillna(0.0)
    df["log_amount"] = np.log1p(df["amount"].astype(float))
    df["is_round_amount"] = (df["amount"] % 10_000_000 == 0).astype(float)
    return df[["payment_id", "log_amount", "settlement_delay_days",
               "amount_ratio", "payer_amount_z", "is_round_amount"]]


def isolation_forest_scores(payments: pd.DataFrame, invoices: pd.DataFrame,
                            *, contamination: float = 0.08,
                            random_state: int = 42) -> pd.DataFrame:
    """Returns payment_id + anomaly_score in [0,1] (higher = more unusual)
    + is_outlier flag from an Isolation Forest."""
    feats = payment_features(payments, invoices)
    X = feats.drop(columns=["payment_id"]).astype(float)
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=random_state)
    model.fit(X)
    raw = -model.score_samples(X)          # higher = more anomalous
    lo, hi = raw.min(), raw.max()
    norm = (raw - lo) / (hi - lo) if hi > lo else raw * 0
    out = pd.DataFrame({
        "payment_id": feats["payment_id"].astype(int),
        "anomaly_score": np.round(norm, 4),
        "is_outlier": model.predict(X) == -1,
    })
    return out


def run_all_detectors(payments: pd.DataFrame,
                      invoices: pd.DataFrame) -> dict:
    """Run every detector; returns detections grouped by type plus the
    Isolation Forest score table."""
    return {
        "duplicate_payment": detect_duplicate_payments(payments),
        "amount_mismatch": detect_amount_mismatches(payments, invoices),
        "settlement_delay": detect_settlement_delays(payments),
        "isolation_forest": isolation_forest_scores(payments, invoices),
    }
