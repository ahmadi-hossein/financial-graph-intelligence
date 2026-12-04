"""Engine 4 - Risk Intelligence & Explainability.

Combines graph signals (Engine 1) and anomaly detections (Engine 2) into
a per-company case report:

  * score 0-100 (a triage priority for a human analyst - explicitly NOT
    a probability of wrongdoing; see the calibration note in the blueprint)
  * reason codes, each with a human-readable explanation and the concrete
    evidence behind it
  * a recommended human action
  * a data-confidence value (how complete the underlying data is), so an
    analyst can tell a strong signal on thin data from a strong signal on
    complete data

Scoring is a transparent weighted sum of capped signal contributions -
deliberately simple and auditable for the MVP. Weights live in WEIGHTS.
"""

from __future__ import annotations

from . import graph_engine as ge

WEIGHTS = {
    "COMMON_INDIRECT_OWNER": 25,     # per distinct hidden ultimate owner, capped
    "COMMON_INDIRECT_OWNER_CAP": 50,
    "SHARED_DIRECTOR": 12,           # per shared-director link, capped
    "SHARED_DIRECTOR_CAP": 24,
    "OWNERSHIP_CYCLE": 25,
    "IN_RISK_CLUSTER": 10,
    "DUPLICATE_PAYMENT": 15,         # per involved duplicate, capped
    "DUPLICATE_PAYMENT_CAP": 30,
    "AMOUNT_MISMATCH": 12,
    "AMOUNT_MISMATCH_CAP": 24,
    "SETTLEMENT_DELAY": 10,
    "SETTLEMENT_DELAY_CAP": 20,
    "RAPID_MANAGEMENT_CHANGE": 25,
    "HIGH_ANOMALY_SHARE": 10,        # >=25% of the company's payments are IF outliers
    "SHARED_ADDRESS_ONLY": 4,        # weak signal, small weight
}

ACTIONS = {
    "COMMON_INDIRECT_OWNER": "Verify the ownership chain and the ultimate "
                             "beneficial owner against registry documents.",
    "SHARED_DIRECTOR": "Confirm the shared director's role and mandate in "
                       "both companies with HR/registry records.",
    "OWNERSHIP_CYCLE": "Map the circular shareholding and confirm it is a "
                       "legitimate group structure with the compliance unit.",
    "DUPLICATE_PAYMENT": "Check the duplicate payment against the invoice "
                         "and bank statement; recover if paid twice in error.",
    "AMOUNT_MISMATCH": "Reconcile the paid amount with the contract and "
                       "invoice; request the missing documentation.",
    "SETTLEMENT_DELAY": "Review the settlement history with the counterparty "
                        "and confirm the reason for the delay in writing.",
    "RAPID_MANAGEMENT_CHANGE": "Review the management-change filings and the "
                               "reasons recorded for the rapid turnover.",
    "HIGH_ANOMALY_SHARE": "Sample this company's payments manually and check "
                          "whether the unusual pattern has a business reason.",
    "SHARED_ADDRESS_ONLY": "Confirm whether the shared address is a registered "
                           "agent address or an actual shared office.",
    "IN_RISK_CLUSTER": "Review this case together with the other cases in "
                       "the same relationship cluster.",
}


def _band(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 35:
        return "medium"
    if score >= 15:
        return "low"
    return "minimal"


def data_confidence(company_id: int, ctx: dict) -> tuple[float, str]:
    """Completeness of the data behind a company's case, 0..1 + note.

    Checks: address known, at least one director, ownership information
    present, at least one transaction, registration data present."""
    checks = []
    comp = ctx["companies_by_id"].get(company_id, {})
    checks.append(("address known", bool(comp.get("address_id"))))
    checks.append(("has directors",
                   company_id in ctx["companies_with_directors"]))
    checks.append(("ownership known",
                   company_id in ctx["companies_with_ownership"]))
    checks.append(("has transactions",
                   company_id in ctx["companies_with_payments"]))
    checks.append(("registration data", bool(comp.get("registration_no"))))
    score = sum(1 for _, ok in checks if ok) / len(checks)
    missing = [name for name, ok in checks if not ok]
    note = ("All expected data sources are present." if not missing else
            "Missing or empty: " + ", ".join(missing) +
            ". Treat signals with extra caution.")
    return round(score, 2), note


def build_context(data: dict, graph, detections: dict,
                  if_scores) -> dict:
    """Precompute shared lookups used by the risk engine."""
    companies = data["companies"]
    ctx = {
        "companies_by_id": {int(r["company_id"]): r
                            for r in companies.to_dict("records")},
        "companies_with_directors": set(
            int(x) for x in data["directorships"]["company_id"].unique()),
        "companies_with_ownership": set(
            int(x) for x in data["ownership"]["company_id"].unique()),
        "companies_with_payments": set(
            int(x) for x in data["payments"]["payer_id"].unique()) | set(
            int(x) for x in data["payments"]["payee_id"].unique()),
        "graph": graph,
        "detections": detections,
        "if_scores": if_scores,
        "shared_director_pairs": ge.shared_director_pairs(graph),
        "shared_addresses": ge.shared_addresses(graph),
        "cycles": ge.ownership_cycles(graph),
        "clusters": ge.risk_clusters(graph),
        "churn": {c["company_id"]: c for c in
                  ge.management_churn(data["directorships"])},
    }
    # company -> cluster index
    ctx["cluster_of"] = {}
    for idx, cluster in enumerate(ctx["clusters"]):
        for cid in cluster["companies"]:
            ctx["cluster_of"][cid] = idx
    # company -> anomaly detections it is involved in
    involved: dict[int, list[dict]] = {}
    for det_type in ("duplicate_payment", "amount_mismatch", "settlement_delay"):
        for det in detections[det_type]:
            for cid in {det["payer_id"], det["payee_id"]}:
                involved.setdefault(cid, []).append(det)
    ctx["anomalies_by_company"] = involved
    # company -> IF outlier share (only meaningful with enough payments)
    pay = data["payments"][["payment_id", "payer_id", "payee_id"]].copy()
    merged = pay.merge(if_scores, on="payment_id", how="left")
    outlier_share: dict[int, float] = {}
    for cid in ctx["companies_by_id"]:
        rows = merged[(merged["payer_id"] == cid) | (merged["payee_id"] == cid)]
        if len(rows) >= 8:
            outlier_share[cid] = float(rows["is_outlier"].mean())
    ctx["if_outlier_share"] = outlier_share
    return ctx


def company_risk(company_id: int, ctx: dict) -> dict:
    """Full explainable risk report for one company."""
    g = ctx["graph"]
    reasons: list[dict] = []
    score = 0

    def add(code: str, points: int, explanation: str, evidence: dict) -> None:
        nonlocal score
        score += points
        reasons.append({"code": code, "points": points,
                        "explanation": explanation, "evidence": evidence})

    # --- graph signals -------------------------------------------------
    # Hidden (indirect) common owners, grouped by ultimate owner so one
    # hidden controller produces one reason, however many companies it
    # links this company to. Directly shared shareholders are visible in
    # any registry extract and are deliberately NOT scored here.
    by_owner: dict[str, dict] = {}
    for other in ctx["companies_by_id"]:
        if other == company_id:
            continue
        for link in ge.hidden_common_owners(g, company_id, other):
            entry = by_owner.setdefault(link["owner"], {
                "owner": link["owner"], "counterparties": [],
                "example": link})
            entry["counterparties"].append(other)
    cio_used = 0
    for owner, entry in by_owner.items():
        if cio_used >= WEIGHTS["COMMON_INDIRECT_OWNER_CAP"]:
            break
        pts = min(WEIGHTS["COMMON_INDIRECT_OWNER"],
                  WEIGHTS["COMMON_INDIRECT_OWNER_CAP"] - cio_used)
        cio_used += pts
        link = entry["example"]
        add("COMMON_INDIRECT_OWNER", pts,
            f"Hidden common owner {owner} indirectly controls both this "
            f"company and company(ies) {entry['counterparties']} through "
            f"intermediate companies. Example chain: "
            f"{' -> '.join(link['path_to_a'])} (effective stake "
            f"{link['effective_stake_a']:.1%}) and "
            f"{' -> '.join(link['path_to_b'])} (effective stake "
            f"{link['effective_stake_b']:.1%}). The companies look "
            f"independent but are controlled through the same chain.",
            {"owner": owner, "counterparties": entry["counterparties"],
             "path_to_a": link["path_to_a"], "path_to_b": link["path_to_b"],
             "effective_stake_a": link["effective_stake_a"],
             "effective_stake_b": link["effective_stake_b"]})

    sd_points = 0
    for (a, b), persons in ctx["shared_director_pairs"].items():
        if company_id in (a, b) and sd_points < WEIGHTS["SHARED_DIRECTOR_CAP"]:
            other = b if a == company_id else a
            pts = min(WEIGHTS["SHARED_DIRECTOR"],
                      WEIGHTS["SHARED_DIRECTOR_CAP"] - sd_points)
            sd_points += pts
            add("SHARED_DIRECTOR", pts,
                f"Shares director(s) {', '.join(persons)} with company {other}.",
                {"other_company": other, "persons": persons})

    cycle_members = {int(n.split(':')[1]) for cyc in ctx["cycles"]
                     for n in cyc if n.startswith("company:")}
    if company_id in cycle_members:
        add("OWNERSHIP_CYCLE", WEIGHTS["OWNERSHIP_CYCLE"],
            "Part of a circular ownership structure: following OWNS edges "
            "from this company eventually returns to it, which hides the "
            "ultimate owner.", {"cycle_members": sorted(cycle_members)})

    if company_id in ctx["cluster_of"]:
        cluster = ctx["clusters"][ctx["cluster_of"][company_id]]
        add("IN_RISK_CLUSTER", WEIGHTS["IN_RISK_CLUSTER"],
            f"Belongs to relationship cluster {ctx['cluster_of'][company_id]} "
            f"with companies {cluster['companies']} via "
            f"{'; '.join(cluster['link_reasons'])}.",
            {"cluster_companies": cluster["companies"],
             "link_reasons": cluster["link_reasons"]})

    for entry in ctx["shared_addresses"]:
        if company_id in entry["companies"] and len(entry["companies"]) >= 3:
            add("SHARED_ADDRESS_ONLY", WEIGHTS["SHARED_ADDRESS_ONLY"],
                f"Registered at an address shared with "
                f"{len(entry['companies']) - 1} other companies "
                f"({entry['address_label']}). Weak signal on its own.",
                {"address": entry["address"],
                 "companies": entry["companies"]})
            break

    if company_id in ctx["churn"]:
        ch = ctx["churn"][company_id]
        add("RAPID_MANAGEMENT_CHANGE", WEIGHTS["RAPID_MANAGEMENT_CHANGE"],
            f"{ch['max_appointments_in_window']} directorship appointments "
            f"within {ch['window_days']} days "
            f"({ch['ceo_appointments_total']} CEO appointments in total) - "
            f"an unusually rapid management turnover.",
            {"appointments_in_window": ch["max_appointments_in_window"],
             "window_days": ch["window_days"]})

    # --- anomaly signals -------------------------------------------------
    caps = {"duplicate_payment": ("DUPLICATE_PAYMENT", 0),
            "amount_mismatch": ("AMOUNT_MISMATCH", 0),
            "settlement_delay": ("SETTLEMENT_DELAY", 0)}
    for det in ctx["anomalies_by_company"].get(company_id, []):
        code, used = caps[det["detector"]]
        cap = WEIGHTS[code + "_CAP"]
        if used >= cap:
            continue
        pts = min(WEIGHTS[code], cap - used)
        caps[det["detector"]] = (code, used + pts)
        role = "payer" if det["payer_id"] == company_id else "payee"
        add(code, pts,
            f"Involved as {role} in a {det['detector'].replace('_', ' ')} "
            f"signal on payment {det['payment_id']}: {det['evidence']}.",
            {"payment_id": det["payment_id"], "detector": det["detector"],
             "evidence": det["evidence"]})

    share = ctx["if_outlier_share"].get(company_id, 0.0)
    if share >= 0.25:
        add("HIGH_ANOMALY_SHARE", WEIGHTS["HIGH_ANOMALY_SHARE"],
            f"{share:.0%} of this company's payments are statistical "
            f"outliers (Isolation Forest) - an unusually high share.",
            {"if_outlier_share": round(share, 3)})

    score = min(100, score)
    reasons.sort(key=lambda r: -r["points"])
    confidence, conf_note = data_confidence(company_id, ctx)
    actions = []
    for r in reasons:
        action = ACTIONS.get(r["code"])
        if action and action not in actions:
            actions.append(action)
    comp = ctx["companies_by_id"][company_id]
    return {
        "case_id": f"CASE-{company_id:04d}",
        "company_id": company_id,
        "company_name": comp["name"],
        "score": score,
        "band": _band(score),
        "disclaimer": "Analytical alert for human review. This score is a "
                      "triage priority, not a probability of wrongdoing "
                      "and not an accusation.",
        "reasons": reasons,
        "recommended_actions": actions[:4],
        "data_confidence": confidence,
        "data_confidence_note": conf_note,
    }


def all_cases(ctx: dict, min_score: int = 15) -> list[dict]:
    """Case reports for every company at or above `min_score`,
    highest score first."""
    cases = [company_risk(cid, ctx) for cid in ctx["companies_by_id"]]
    cases = [c for c in cases if c["score"] >= min_score]
    return sorted(cases, key=lambda c: -c["score"])
