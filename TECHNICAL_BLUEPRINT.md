# Technical Blueprint — Financial Graph Intelligence Platform

**سامانه هوشمند کشف ریسک‌های مالی، تحلیل شبکه‌های مالکیت و ردیابی جریان وجوه**

Version 0.1 (MVP foundation) · Status: Engines 1, 2 and 4 implemented and
evaluated on synthetic data; Engine 3 deferred (see §10).

**Product rule that constrains everything below:** the platform produces
*analytical alerts for a human analyst*. A risk score is a triage
priority — never a probability of wrongdoing and never an accusation.
Every score ships with reason codes, the concrete evidence behind each
reason, a recommended human action, and a data-confidence value.

---

## 1. System architecture

```mermaid
flowchart LR
    subgraph Sources["Data sources (per deployment, authorised only)"]
        REG["Company registry extracts"]
        BANK["Bank / ERP transactions (licensed)"]
        DOCS["Contracts, invoices, waybills"]
        SANC["Official sanctions / watch lists"]
    end
    subgraph Ingest["Ingestion & storage"]
        ETL["Ingestion jobs (Python)<br/>validation, dedup, entity resolution"]
        PG[("PostgreSQL<br/>system of record")]
        NEO[("Neo4j<br/>relationship graph")]
        SYNC["Graph sync<br/>(change-data-capture / batch)"]
        PG --> SYNC --> NEO
    end
    subgraph Engines["Intelligence engines"]
        G["Engine 1: Corporate Relationship<br/>Intelligence (graph analytics)"]
        A["Engine 2: Financial Anomaly<br/>Detection (IF + rules)"]
        D["Engine 3: Document Intelligence<br/>(OCR + LLM/RAG) — DEFERRED"]
        R["Engine 4: Risk Intelligence &<br/>Explainability (case builder)"]
    end
    subgraph Serve["Serving"]
        API["FastAPI REST API<br/>RBAC + audit trail"]
        UI["Analyst dashboard (React)<br/>graph explorer + case queue"]
    end
    Sources --> ETL --> PG
    NEO --> G
    PG --> A
    DOCS --> D
    G --> R
    A --> R
    D -.-> R
    R --> API --> UI
    MON["Monitoring: MLflow, Prometheus, Grafana<br/>model & data drift"] -.-> Engines
```

**MVP realisation of this diagram (what runs today):** the relational
tables are CSV files produced by the synthetic generator; the graph lives
in memory as a NetworkX `MultiDiGraph` (the exact in-code equivalent of
the Neo4j model in §3); the API is the FastAPI app in `src/fgi/api.py`.
The interfaces between layers (table schemas, graph schema, detector
output shape, case shape) are the production contracts, so swapping CSV →
PostgreSQL and NetworkX → Neo4j does not change engine code semantics.

---

## 2. Relational data model (PostgreSQL-oriented)

System of record. All tables carry `created_at`/`updated_at` in
production; the MVP CSVs omit them for brevity.

| Table | Key columns | Notes |
|---|---|---|
| `companies` | `company_id PK`, `name`, `registration_no UNIQUE`, `industry`, `address_id FK`, `founded_year`, `declared_capital` | one row per legal entity |
| `persons` | `person_id PK`, `full_name`, `national_id` | raw records; duplicates resolved at graph-build time (§4) |
| `addresses` | `address_id PK`, `street`, `plaque`, `city` | normalised so address-sharing is a join, not string matching |
| `ownership` | `owner_type ('company'|'person')`, `owner_id`, `company_id FK`, `share_pct`, `since` | shareholding edges; a company's shares should sum to ≤ 100 |
| `directorships` | `person_id FK`, `company_id FK`, `role`, `start_date`, `end_date NULL` | history kept (end-dated rows) so churn is computable |
| `contracts` | `contract_id PK`, `buyer_id FK`, `seller_id FK`, `amount`, `signed_date`, `due_days` | commercial agreements |
| `invoices` | `invoice_id PK`, `contract_id FK`, `issuer_id`, `payer_id`, `amount`, `issue_date` | issued against a contract |
| `payments` | `payment_id PK`, `invoice_id FK`, `payer_id`, `payee_id`, `amount`, `payment_date`, `due_date`, `settlement_date`, `settlement_delay_days`, `channel` | one row per executed payment; settlement fields support the delay detector |

Indexes (production): `payments(invoice_id)`, `payments(payer_id, payment_date)`,
`ownership(company_id)`, `ownership(owner_type, owner_id)`,
`directorships(company_id, start_date)`, `persons(national_id)`.

---

## 3. Graph model (Neo4j-oriented; NetworkX equivalent in the MVP)

```
(:Company {company_id, name, registration_no, industry})
(:Person  {person_id, name, national_id})            -- canonical, post-resolution
(:Address {address_id, label})

(:Person|:Company)-[:OWNS {share_pct, since}]->(:Company)
(:Person)-[:DIRECTS {role, start_date, end_date}]->(:Company)
(:Company)-[:LOCATED_AT]->(:Address)
(:Company)-[:PAID {amount, payment_id, payment_date}]->(:Company)
```

MVP mapping: node ids are strings `company:<id>`, `person:<id>`,
`address:<id>`; relationships are edge attributes `rel` on a
`MultiDiGraph` (parallel `PAID` edges preserved). Cypher equivalents of
the MVP's core queries are one-liners, e.g. indirect owners of a company:
`MATCH (o)-[:OWNS*1..5]->(c:Company {company_id:$id}) RETURN o`.

**Sync approach (production):** PostgreSQL is the source of truth. A
sync job (batch in the MVP's spirit; change-data-capture via logical
replication / Debezium at scale) projects the five relationship-bearing
tables into Neo4j with idempotent `MERGE` statements keyed by the
relational PKs. The graph is a *derived, rebuildable* store: it can be
dropped and rebuilt from PostgreSQL at any time, which keeps recovery
and schema evolution simple. The MVP's `build_graph()` is exactly this
projection, with CSVs standing in for the tables.

---

## 4. Entity resolution

Duplicate person records (same person, two registry extracts, spelling
variants) would silently split every person-based link. MVP rule
(deterministic, auditable): records sharing a `national_id` are the same
person; the lowest `person_id` is canonical; all graph edges are
rewritten to the canonical id at build time (`resolve_persons`).
Production path: blocking on national id + fuzzy name matching
(Jaro-Winkler / embedding similarity) with a human review queue for
borderline pairs; ER quality is a tracked KPI (§9). Family relationship
or name similarity alone is **never** used as a risk signal (proposal §10).

---

## 5. Engine 1 — Corporate Relationship Intelligence (implemented)

Algorithms (all in `src/fgi/graph_engine.py`):

* **Indirect ownership resolution.** On the directed OWNS graph, find
  (i) *chains* A → … → B and (ii) *common owners* that reach two
  companies. The **effective stake** along a path is the product of the
  share fractions; an owner's total effective stake in a company is the
  sum over all simple paths (depth ≤ 6). A common-owner link counts as
  **hidden** only if at least one side is reached through an intermediate
  company (path ≥ 2 edges) — a directly shared shareholder is visible in
  any registry extract and is not scored.
* **Shared-director / shared-address detection.** Persons directing ≥ 2
  companies; addresses used by ≥ 2 companies. Address-sharing alone is a
  weak signal (registered agents) and is weighted accordingly.
* **Cycle detection.** `simple_cycles` on the OWNS graph finds circular
  shareholding (A owns B owns C owns A), a classic layering pattern that
  hides the ultimate owner.
* **Layering depth.** Longest OWNS path into a company; deep chains
  (> 3 layers) are reported as evidence inside the common-owner reason.
* **Risk clusters.** Company–company projection over *strong* links only
  (shared director, hidden common owner, ownership cycle); connected
  components of size ≥ 2 become clusters that analysts review together.
* **Money-flow path tracing.** All simple paths (≤ 4 hops) over `PAID`
  edges between two companies, with the summed amount per path — used to
  show *how* money could travel between two apparently unrelated parties.
* **Management churn.** Sliding-window count of directorship
  appointments per company (MVP: ≥ 4 starts within 90 days flags).

## 6. Engine 2 — Financial Anomaly Detection (implemented)

**Rule detectors** (`src/fgi/anomaly.py`) — transparent, each returns
structured evidence:

| Detector | Rule | Severity |
|---|---|---|
| Duplicate payment | same invoice paid more than once; or identical payer/payee/amount repeated ≤ 7 days apart on different invoices | high / medium |
| Amount mismatch | \|paid − invoiced\| / invoiced > 5% | high if > 20% |
| Settlement delay | delay > max(21 days, median + 6·MAD·1.4826) over the portfolio | high if > 2× threshold |

**Isolation Forest** — 200 trees over per-payment features:
`log_amount`, `settlement_delay_days`, `amount_ratio` (paid ÷ invoiced),
`payer_amount_z` (robust z-score vs the payer's own history),
`is_round_amount`. Output is a normalised score in [0, 1] plus an
outlier flag at 8% contamination. The IF is a *recall net* for unnamed
patterns; it never produces a case on its own — the risk engine only
uses the per-company outlier share (≥ 25% of a company's payments, with
≥ 8 payments, adds a capped contribution).

**Production additions (blueprint):** supervised gradient boosting
(XGBoost) once labelled outcomes exist; an autoencoder variant for
sequence-level behaviour; temporal detectors (burstiness, dormant-account
activation). All models versioned in MLflow with drift monitoring (§8).

## 7. Engine 4 — Risk scoring design (implemented)

Transparent weighted sum of capped signal contributions (auditable by
design; weights in `risk.WEIGHTS`):

| Reason code | Points | Cap | Meaning |
|---|---|---|---|
| `COMMON_INDIRECT_OWNER` | 25 per distinct hidden ultimate owner | 50 | hidden control through ≥ 2 layers |
| `OWNERSHIP_CYCLE` | 25 | — | circular shareholding |
| `RAPID_MANAGEMENT_CHANGE` | 25 | — | ≥ 4 appointments / 90 days |
| `DUPLICATE_PAYMENT` | 15 each | 30 | company involved in a duplicate payment |
| `SHARED_DIRECTOR` | 12 each | 24 | director shared with another company |
| `AMOUNT_MISMATCH` | 12 each | 24 | paid ≠ invoiced beyond 5% |
| `SETTLEMENT_DELAY` | 10 each | 20 | extreme settlement delay |
| `IN_RISK_CLUSTER` | 10 | — | member of a strong-link cluster |
| `HIGH_ANOMALY_SHARE` | 10 | — | ≥ 25% of payments are IF outliers |
| `SHARED_ADDRESS_ONLY` | 4 | — | address shared with ≥ 2 other companies |

Bands: ≥ 60 high · 35–59 medium · 15–34 low · < 15 minimal.
Each reason carries: human-readable explanation, evidence object (ids,
paths, amounts, stakes), and a mapped **recommended human action**.

**Calibration note (important):** these weights are expert-set triage
weights, *not* fitted probabilities. The score answers "what should an
analyst look at first", not "how likely is wrongdoing". Before any
production use, weights must be calibrated on labelled historical cases
(e.g. logistic regression / Platt scaling over the same signal features),
and the UI must keep showing the disclaimer that ships in every API
payload today.

**Data confidence:** per company, the fraction of expected data present
(address, directors, ownership, transactions, registration) in [0, 1],
with a note naming what is missing — a strong signal on thin data must
read differently from the same signal on complete data.

## 8. API design (implemented subset + production notes)

Implemented (FastAPI, OpenAPI at `/docs`):

```
GET /health
GET /companies                                  -> [{company_id, name, ..., risk_score, risk_band}]
GET /companies/{id}                             -> company + risk summary
GET /companies/{id}/network?depth=2             -> {nodes:[{id,kind,label}], edges:[{source,target,rel,share_pct,amount}]}
GET /companies/{id}/risk                        -> case report (below)
GET /cases?min_score=15                         -> [{case_id, company_id, company_name, score, band, data_confidence}]
GET /cases/{case_id}                            -> full case report
```

Case report shape (mirrors the proposal's sample case FI-2026-001):

```json
{
  "case_id": "CASE-0048", "company_id": 48, "company_name": "Arman Trading 101",
  "score": 47, "band": "medium",
  "disclaimer": "Analytical alert for human review. ... not an accusation.",
  "reasons": [{"code": "COMMON_INDIRECT_OWNER", "points": 25,
               "explanation": "Hidden common owner person:81 ...",
               "evidence": {"owner": "person:81", "path_to_a": [...],
                            "effective_stake_a": 0.595}}],
  "recommended_actions": ["Verify the ownership chain ..."],
  "data_confidence": 1.0, "data_confidence_note": "All expected data sources are present."
}
```

Production additions: `POST /cases/{id}/decision` (analyst disposition —
the human-in-the-loop record), `GET /graph/paths?from=&to=`,
`POST /ingest/batches`, pagination, and per-tenant API keys.

**Security / RBAC / audit (blueprint; demo API is unauthenticated):**
roles `admin` (ingestion, user management), `analyst` (read cases,
record decisions), `auditor` (read-only incl. audit log), `api-client`
(read-only, scoped). Every read of a case and every decision is written
to an append-only audit trail (who, what, when, before/after). Data
encrypted in transit (TLS) and at rest; field-level masking of national
ids for non-privileged roles; on-premise deployment supported (the
target customers will not send financial data to a third-party cloud).

**Drift monitoring:** input-distribution drift (PSI per feature) and
score-distribution drift are computed on each ingestion batch; a PSI
> 0.2 on any detector feature raises a model-health alert in
Grafana and freezes automatic weight changes. Detector precision is
re-measured against analyst dispositions (the labels the human loop
produces), which is also the training signal for the supervised phase.

## 9. Evaluation plan & measured MVP results

KPIs from the proposal, and how the MVP measures them (all numbers below
are **actual output** of `scripts/evaluate.py` on the generated dataset:
53 companies, 97 persons, 187 payments, 106 ownership edges):

| Proposal KPI | MVP measurement | Result |
|---|---|---|
| Precision / recall of anomaly detection | planted payment-level labels, per detector | duplicates P=1.000 R=1.000 · mismatches P=1.000 R=1.000 · delays P=1.000 R=1.000 · combined F1=1.000, 0 false positives |
| False-positive rate | FP / all payments | 0.0000 (rules) |
| — (ML layer) | Isolation Forest recall on the union of planted anomalous payments | 10/18 = 0.556 (15 outliers flagged at 8% contamination) |
| Entity-resolution quality | planted duplicate person record merged to canonical id | recovered correctly |
| Graph correctness | planted structures recovered: hidden link, shared director, ownership cycle, management churn | all found; computed effective stakes 0.595 / 0.5525 exactly match the planted 0.85×0.70 / 0.85×0.65 |
| Money-flow tracing | paths between the hidden-link pair | 4 paths found (incl. the planted direct payment) |
| Case quality | planted risk companies (6) surfaced at score ≥ 25 | 6/6; the hidden-link pair scores 47/47, the holding 35, the cycle trio 85 each, the churn company 25 |
| Processing time per case | full scoring of one company | ≈ 22 ms average (whole store build incl. graph + detectors ≈ 1 s) |

**Honesty caveats.** (1) Perfect rule-detector scores are expected on
this synthetic data: normal payments are generated so they never violate
the rules the detectors encode. This validates the *plumbing*, not
real-world precision — that requires the pilot with authorised real data
(proposal §13). (2) The IF recall of 0.556 is the honest, un-tuned
number; tuning contamination per deployment is a Phase-3 task.
(3) Risk-score distribution on this dataset: median 34, 5 companies
≥ 60, 6 below 15 — the weights are uncalibrated triage weights (§7).

## 10. Roadmap — proposal phases vs current state

| Phase (proposal) | Scope | State |
|---|---|---|
| 1 · Weeks 1–3: Research & Data Modeling | data model, risk scenarios, synthetic dataset | ✅ **done in this foundation** (schema §2–3, generator + 7 planted scenario families) |
| 2 · Weeks 4–7: Graph Intelligence | ownership network, indirect links, clusters | ✅ **core done** (Engine 1); next: Neo4j projection + graph UI, GNN link prediction (research track) |
| 3 · Weeks 8–11: Anomaly Detection | transaction anomaly models | ✅ **core done** (Engine 2: rules + IF); next: supervised XGBoost on analyst labels, temporal detectors, per-deployment threshold calibration |
| 4 · Weeks 12–15: Document Intelligence | OCR + structured extraction, contract↔payment matching | ⏸ **deferred by design** — highest dependence on real data/OCR quality; blueprint only (architecture §1, Engine 3). MVP hook: amount-mismatch detector already consumes the *output* such an engine would produce (invoice vs payment), so integration is a data-source swap |
| 5 · Weeks 16–20: Enterprise MVP | dashboard, API, reporting, pilot deployment | 🟡 **API done** (read-only); next: analyst dashboard (React + graph explorer), case-decision workflow, RBAC + audit trail, Docker packaging, pilot with one audit firm (go-to-market starts with audit/forensic firms, not central banks — proposal §11) |

**Validation gates before heavy investment (proposal §13):** 10 customer
interviews (willingness to pay), one PoC on authorised data (data
sufficiency), and a time/accuracy comparison against the customer's
current manual process. The sales path is PoC → Pilot → Enterprise
Contract → Annual License.
