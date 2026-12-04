"""Data store: loads the generated CSVs once, builds the graph, runs the
detectors and prepares the risk context shared by the API and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import anomaly, graph_engine as ge, risk

TABLES = ["companies", "persons", "addresses", "ownership",
          "directorships", "contracts", "invoices", "payments"]


class Store:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.data: dict[str, pd.DataFrame] = {
            name: pd.read_csv(self.data_dir / f"{name}.csv") for name in TABLES
        }
        gt_path = self.data_dir / "ground_truth.json"
        self.ground_truth = (json.loads(gt_path.read_text(encoding="utf-8"))
                             if gt_path.exists() else {})
        self.graph = ge.build_graph(
            self.data["companies"], self.data["persons"],
            self.data["addresses"], self.ownership_frame(),
            self.data["directorships"], self.data["payments"])
        results = anomaly.run_all_detectors(self.data["payments"],
                                            self.data["invoices"])
        self.detections = {k: v for k, v in results.items()
                           if k != "isolation_forest"}
        self.if_scores = results["isolation_forest"]
        self.ctx = risk.build_context(self.data, self.graph, self.detections,
                                      self.if_scores)

    def ownership_frame(self) -> pd.DataFrame:
        return self.data["ownership"]

    # ------------------------------------------------------------ queries
    def companies(self) -> list[dict]:
        out = []
        for rec in self.data["companies"].to_dict("records"):
            cid = int(rec["company_id"])
            report = risk.company_risk(cid, self.ctx)
            out.append({**rec, "risk_score": report["score"],
                        "risk_band": report["band"]})
        return out

    def company(self, company_id: int) -> dict | None:
        for rec in self.companies():
            if rec["company_id"] == company_id:
                return rec
        return None

    def network(self, company_id: int, depth: int = 2) -> dict:
        return ge.ego_network(self.graph, company_id, depth=depth)

    def company_risk(self, company_id: int) -> dict | None:
        if company_id not in self.ctx["companies_by_id"]:
            return None
        return risk.company_risk(company_id, self.ctx)

    def cases(self, min_score: int = 15) -> list[dict]:
        return risk.all_cases(self.ctx, min_score=min_score)

    def case(self, case_id: str) -> dict | None:
        for c in self.cases(min_score=0):
            if c["case_id"] == case_id:
                return c
        return None


_store: Store | None = None


def get_store(data_dir: str | Path = "data") -> Store:
    global _store
    if _store is None:
        _store = Store(data_dir)
    return _store
