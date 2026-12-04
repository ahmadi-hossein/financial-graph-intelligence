#!/usr/bin/env python
"""Evaluation: detectors vs the planted ground truth.

Measures, per detector and combined:
  precision / recall / F1 against the payment ids planted by the
  generator, the false-positive count, and (for the graph engine)
  whether the planted hidden link, the shared director, the ownership
  cycle and the management churn were recovered. Also reports the
  Isolation Forest's recall on the union of planted anomalous payments.

Run:  python scripts/evaluate.py [data_dir]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fgi import graph_engine as ge          # noqa: E402
from fgi.store import Store                 # noqa: E402


def prf(flagged: set[int], truth: set[int]) -> tuple[float, float, float, int]:
    tp = len(flagged & truth)
    fp = len(flagged - truth)
    fn = len(truth - flagged)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, fp


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    t0 = time.perf_counter()
    store = Store(data_dir)
    load_s = time.perf_counter() - t0
    gt = store.ground_truth
    det = store.detections

    print("=" * 68)
    print("FINANCIAL GRAPH INTELLIGENCE - EVALUATION vs PLANTED GROUND TRUTH")
    print("=" * 68)
    print(f"Dataset: {len(store.data['companies'])} companies, "
          f"{len(store.data['persons'])} persons, "
          f"{len(store.data['payments'])} payments, "
          f"{len(store.data['ownership'])} ownership edges")
    print(f"Store build (graph + detectors + risk context): {load_s:.2f}s")

    print("\n-- Rule detectors (payment level) " + "-" * 34)
    combined_flagged: set[int] = set()
    combined_truth: set[int] = set()
    for name, key in (("duplicate_payment", "duplicate_payments"),
                      ("amount_mismatch", "amount_mismatches"),
                      ("settlement_delay", "settlement_delays")):
        flagged = {d["payment_id"] for d in det[name]}
        truth = set(gt[key]["payment_ids"])
        p, r, f1, fp = prf(flagged, truth)
        combined_flagged |= flagged
        combined_truth |= truth
        print(f"{name:18s} flagged={len(flagged):3d} truth={len(truth)} "
              f"precision={p:.3f} recall={r:.3f} f1={f1:.3f} fp={fp}")
    p, r, f1, fp = prf(combined_flagged, combined_truth)
    print(f"{'COMBINED RULES':18s} flagged={len(combined_flagged):3d} "
          f"truth={len(combined_truth)} precision={p:.3f} recall={r:.3f} "
          f"f1={f1:.3f} fp={fp}")
    print(f"False-positive rate over all payments: "
          f"{fp / len(store.data['payments']):.4f}")

    print("\n-- Isolation Forest (planted-anomaly recall) " + "-" * 22)
    if_flagged = set(int(x) for x in
                     store.if_scores.loc[store.if_scores["is_outlier"],
                                         "payment_id"])
    tp = len(if_flagged & combined_truth)
    print(f"IF outliers={len(if_flagged)} of {len(store.data['payments'])} "
          f"payments; planted anomalies caught={tp}/{len(combined_truth)} "
          f"(recall={tp / len(combined_truth):.3f})")

    print("\n-- Graph engine recovery of planted structures " + "-" * 17)
    hl = gt["hidden_link"]
    links = ge.indirect_ownership_paths(store.graph, hl["company_a"],
                                        hl["company_b"])
    common = [l for l in links if l["type"] == "common_owner"]
    print(f"hidden link (companies {hl['company_a']} & {hl['company_b']}): "
          f"{'FOUND' if common else 'MISSED'} "
          f"({len(common)} common-owner link(s))")
    owner_node = f"person:{hl['hidden_owner_person']}"
    ultimate = next((l for l in common if l["owner"] == owner_node), None)
    if ultimate:
        ok = (abs(ultimate["effective_stake_a"] - hl["effective_stake_a"]) < 1e-6
              and abs(ultimate["effective_stake_b"] - hl["effective_stake_b"]) < 1e-6)
        print(f"  ultimate owner {owner_node} effective stakes: "
              f"a={ultimate['effective_stake_a']}, b={ultimate['effective_stake_b']} "
              f"(planted {hl['effective_stake_a']:.4f} / "
              f"{hl['effective_stake_b']:.4f}) -> {'MATCH' if ok else 'MISMATCH'}")
    pairs = ge.shared_director_pairs(store.graph)
    key = tuple(sorted((hl["company_a"], hl["company_b"])))
    print(f"shared director on the hidden-link pair: "
          f"{'FOUND ' + str(pairs[key]) if key in pairs else 'MISSED'}")
    cycles = ge.ownership_cycles(store.graph)
    planted_cycle = {f"company:{c}" for c in gt["ownership_cycle"]["companies"]}
    cycle_found = any(planted_cycle <= set(c) for c in cycles)
    print(f"ownership cycle: {'FOUND' if cycle_found else 'MISSED'} "
          f"({len(cycles)} cycle(s) total)")
    churn = {c["company_id"] for c in
             ge.management_churn(store.data["directorships"])}
    print(f"management churn company {gt['management_churn']['company_id']}: "
          f"{'FOUND' if gt['management_churn']['company_id'] in churn else 'MISSED'}")
    mapping = ge.resolve_persons(store.data["persons"])
    dup = gt["duplicate_persons"][0]
    print(f"entity resolution (person {dup['variant_id']} -> canonical "
          f"{dup['canonical_id']}): "
          f"{'OK' if mapping[dup['variant_id']] == dup['canonical_id'] else 'FAILED'}")
    flow = ge.trace_money_flow(store.graph, hl["company_a"], hl["company_b"])
    print(f"money-flow paths company {hl['company_a']} -> {hl['company_b']}: "
          f"{len(flow)} path(s)")

    print("\n-- Risk cases " + "-" * 53)
    t0 = time.perf_counter()
    cases = store.cases(min_score=15)
    per_case_ms = (time.perf_counter() - t0) / max(1, len(store.ctx["companies_by_id"])) * 1000
    print(f"{len(cases)} cases at score >= 15; "
          f"avg full scoring time per company: {per_case_ms:.1f} ms")
    for c in cases[:8]:
        print(f"  {c['case_id']}  score={c['score']:3d} ({c['band']})  "
              f"confidence={c['data_confidence']:.2f}  {c['company_name']}  "
              f"top reasons: {[r['code'] for r in c['reasons'][:3]]}")
    planted_flagged = {hl["company_a"], hl["company_b"],
                       gt["management_churn"]["company_id"],
                       *gt["ownership_cycle"]["companies"]}
    case_companies = {c["company_id"] for c in store.cases(min_score=25)}
    print(f"planted risk companies surfaced at score>=25: "
          f"{len(planted_flagged & case_companies)}/{len(planted_flagged)}")


if __name__ == "__main__":
    main()
