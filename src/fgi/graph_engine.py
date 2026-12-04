"""Engine 1 - Corporate Relationship Intelligence (graph engine).

Builds a NetworkX MultiDiGraph from the relational tables. This is the
in-code equivalent of the Neo4j model described in the blueprint:

  Nodes:  (:Company), (:Person), (:Address)
  Edges:  (:Person|:Company)-[:OWNS {share_pct}]->(:Company)
          (:Person)-[:DIRECTS {role}]->(:Company)
          (:Company)-[:LOCATED_AT]->(:Address)
          (:Company)-[:PAID {amount, payment_id}]->(:Company)

Provided analytics:
  * entity resolution of duplicate person records (same national id)
  * indirect ownership: all ownership paths between two companies and
    effective (multiplicative) stake of an ultimate owner
  * shared-director / shared-address detection
  * ownership cycle detection (layering / circular shareholding)
  * risk clusters: companies connected by strong relationship signals
  * money-flow path tracing over PAID edges
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import networkx as nx
import pandas as pd


def company_node(cid: int) -> str:
    return f"company:{cid}"


def person_node(pid: int) -> str:
    return f"person:{pid}"


def address_node(aid: int) -> str:
    return f"address:{aid}"


# --------------------------------------------------------------- entity resolution
def resolve_persons(persons: pd.DataFrame) -> dict[int, int]:
    """Map every person_id to its canonical person_id.

    Two records are the same real person when they share a national id.
    The lowest id in each group is canonical. Returns {person_id: canonical_id}.
    """
    mapping: dict[int, int] = {}
    by_national: dict[str, list[int]] = defaultdict(list)
    for _, row in persons.iterrows():
        by_national[str(row["national_id"])].append(int(row["person_id"]))
    for ids in by_national.values():
        canonical = min(ids)
        for pid in ids:
            mapping[pid] = canonical
    return mapping


# ------------------------------------------------------------------ graph build
def build_graph(companies: pd.DataFrame, persons: pd.DataFrame,
                addresses: pd.DataFrame, ownership: pd.DataFrame,
                directorships: pd.DataFrame, payments: pd.DataFrame,
                *, resolve: bool = True) -> nx.MultiDiGraph:
    """Build the relationship graph. Person ids are canonicalised first
    (entity resolution), so a duplicated person record cannot split a link."""
    canon = resolve_persons(persons) if resolve else {
        int(p): int(p) for p in persons["person_id"]}

    g = nx.MultiDiGraph()
    addr_by_id = addresses.set_index("address_id").to_dict("index")
    for _, c in companies.iterrows():
        cid = int(c["company_id"])
        g.add_node(company_node(cid), kind="company", name=c["name"],
                   registration_no=c["registration_no"], industry=c["industry"])
        aid = int(c["address_id"])
        a = addr_by_id[aid]
        g.add_node(address_node(aid), kind="address",
                   label=f"{a['street']} No. {a['plaque']}, {a['city']}")
        g.add_edge(company_node(cid), address_node(aid), rel="LOCATED_AT")
    for _, p in persons.iterrows():
        pid = canon[int(p["person_id"])]
        if not g.has_node(person_node(pid)):
            g.add_node(person_node(pid), kind="person", name=p["full_name"],
                       national_id=str(p["national_id"]))
    for _, o in ownership.iterrows():
        target = company_node(int(o["company_id"]))
        if o["owner_type"] == "person":
            src = person_node(canon[int(o["owner_id"])])
        else:
            src = company_node(int(o["owner_id"]))
        g.add_edge(src, target, rel="OWNS", share_pct=float(o["share_pct"]),
                   since=o["since"])
    for _, d in directorships.iterrows():
        g.add_edge(person_node(canon[int(d["person_id"])]),
                   company_node(int(d["company_id"])), rel="DIRECTS",
                   role=d["role"], start_date=d["start_date"],
                   end_date=d["end_date"] or None)
    for _, p in payments.iterrows():
        g.add_edge(company_node(int(p["payer_id"])),
                   company_node(int(p["payee_id"])), rel="PAID",
                   amount=int(p["amount"]), payment_id=int(p["payment_id"]),
                   payment_date=p["payment_date"])
    return g


# ------------------------------------------------------------- ownership logic
def _ownership_graph(g: nx.MultiDiGraph) -> nx.DiGraph:
    """Simple directed graph of OWNS edges (owner -> company)."""
    og = nx.DiGraph()
    for u, v, data in g.edges(data=True):
        if data.get("rel") == "OWNS":
            w = data["share_pct"] / 100.0
            # parallel edges (rare): keep the largest single stake
            if og.has_edge(u, v):
                og[u][v]["weight"] = max(og[u][v]["weight"], w)
            else:
                og.add_edge(u, v, weight=w)
    return og


def indirect_ownership_paths(g: nx.MultiDiGraph, company_a: int,
                             company_b: int, max_depth: int = 5) -> list[dict]:
    """Find how two companies are linked through ownership.

    Returns a list of link descriptions. Two kinds of links are reported:
      * common_owner: a node (person or company) that can reach BOTH
        companies through OWNS edges - with the path to each company;
      * chain: a direct ownership path from one company to the other.
    Each entry carries the effective stake along each path (product of
    share fractions), which is how indirect ownership is quantified.
    """
    og = _ownership_graph(g)
    a, b = company_node(company_a), company_node(company_b)
    links: list[dict] = []

    def path_stake(path: list[str]) -> float:
        stake = 1.0
        for u, v in zip(path, path[1:]):
            stake *= og[u][v]["weight"]
        return round(stake, 4)

    # chain: a owns ... b or b owns ... a
    for src, dst in ((a, b), (b, a)):
        if nx.has_path(og, src, dst):
            for path in nx.all_simple_paths(og, src, dst, cutoff=max_depth):
                if len(path) > 2:  # strictly indirect
                    links.append({
                        "type": "chain", "from": src, "to": dst,
                        "path": path, "effective_stake": path_stake(path),
                    })
    # common owner reaching both
    ancestors_a = nx.ancestors(og, a) if og.has_node(a) else set()
    ancestors_b = nx.ancestors(og, b) if og.has_node(b) else set()
    for common in sorted(ancestors_a & ancestors_b):
        pa = next(nx.all_simple_paths(og, common, a, cutoff=max_depth))
        pb = next(nx.all_simple_paths(og, common, b, cutoff=max_depth))
        links.append({
            "type": "common_owner", "owner": common,
            "path_to_a": pa, "path_to_b": pb,
            "effective_stake_a": path_stake(pa),
            "effective_stake_b": path_stake(pb),
        })
    return links


def hidden_common_owners(g: nx.MultiDiGraph, company_a: int,
                         company_b: int) -> list[dict]:
    """Common-owner links where the ownership is INDIRECT (hidden):
    at least one side reaches the common owner through an intermediate
    company (path of >= 2 OWNS edges). A directly shared shareholder is
    visible in any registry extract and is NOT a hidden link."""
    out = []
    for link in indirect_ownership_paths(g, company_a, company_b):
        if link["type"] == "common_owner" and (
                len(link["path_to_a"]) >= 3 or len(link["path_to_b"]) >= 3):
            out.append(link)
    return out


def effective_ownership(g: nx.MultiDiGraph, owner_node: str,
                        company_id: int) -> float:
    """Total effective stake of an owner in a company: sum over all
    ownership paths of the product of share fractions along the path."""
    og = _ownership_graph(g)
    target = company_node(company_id)
    if not (og.has_node(owner_node) and og.has_node(target)):
        return 0.0
    if not nx.has_path(og, owner_node, target):
        return 0.0
    total = 0.0
    for path in nx.all_simple_paths(og, owner_node, target, cutoff=6):
        stake = 1.0
        for u, v in zip(path, path[1:]):
            stake *= og[u][v]["weight"]
        total += stake
    return round(total, 4)


def ownership_cycles(g: nx.MultiDiGraph) -> list[list[str]]:
    """Circular shareholding structures in the ownership graph."""
    og = _ownership_graph(g)
    cycles = []
    for cycle in nx.simple_cycles(og):
        if len(cycle) >= 2:
            cycles.append(cycle)
    return cycles


# ------------------------------------------------------- shared-attribute links
def _companies_of(g: nx.MultiDiGraph, node: str, rel: str) -> set[int]:
    out = set()
    for _, v, data in g.edges(node, data=True):
        if data.get("rel") == rel and v.startswith("company:"):
            out.add(int(v.split(":")[1]))
    return out


def shared_directors(g: nx.MultiDiGraph, min_companies: int = 2) -> list[dict]:
    """Persons who direct at least `min_companies` companies."""
    result = []
    for node, data in g.nodes(data=True):
        if data.get("kind") != "person":
            continue
        companies = _companies_of(g, node, "DIRECTS")
        if len(companies) >= min_companies:
            result.append({
                "person": node, "person_name": data.get("name"),
                "companies": sorted(companies),
            })
    return sorted(result, key=lambda r: -len(r["companies"]))


def shared_addresses(g: nx.MultiDiGraph, min_companies: int = 2) -> list[dict]:
    """Addresses used by at least `min_companies` companies."""
    result = []
    for node, data in g.nodes(data=True):
        if data.get("kind") != "address":
            continue
        companies = set()
        for u, _, d in g.edges(data=True):
            if d.get("rel") == "LOCATED_AT" and _ == node:
                companies.add(int(u.split(":")[1]))
        if len(companies) >= min_companies:
            result.append({
                "address": node, "address_label": data.get("label"),
                "companies": sorted(companies),
            })
    return sorted(result, key=lambda r: -len(r["companies"]))


def shared_director_pairs(g: nx.MultiDiGraph) -> dict[tuple[int, int], list[str]]:
    """Map company pair -> persons directing both (current directorships)."""
    pairs: dict[tuple[int, int], list[str]] = defaultdict(list)
    for entry in shared_directors(g, min_companies=2):
        comps = entry["companies"]
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                pairs[(comps[i], comps[j])].append(entry["person"])
    return dict(pairs)


# ------------------------------------------------------------------ churn
def management_churn(directorships: pd.DataFrame, *, window_days: int = 90,
                     min_changes: int = 4) -> list[dict]:
    """Companies with >= `min_changes` directorship starts (any role counts
    appointments; CEO changes weighted in the risk engine) inside any
    sliding `window_days` window."""
    out = []
    df = directorships.copy()
    df["start"] = pd.to_datetime(df["start_date"]).dt.date
    for cid, grp in df.groupby("company_id"):
        starts = sorted(grp["start"])
        best = 0
        for i, s in enumerate(starts):
            count = sum(1 for t in starts[i:] if (t - s).days <= window_days)
            best = max(best, count)
        if best >= min_changes:
            ceo_starts = sorted(
                grp.loc[grp["role"] == "CEO", "start"])
            out.append({
                "company_id": int(cid), "max_appointments_in_window": best,
                "window_days": window_days,
                "ceo_appointments_total": len(ceo_starts),
            })
    return out


# ------------------------------------------------------------------ clusters
def risk_clusters(g: nx.MultiDiGraph) -> list[dict]:
    """Connected clusters of companies joined by STRONG links:
    shared director, common indirect owner, or an ownership cycle.
    (Shared address alone is weak and does not create a cluster.)"""
    proj = nx.Graph()
    companies = [n for n, d in g.nodes(data=True) if d.get("kind") == "company"]
    proj.add_nodes_from(companies)

    def cid(node: str) -> int:
        return int(node.split(":")[1])

    link_reasons: dict[tuple[int, int], list[str]] = defaultdict(list)
    for pair, persons in shared_director_pairs(g).items():
        proj.add_edge(company_node(pair[0]), company_node(pair[1]))
        link_reasons[pair].append(f"shared_director:{','.join(persons)}")

    comp_ids = [cid(c) for c in companies]
    for i in range(len(comp_ids)):
        for j in range(i + 1, len(comp_ids)):
            a, b = comp_ids[i], comp_ids[j]
            for link in hidden_common_owners(g, a, b):
                proj.add_edge(company_node(a), company_node(b))
                link_reasons[(a, b)].append(
                    f"hidden_common_owner:{link['owner']}")
                break

    for cycle in ownership_cycles(g):
        members = [cid(n) for n in cycle if n.startswith("company:")]
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pair = tuple(sorted((members[x], members[y])))
                proj.add_edge(company_node(pair[0]), company_node(pair[1]))
                link_reasons[pair].append("ownership_cycle")

    clusters = []
    for component in nx.connected_components(proj):
        if len(component) < 2:
            continue
        members = sorted(cid(n) for n in component)
        reasons = []
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                reasons.extend(link_reasons.get((members[x], members[y]), []))
        clusters.append({"companies": members, "link_reasons": sorted(set(reasons))})
    return sorted(clusters, key=lambda c: -len(c["companies"]))


# --------------------------------------------------------------- money flow
def trace_money_flow(g: nx.MultiDiGraph, source_company: int,
                     target_company: int, max_depth: int = 4) -> list[dict]:
    """All simple payment paths source -> target over PAID edges,
    with total amount along each path."""
    flow = nx.DiGraph()
    amounts: dict[tuple[str, str], int] = defaultdict(int)
    for u, v, data in g.edges(data=True):
        if data.get("rel") == "PAID":
            flow.add_edge(u, v)
            amounts[(u, v)] += int(data["amount"])
    src, dst = company_node(source_company), company_node(target_company)
    if not (flow.has_node(src) and flow.has_node(dst)):
        return []
    paths = []
    if nx.has_path(flow, src, dst):
        for path in nx.all_simple_paths(flow, src, dst, cutoff=max_depth):
            total = sum(amounts[(u, v)] for u, v in zip(path, path[1:]))
            paths.append({"path": path, "total_amount": total,
                          "hops": len(path) - 1})
    return sorted(paths, key=lambda p: p["hops"])


def ego_network(g: nx.MultiDiGraph, company_id: int, depth: int = 2) -> dict:
    """Nodes/edges around a company for API visualisation payloads."""
    centre = company_node(company_id)
    if centre not in g:
        return {"nodes": [], "edges": []}
    undirected = g.to_undirected()
    nodes = {centre}
    frontier = {centre}
    for _ in range(depth):
        nxt = set()
        for n in frontier:
            nxt.update(undirected.neighbors(n))
        nodes |= nxt
        frontier = nxt
    sub = g.subgraph(nodes)
    return {
        "nodes": [{"id": n, "kind": d.get("kind"), "label": d.get("name") or d.get("label")}
                  for n, d in sub.nodes(data=True)],
        "edges": [{"source": u, "target": v, "rel": d.get("rel"),
                   "share_pct": d.get("share_pct"), "amount": d.get("amount")}
                  for u, v, d in sub.edges(data=True)],
    }
