"""Financial Graph Intelligence Platform - Streamlit web app.

Runs the MVP pipeline (Engines 1, 2 and 4) end to end in the browser:

  1. generate the deterministic synthetic dataset (fixed seed),
  2. build the corporate relationship graph,
  3. run the anomaly detectors,
  4. score every company and show the explainable risk report,
     including a plot of the selected company's relationship
     neighbourhood.

Run from the repository root:   streamlit run app.py

Everything shown is SYNTHETIC data. Every output is an analytical
alert for a human analyst - never an accusation.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

# Make the src-layout package importable with no installation step,
# so the app runs from the repo root on Streamlit Cloud / HF Spaces.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from fgi import anomaly, graph_engine as ge, risk  # noqa: E402
from fgi.generate import Generator  # noqa: E402

st.set_page_config(
    page_title="Financial Graph Intelligence Platform",
    page_icon="🕸️",
    layout="wide",
)

KIND_COLORS = {"company": "#2563eb", "person": "#16a34a", "address": "#9333ea"}
CENTRE_COLOR = "#dc2626"


# --------------------------------------------------------------------- pipeline
@st.cache_resource(show_spinner="Generating data, building the graph "
                                "and running the detectors...")
def build_analysis() -> dict:
    """Run the full MVP pipeline once and cache the result.

    The generator uses its fixed seed, so every run of the app sees the
    same synthetic universe and the same planted risk scenarios.
    """
    gen = Generator().run()
    frames = gen.frames()
    graph = ge.build_graph(
        frames["companies"], frames["persons"], frames["addresses"],
        frames["ownership"], frames["directorships"], frames["payments"])
    results = anomaly.run_all_detectors(frames["payments"], frames["invoices"])
    detections = {k: v for k, v in results.items() if k != "isolation_forest"}
    ctx = risk.build_context(frames, graph, detections,
                             results["isolation_forest"])
    return {
        "frames": frames,
        "graph": graph,
        "ctx": ctx,
        "ground_truth": gen.ground_truth,
        "detections": detections,
    }


# --------------------------------------------------------------------- plotting
def plot_neighbourhood(graph, company_id: int):
    """Matplotlib figure of a company's ownership/relationship neighbourhood.

    Node selection keeps the picture focused on the ownership story:
      * hop 1 - every direct neighbour of the selected company (owners,
        directors, its address, and payment counterparties);
      * hop 2 - expanded only along relationship edges (OWNS / DIRECTS /
        LOCATED_AT) from hop-1 relationship nodes, so a counterparty's
        whole world is not pulled in through a single transaction.
    Payment (PAID) edges are drawn only where they touch the selected
    company.
    """
    centre = ge.company_node(company_id)
    rel_kinds = {"OWNS", "DIRECTS", "LOCATED_AT"}
    und = graph.to_undirected()
    all_nbrs: dict[str, set] = {n: set() for n in und.nodes}
    rel_nbrs: dict[str, set] = {n: set() for n in und.nodes}
    for u, v, d in und.edges(data=True):
        all_nbrs[u].add(v)
        all_nbrs[v].add(u)
        if d.get("rel") in rel_kinds:
            rel_nbrs[u].add(v)
            rel_nbrs[v].add(u)

    keep = {centre} | all_nbrs.get(centre, set())
    for node in rel_nbrs.get(centre, set()):
        keep |= rel_nbrs.get(node, set())

    g = nx.Graph()
    for node in keep:
        g.add_node(node)
    for u, v, d in und.edges(data=True):
        if u not in keep or v not in keep:
            continue
        if d.get("rel") == "PAID" and centre not in (u, v):
            continue
        g.add_edge(u, v, rel=d.get("rel"))
    isolates = [n for n in g.nodes if n != centre and g.degree(n) == 0]
    g.remove_nodes_from(isolates)

    kinds = {n: graph.nodes[n].get("kind") for n in g.nodes}
    labels = {n: graph.nodes[n].get("name") or graph.nodes[n].get("label") or n
              for n in g.nodes}

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No neighbourhood data", ha="center")
        ax.axis("off")
        return fig
    pos = nx.spring_layout(g, seed=42, k=1.4 / max(1, g.number_of_nodes()) ** 0.25)
    colors = [CENTRE_COLOR if n == centre else KIND_COLORS.get(kinds.get(n), "#666666")
              for n in g.nodes]
    sizes = [950 if n == centre else
             {"company": 520, "person": 330, "address": 300}.get(kinds.get(n), 300)
             for n in g.nodes]
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#9ca3af", alpha=0.6)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=sizes,
                           edgecolors="white", linewidths=0.8)
    wrapped = {n: "\n".join(textwrap.wrap(labels[n], 16)) for n in g.nodes}
    nx.draw_networkx_labels(g, pos, labels=wrapped, ax=ax, font_size=7)
    handles = [plt.Line2D([0], [0], marker="o", color="w", label="Selected company",
                          markerfacecolor=CENTRE_COLOR, markersize=10),
               plt.Line2D([0], [0], marker="o", color="w", label="Company",
                          markerfacecolor=KIND_COLORS["company"], markersize=10),
               plt.Line2D([0], [0], marker="o", color="w", label="Person",
                          markerfacecolor=KIND_COLORS["person"], markersize=10),
               plt.Line2D([0], [0], marker="o", color="w", label="Address",
                          markerfacecolor=KIND_COLORS["address"], markersize=10)]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    ax.set_title("Ownership / relationship neighbourhood "
                 "(payment edges shown only for the selected company)",
                 fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- page
st.title("🕸️ Financial Graph Intelligence Platform")
st.markdown(
    "A decision-support demo that maps corporate ownership and relationship "
    "networks, detects anomalous payments, and turns the combined signals "
    "into an **explainable risk report** for each company. **All data is "
    "synthetic** - generated deterministically with known risk scenarios "
    "planted in it - and every score is an **analytical alert for a human "
    "analyst, never an accusation**: the platform says *\"look here first, "
    "and here is why\"*, and the decision always stays with the analyst."
)

if "analysis" not in st.session_state:
    st.info("Step 1: generate the synthetic dataset and run the full "
            "pipeline (graph engine + anomaly detectors + risk scoring).")
    if st.button("▶ Generate data & run analysis", type="primary"):
        st.session_state["analysis"] = build_analysis()
        st.rerun()
    st.stop()

analysis = st.session_state["analysis"]
frames, ctx = analysis["frames"], analysis["ctx"]

# ------------------------------------------------------------- dataset summary
st.subheader("Dataset summary")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Companies", len(frames["companies"]))
c2.metric("Persons", len(frames["persons"]))
c3.metric("Payments", len(frames["payments"]))
c4.metric("Ownership edges", len(frames["ownership"]))
n_detections = sum(len(v) for v in analysis["detections"].values())
c5.metric("Rule detections", n_detections)

# ----------------------------------------------------------------- case table
cases = risk.all_cases(ctx, min_score=0)
table = pd.DataFrame([{
    "Case": c["case_id"],
    "Company": c["company_name"],
    "Company ID": c["company_id"],
    "Risk score": c["score"],
    "Band": c["band"],
    "Reasons": len(c["reasons"]),
    "Data confidence": c["data_confidence"],
} for c in cases])

st.subheader("Cases - all companies by risk score")
st.caption("The score is a triage priority (0-100) for human review, "
           "not a probability of wrongdoing.")
st.dataframe(table, width="stretch", hide_index=True)

# --------------------------------------------------------------- risk report
st.subheader("Company risk report")
options = [c["company_id"] for c in cases]
selected = st.selectbox(
    "Select a company",
    options,
    format_func=lambda cid: (f"{ctx['companies_by_id'][cid]['name']} "
                             f"- score {next(c['score'] for c in cases if c['company_id'] == cid)}"),
)
report = risk.company_risk(int(selected), ctx)

m1, m2, m3 = st.columns(3)
m1.metric("Risk score", f"{report['score']} / 100")
m2.metric("Band", report["band"])
m3.metric("Data confidence", f"{report['data_confidence']:.0%}")
st.caption(f"ℹ️ {report['disclaimer']} {report['data_confidence_note']}")

if report["reasons"]:
    st.markdown("**Why this company was flagged**")
    for reason in report["reasons"]:
        st.markdown(f"- **{reason['code']}** (+{reason['points']} pts) - "
                    f"{reason['explanation']}")
        with st.expander(f"Evidence for {reason['code']}"):
            st.json(reason["evidence"])
else:
    st.success("No risk signals were found for this company.")

if report["recommended_actions"]:
    st.markdown("**Recommended actions for the analyst**")
    for action in report["recommended_actions"]:
        st.markdown(f"- {action}")

# ---------------------------------------------------------------- network view
st.subheader("Relationship network")
st.pyplot(plot_neighbourhood(analysis["graph"], int(selected)))
