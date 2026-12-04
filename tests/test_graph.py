"""Graph engine tests against the planted structures."""

import pytest

from fgi import graph_engine as ge
from fgi.generate import Generator


@pytest.fixture(scope="module")
def built():
    gen = Generator().run()
    f = gen.frames()
    g = ge.build_graph(f["companies"], f["persons"], f["addresses"],
                       f["ownership"], f["directorships"], f["payments"])
    return gen, f, g


def test_hidden_link_found_with_correct_stakes(built):
    gen, _, g = built
    hl = gen.ground_truth["hidden_link"]
    links = ge.hidden_common_owners(g, hl["company_a"], hl["company_b"])
    assert links, "hidden indirect link not found"
    owner = ge.person_node(hl["hidden_owner_person"])
    mine = [l for l in links if l["owner"] == owner]
    assert mine
    assert mine[0]["effective_stake_a"] == pytest.approx(hl["effective_stake_a"])
    assert mine[0]["effective_stake_b"] == pytest.approx(hl["effective_stake_b"])


def test_effective_ownership_function(built):
    gen, _, g = built
    hl = gen.ground_truth["hidden_link"]
    stake = ge.effective_ownership(
        g, ge.person_node(hl["hidden_owner_person"]), hl["company_a"])
    assert stake == pytest.approx(0.85 * 0.70)


def test_direct_common_owner_is_not_hidden(built):
    """Two ordinary companies sharing a direct person shareholder must
    NOT be reported as a hidden link."""
    gen, f, g = built
    own = f["ownership"]
    person_owns = own[own["owner_type"] == "person"]
    counts = person_owns.groupby("owner_id")["company_id"].nunique()
    multi = counts[counts >= 2]
    assert len(multi) > 0  # the situation exists in the data
    pid = int(multi.index[0])
    comps = sorted(person_owns[person_owns["owner_id"] == pid]["company_id"].unique())
    hidden = ge.hidden_common_owners(g, int(comps[0]), int(comps[1]))
    owners = {l["owner"] for l in hidden}
    assert ge.person_node(pid) not in owners


def test_shared_director_pair(built):
    gen, _, g = built
    hl = gen.ground_truth["hidden_link"]
    pairs = ge.shared_director_pairs(g)
    key = tuple(sorted((hl["company_a"], hl["company_b"])))
    assert key in pairs
    assert ge.person_node(hl["shared_director_person"]) in pairs[key]


def test_ownership_cycle_detected(built):
    gen, _, g = built
    planted = {ge.company_node(c)
               for c in gen.ground_truth["ownership_cycle"]["companies"]}
    cycles = ge.ownership_cycles(g)
    assert any(planted <= set(c) for c in cycles)


def test_management_churn_detected(built):
    gen, f, _ = built
    churn = {c["company_id"] for c in ge.management_churn(f["directorships"])}
    assert gen.ground_truth["management_churn"]["company_id"] in churn


def test_entity_resolution_merges_duplicate_person(built):
    gen, f, _ = built
    dup = gen.ground_truth["duplicate_persons"][0]
    mapping = ge.resolve_persons(f["persons"])
    assert mapping[dup["variant_id"]] == dup["canonical_id"]


def test_money_flow_path_exists(built):
    gen, _, g = built
    hl = gen.ground_truth["hidden_link"]
    paths = ge.trace_money_flow(g, hl["company_a"], hl["company_b"])
    assert paths and paths[0]["hops"] == 1  # direct planted payment
    assert paths[0]["total_amount"] == 95_000_000


def test_risk_cluster_contains_hidden_pair(built):
    gen, _, g = built
    hl = gen.ground_truth["hidden_link"]
    clusters = ge.risk_clusters(g)
    assert any(hl["company_a"] in c["companies"] and
               hl["company_b"] in c["companies"] for c in clusters)
