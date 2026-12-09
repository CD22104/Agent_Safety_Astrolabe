"""Workspace: named candidate sets and the ledger of what was done and shown."""

import json

import pytest

from atlas_query import QueryError, Snapshot, Workspace, build
from test_build_v2 import source

CAMEL = "REC-C01-DS001-2503-18813"   # 'Defeating Prompt Injections by Design'


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A, B, C, G; vectors A=(1,0,0) B~A C=(0,1,0) G=(0,0,1); cites A->B, C->A, G->A, G->B."""
    root = tmp_path_factory.mktemp("small")
    build(source(root), root / "out")
    return Snapshot(root / "out")


@pytest.fixture
def ws(small, tmp_path):
    return Workspace(small, tmp_path / "run")


def ids_of(ws, name):
    return [i["id"] for i in json.loads((ws.path / "sets" / f"{name}.json").read_text())["items"]]


def kinds(ws, name):
    return {i["id"]: sorted({v["match"] for v in i["via"]})
            for i in json.loads((ws.path / "sets" / f"{name}.json").read_text())["items"]}


# ---- 1. keyword ---------------------------------------------------------

def test_t1_keyword_total_equals_count_and_set_file_written(snap, tmp_path):
    ws = Workspace(snap, tmp_path / "run")
    q, f = "monitor OR monitoring", {"topics": ["Red teaming"]}
    got = ws.match_keyword(q, f, mode="all")
    assert got["total"] == snap.count_works(f, query=q)["denominator"] > 0
    assert (got["snapshot"], got["set"], got["shown"], got["remaining"]) == (snap.release, "s1", 0, got["total"])
    stored = json.loads((tmp_path / "run" / "sets" / "s1.json").read_text())
    assert stored["release"] == snap.release and stored["op"] == "match_keyword" and stored["n"] == got["total"]
    assert len(stored["items"]) == got["total"]
    item = stored["items"][0]
    assert item["id"] in snap.works and item["via"] == [{"match": "keyword", "set": "s1", "score": item["via"][0]["score"]}]
    assert item["via"][0]["score"] > 0


# ---- 2. similar ---------------------------------------------------------

def test_t2_similar_from_seeds(snap, tmp_path):
    ws = Workspace(snap, tmp_path / "run")
    got = ws.match_similar(k=50, seeds=[CAMEL])
    assert got["total"] == 50 and got["ranking"] is True
    assert any("ranking" in n and "count" in n for n in got["notes"])
    page = ws.list("s1")
    listed = [r.split("\t")[0] for r in page["rows"]]
    assert CAMEL not in listed and len(set(listed)) == 50
    assert listed == [i for i, _ in snap.similar_to_works([CAMEL], k=50)]      # default sort: score, best first


def test_similar_seeds_can_be_a_set_and_needs_exactly_one_source(ws):
    ws.match_tags({"ids": ["A", "C"]}, name="seeds")
    got = ws.match_similar(k=5, seeds="seeds")
    assert got["total"] == 2 and sorted(ids_of(ws, got["set"])) == ["B", "G"]
    assert any("2 of 5" in n for n in got["notes"])                  # fewer than k were available, and it says so
    with pytest.raises(QueryError, match="exactly one"):
        ws.match_similar(k=5)
    with pytest.raises(QueryError, match="exactly one"):
        ws.match_similar(k=5, text="x", seeds=["A"])
    with pytest.raises(TypeError):
        ws.match_similar(seeds=["A"])                                # k is required


def test_t9_text_similarity_without_encoder_fails_clearly_and_leaves_no_trace(ws):
    with pytest.raises(QueryError, match="matching by text is not available"):
        ws.match_similar(k=5, text="tool poisoning")
    assert ws.ledger()["steps"] == [] and not list((ws.path / "sets").glob("*.json"))
    assert ws.match_keyword("Title")["total"] == 4                   # everything else still works


# ---- 3. citations -------------------------------------------------------

def test_t3_expand_citations_directions_and_min_links(small, tmp_path_factory, ws):
    root = tmp_path_factory.mktemp("chain")
    build(source(root, cites=[("A", "B"), ("C", "A")]), root / "out")
    chain = Workspace(Snapshot(root / "out"), root / "run")
    assert ids_of(chain, chain.expand_citations(["A"], direction="refs")["set"]) == ["B"]
    assert ids_of(chain, chain.expand_citations(["A"], direction="cited_by")["set"]) == ["C"]
    assert ids_of(chain, chain.expand_citations(["A"])["set"]) == ["B", "C"]

    ws.match_tags({"ids": ["A", "B"]}, name="seeds")
    both = ws.expand_citations("seeds")
    assert ids_of(ws, both["set"]) == ["A", "B", "C", "G"] and both["already_in_source"] == 2
    two = ws.expand_citations("seeds", min_links=2)
    assert ids_of(ws, two["set"]) == ["G"]                           # only G is linked to both seeds
    stored = json.loads((ws.path / "sets" / f"{two['set']}.json").read_text())
    assert stored["items"][0]["via"] == [{"match": "citations", "set": two["set"], "score": 2}]
    with pytest.raises(QueryError, match="min_links"):
        ws.expand_citations("seeds", min_links=0)


def test_t3_without_citation_data_expand_says_why(tmp_path_factory, ws):
    root = tmp_path_factory.mktemp("nocites")
    build(source(root, cites=[]), root / "out")
    bare = Snapshot(root / "out")
    assert not bare.has_citations and ws.snap.has_citations
    none = Workspace(bare, root / "run").expand_citations(["A"])
    assert none["total"] == 0 and none["notes"][0].startswith("This release has no citation data")
    some = ws.expand_citations(["A"])
    assert not any("no citation data" in n for n in some["notes"])


# ---- 4. combine ---------------------------------------------------------

def test_t4_combine_keeps_which_match_brought_each_work(ws):
    ws.match_tags({"ids": ["A", "B"]}, name="tags")
    ws.match_similar(k=2, seeds=["A"], name="sim")                   # B, C
    ws.expand_citations(["B"], name="cit")                           # A, G
    union = ws.combine("union", ["tags", "sim", "cit"])
    assert union["total"] == 4
    assert kinds(ws, union["set"]) == {"A": ["citations", "tags"], "B": ["similar", "tags"],
                                       "C": ["similar"], "G": ["citations"]}
    assert union["by_match"] == {"citations": 2, "similar": 2, "tags": 2}
    inter = ws.combine("intersect", ["tags", "sim"])
    assert kinds(ws, inter["set"]) == {"B": ["similar", "tags"]}
    sub = ws.combine("subtract", ["tags", "sim"], name="only-tags")
    assert kinds(ws, "only-tags") == {"A": ["tags"]} and sub["set"] == "only-tags"
    assert ids_of(ws, ws.combine("subtract", ["sim", "tags", "cit"])["set"]) == ["C"]
    with pytest.raises(QueryError, match="union, intersect, subtract"):
        ws.combine("xor", ["tags", "sim"])
    with pytest.raises(QueryError, match="at least two"):
        ws.combine("union", ["tags"])


# ---- 5. list ------------------------------------------------------------

def test_t5_paging_is_complete_and_counts_are_right(snap, tmp_path):
    ws = Workspace(snap, tmp_path / "run")
    total = ws.match_keyword("benchmark", {"date_from": "2025-01"}, mode="all")["total"]
    assert total > 400
    seen, cursor, shown = [], None, 0
    while True:
        page = ws.list("s1", cursor=cursor)
        seen += [r.split("\t")[0] for r in page["rows"]]
        shown += page["shown"]
        assert page["total"] == total and page["shown"] == len(page["rows"]) <= 200
        assert page["remaining"] == total - shown and page["set"] == "s1" and page["snapshot"] == snap.release
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == total and page["remaining"] == 0
    first = ws.list("s1", limit=3)
    assert first["shown"] == 3 and first["remaining"] == total - 3 and first["columns"] == ["id", "date", "topics", "title"]
    wid, date, topics, title = first["rows"][0].split("\t")
    assert title == snap.works[wid]["title"] and date == snap.works[wid]["date"]
    assert topics == "; ".join(snap.work_topics[wid])


def test_list_sorts(ws):
    ws.match_tags({"ids": ["A", "B", "C", "G"]}, name="all")
    page = ws.list("all")                                            # tag sets have no score: newest first
    assert [r.split("\t")[0] for r in page["rows"]] == ["G", "B", "C", "A"] and page["sort"] == "date"
    assert any("no single score" in n for n in page["notes"])
    assert [r.split("\t")[0] for r in ws.list("all", sort="id")["rows"]] == ["A", "B", "C", "G"]
    with pytest.raises(QueryError, match="sort must be"):
        ws.list("all", sort="random")
    with pytest.raises(QueryError, match="limit"):
        ws.list("all", limit=0)


# ---- 6. ledger ----------------------------------------------------------

def test_t6_ledger_has_three_steps_and_survives_reopening(small, tmp_path):
    ws = Workspace(small, tmp_path / "run")
    ws.match_keyword("Title", {"topics": ["Prompt injection"]})      # A, B
    ws.expand_citations("s1")
    ws.keep("s2", ids=["G", "C"], note="read the titles")
    steps = ws.ledger()["steps"]
    assert [(s["step"], s["op"], s["inputs"], s["output"], s["n"]) for s in steps] == [
        (1, "match_keyword", [], "s1", 2), (2, "expand_citations", ["s1"], "s2", 4), (3, "keep", ["s2"], "s3", 2)]
    assert steps[0]["params"] == {"query": "Title", "filters": {"topics": ["Prompt injection"], "topics_mode": "any"},
                                  "mode": "any", "k": 1000}
    assert steps[2]["params"]["note"] == "read the titles"

    again = Workspace(small, tmp_path / "run")                       # a new process picks the run up
    assert again.ledger()["steps"] == steps
    assert [s["name"] for s in again.ledger()["sets"]] == ["s1", "s2", "s3"]
    assert again.match_tags({"forms": ["method"]})["set"] == "s4"    # numbering continues
    assert again.ledger()["steps"][-1]["step"] == 4


def test_ledger_records_what_was_shown(ws):
    ws.match_tags({"ids": ["A", "B", "C"]}, name="t")
    ws.list("t", limit=2, sort="id")
    ws.get(["B", "G"])
    led = ws.ledger()
    assert [(s["op"], s["shown"]) for s in led["steps"][1:]] == [("list", 2), ("get", 2)]
    assert led["listed"] == 2 and led["opened"] == 2
    lines = [json.loads(x) for x in (ws.path / "ledger.jsonl").read_text().splitlines()]
    assert lines[1]["shown_ids"] == ["A", "B"] and lines[2]["shown_ids"] == ["B", "G"]
    assert led["sets"][0]["listed"] == 2                             # of set t, 2 of 3 have been listed


def test_keep_rejects_ids_outside_the_source(ws):
    ws.match_tags({"ids": ["A", "B"]}, name="t")
    with pytest.raises(QueryError, match="not in set 't'.*G"):
        ws.keep("t", ids=["A", "G"])
    kept = ws.keep("t", ids=["A", "A"])
    assert kept["total"] == 1 and kinds(ws, kept["set"]) == {"A": ["tags"]}


# ---- 7. names -----------------------------------------------------------

def test_t7_duplicate_and_unknown_set_names(ws):
    ws.match_tags({"ids": ["A"]}, name="mine")
    ws.match_tags({"ids": ["B"]})
    with pytest.raises(QueryError, match="already exists"):
        ws.match_tags({"ids": ["C"]}, name="mine")
    assert ids_of(ws, "mine") == ["A"]                               # the first set is untouched
    for call in (lambda: ws.list("nope"), lambda: ws.overview("nope"), lambda: ws.keep("nope", ids=["A"]),
                 lambda: ws.combine("union", ["mine", "nope"]), lambda: ws.expand_citations("nope")):
        with pytest.raises(QueryError, match=r"no set named 'nope'.*mine.*s1"):
            call()
    with pytest.raises(QueryError, match="letters, digits"):
        ws.match_tags({"ids": ["C"]}, name="../x")
    assert len(ws.ledger()["steps"]) == 2                            # failed calls leave no ledger line


def test_auto_names_skip_taken_ones(ws):
    ws.match_tags({"ids": ["A"]}, name="s1")
    assert ws.match_tags({"ids": ["B"]})["set"] == "s2"


# ---- overview, get, snapshot binding -------------------------------------

def test_overview_gives_the_whole_picture_first(ws):
    ws.match_keyword("Title", name="k")
    ws.match_similar(k=2, seeds=["A"], name="sim")
    ws.combine("union", ["k", "sim"], name="u")
    o = ws.overview("u")
    assert (o["set"], o["total"], o["shown"], o["remaining"]) == ("u", 4, 0, 4)
    assert o["by_match"] == {"keyword_any": 4, "similar": 2}
    assert {r["value"]: r["n"] for r in o["by_year"]} == {2025: 3} and o["unknown_year"] == 1
    assert {r["value"]: r["n"] for r in o["by_topic"]} == {"Prompt injection": 2, "Jailbreaks": 2}
    assert o["created_by"]["op"] == "combine"
    grouped = ws.overview("u", group_by=["topic"], time_bin="year")
    assert {(r["topic"], r["year"]): r["n"] for r in grouped["rows"]} == {
        ("Jailbreaks", 2025): 2, ("Prompt injection", 2025): 2}
    assert grouped["denominator"] == 4


def test_get_returns_details_and_is_recorded(ws):
    got = ws.get(["A", "NOPE"])
    assert [i["id"] for i in got["items"]] == ["A"] and got["missing"] == ["NOPE"]
    assert (got["set"], got["total"], got["shown"], got["remaining"]) == (None, 2, 1, 0)


def test_workspace_is_bound_to_one_snapshot(small, tmp_path, tmp_path_factory):
    Workspace(small, tmp_path / "run").match_tags({"ids": ["A"]})
    root = tmp_path_factory.mktemp("other")
    build(source(root, cites=[("A", "B")]), root / "out")
    with pytest.raises(QueryError, match="different snapshot"):
        Workspace(Snapshot(root / "out"), tmp_path / "run")


def test_real_run_like_the_card(snap, tmp_path):
    ws = Workspace(snap, tmp_path / "run")
    s1 = ws.match_keyword("GUI monitor*", mode="all")
    s2 = ws.expand_citations("s1")
    seeds = [r.split("\t")[0] for r in ws.list("s1", limit=3)["rows"]]
    s3 = ws.match_similar(k=200, seeds=seeds)
    s4 = ws.combine("union", ["s1", "s2", "s3"])
    assert s1["total"] > 0 and s3["total"] == 200 and s4["total"] >= max(s1["total"], s2["total"], 200)
    assert sum(ws.overview("s4")["by_match"].values()) >= s4["total"]
    page = ws.list("s4")
    keep = [r.split("\t")[0] for r in page["rows"][:5]]
    s5 = ws.keep("s4", ids=keep, note="after reading titles")
    assert s5["total"] == 5 and [s["op"] for s in ws.ledger()["steps"]] == [
        "match_keyword", "expand_citations", "list", "match_similar", "combine", "overview", "list", "keep"]
