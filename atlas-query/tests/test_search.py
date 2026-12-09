"""Text search, paging, provenance and lookup by external identifiers."""

import pytest

from atlas_query import QueryError
from atlas_query.core import fts_expression

CAMEL = "REC-C01-DS001-2503-18813"   # 'Defeating Prompt Injections by Design'


def test_fts_expression():
    assert fts_expression("prompt-injection defense") == '"prompt injection" AND "defense"'
    assert fts_expression('"tool poisoning" OR MCP*') == '"tool poisoning" OR "MCP"*'
    assert fts_expression("(allow OR deny) NOT jailbreak") == '( "allow" OR "deny" ) NOT "jailbreak"'
    assert fts_expression('(GUI OR "OS agent*") (monitor*)') == '( "GUI" OR "OS agent"* ) AND ( "monitor"* )'
    assert fts_expression("gpt-4o's   ") == '"gpt 4o s"'


def test_text_search_finds_work_the_topic_filter_misses(snap, full_snapshot):
    assert "Prompt injection" not in snap.work_topics[CAMEL]
    hits = snap.search_works('"prompt injection" CaMeL', limit=5)
    top = {i["id"]: i for i in hits["items"]}
    assert CAMEL in top                        # follow-ups such as 'Can CaMeLs Talk?' may rank above it
    assert "[" in (top[CAMEL]["snippet"] or "")


def test_count_with_query_equals_search_total(snap):
    q, f = "monitor OR monitoring", {"topics": ["Red teaming"]}
    assert snap.count_works(f, query=q)["denominator"] == snap.search_works(q, f)["total"]


def test_t6_paging_covers_total_without_duplicates(snap):
    seen, cursor, calls = [], None, 0
    while True:
        page = snap.search_works("benchmark", {"date_from": "2025-01"}, limit=100, cursor=cursor)
        seen += [i["id"] for i in page["items"]]
        cursor, calls = page["next_cursor"], calls + 1
        if cursor is None:
            break
    assert calls > 1 and len(seen) == len(set(seen)) == page["total"]
    again = snap.search_works("benchmark", {"date_from": "2025-01"}, limit=100)
    assert [i["id"] for i in again["items"]] == seen[:100]


def test_t5_every_result_is_traceable(snap, full_snapshot):
    res = snap.search_works("memory poisoning", limit=50)
    assert res["items"]
    for it in res["items"]:
        assert it["id"] in snap.works and it["url"] and it["date"] and it["date_precision"]
    detail = snap.get_works([CAMEL])["items"][0]
    assert detail["evidence"] and all(e["url"] and e["locator"] for e in detail["evidence"])
    assert detail["authors"] and detail["abstract"] and detail["abstract_source"]


def test_sort_orders(snap, full_snapshot):
    by_date = snap.search_works(filters={"topics": ["Jailbreaks"]}, limit=50)
    ends = [snap.works[i["id"]]["date_end"] for i in by_date["items"]]
    assert by_date["sort"] == "date" and ends == sorted(ends, reverse=True)
    by_cites = snap.search_works(filters={"topics": ["Jailbreaks"]}, sort="citations", limit=50)
    cs = [i["citations"] for i in by_cites["items"]]
    assert cs == sorted(cs, reverse=True) and any("not zero" in n or "not quality" in n for n in by_cites["notes"])


def test_get_works_resolves_arxiv_and_doi(snap, full_snapshot):
    w = snap.works[CAMEL]
    got = snap.get_works(["arXiv:2503.18813v2", "https://arxiv.org/abs/2503.18813", "NOT-A-WORK"])
    assert [i["id"] for i in got["items"]] == [CAMEL, CAMEL]
    assert got["missing"] == ["NOT-A-WORK"] and "not absence" in got["notes"][0]
    doi_work = next(i for i, x in snap.works.items() if x["doi"])
    assert snap.get_works(["https://doi.org/" + snap.works[doi_work]["doi"].upper()])["items"][0]["id"] == doi_work
    assert w["arxiv_id"] == "2503.18813"


def test_search_errors(snap):
    with pytest.raises(QueryError, match="could not parse"):
        snap.search_works("(unbalanced")
    with pytest.raises(QueryError, match="limit"):
        snap.search_works("agent", limit=500)
    with pytest.raises(QueryError, match="at most 20"):
        snap.get_works([f"x{i}" for i in range(21)])
