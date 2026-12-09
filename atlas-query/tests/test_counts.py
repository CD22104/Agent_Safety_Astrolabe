"""Counts must agree with the site's own compiled view and with an independent recount.

These checks hold for release R078 only: the snapshot is the fixed R078 one and the site's files are read
from git at the commit it was built from (conftest.site_file). They say nothing about later releases.
"""

import collections
import re

import pytest

from atlas_query import QueryError


def test_population_matches_site_r078(snap, site_papers):
    assert sorted(snap.works) == sorted(p["id"] for p in site_papers)
    assert snap.count_works()["denominator"] == len(site_papers)


def test_t1_topic_count_matches_independent_recount(snap, atlas, taxonomy):
    cutoff = atlas["meta"]["cutoff"]
    active = [p["id"] for p in atlas["papers"]
              if p["status"] == "included" and not (p.get("attributes") or {}).get("withdrawal")
              and not (re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["firstRecordedDate"] or "")
                       and p["firstRecordedDate"] > cutoff)]
    expected = sum(1 for i in active if "Prompt injection" in taxonomy["paperTopics"].get(i, []))
    got = snap.count_works({"topics": ["Prompt injection"]})
    assert got["denominator"] == expected
    assert got["snapshot"] == snap.release


def test_t2_topic_by_year_matches_site_r078(snap, site_papers):
    expected = collections.Counter((t, int(p["year"])) for p in site_papers if p["year"] for t in p["topics"])
    got = snap.count_works(group_by=["topic"], time_bin="year")
    assert {(r["topic"], r["year"]): r["n"] for r in got["rows"]} == dict(expected)


@pytest.mark.parametrize("dim,site_key", [("has_code", "code"), ("published", "published"), ("form", "form")])
def test_flags_match_site_r078(snap, site_papers, dim, site_key):
    expected = collections.Counter(p[site_key] for p in site_papers if p[site_key] is not None)
    got = snap.count_works(group_by=[dim])
    assert {r[dim]: r["n"] for r in got["rows"]} == dict(expected)


def test_t3_topic_overlap_is_stated(snap):
    got = snap.count_works(group_by=["topic"])
    with_topic = got["denominator"] - got["unknown"]["topic"]
    assert sum(r["n"] for r in got["rows"]) > with_topic
    assert any("overlap" in n for n in got["notes"])


def test_t4_unknown_is_not_dropped(snap, atlas):
    got = snap.count_works(time_bin="month")
    assert sum(r["n"] for r in got["rows"]) + got["unknown"]["month"] == got["denominator"]
    ids = set(snap.works)
    year_only = sum(1 for p in atlas["papers"] if p["id"] in ids and re.fullmatch(r"\d{4}", p["firstRecordedDate"]))
    assert got["unknown"]["month"] >= year_only > 0
    assert any("unknown is not zero" in n for n in got["notes"])


def test_date_filter_drops_coarse_dates_and_says_so(snap):
    got = snap.count_works({"date_from": "2025-06-01", "date_to": "2025-12-31"})
    inside = [w for w in snap.works.values()
              if w["date_start"] and w["date_start"] >= "2025-06-01" and w["date_end"] <= "2025-12-31"]
    straddling = [w for w in snap.works.values()
                  if w["date_start"] and w["date_start"] <= "2025-12-31" and w["date_end"] >= "2025-06-01"
                  and not (w["date_start"] >= "2025-06-01" and w["date_end"] <= "2025-12-31")]
    assert got["denominator"] == len(inside)
    assert straddling and any(f"{len(straddling)} works were left out" in n for n in got["notes"])


@pytest.mark.parametrize("time_bin", ["year", "half", "quarter", "month"])
def test_incomplete_last_bin_is_flagged(snap, time_bin):
    got = snap.count_works(time_bin=time_bin)
    cutoff = snap.manifest["cutoff"]                     # R077: 2026-11-24, inside every bin type
    flagged = [n for n in got["notes"] if "incomplete" in n]
    assert len(flagged) == 1 and cutoff in flagged[0]
    assert snap.list_facets("year")["notes"][-1].startswith("The 2026 bin is incomplete")


def test_topics_all_is_intersection(snap, site_papers):
    pair = ["Runtime monitoring", "Red teaming"]
    expected = sum(1 for p in site_papers if set(pair) <= set(p["topics"]))
    assert snap.count_works({"topics": pair, "topics_mode": "all"})["denominator"] == expected
    any_n = snap.count_works({"topics": pair})["denominator"]
    assert any_n > expected


def test_list_facets_shows_full_topic_vocabulary(snap):
    camel = "REC-C01-DS001-2503-18813"   # 'Defeating Prompt Injections by Design'
    got = snap.list_facets("topic", {"ids": [camel]})
    assert len(got["values"]) == len(snap.topics) == 19
    assert {v["value"] for v in got["values"] if v["n"]} == set(snap.work_topics[camel])
    ns = [v["n"] for v in got["values"]]
    assert ns == sorted(ns, reverse=True) and 0 in ns


def test_errors_guide_the_agent(snap):
    with pytest.raises(QueryError, match="valid values"):
        snap.count_works({"topics": ["Prompt Injection"]})            # wrong case
    with pytest.raises(QueryError, match="valid keys"):
        snap.count_works({"topic": ["Prompt injection"]})
    with pytest.raises(QueryError, match="at most 2"):
        snap.count_works(group_by=["topic", "form", "published"])
    with pytest.raises(QueryError, match="YYYY"):
        snap.count_works({"date_from": "June 2025"})


def test_dataset_info_states_release_and_limits(snap):
    info = snap.dataset_info()
    assert info["release"] == snap.release and info["counts"]["works"] == len(snap.works)
    assert sum(len(t["topics"]) for t in info["themes"]) == 19
    assert any("not an exhaustive classification" in x for x in info["known_limits"])
