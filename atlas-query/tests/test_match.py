"""Matching primitives on Snapshot: semantic similarity, citation neighbours, threads."""
import os

import numpy as np
import pytest

from atlas_query import QueryError, Snapshot, build
from test_build_v2 import source

CAMEL = "REC-C01-DS001-2503-18813"   # 'Defeating Prompt Injections by Design'


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A, B, C, G with vectors A=(1,0,0) B~A C=(0,1,0) G=(0,0,1); cites A->B, C->A, G->A, G->B."""
    root = tmp_path_factory.mktemp("small")
    build(source(root), root / "out")
    return Snapshot(root / "out")


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """The card's citation example: A cites B, C cites A."""
    root = tmp_path_factory.mktemp("chain")
    build(source(root, cites=[("A", "B"), ("C", "A")]), root / "out")
    return Snapshot(root / "out")


# ---- similar_to_works ---------------------------------------------------

def test_similar_to_works_excludes_seed_and_is_ranked(small):
    got = small.similar_to_works(["A"], k=3)
    assert [i for i, _ in got] == ["B", "C", "G"]             # B is nearly parallel to A; C and G tie at 0, by id
    assert got[0][1] == pytest.approx(0.9939, abs=1e-4) and got[1][1] == 0.0
    assert small.similar_to_works(["A"], k=1) == got[:1]


def test_similar_to_works_several_seeds_use_mean_similarity(small):
    got = dict(small.similar_to_works(["A", "C"], k=2))
    assert set(got) == {"B", "G"}                             # neither seed is returned
    assert got["B"] == pytest.approx((0.9939 + 0.1104) / 2, abs=1e-3) and got["G"] == 0.0


def test_similar_to_works_filters_restrict_the_pool(small):
    assert [i for i, _ in small.similar_to_works(["A"], k=3, filters={"topics": ["Jailbreaks"]})] == ["C"]


def test_similar_to_works_errors(small):
    with pytest.raises(QueryError, match="not in this snapshot.*NOPE"):
        small.similar_to_works(["A", "NOPE"], k=2)
    with pytest.raises(QueryError, match="k must be"):
        small.similar_to_works(["A"], k=0)
    with pytest.raises(QueryError, match="non-empty list"):
        small.similar_to_works([], k=2)


def test_t2_real_similar_exactly_k_descending_without_seed(snap):
    got = snap.similar_to_works([CAMEL], k=200)
    ids, scores = [i for i, _ in got], [s for _, s in got]
    assert len(ids) == len(set(ids)) == 200 and CAMEL not in ids
    assert scores == sorted(scores, reverse=True) and scores[0] <= 1.0
    assert all(i in snap.works for i in ids)
    # the neighbours of a prompt-injection defence are mostly about prompt injection
    top = ids[:20]
    assert sum("inject" in snap.works[i]["title"].lower() for i in top) >= 10


def test_real_similar_accepts_arxiv_id_and_filters(snap, full_snapshot):
    got = snap.similar_to_works(["arXiv:2503.18813"], k=30, filters={"forms": ["benchmark"]})
    assert len(got) == 30 and all(snap.works[i]["form"] == "benchmark" for i, _ in got)


# ---- similar_to_text ----------------------------------------------------

def test_t9_no_text_model_is_a_clear_error_and_nothing_else_breaks(small):
    with pytest.raises(QueryError, match="matching by text is not available.*text_model.safetensors") as e:
        small.similar_to_text("tool poisoning", k=2)
    assert "match_similar" in str(e.value)                    # says what still works
    assert small.count_works()["denominator"] == 4
    assert small.similar_to_works(["A"], k=1)[0][0] == "B"
    assert small.search_works("Title")["total"] == 4


def test_similar_to_text_checks_its_arguments_first(tmp_path):
    # (the plugged SPECTER2 encoder of the first version is gone: the text model has its own files, see test_v2.py)
    build(source(tmp_path), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    with pytest.raises(QueryError, match="k must be"):
        s.similar_to_text("anything", k=0)
    with pytest.raises(QueryError, match="non-empty"):
        s.similar_to_text("  ", k=2)


# ---- citation_neighbors -------------------------------------------------

def test_t3_citation_directions(chain):
    assert chain.citation_neighbors(["A"], "refs") == {"B": ["A"]}
    assert chain.citation_neighbors(["A"], "cited_by") == {"C": ["A"]}
    assert chain.citation_neighbors(["A"]) == {"B": ["A"], "C": ["A"]}
    assert chain.citation_neighbors(["G"]) == {}


def test_citation_neighbors_report_linking_seeds(small):
    got = small.citation_neighbors(["A", "B"])
    assert got == {"A": ["B"], "B": ["A"], "C": ["A"], "G": ["A", "B"]}   # seeds linked by another seed are listed
    assert {n for n, seeds in got.items() if len(seeds) >= 2} == {"G"}
    with pytest.raises(QueryError, match="direction"):
        small.citation_neighbors(["A"], "up")
    with pytest.raises(QueryError, match="NOPE"):
        small.citation_neighbors(["NOPE"])


def test_real_citation_graph_is_consistent(snap, full_snapshot):
    n = snap.conn.execute("SELECT COUNT(*) FROM citations").fetchone()[0]
    assert n == snap.manifest["counts"]["citations"] > 40000
    refs = snap.citation_neighbors([CAMEL], "refs")
    citing = snap.citation_neighbors([CAMEL], "cited_by")
    assert refs and len(citing) > len(refs) and CAMEL not in refs and CAMEL not in citing
    one = next(iter(refs))
    assert CAMEL in snap.citation_neighbors([one], "cited_by")


# ---- threads ------------------------------------------------------------

def test_list_threads(small):
    got = small.list_threads()
    assert got["snapshot"] == "R002" and got["total"] == 3
    by_id = {t["id"]: t for t in got["threads"]}
    assert by_id["00-01"] == {"id": "00-01", "topic": "Prompt injection", "label": "tool, poisoning",
                              "median_year": 2025, "unclustered": False, "members": 2, "attached": 1,
                              "examples": ["Title A"]}
    assert by_id["00-00"]["unclustered"] is True and by_id["00-00"]["members"] == 1
    assert [t["id"] for t in small.list_threads("Jailbreaks")["threads"]] == ["01-01"]
    with pytest.raises(QueryError, match="valid values"):
        small.list_threads("jailbreaks")


def test_threads_filter(small):
    assert small.count_works({"threads": ["00-01"]})["denominator"] == 3          # members A, B and attached C
    assert small.count_works({"threads": ["00-01", "00-00"]})["denominator"] == 4
    assert small.search_works("Title", {"threads": ["01-01"]})["total"] == 2
    with pytest.raises(QueryError, match="list_threads"):
        small.count_works({"threads": ["99-99"]})


def test_real_threads(snap):
    got = snap.list_threads()
    assert got["total"] == len(got["threads"]) == snap.manifest["counts"]["threads"] == 248
    assert sum(t["unclustered"] for t in got["threads"]) == 19
    t = next(t for t in got["threads"] if not t["unclustered"])
    n = snap.count_works({"threads": [t["id"]]})["denominator"]
    assert n == t["members"] + t["attached"] > 0


# ---- older snapshots ----------------------------------------------------

def test_format_1_snapshot_explains_what_is_missing():
    from pathlib import Path
    r077 = Path(os.environ.get("ATLAS_R077_SNAPSHOT_DIR", "/nonexistent"))
    if not (r077 / "atlas.sqlite").is_file():
        pytest.skip("needs a format 1 snapshot (release R077, not public) at ATLAS_R077_SNAPSHOT_DIR")
    s = Snapshot(r077)
    for call in (lambda: s.similar_to_works([CAMEL], k=5), lambda: s.citation_neighbors([CAMEL]),
                 lambda: s.list_threads(), lambda: s.count_works({"threads": ["00-01"]})):
        with pytest.raises(QueryError, match="format 1"):
            call()
