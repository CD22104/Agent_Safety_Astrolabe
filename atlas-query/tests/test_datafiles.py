"""Text data files: export from a snapshot, check, and rebuild a local snapshot from them."""

import collections
import csv
import json

import numpy as np
import pytest

from atlas_query import DataError, QueryError, Snapshot, Workspace, build, check_data, export_data, load_data
from atlas_query.build import sha256_file
from atlas_query.datafiles import ABSENT_FIELDS, DATA_FILES, WORK_FIELDS, data_hashes
from test_build_v2 import CITES, source


@pytest.fixture
def snap_dir(tmp_path):
    build(source(tmp_path), tmp_path / "snap")
    return tmp_path / "snap"


@pytest.fixture
def data_dir(snap_dir, tmp_path):
    export_data(snap_dir, tmp_path / "data")
    return tmp_path / "data"


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_export_twice_gives_identical_files(snap_dir, tmp_path):
    export_data(snap_dir, tmp_path / "one")
    export_data(snap_dir, tmp_path / "two")
    one, two = data_hashes(tmp_path / "one"), data_hashes(tmp_path / "two")
    assert one == two and sorted(one) == sorted(DATA_FILES + ["MANIFEST.json"])


def test_works_lines_carry_only_the_basic_fields(data_dir):
    works = lines(data_dir / "works.jsonl")
    assert [w["id"] for w in works] == ["A", "B", "C", "G"]
    assert all(list(w) == WORK_FIELDS for w in works)
    assert works[0] == {"id": "A", "title": "Title A", "authors": [], "date": "2025-03-04", "form": None,
                        "venue": None, "citations": 0, "url": "https://x/A", "has_code": False,
                        "topics": ["Jailbreaks", "Prompt injection"], "threads": ["00-01", "01-01"]}
    assert works[2]["threads"] == ["00-01", "01-01"]          # attached to 00-01, member of 01-01
    abstracts = lines(data_dir / "abstracts.jsonl")
    assert [list(a) for a in abstracts] == [["id", "abstract", "summary"]] * 4
    assert abstracts[0]["abstract"] == "Abstract of A"
    assert "attributes" not in (data_dir / "works.jsonl").read_text()


def test_other_files(data_dir, snap_dir):
    rows = list(csv.reader(open(data_dir / "citations.csv")))
    assert rows[0] == ["citing", "cited"] and sorted(map(tuple, rows[1:])) == sorted(CITES)
    threads = {t["id"]: t for t in json.loads((data_dir / "threads.json").read_text())}
    assert threads["00-01"] == {"id": "00-01", "topic": "Prompt injection", "label": "tool, poisoning",
                                "median_year": 2025, "unclustered": False, "members": ["A", "B"],
                                "attached": ["C"], "bright": ["A"]}
    assert threads["00-00"]["unclustered"] is True
    ids = json.loads((data_dir / "vector_ids.json").read_text())
    assert ids == ["A", "B", "C", "G"] and np.load(data_dir / "vectors.npy").shape == (4, 3)
    assert (data_dir / "vectors.npy").read_bytes() == (snap_dir / "vectors.npy").read_bytes()
    assert (data_dir / "outside.jsonl").read_bytes() == (snap_dir / "outside.jsonl").read_bytes()


def test_manifest(data_dir, snap_dir):
    m = json.loads((data_dir / "MANIFEST.json").read_text())
    assert (m["release"], m["cutoff"], m["works"], m["citations_observed"]) == ("R002", "2026-01-31", 4, "2026-01-01")
    assert m["files"]["works.jsonl"] == {"sha256": sha256_file(data_dir / "works.jsonl"), "records": 4}
    assert sorted(m["files"]) == sorted(DATA_FILES) and m["files"]["citations.csv"]["records"] == 4
    assert m["themes"] == [{"theme": "adv", "label": "Adversarial", "topics": ["Prompt injection", "Jailbreaks"]}]
    assert m["source"]["snapshot_content_hash"] == Snapshot(snap_dir).manifest["content_hash"]
    assert "built_at" not in m and str(data_dir) not in json.dumps(m)
    assert check_data(data_dir) == m


def test_topic_counts_of_works_file_equal_the_rebuilt_database(data_dir, snap_dir, tmp_path):
    from_file = collections.Counter(t for w in lines(data_dir / "works.jsonl") for t in w["topics"])
    rebuilt = Snapshot(load_data(data_dir, tmp_path / "cache"))
    facet = rebuilt.list_facets("topic")
    assert {v["value"]: v["n"] for v in facet["values"]} == dict(from_file) == {"Prompt injection": 2, "Jailbreaks": 2}
    original = Snapshot(snap_dir)
    assert facet["values"] == original.list_facets("topic")["values"]
    args = dict(group_by=["topic", "form"], time_bin="year")
    assert rebuilt.count_works(**args)["rows"] == original.count_works(**args)["rows"]
    assert rebuilt.count_works(query="Title")["denominator"] == original.count_works(query="Title")["denominator"]


def test_rebuilt_snapshot_matches_and_expands_like_the_original(data_dir, snap_dir, tmp_path):
    rebuilt, original = Snapshot(load_data(data_dir, tmp_path / "cache")), Snapshot(snap_dir)
    assert rebuilt.similar_to_works(["A"], 3) == original.similar_to_works(["A"], 3)
    assert rebuilt.citation_neighbors(["A"]) == original.citation_neighbors(["A"])
    assert rebuilt.list_threads()["threads"] == original.list_threads()["threads"]
    f = {"threads": ["00-01"], "date_from": "2025-01"}
    assert rebuilt.count_works(f)["denominator"] == original.count_works(f)["denominator"]
    assert rebuilt.manifest["release"] == "R002" and rebuilt.manifest["cutoff"] == "2026-01-31"


def test_fields_not_in_the_data_files_are_refused_not_blank(data_dir, tmp_path):
    s = Snapshot(load_data(data_dir, tmp_path / "cache"))
    assert s.absent == set(ABSENT_FIELDS)
    with pytest.raises(QueryError, match="'aliases' is not available"):
        s._refuse_absent("aliases")
    assert s.count_works({"has_code": True})["denominator"] == 0          # has_code is in the data files now
    item = s.get_works(["A"])["items"][0]
    assert not set(item) & set(ABSENT_FIELDS)
    assert item["abstract"] == "Abstract of A" and item["published"] is False
    assert not set(s.search_works("Title")["items"][0]) & set(ABSENT_FIELDS)
    assert "aliases" not in json.dumps(s.search_works("Title")["notes"])
    got = Workspace(s, tmp_path / "run").match_tags({"published": False})      # published follows the venue
    assert got["total"] == 4


def test_cache_is_built_once_and_keyed_by_the_manifest(data_dir, tmp_path):
    first = load_data(data_dir, tmp_path / "cache")
    stamp = (first / "atlas.sqlite").stat().st_mtime_ns
    assert load_data(data_dir, tmp_path / "cache") == first
    assert (first / "atlas.sqlite").stat().st_mtime_ns == stamp
    assert [p.name for p in (tmp_path / "cache").iterdir()] == [first.name]     # no leftovers
    assert first.name.startswith("R002-")


def test_cache_directory_from_the_environment(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_CACHE_DIR", str(tmp_path / "envcache"))
    assert load_data(data_dir).parent == tmp_path / "envcache"


def test_changed_or_missing_data_is_rejected(data_dir, tmp_path):
    load_data(data_dir, tmp_path / "cache")
    with open(data_dir / "works.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(DataError, match="works.jsonl does not match"):
        load_data(data_dir, tmp_path / "cache")                                  # even with a cache present
    (data_dir / "citations.csv").unlink()
    with pytest.raises(DataError):
        check_data(data_dir)
    with pytest.raises(DataError, match="not an Atlas data directory"):
        check_data(tmp_path)
