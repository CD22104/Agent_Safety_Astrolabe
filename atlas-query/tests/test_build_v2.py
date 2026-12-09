"""Format 2 build rules: citations, threads, vectors, and records outside the main library."""
import os

import json
from pathlib import Path

import numpy as np
import pytest

from atlas_query import BuildError, Snapshot, SnapshotError, build
from atlas_query.build import sha256_file
from conftest import paper, write_source

CITES = [("A", "B"), ("C", "A"), ("G", "A"), ("G", "B")]
THREADS = [
    {"id": "00-00", "topic": "Prompt injection", "members": ["G"], "unclustered": True},
    {"id": "00-01", "topic": "Prompt injection", "label": ["tool", "poisoning"], "members": ["A", "B"],
     "attached": ["C"], "bright": ["A"], "medianYear": 2025},
    {"id": "01-01", "topic": "Jailbreaks", "label": ["roleplay"], "members": ["A", "C"], "attached": []},
]
VECTORS = {"A": [1, 0, 0], "B": [0.9, 0.1, 0], "C": [0, 1, 0], "G": [0, 0, 1]}


def source(tmp_path, **kw):
    papers = [
        paper("A", "2025-03-04"), paper("B", "2025"), paper("C", "2025-07"), paper("G", "2027"),
        paper("D", "2025-05-01", withdrawal={"date": "2025-06-01"}),    # withdrawn: nowhere
        paper("E", "2025-05-01", status="needs_review"),                # pending -> outside.jsonl
        paper("X", "2024-01-01", status="out_of_scope"),                # out of scope -> outside.jsonl
    ]
    kw.setdefault("active_ids", ["A", "B", "C", "G"])
    kw.setdefault("cites", CITES)
    kw.setdefault("threads", THREADS)
    kw.setdefault("vectors", VECTORS)
    topics = {"A": ["Prompt injection", "Jailbreaks"], "B": ["Prompt injection"], "C": ["Jailbreaks"]}
    return write_source(tmp_path / "src", papers, paper_topics=topics, **kw)


def rows(snap, sql):
    return [tuple(r) for r in snap.conn.execute(sql)]


def test_citations_come_from_refs_as_work_ids(tmp_path):
    m = build(source(tmp_path), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    assert rows(s, "SELECT src, dst FROM citations ORDER BY src, dst") == sorted(CITES)
    assert m["format"] == 2 and m["counts"]["citations"] == 4


def test_stale_shards_are_ignored(tmp_path):
    src = source(tmp_path, stale_shards=2)                 # files 2 and 3 exist, meta.shards is 2
    assert (src / "dist/data/starmap-rel-3.json").is_file()
    m = build(src, tmp_path / "out")
    assert rows(Snapshot(tmp_path / "out"), "SELECT src, dst FROM citations ORDER BY src, dst") == sorted(CITES)
    assert sorted(k for k in m["inputs"] if k.startswith("rel-")) == ["rel-0", "rel-1"]


def test_missing_or_inconsistent_shards_refused(tmp_path):
    src = source(tmp_path)
    (src / "dist/data/starmap-rel-1.json").unlink()
    with pytest.raises(BuildError, match="starmap-rel-1.json"):
        build(src, tmp_path / "out")
    src2 = source(tmp_path / "two")
    f = src2 / "dist/data/starmap-rel-0.json"
    rel = json.loads(f.read_text())
    rel["0"]["refs"].append(3)                             # A cites G, but G's citedBy does not say so
    f.write_text(json.dumps(rel))
    with pytest.raises(BuildError, match="refs and citedBy disagree"):
        build(src2, tmp_path / "out2")


def test_threads_keep_member_and_attached_apart(tmp_path):
    m = build(source(tmp_path), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    assert rows(s, "SELECT id, topic, label, median_year, unclustered FROM threads ORDER BY id") == [
        ("00-00", "Prompt injection", "", None, 1),
        ("00-01", "Prompt injection", "tool, poisoning", 2025, 0),
        ("01-01", "Jailbreaks", "roleplay", None, 0)]
    assert rows(s, "SELECT thread, id, role, bright FROM work_threads ORDER BY thread, id") == [
        ("00-00", "G", "member", 0), ("00-01", "A", "member", 1), ("00-01", "B", "member", 0),
        ("00-01", "C", "attached", 0), ("01-01", "A", "member", 0), ("01-01", "C", "member", 0)]
    assert m["counts"]["threads"] == 3


def test_vector_rows_align_with_works(tmp_path):
    # the star-map build stores embeddings in its own order; the snapshot stores them in works order
    m = build(source(tmp_path, embedding_order=["C", "G", "A", "B"]), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    vec = np.load(tmp_path / "out" / "vectors.npy")
    assert vec.dtype == np.float32 and vec.shape == (4, 3)
    for i, wid in enumerate(sorted(s.works)):
        want = np.array(VECTORS[wid], dtype=np.float32)
        assert np.allclose(vec[i], want / np.linalg.norm(want), atol=1e-6)
    assert m["files"]["vectors.npy"]["sha256"] == sha256_file(tmp_path / "out" / "vectors.npy")
    assert m["files"]["vectors.npy"]["rows"] == 4 and m["embedding_model"] == {"base": "test-encoder"}


def test_embeddings_for_other_works_refused(tmp_path):
    with pytest.raises(BuildError, match="embeddings"):
        build(source(tmp_path, embedding_order=["A", "B", "C"]), tmp_path / "out")
    assert not (tmp_path / "out" / "atlas.sqlite").exists()


def test_outside_records_are_kept_apart_and_not_counted(tmp_path):
    m = build(source(tmp_path), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    outside = [json.loads(line) for line in (tmp_path / "out" / "outside.jsonl").read_text().splitlines()]
    assert [(r["id"], r["status"]) for r in outside] == [("E", "needs_review"), ("X", "out_of_scope")]
    assert outside[0]["title"] == "Title E" and outside[0]["date"] == "2025-05-01"
    assert sorted(s.works) == ["A", "B", "C", "G"]
    assert m["counts"]["works"] == 4 == s.count_works()["denominator"]
    assert m["files"]["outside.jsonl"]["records"] == 2
    assert m["files"]["outside.jsonl"]["by_status"] == {"needs_review": 1, "out_of_scope": 1}
    assert m["files"]["outside.jsonl"]["sha256"] == sha256_file(tmp_path / "out" / "outside.jsonl")
    assert s.get_works(["E"])["missing"] == ["E"]


def test_starmap_release_must_match_atlas(tmp_path):
    with pytest.raises(BuildError, match="starmap.json is stale"):
        build(source(tmp_path, starmap_release="R001"), tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_changed_snapshot_files_refused(tmp_path):
    build(source(tmp_path), tmp_path / "out")
    with open(tmp_path / "out" / "outside.jsonl", "a") as f:
        f.write("{}\n")
    with pytest.raises(SnapshotError, match="outside.jsonl"):
        Snapshot(tmp_path / "out")


def test_manifest_hashes_every_input(tmp_path):
    src = source(tmp_path)
    m = build(src, tmp_path / "out")
    assert {"embeddings", "embedding_ids", "rel-0", "rel-1", "starmap", "atlas"} <= set(m["inputs"])
    for rec in m["inputs"].values():
        assert rec["sha256"] == sha256_file(src / rec["path"])


def test_format_1_snapshots_still_open():
    r077 = Path(os.environ.get("ATLAS_R077_SNAPSHOT_DIR", "/nonexistent"))
    if not (r077 / "atlas.sqlite").is_file():
        pytest.skip("needs a format 1 snapshot (release R077, not public) at ATLAS_R077_SNAPSHOT_DIR")
    s = Snapshot(r077)
    assert s.release == "R077" and s.manifest["format"] == 1
    assert s.count_works()["denominator"] == s.manifest["counts"]["works"]
