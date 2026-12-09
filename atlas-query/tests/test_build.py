import shutil
import sqlite3
import subprocess

import pytest

from atlas_query import BuildError, Snapshot, SnapshotError, build
from atlas_query.build import date_parts
from conftest import paper, write_source


def synthetic(tmp_path, **kw):
    papers = [
        paper("A", "2025-03-04", resources=["R1"]),                     # repository -> has_code
        paper("B", "2025", publication={"status": "accepted", "venueName": "USENIX Security"}),
        paper("C", "2025-07", resources=["R2"]),                        # dataset only -> no code
        paper("D", "2025-05-01", withdrawal={"date": "2025-06-01"}),    # withdrawn -> excluded
        paper("E", "2025-05-01", status="needs_review"),                # pending -> excluded
        paper("F", "2026-02-10"),                                       # exact date after cutoff -> excluded
        paper("G", "2027"),                                             # year after cutoff year -> kept, year unknown
    ]
    resources = [{"id": "R1", "kind": "repository"}, {"id": "R2", "kind": "dataset"}]
    topics = {"A": ["Prompt injection", "Jailbreaks"], "B": ["Other topics"], "C": ["Jailbreaks"]}
    kw.setdefault("active_ids", ["A", "B", "C", "G"])
    return write_source(tmp_path / "src", papers, resources, paper_topics=topics,
                        paper_forms={"A": "method"}, **kw)


def test_build_rules_on_synthetic_source(tmp_path):
    build(synthetic(tmp_path), tmp_path / "out")
    s = Snapshot(tmp_path / "out")
    assert sorted(s.works) == ["A", "B", "C", "G"]
    assert s.works["A"]["has_code"] == 1 and s.works["C"]["has_code"] == 0
    assert s.works["B"]["published"] == 1 and s.works["A"]["published"] == 0
    assert s.work_topics["A"] == ["Jailbreaks", "Prompt injection"]
    assert s.work_topics["B"] == []                    # 'Other topics' is not canonical
    assert s.works["G"]["year"] is None and s.works["G"]["date_precision"] == "year"
    assert s.manifest["counts"]["works_without_topic"] == 2


def test_date_parts():
    assert date_parts("2025-02", "2026-01-31") == {
        "date": "2025-02", "date_precision": "month", "date_start": "2025-02-01", "date_end": "2025-02-28",
        "year": 2025, "half": "2025-H1", "quarter": "2025-Q1", "month": "2025-02"}
    p = date_parts("2024", "2026-01-31")
    assert (p["date_start"], p["date_end"], p["year"], p["month"]) == ("2024-01-01", "2024-12-31", 2024, None)
    assert date_parts(None, "2026-01-31")["date_precision"] is None


def test_t8_release_mismatch_refused(tmp_path):
    src = synthetic(tmp_path, release_guides="R001")
    with pytest.raises(BuildError, match="inputs disagree"):
        build(src, tmp_path / "out")
    assert not (tmp_path / "out" / "atlas.sqlite").exists()


def test_stale_star_map_inputs_refused(tmp_path):
    with pytest.raises(BuildError, match="starmap.json is stale"):
        build(synthetic(tmp_path, starmap_release="R001"), tmp_path / "out")
    with pytest.raises(BuildError, match="stale"):
        build(synthetic(tmp_path, active_ids=["A", "B", "C"]), tmp_path / "out2")


def test_t8_expected_release_refused(tmp_path):
    with pytest.raises(BuildError, match="expected release R999"):
        build(synthetic(tmp_path), tmp_path / "out", expect_release="R999")


def test_t8_tampered_snapshot_refused(tmp_path):
    build(synthetic(tmp_path), tmp_path / "out")
    shutil.copytree(tmp_path / "out", tmp_path / "bad")
    with sqlite3.connect(tmp_path / "bad" / "atlas.sqlite") as c:
        c.execute("UPDATE works SET has_code = 1 WHERE id = 'C'")
    with pytest.raises(SnapshotError, match="content hash"):
        Snapshot(tmp_path / "bad")


def test_dirty_input_refused(tmp_path):
    src = synthetic(tmp_path)
    git = ["git", "-C", str(src), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "x"], check=True)
    build(src, tmp_path / "ok")                          # clean commit builds
    with open(src / "dist/data/topic-taxonomy.json", "a") as f:
        f.write(" ")
    with pytest.raises(BuildError, match="uncommitted"):
        build(src, tmp_path / "out")


def test_t7_build_is_deterministic(tmp_path):
    # Two builds of the same (synthetic) source give the same content. This used to rebuild the real
    # platform checkout; the real data is now read from a fixed snapshot, which cannot be rebuilt from git
    # (the embeddings and texts it was built from are not tracked).
    src = synthetic(tmp_path)
    first, second = build(src, tmp_path / "one"), build(src, tmp_path / "two")
    assert second["content_hash"] == first["content_hash"]
    assert second["counts"] == first["counts"]
    assert (tmp_path / "one/vectors.npy").read_bytes() == (tmp_path / "two/vectors.npy").read_bytes()


def test_fixed_snapshot_is_the_recorded_r078(snap):
    # The integration tests' data: release R078 as built on 2026-11-30 (see conftest.real_snapshot_dir).
    assert snap.release == "R078" and snap.manifest["counts"]["works"] == 6686
