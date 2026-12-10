"""Citations from a citations file (build --citations): links and counts from OpenAlex instead of the star map."""

import json

import pytest

from atlas_query import BuildError, Snapshot, Workspace, build, export_data, load_data
from atlas_query.build import sha256_file
from atlas_query.cli import main
from atlas_query.packaging import build_packages
from atlas_query.textenc import build_text_index
from atlas_query.workspace import CITATION_NOTE, NO_CITATIONS_NOTE, NO_CITATIONS_SEARCH_NOTE
from conftest import paper, write_source, write_text_model
from test_v2 import TEXTS, VECTORS, WORDS

STAR_CITES = [("C", "A")]          # the star map's (Semantic Scholar) links: a file replaces them
OPENALEX = {
    "source": "OpenAlex", "fetched": "2026-12-09", "license": "CC0 1.0", "licenseUrl": "https://openalex.org/about",
    "edges": [["A", "B"], ["G", "A"], ["H", "G"],
              ["H", "G"],                                   # the same link twice
              ["A", "REC-OUT-1"], ["REC-OUT-2", "B"],       # one end is not a work of the snapshot
              ["REC-OUT-1", "REC-OUT-2"]],                  # neither end is
    "citedByCount": {"A": 12, "B": 0, "G": 3, "REC-OUT-1": 99},
}
KEPT = [("A", "B"), ("G", "A"), ("H", "G")]
LICENCE = {"name": "CC0 1.0", "url": "https://openalex.org/about"}
DROP = object()                    # write_file: leave the field out


def make_source(root, cites=STAR_CITES):
    """Works A, B, C, G, H with titles and abstracts (as in test_v2), and the star map's links `cites`."""
    papers = [paper(i, f"2025-0{n}-01", title=t) for n, (i, (t, _)) in enumerate(TEXTS.items(), 1)]
    src = write_source(root / "src", papers, cites=cites, vectors=VECTORS)
    (src / "research-paths/starmap/texts.jsonl").write_text("".join(
        json.dumps({"id": i, "title": t, "text": a, "source": "test"}) + "\n" for i, (t, a) in TEXTS.items()))
    return src


def write_file(path, **changes):
    data = {k: v for k, v in {**OPENALEX, **changes}.items() if v is not DROP}
    path.write_text(json.dumps(data))
    return path


def rows(snap, sql):
    return [tuple(r) for r in snap.conn.execute(sql)]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("openalex")
    m = build(make_source(root), root / "snap", citations=write_file(root / "openalex.json"))
    return root, m


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """The same works with no citation data: no links in the star map and no file."""
    root = tmp_path_factory.mktemp("bare")
    build(make_source(root, cites=[]), root / "snap")
    return root


# ---- without a file: as before ------------------------------------------------------------------

def test_without_a_file_the_build_is_as_before(tmp_path):
    m = build(make_source(tmp_path), tmp_path / "snap")
    assert "citations_licence" not in m and "citations_file" not in m and "citations" not in m["inputs"]
    assert (m["citations_source"], m["citations_observed"]) == ("test", "2026-01-01")
    assert sorted(k for k in m["inputs"] if k.startswith("rel-")) == ["rel-0", "rel-1", "rel-2"]
    s = Snapshot(tmp_path / "snap")
    assert rows(s, "SELECT src, dst FROM citations ORDER BY src, dst") == STAR_CITES
    assert [k for k, in rows(s, "SELECT key FROM meta ORDER BY key")] == [
        "citations_observed", "citations_source", "cutoff", "embedding_model", "format", "release",
        "scope_policy", "source_commit"]
    assert "citations_licence" not in export_data(tmp_path / "snap", tmp_path / "data")


# ---- 2. which links are kept ----------------------------------------------------------------------

def test_only_links_between_works_of_the_snapshot_are_kept_and_the_rest_counted(built):
    root, m = built
    s = Snapshot(root / "snap")
    assert rows(s, "SELECT src, dst FROM citations ORDER BY src, dst") == KEPT     # the star map's C->A is gone
    assert m["citations_file"] == {"edges": 7, "duplicates": 1, "dropped": 3, "kept": 3, "works_with_count": 3}
    assert m["counts"]["citations"] == 3
    # counts come from citedByCount; a work it does not name has an unknown count, not zero
    assert {i: w["citations"] for i, w in s.works.items()} == {"A": 12, "B": 0, "C": None, "G": 3, "H": None}
    assert m["inputs"]["citations"]["sha256"] == sha256_file(root / "openalex.json")
    assert not any(k.startswith("rel-") for k in m["inputs"])                    # the shards are not read


@pytest.mark.parametrize("loop", [["B", "B"], ["REC-OUT-1", "REC-OUT-1"]])
def test_a_link_from_a_work_to_itself_is_an_error(tmp_path, loop):
    f = write_file(tmp_path / "loop.json", edges=OPENALEX["edges"] + [loop])
    with pytest.raises(BuildError, match="links from a work to itself"):
        build(make_source(tmp_path), tmp_path / "snap", citations=f)
    assert not (tmp_path / "snap").exists()


def test_malformed_edges_and_counts_are_refused(tmp_path):
    src = make_source(tmp_path)
    for changes, message in [({"edges": [["A", "B", "C"]]}, "not a \\[citing id, cited id\\] pair"),
                             ({"edges": DROP}, "needs 'edges'"),
                             ({"citedByCount": {"A": -1}}, "not a count"),
                             ({"citedByCount": {"A": True}}, "not a count")]:
        with pytest.raises(BuildError, match=message):
            build(src, tmp_path / "snap", citations=write_file(tmp_path / "bad.json", **changes))


# ---- 3. source, fetch date and licence -----------------------------------------------------------

def test_the_manifest_carries_source_fetch_date_and_licence(built):
    root, m = built
    assert (m["citations_source"], m["citations_observed"], m["citations_licence"]) == (
        "OpenAlex", "2026-12-09", LICENCE)
    meta = {k: json.loads(v) for k, v in rows(Snapshot(root / "snap"), "SELECT key, value FROM meta")}
    assert (meta["citations_source"], meta["citations_observed"], meta["citations_licence"]) == (
        "OpenAlex", "2026-12-09", LICENCE)


@pytest.mark.parametrize("field", ["source", "fetched", "license", "licenseUrl"])
def test_a_file_without_source_fetch_date_or_licence_is_refused(tmp_path, field):
    src = make_source(tmp_path)
    for value in (DROP, "", "  "):
        with pytest.raises(BuildError, match=f"lacks \\['{field}'\\]"):
            build(src, tmp_path / "snap", citations=write_file(tmp_path / "bad.json", **{field: value}))
    with pytest.raises(BuildError, match="not a day"):
        build(src, tmp_path / "snap", citations=write_file(tmp_path / "bad.json", fetched="2026-12"))
    assert not (tmp_path / "snap").exists()


def test_the_packages_pass_the_licence_through(built, tmp_path):
    root, _ = built
    build_packages(root / "snap", tmp_path / "pkg")
    for package in ("skill", "raw"):
        dm = json.loads((tmp_path / "pkg" / package / "data/MANIFEST.json").read_text())
        assert (dm["citations_source"], dm["citations_observed"], dm["citations_licence"]) == (
            "OpenAlex", "2026-12-09", LICENCE)
    data = tmp_path / "pkg/raw/data"
    assert (data / "citations.csv").read_text().splitlines() == ["citing,cited", "A,B", "G,A", "H,G"]
    works = [json.loads(line) for line in (data / "works.jsonl").read_text().splitlines()]
    assert [w["citations"] for w in works] == [12, 0, None, 3, None]
    # the skill rebuilds its snapshot from the data files: the links are there too, and so is the licence
    rebuilt = Snapshot(load_data(data, cache_root=tmp_path / "cache"))
    assert rebuilt.has_citations and rebuilt.citation_neighbors(["G"]) == {"A": ["G"], "H": ["G"]}
    assert rebuilt.manifest["citations_licence"] == LICENCE
    meta = {k: json.loads(v) for k, v in rows(rebuilt, "SELECT key, value FROM meta")}
    assert (meta["citations_source"], meta["citations_observed"], meta["citations_licence"]) == (
        "OpenAlex", "2026-12-09", LICENCE)
    # the documents state where the citations come from, when they were fetched and their licence
    stated = "CC0 1.0 (https://openalex.org/about)"
    for doc in ("skill/SKILL.md", "skill/reference/fields.md", "raw/README.md"):
        text = (tmp_path / "pkg" / doc).read_text()
        assert stated in text and "OpenAlex" in text and "2026-12-09" in text, doc


def test_data_without_a_licence_rebuild_as_before(tmp_path):
    """Data files of a snapshot built without a citations file: no licence in the rebuilt meta table."""
    build(make_source(tmp_path), tmp_path / "snap")
    export_data(tmp_path / "snap", tmp_path / "data")
    rebuilt = Snapshot(load_data(tmp_path / "data", cache_root=tmp_path / "cache"))
    assert "citations_licence" not in rebuilt.manifest
    assert [k for k, in rows(rebuilt, "SELECT key FROM meta ORDER BY key")] == [
        "citations_observed", "citations_source", "cutoff", "embedding_model", "format", "release",
        "scope_policy", "source_commit"]


# ---- 4. expand_citations and search on a snapshot built with the file ---------------------------

def test_expand_citations_returns_the_neighbours_and_no_missing_data_note(built, bare, tmp_path):
    root, _ = built
    s = Snapshot(root / "snap")
    assert s.has_citations
    got = Workspace(s, tmp_path / "run").expand_citations(["G"])
    items = json.loads((tmp_path / "run/sets" / f"{got['set']}.json").read_text())["items"]
    assert [i["id"] for i in items] == ["A", "H"]                 # G cites A, H cites G: both from the file
    assert got["notes"][0] == CITATION_NOTE and not any("no citation data" in n for n in got["notes"])
    # the same works without the file have no citation data, and the note says so
    none = Workspace(Snapshot(bare / "snap"), tmp_path / "run2").expand_citations(["G"])
    assert none["total"] == 0 and none["notes"][0] == NO_CITATIONS_NOTE


def test_search_with_expand_takes_the_citations_route(built, bare, tmp_path):
    model = write_text_model(tmp_path / "model", WORDS)
    results = {}
    for name, root in (("file", built[0]), ("bare", bare)):
        build_text_index(root / "snap", model, tmp_path / name / "index")
        ws = Workspace(Snapshot(root / "snap", text_dir=tmp_path / name / "index"), tmp_path / name / "run")
        got = ws.search(["provenance labels"], expand=True)
        items = json.loads((ws.path / "sets" / f"{got['set']}.json").read_text())["items"]
        results[name] = got, {i["id"]: [v["match"] for v in i["via"]] for i in items}
    got, via = results["file"]
    assert got["routes"]["citations"]["ranked"] > 0 and "citations" in via["G"]
    assert not any("no citation data" in n for n in got["notes"])
    got, via = results["bare"]
    assert got["routes"]["citations"]["ranked"] == 0 and NO_CITATIONS_SEARCH_NOTE in got["notes"]


# ---- the command line ------------------------------------------------------------------------------

def test_build_command_takes_a_citations_file(capsys, tmp_path):
    src = make_source(tmp_path)
    code = main(["build", "--source", str(src), "--out", str(tmp_path / "plain")])
    assert code == 0 and list(json.loads(capsys.readouterr().out)) == [
        "release", "cutoff", "content_hash", "counts", "files"]
    code = main(["build", "--source", str(src), "--out", str(tmp_path / "snap"),
                 "--citations", str(write_file(tmp_path / "openalex.json"))])
    got = json.loads(capsys.readouterr().out)
    assert code == 0 and got["citations_licence"] == LICENCE and got["citations_file"]["dropped"] == 3
    assert (got["citations_source"], got["citations_observed"], got["counts"]["citations"]) == (
        "OpenAlex", "2026-12-09", 3)
    code = main(["build", "--source", str(src), "--out", str(tmp_path / "bad"),
                 "--citations", str(write_file(tmp_path / "bad.json", licenseUrl=DROP))])
    assert code == 2 and "licenseUrl" in capsys.readouterr().err
