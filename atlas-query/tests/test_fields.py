"""Teams, open resources, authors and has_code: in the data files, in filters and in grouped counts."""

import json

import pytest

from atlas_query import QueryError, Snapshot, Workspace, build, export_data, load_data
from atlas_query.datafiles import ABSENT_FIELDS, DATA_FILES, WORK_FIELDS, data_hashes
from conftest import paper, write_source
from test_build_v2 import CITES, THREADS, VECTORS

TEAMS = [
    {"id": "T1", "name": "Alpha University", "type": "organization"},
    {"id": "T2", "name": "Beta Lab", "type": "research_group"},
    {"id": "T4", "name": "Delta Corp", "type": "organization"},       # only on a pending record: not exported
    {"id": "T5", "name": "alpha university", "type": "organization"},  # same name recorded twice
]
RESOURCES = [
    {"id": "R1", "kind": "repository", "title": "org/code", "url": "https://git/x"},
    {"id": "R2", "kind": "dataset", "title": "The data", "url": "https://data/x"},
    {"id": "R3", "kind": "project_page", "title": "Project", "url": "https://page/x"},
    {"id": "R9", "kind": "repository", "title": "org/out", "url": "https://git/out"},   # only on an out-of-scope record
]


def source(tmp_path):
    papers = [
        paper("A", "2025-03-04", title="Pop-up attacks on GUI agents", authors=["Ann Lee"], teams=["T1", "T2"],
              resources=["R1", "R2"]),
        paper("B", "2025", title="Layer scaling defence", authors=["Jiaping Gui", "Bo Chen"], teams=["T1"],
              resources=["R3"], aliases=["Layer scaling defence", "Jiaping Gui", "Bo Chen"]),
        paper("C", "2025-07", teams=["T5"], authors=[]),
        paper("G", "2027", resources=["R1"]),                                   # no team, no authors recorded
        paper("E", "2025-05-01", status="needs_review", teams=["T4"]),
        paper("X", "2024-01-01", status="out_of_scope", resources=["R9"]),
    ]
    topics = {"A": ["Prompt injection", "Jailbreaks"], "B": ["Prompt injection"], "C": ["Jailbreaks"]}
    return write_source(tmp_path / "src", papers, resources=RESOURCES, teams=TEAMS, paper_topics=topics,
                        active_ids=["A", "B", "C", "G"], cites=CITES, threads=THREADS, vectors=VECTORS)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fields")
    build(source(tmp), tmp / "snap")
    export_data(tmp / "snap", tmp / "data")
    return tmp / "snap", tmp / "data", load_data(tmp / "data", tmp / "cache")


@pytest.fixture(scope="module")
def original(dirs):
    return Snapshot(dirs[0])


@pytest.fixture(scope="module")
def rebuilt(dirs):
    return Snapshot(dirs[2])


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


# ---- data files ---------------------------------------------------------------

def test_works_file_has_authors_and_has_code(dirs):
    works = lines(dirs[1] / "works.jsonl")
    assert all(list(w) == WORK_FIELDS for w in works) and {"authors", "has_code"} <= set(WORK_FIELDS)
    by_id = {w["id"]: w for w in works}
    assert by_id["B"]["authors"] == ["Jiaping Gui", "Bo Chen"] and by_id["C"]["authors"] == []
    assert [by_id[i]["has_code"] for i in "ABCG"] == [True, False, False, True]


def test_teams_and_resources_files_have_the_rows_of_the_snapshot_tables(dirs, original):
    _, data, _ = dirs
    teams, resources = lines(data / "teams.jsonl"), lines(data / "resources.jsonl")
    n = lambda table: original.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    assert len(teams) == n("teams") == 3 and len(resources) == n("resources") == 3
    assert teams == [{"id": "T1", "name": "Alpha University", "type": "organization", "works": ["A", "B"]},
                     {"id": "T2", "name": "Beta Lab", "type": "research_group", "works": ["A"]},
                     {"id": "T5", "name": "alpha university", "type": "organization", "works": ["C"]}]
    assert resources[0] == {"id": "R1", "kind": "repository", "title": "org/code", "url": "https://git/x",
                            "works": ["A", "G"]}
    assert [r["kind"] for r in resources] == ["repository", "dataset", "project_page"]
    m = json.loads((data / "MANIFEST.json").read_text())
    assert m["files"]["teams.jsonl"]["records"] == 3 and m["files"]["resources.jsonl"]["records"] == 3
    assert m["teams_by_type"] == {"organization": 2, "research_group": 1}
    assert m["resources_by_kind"] == {"dataset": 1, "project_page": 1, "repository": 1}
    assert (m["works_with_code"], m["works_without_team"]) == (2, 1)
    assert {"teams.jsonl", "resources.jsonl"} <= set(DATA_FILES)


def test_export_twice_gives_identical_files_including_the_new_ones(dirs, tmp_path):
    export_data(dirs[0], tmp_path / "again")
    assert data_hashes(tmp_path / "again") == data_hashes(dirs[1])
    assert len(data_hashes(dirs[1])) == 10


def test_screening_records_and_aliases_stay_out(dirs, rebuilt):
    text = "".join((dirs[1] / n).read_text() for n in ("works.jsonl", "teams.jsonl", "resources.jsonl"))
    assert "Delta Corp" not in text and "org/out" not in text and "searchAliases" not in text
    assert not {"has_code", "authors", "teams", "resources"} & set(ABSENT_FIELDS)
    assert {"aliases", "scope_reason", "claim_status", "status_note", "raw_tags", "evidence"} <= rebuilt.absent
    item = rebuilt.get_works(["A"])["items"][0]
    assert not set(item) & rebuilt.absent


# ---- the rebuilt database answers like the full snapshot ----------------------------

def test_get_returns_authors_teams_and_resources(rebuilt, original):
    item = rebuilt.get_works(["A"])["items"][0]
    assert item["authors"] == ["Ann Lee"] and item["has_code"] is True
    assert item["teams"] == [{"id": "T1", "name": "Alpha University", "type": "organization"},
                             {"id": "T2", "name": "Beta Lab", "type": "research_group"}]
    assert item["resources"] == [{"id": "R1", "kind": "repository", "title": "org/code", "url": "https://git/x"},
                                 {"id": "R2", "kind": "dataset", "title": "The data", "url": "https://data/x"}]
    full = original.get_works(["A"])["items"][0]
    assert all(item[k] == full[k] for k in ("authors", "teams", "resources", "has_code"))


def test_has_code_filter_and_grouping(rebuilt, original):
    for s in (rebuilt, original):
        assert s._select(s._normalize_filters({"has_code": True}))[0] == ["A", "G"]
        assert s.count_works(group_by=["has_code"])["rows"] == [{"has_code": False, "n": 2}, {"has_code": True, "n": 2}]


def test_team_filter_takes_ids_or_names_and_counts_a_work_once(rebuilt, original):
    for s in (rebuilt, original):
        pick = lambda f: s._select(s._normalize_filters(f))[0]
        assert pick({"teams": ["T1"]}) == ["A", "B"]
        assert pick({"teams": ["T1", "T2"]}) == ["A", "B"]                # A has both teams: still one work
        assert pick({"teams": ["Beta Lab"]}) == ["A"]
        assert pick({"teams": ["ALPHA university"]}) == ["A", "B", "C"]   # every team recorded under that name
        with pytest.raises(QueryError, match="Alpha University"):         # an unknown name is answered with near ones
            pick({"teams": ["alpha"]})
        with pytest.raises(QueryError, match="no team"):
            pick({"teams": ["Delta Corp"]})


def test_group_by_team_equals_the_snapshot_and_states_how_it_counts(rebuilt, original):
    direct: dict[str, int] = {}
    for r in original.conn.execute("SELECT json_extract(record, '$.teams') AS t FROM works"):
        for tid in json.loads(r["t"] or "[]"):
            direct[tid] = direct.get(tid, 0) + 1
    assert direct == {"T1": 2, "T2": 1, "T5": 1}
    for s in (rebuilt, original):
        got = s.count_works(group_by=["team"])
        assert {r["team"]: r["n"] for r in got["rows"]} == direct
        assert got["rows"][0] == {"team": "T1", "team_name": "Alpha University", "n": 2}
        assert got["denominator"] == 4 and got["unknown"] == {"team": 1}   # 4 works, not 2 + 1 + 1 + unknown
        assert got["unit"] == "distinct works"
        assert any("counted once under each" in n for n in got["notes"])
        assert got["team_rows"] == {"teams": 3, "shown": 3}
        cross = s.count_works(group_by=["team", "has_code"])["rows"]
        assert {"team": "T1", "team_name": "Alpha University", "has_code": True, "n": 1} in cross


def test_only_the_largest_teams_are_listed(rebuilt, monkeypatch):
    monkeypatch.setattr("atlas_query.core.TEAM_ROWS", 2)
    got = rebuilt.count_works(group_by=["team"])
    assert [r["team"] for r in got["rows"]] == ["T1", "T5"] and got["team_rows"] == {"teams": 3, "shown": 2}
    assert any("2 teams with the most works" in n for n in got["notes"])


def test_resource_kind_filter_and_grouping(rebuilt, original):
    for s in (rebuilt, original):
        pick = lambda f: s._select(s._normalize_filters(f))[0]
        assert pick({"resource_kinds": ["repository"]}) == ["A", "G"]
        assert pick({"resource_kinds": ["dataset", "project_page"]}) == ["A", "B"]
        with pytest.raises(QueryError, match="valid values"):
            pick({"resource_kinds": ["code"]})
        got = s.count_works(group_by=["resource_kind"])
        assert got["rows"] == [{"resource_kind": "dataset", "n": 1}, {"resource_kind": "project_page", "n": 1},
                               {"resource_kind": "repository", "n": 2}]
        assert got["denominator"] == 4 and got["unknown"] == {"resource_kind": 1} and got["unit"] == "distinct works"


def test_keywords_do_not_match_author_names_but_the_author_filter_does(dirs, rebuilt, original, tmp_path):
    # In the full snapshot the aliases (author names) are searched: "GUI" finds the paper by Jiaping Gui.
    assert sorted(original._match("GUI")[1]) == ["A", "B"]
    ws = Workspace(rebuilt, tmp_path / "run")
    got = ws.match_keyword("GUI")
    assert got["total"] == 1 and ws.list(got["set"])["rows"][0].startswith("A\t")
    by_author = ws.match_tags({"authors": ["Gui"]})
    assert by_author["total"] == 1 and ws.list(by_author["set"])["rows"][0].startswith("B\t")
    pick = lambda f: rebuilt._select(rebuilt._normalize_filters(f))[0]
    assert pick({"authors": ["jiaping gui"]}) == ["B"] and pick({"authors": ["Gui Jiaping"]}) == ["B"]
    assert pick({"authors": ["Gu"]}) == [] and pick({"authors": ["Lee", "Chen"]}) == ["A", "B"]   # whole words; any
    assert ws.match_keyword("GUI", {"authors": ["Ann Lee"]})["total"] == 1
    with pytest.raises(QueryError, match="authors"):
        pick({"authors": [""]})


def test_overview_groups_by_team_and_resource_kind(rebuilt, tmp_path):
    ws = Workspace(rebuilt, tmp_path / "run")
    s = ws.match_tags({"date_from": "2025", "date_to": "2027"})["set"]
    got = ws.overview(s, group_by=["team"])
    assert got["total"] == 4 and got["unit"] == "distinct works" and got["team_rows"]["teams"] == 3
    assert ws.overview(s, group_by=["resource_kind"])["rows"][-1] == {"resource_kind": "repository", "n": 2}


def test_dataset_info_reports_teams_and_resources(rebuilt, original):
    for s in (rebuilt, original):
        info = s.dataset_info()
        assert info["teams"] == {"total": 3, "by_type": {"organization": 2, "research_group": 1}}
        assert info["resources"] == {"total": 3, "by_kind": {"dataset": 1, "project_page": 1, "repository": 1}}
        assert {"team", "resource", "authors", "has_code"} <= set(info["definitions"])


def test_info_and_threads_are_read_only_steps_of_a_run(rebuilt, tmp_path):
    ws = Workspace(rebuilt, tmp_path / "run")
    info = ws.info()
    assert info == rebuilt.dataset_info() and info["counts"]["teams"] == 3
    got = ws.threads("Prompt injection")
    assert (got["total"], got["shown"], got["remaining"]) == (2, 2, 0)
    assert got["threads"][1]["examples"] == ["Pop-up attacks on GUI agents"]
    with pytest.raises(QueryError, match="unknown topic"):
        ws.threads("nope")
    ledger = ws.ledger()
    assert [s["op"] for s in ledger["steps"]] == ["info", "threads"] and ledger["sets"] == []
