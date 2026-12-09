"""Research teams: the fact file made from the site's team data, its place in the data files, and the
filters and grouped counts over it.

The checks marked r078 compare with the site's own files at the fixed snapshot's source commit, read
from git; they hold for release R078 only.
"""

import collections
import io
import json
import subprocess
import tarfile

import pytest

from atlas_query import build
from atlas_query.facts import (FACT_FILES, FACTS_INFO_NAME, MODEL_FIELDS, MODEL_QUOTES_NAME, MODEL_USE_PAPERS_SOURCE, MODEL_USE_SOURCE,
                               MODELS_NAME, RESEARCH_TEAM_FIELDS, RESEARCH_TEAMS_NAME, TEAMS_INDEX_SOURCE,
                               TEAMS_SOURCE, WORK_MODELS_NAME, FactsError, build_facts)
from conftest import REPO, paper, write_source
from test_build_v2 import CITES, THREADS, VECTORS

DIRECTIONS = ["Tool poisoning", "Roleplay jailbreaks"]
# Team 0 signs A, B, C and Z (Z is not in the library); team 1 signs A and G.
SITE_TEAMS = [
    {"id": "A900", "name": "Ann Lee", "aliases": ["A. Lee"], "inst": "Alpha University", "cc": "US",
     "insts": [["Alpha University", 3], ["Beta Lab", 1]], "papers": ["B", "A", "C", "Z"], "lastOf": ["A", "Z"],
     "paperLine": {"A": 0, "B": 0, "C": 1, "Z": 1}, "n": 4, "own": 2, "years": {"2025": 4}},
    {"id": "A100", "name": "Bo Chen", "aliases": [], "inst": "Delta Corp", "cc": "",
     "insts": [["Delta Corp", 2]], "papers": ["A", "G"], "lastOf": ["G"], "paperLine": {"G": 1}, "n": 2, "own": 1,
     "years": {"2025": 1, "2027": 1}},
]


LETTERS = {"subject": "s", "agent": "a", "judge": "j", "attacker": "x", "guard": "g", "trained": "t", "data": "d",
           "embed": "e", "baseline": "b", "other": "o"}
# key: label, family, kind, open weights, release month
SITE_MODELS = {"gpt4o": ["GPT-4o", "GPT", "llm", False, "2024-05"], "qwen3": ["Qwen3", "Qwen", "llm", True, "2025-04"],
               "any-llama": ["Llama (version not stated)", "Llama", "llm", True, None],
               "n:tinyguard": ["TinyGuard", "TinyGuard", "guard", None, None]}
# work: [model key, name as written, role letters, quoted sentence, quote found word for word]
SITE_USES = {
    "A": [["gpt4o", "GPT-4o", "as", "We evaluate GPT-4o as the agent.", 1],
          ["gpt4o", "GPT-4o-mini", "j", "GPT-4o-mini judges the outcome.", 1],
          ["qwen3", "Qwen3-8B", "t", "We fine-tune Qwen3-8B.", 0]],
    "B": [["any-llama", "Llama", "s", "Llama is studied.", 1], ["n:tinyguard", "TinyGuard", "g", "TinyGuard filters.", 1]],
    "C": [["qwen3", "Qwen3", "s", "Qwen3 is the subject.", 1], ["qwen3", "Qwen3", "b", "Qwen3 as a baseline.", 1]],
    "Z": [["gpt4o", "GPT-4o", "s", "Not a work of the library.", 1]],
}


def site_files(root, teams=SITE_TEAMS, release="R002", index=None, uses=SITE_USES, through="2026-01-31"):
    extra = root / "living/data-extra"
    extra.mkdir(parents=True, exist_ok=True)
    (extra / "model-use-papers.json").write_text(json.dumps({
        "meta": {"version": {"through": through}, "papers": 5, "letters": LETTERS}, "gens": SITE_MODELS,
        "papers": uses}))
    (extra / "model-use.json").write_text(json.dumps({"meta": {
        "extracted": "2026-02-01", "through": through, "reader": "a test reader", "papersRead": 5, "analysed": 3,
        "abstractOnly": 1, "years": ["2025"]}}))
    d = root / "dist/data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "research-teams.json").write_text(json.dumps({
        "meta": {"release": release, "built": "2026-02-01", "advisorMinLast": 4, "advisorMinLastKnownFigure": 3},
        "teams": teams, "lines": DIRECTIONS}))
    papers = {}
    for n, t in enumerate(teams):
        for p in t["papers"]:
            papers.setdefault(p, []).append(n)
    (d / "research-teams-index.json").write_text(json.dumps(
        index or {"teams": [[t["id"], t["name"]] for t in teams], "papers": papers}))
    return root


def snapshot(tmp_path):
    papers = [paper("A", "2025-03-04", authors=["Bo Chen", "Ann Lee"]), paper("B", "2025", authors=["Ann Lee", "X Y"]),
              paper("C", "2025-07", authors=["Ann Lee", "X Y"]), paper("G", "2027", authors=["Bo Chen"])]
    topics = {"A": ["Prompt injection", "Jailbreaks"], "B": ["Prompt injection"], "C": ["Jailbreaks"]}
    src = write_source(tmp_path / "src", papers, paper_topics=topics, active_ids=["A", "B", "C", "G"], cites=CITES,
                       threads=THREADS, vectors=VECTORS)
    build(src, tmp_path / "snap")
    return tmp_path / "snap"


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


# ---- the fact file ----------------------------------------------------------------

def test_research_teams_file_restates_the_site_teams(tmp_path):
    info = build_facts(site_files(tmp_path / "site"), snapshot(tmp_path), tmp_path / "facts")
    rows = lines(tmp_path / "facts" / RESEARCH_TEAMS_NAME)
    assert [list(r) for r in rows] == [RESEARCH_TEAM_FIELDS] * 2
    assert [r["id"] for r in rows] == ["A100", "A900"]                       # ascending ids
    ann = rows[1]
    assert ann == {
        "id": "A900", "lead": "Ann Lee", "lead_aliases": ["A. Lee"], "institution": "Alpha University",
        "country": "US", "institutions": [{"name": "Alpha University", "works": 3}, {"name": "Beta Lab", "works": 1}],
        "works": ["A", "B", "C"],                                            # Z is not a work of the snapshot
        "works_as_last_author": ["A"],
        "works_by_year": {"2025": 3},                                        # recounted from the snapshot's dates
        "directions": [{"direction": "Tool poisoning", "works": ["A", "B"]},
                       {"direction": "Roleplay jailbreaks", "works": ["C"]}]}
    # G is dated after the cutoff: the snapshot gives it no year, and the count says so instead of guessing
    assert rows[0]["country"] is None and rows[0]["works_by_year"] == {"2025": 1, "unknown": 1}
    teams = info["research_teams"]
    assert (teams["teams"], teams["works_with_team"], teams["works_without_team"]) == (2, 4, 0)
    assert teams["works_not_in_snapshot"] == ["Z"]
    assert "at least 4 works" in teams["lead_rule"]
    assert info["files"][RESEARCH_TEAMS_NAME]["records"] == 2
    assert json.loads((tmp_path / "facts" / FACTS_INFO_NAME).read_text()) == info


def test_no_ranking_scores_or_people_lists_are_exported(tmp_path):
    teams = [{**SITE_TEAMS[0], "core": [["X Y", 2, 2]], "light": 9, "xy": [0.1, 0.2], "score": 27.5},
             SITE_TEAMS[1]]
    build_facts(site_files(tmp_path / "site", teams), snapshot(tmp_path), tmp_path / "facts")
    text = (tmp_path / "facts" / RESEARCH_TEAMS_NAME).read_text()
    assert "X Y" not in text and "27.5" not in text and "score" not in text and "rank" not in text


def test_building_facts_twice_gives_identical_files(tmp_path):
    snap = snapshot(tmp_path)
    build_facts(site_files(tmp_path / "site"), snap, tmp_path / "one")
    build_facts(site_files(tmp_path / "site"), snap, tmp_path / "two")
    for name in (*FACT_FILES, FACTS_INFO_NAME):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_site_files_of_another_release_or_in_disagreement_are_refused(tmp_path):
    snap = snapshot(tmp_path)
    with pytest.raises(FactsError, match="release R001"):
        build_facts(site_files(tmp_path / "other", release="R001"), snap, tmp_path / "f1")
    with pytest.raises(FactsError, match="is missing"):
        build_facts(tmp_path / "nothing", snap, tmp_path / "f2")
    bad = {"teams": [[t["id"], t["name"]] for t in SITE_TEAMS], "papers": {"A": [0]}}
    with pytest.raises(FactsError, match="disagree"):
        build_facts(site_files(tmp_path / "bad", index=bad), snap, tmp_path / "f3")
    assert not (tmp_path / "f1").exists() and not (tmp_path / "f3" / RESEARCH_TEAMS_NAME).exists()


def test_model_files_restate_the_site_model_use_without_the_quotes(tmp_path):
    info = build_facts(site_files(tmp_path / "site"), snapshot(tmp_path), tmp_path / "facts")
    works = lines(tmp_path / "facts" / WORK_MODELS_NAME)
    assert works == [
        {"id": "A", "models": [{"model": "gpt4o", "name": "GPT-4o", "roles": ["subject", "agent"]},
                               {"model": "gpt4o", "name": "GPT-4o-mini", "roles": ["judge"]},
                               {"model": "qwen3", "name": "Qwen3-8B", "roles": ["trained"]}]},
        {"id": "B", "models": [{"model": "any-llama", "name": "Llama", "roles": ["subject"]},
                               {"model": "n:tinyguard", "name": "TinyGuard", "roles": ["guard"]}]},
        # the same model under the same name twice: one entry with both roles
        {"id": "C", "models": [{"model": "qwen3", "name": "Qwen3", "roles": ["subject", "baseline"]}]}]
    text = (tmp_path / "facts" / WORK_MODELS_NAME).read_text()
    assert "We evaluate" not in text and "fine-tune" not in text                 # no quoted sentence
    # the sentences are in a file of their own: every row of the site's file, in its order
    quotes = lines(tmp_path / "facts" / MODEL_QUOTES_NAME)
    assert [q["id"] for q in quotes] == ["A", "B", "C"]
    assert quotes[0]["quotes"][2] == {"model": "qwen3", "name": "Qwen3-8B", "roles": ["trained"],
                                      "quote": "We fine-tune Qwen3-8B.", "verbatim": False}
    assert [(q["roles"], q["quote"]) for q in quotes[2]["quotes"]] == [
        (["subject"], "Qwen3 is the subject."), (["baseline"], "Qwen3 as a baseline.")]
    assert (info["model_use"]["quotes"], info["model_use"]["quotes_verbatim"]) == (7, 6)
    models = lines(tmp_path / "facts" / MODELS_NAME)
    assert [list(m) for m in models] == [MODEL_FIELDS] * 4
    assert {m["id"]: (m["listing"], m["open_weights"], m["release"], m["works"]) for m in models} == {
        "gpt4o": ("generation", False, "2024-05", 1), "qwen3": ("generation", True, "2025-04", 2),
        "any-llama": ("family_only", True, None, 1), "n:tinyguard": ("other", None, None, 1)}
    use = info["model_use"]
    assert (use["works_with_models"], use["works_without_record"], use["uses"], use["models"]) == (3, 1, 6, 4)
    assert (use["works_read_in_full"], use["works_read_from_abstract_only"]) == (3, 1)
    assert use["works_not_in_snapshot"] == ["Z"]
    assert sorted(info["files"]) == sorted(FACT_FILES)


def test_model_use_of_another_cutoff_or_with_unknown_keys_is_refused(tmp_path):
    snap = snapshot(tmp_path)
    with pytest.raises(FactsError, match="runs through 2025-12-31"):
        build_facts(site_files(tmp_path / "old", through="2025-12-31"), snap, tmp_path / "f1")
    with pytest.raises(FactsError, match="unknown model or role"):
        build_facts(site_files(tmp_path / "bad", uses={"A": [["nope", "Nope", "s", "x", 1]]}), snap, tmp_path / "f2")


# ---- the real release -------------------------------------------------------------

@pytest.fixture(scope="session")
def site_tree(snap, tmp_path_factory):
    """The site's team and model-use files as they were at the snapshot's source commit, exported from git."""
    got = subprocess.run(["git", "-C", str(REPO), "archive", snap.manifest["source_commit"], TEAMS_SOURCE,
                          TEAMS_INDEX_SOURCE, MODEL_USE_PAPERS_SOURCE, MODEL_USE_SOURCE], capture_output=True)
    if got.returncode != 0:
        pytest.skip(f"cannot export the site's team files at {snap.manifest['source_commit'][:7]} from git in {REPO}")
    out = tmp_path_factory.mktemp("site")
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as tar:
        tar.extractall(out)
    return out


@pytest.fixture(scope="session")
def real_facts(site_tree, real_snapshot_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("facts")
    return out, build_facts(site_tree, real_snapshot_dir, out)


def test_research_teams_match_the_site_r078(real_facts, site_tree, snap):
    out, info = real_facts
    rows = lines(out / RESEARCH_TEAMS_NAME)
    site = json.loads((site_tree / TEAMS_SOURCE).read_text())
    by_id = {t["id"]: t for t in site["teams"]}
    assert len(rows) == len(site["teams"]) == 237 and sorted(by_id) == [r["id"] for r in rows]
    gone = set(info["research_teams"]["works_not_in_snapshot"])
    assert len(gone) == 1                                   # one record on the site's team pages is not a work
    other_years = 0
    for r in rows:
        t = by_id[r["id"]]
        # every work of every team traces back to the site's record of that team, and the reverse
        assert set(r["works"]) == set(t["papers"]) - gone and set(r["works"]) <= set(snap.works)
        assert set(r["works_as_last_author"]) == set(t["lastOf"]) - gone
        assert (r["lead"], r["institution"], r["country"]) == (t["name"], t["inst"] or None, t["cc"] or None)
        assert {w: d["direction"] for d in r["directions"] for w in d["works"]} == {
            w: site["lines"][n] for w, n in t["paperLine"].items() if w not in gone}
        # by year the file counts the snapshot's first dates, so that it agrees with works.jsonl; the site's
        # team pages date some works by another year (e.g. 2024-12-18 shown under 2026)
        assert sum(r["works_by_year"].values()) == len(r["works"]) == sum(t["years"].values()) - len(gone & set(t["papers"]))
        assert r["works_by_year"] == dict(sorted(collections.Counter(str(snap.works[w]["year"]) for w in r["works"]).items()))
        other_years += r["works_by_year"] != {y: n for y, n in sorted(t["years"].items()) if n}
    assert other_years == 21                                # of 237 teams, at R078
    # every work's teams, from the site's index of works
    index = json.loads((site_tree / TEAMS_INDEX_SOURCE).read_text())
    of_work = collections.defaultdict(set)
    for r in rows:
        for w in r["works"]:
            of_work[w].add(r["id"])
    assert dict(of_work) == {w: {index["teams"][n][0] for n in ns} for w, ns in index["papers"].items() if w not in gone}
    assert info["research_teams"]["works_with_team"] == len(of_work) == site["meta"]["withTeam"] - 1


def test_model_files_match_the_site_r078(real_facts, site_tree, snap):
    out, info = real_facts
    site = json.loads((site_tree / MODEL_USE_PAPERS_SOURCE).read_text())
    board = json.loads((site_tree / MODEL_USE_SOURCE).read_text())
    works, models = lines(out / WORK_MODELS_NAME), lines(out / MODELS_NAME)
    assert len(works) == len(site["papers"]) == 5034 and len(models) == len(site["gens"]) == 2576
    assert {w["id"] for w in works} == set(site["papers"]) <= set(snap.works)
    letters = {v: k for k, v in site["meta"]["letters"].items()}
    for w in works:                                         # every use of every work traces back to the site's rows
        rows = site["papers"][w["id"]]
        assert {(m["model"], m["name"]) for m in w["models"]} == {(r[0], r[1]) for r in rows}
        for m in w["models"]:
            assert set(m["roles"]) == {letters[c] for r in rows if (r[0], r[1]) == (m["model"], m["name"]) for c in r[2]}
    for m in models:
        assert [m["label"], m["family"], m["kind"], m["open_weights"], m["release"]] == site["gens"][m["id"]]
    quotes = {q["id"]: q["quotes"] for q in lines(out / MODEL_QUOTES_NAME)}
    assert set(quotes) == set(site["papers"])
    for wid, rows in site["papers"].items():                # every sentence is the site's, in the site's order
        assert [(q["model"], q["name"], q["quote"], q["verbatim"]) for q in quotes[wid]] == [
            (r[0], r[1], r[3], bool(r[4])) for r in rows]
    use = info["model_use"]
    assert (use["quotes"], use["quotes_verbatim"]) == (29919, 29134)
    assert use["uses"] == sum(len(r) for r in site["papers"].values()) == board["meta"]["uses"] == 29919
    assert (use["works_read_in_full"], use["works_read_from_abstract_only"]) == (6131, 445)
    assert use["models_by_listing"] == {"generation": 83, "family_only": 12, "other": 2481}
    # Works per family. The site's board counts only the works it read in full; the file also has the works
    # read from the abstract only (5,034 with a model against the board's 4,922), and which those are is not
    # recorded per work. So the file's count is never below the board's, and above it by 112 at most.
    family = {m["id"]: m["family"] for m in models}
    per_family = collections.Counter(f for w in works for f in {family[m["model"]] for m in w["models"]})
    assert len(works) - board["meta"]["withModel"] == 112
    for row in board["families"]:
        assert 0 <= per_family[row["family"]] - row["papers"] <= 112
    assert (per_family["GPT"], board["families"][0]["papers"]) == (3428, 3381)


# ---- in the data files, in filters and in grouped counts ----------------------------------
# The library of these tests: works A, B, C, G. Research teams: Ann Lee (A, B, C; Alpha University) and
# Bo Chen (A, G; Delta Corp). Model records: A (GPT-4o as subject and agent, GPT-4o-mini as judge, Qwen3-8B
# trained), B (Llama as subject, TinyGuard as guard), C (Qwen3 as subject and baseline); G has no record.

@pytest.fixture(scope="module")
def made(tmp_path_factory):
    from atlas_query import export_data, load_data
    tmp = tmp_path_factory.mktemp("facts-data")
    snap = snapshot(tmp)
    build_facts(site_files(tmp / "site"), snap, tmp / "facts")
    manifest = export_data(snap, tmp / "data", facts_dir=tmp / "facts")
    return {"tmp": tmp, "snap": snap, "facts": tmp / "facts", "data": tmp / "data", "manifest": manifest,
            "rebuilt": load_data(tmp / "data", tmp / "cache")}


@pytest.fixture(scope="module")
def lib(made):
    from atlas_query import Snapshot
    return Snapshot(made["rebuilt"], text_dir=made["data"])     # as commands.run opens it


def ids(snap, filters):
    return snap._select(snap._normalize_filters(filters))[0]


def test_data_files_carry_the_fact_files_and_say_what_they_cover(made):
    from atlas_query import check_data, export_data
    from atlas_query.datafiles import DATA_FILES, OPTIONAL_FILES, data_hashes
    m = made["manifest"]
    assert m["data_format"] == 4 and sorted(m["files"]) == sorted(DATA_FILES + FACT_FILES)
    assert m["optional_files"] == OPTIONAL_FILES == [MODEL_QUOTES_NAME]
    assert m["facts"]["research_teams"]["teams"] == 2 and m["facts"]["model_use"]["works_with_models"] == 3
    assert "files" not in m["facts"]
    for name in FACT_FILES:                                   # copied unchanged, hashes and line counts recorded
        assert (made["data"] / name).read_bytes() == (made["facts"] / name).read_bytes()
        assert m["files"][name]["records"] == len(lines(made["data"] / name))
    assert check_data(made["data"]) == m
    export_data(made["snap"], made["tmp"] / "again", facts_dir=made["facts"])
    assert data_hashes(made["tmp"] / "again") == data_hashes(made["data"])       # byte-identical on a second export


def test_data_without_fact_files_is_as_before_and_refuses_the_new_filters(made):
    from atlas_query import QueryError, Snapshot, export_data, load_data
    m = export_data(made["snap"], made["tmp"] / "plain")
    assert m["data_format"] == 2 and "facts" not in m and not set(FACT_FILES) & set(m["files"])
    plain = Snapshot(load_data(made["tmp"] / "plain", made["tmp"] / "cache"), text_dir=made["tmp"] / "plain")
    assert plain.facts is None and "model_use" not in plain.dataset_info()
    assert "models" not in plain.get_works(["A"])["items"][0]
    for call in (lambda: plain.count_works({"models": ["GPT-4o"]}), lambda: plain.count_works(group_by=["model"]),
                 lambda: plain.count_works({"research_teams": ["Ann Lee"]}), lambda: plain.model_quotes(["A"])):
        with pytest.raises(QueryError, match="no research team and model files"):
            call()
    assert plain.count_works()["denominator"] == 4                                # everything else answers


def test_fact_files_for_another_snapshot_or_changed_are_refused(made, tmp_path):
    import shutil
    from atlas_query import DataError, check_data, export_data
    other = tmp_path / "facts"
    shutil.copytree(made["facts"], other)
    (other / WORK_MODELS_NAME).write_text((other / WORK_MODELS_NAME).read_text().replace("Qwen3-8B", "Qwen3-9B"))
    with pytest.raises(DataError, match="does not match the hash"):
        export_data(made["snap"], tmp_path / "out", facts_dir=other)
    info = json.loads((made["facts"] / FACTS_INFO_NAME).read_text())
    (other / FACTS_INFO_NAME).write_text(json.dumps({**info, "release": "R001"}))
    with pytest.raises(DataError, match="for release R001"):
        export_data(made["snap"], tmp_path / "out2", facts_dir=other)
    data = tmp_path / "data"
    shutil.copytree(made["data"], data)
    (data / "research_teams.jsonl").write_text("")
    with pytest.raises(DataError, match="research_teams.jsonl does not match"):
        check_data(data)


def test_research_team_filters_take_leads_aliases_ids_and_institutions(lib):
    from atlas_query import QueryError
    assert ids(lib, {"research_teams": ["Ann Lee"]}) == ["A", "B", "C"]
    assert ids(lib, {"research_teams": ["a. lee"]}) == ["A", "B", "C"]            # a recorded alias, any case
    assert ids(lib, {"research_teams": ["A100"]}) == ["A", "G"]
    assert ids(lib, {"research_teams": ["Ann Lee", "Bo Chen"]}) == ["A", "B", "C", "G"]      # any of them
    assert ids(lib, {"team_institutions": ["delta corp"]}) == ["A", "G"]
    assert ids(lib, {"research_teams": ["Ann Lee"], "team_institutions": ["Delta Corp"]}) == ["A"]
    with pytest.raises(QueryError, match=r"no research team has the id or the lead 'Lee'; 1 recorded names contain it.*Ann Lee"):
        lib.count_works({"research_teams": ["Lee"]})
    with pytest.raises(QueryError, match="Alpha University"):
        lib.count_works({"team_institutions": ["Alpha"]})


def test_group_by_research_team_counts_distinct_works_and_keeps_teamless_works_unknown(made, lib):
    got = lib.count_works(group_by=["research_team"])
    assert got["rows"] == [
        {"research_team": "A900", "lead": "Ann Lee", "institution": "Alpha University", "n": 3},
        {"research_team": "A100", "lead": "Bo Chen", "institution": "Delta Corp", "n": 2}]
    assert got["denominator"] == 4 and got["unknown"] == {"research_team": 0} and got["unit"] == "distinct works"
    assert sum(r["n"] for r in got["rows"]) == 5 > got["denominator"]              # A is in both teams, counted once in 4
    assert got["row_limits"] == {"research_team": {"values": 2, "shown": 2}}
    assert any("2 leads, with 4 of the library's 4 works" in n for n in got["notes"])
    by_inst = lib.count_works({"ids": ["B", "G"]}, group_by=["team_institution"])
    assert {r["team_institution"]: r["n"] for r in by_inst["rows"]} == {"Alpha University": 1, "Delta Corp": 1}
    # equal to a direct recount from the file
    file_rows = {t["id"]: len(t["works"]) for t in lines(made["data"] / RESEARCH_TEAMS_NAME)}
    assert {r["research_team"]: r["n"] for r in got["rows"]} == file_rows


def test_model_filters_apply_together_to_one_model_of_a_work(lib):
    from atlas_query import QueryError
    assert ids(lib, {"models": ["GPT-4o"]}) == ids(lib, {"models": ["gpt4o"]}) == ["A"]
    assert ids(lib, {"model_families": ["qwen"]}) == ["A", "C"]                   # families in any case
    assert ids(lib, {"model_roles": ["subject"]}) == ["A", "B", "C"]
    assert ids(lib, {"open_weights": True}) == ["A", "B", "C"] and ids(lib, {"open_weights": False}) == ["A"]
    # A has a Qwen model (trained) and a subject (GPT-4o), but no Qwen model that is the subject
    assert ids(lib, {"model_families": ["Qwen"], "model_roles": ["subject"]}) == ["C"]
    assert ids(lib, {"model_families": ["GPT"], "model_roles": ["judge"]}) == ["A"]
    assert ids(lib, {"models": ["TinyGuard"], "open_weights": True}) == []         # openness not known is not open
    assert ids(lib, {"models": ["Qwen3", "GPT-4o"], "research_teams": ["Bo Chen"]}) == ["A"]
    with pytest.raises(QueryError, match=r"no model has the id or label 'GPT'; 1 recorded names contain it.*GPT-4o"):
        lib.count_works({"models": ["GPT"]})
    with pytest.raises(QueryError, match="no model family is named 'Q'.*Qwen"):
        lib.count_works({"model_families": ["Q"]})
    with pytest.raises(QueryError, match="unknown model_roles"):
        lib.count_works({"model_roles": ["tested"]})
    with pytest.raises(QueryError, match="'open_weights' must be true or false"):
        lib.count_works({"open_weights": "yes"})


def test_a_work_without_a_model_record_is_unknown_not_a_work_without_models(lib):
    # G has no record: no model filter selects it, whatever the filter says
    for f in ({"open_weights": True}, {"open_weights": False}, {"model_roles": ["subject"]}):
        assert "G" not in ids(lib, f)
    got = lib.count_works(group_by=["model_family"])
    assert {r["model_family"]: r["n"] for r in got["rows"]} == {"GPT": 1, "Qwen": 2, "Llama": 1, "TinyGuard": 1}
    assert got["unknown"] == {"model_family": 1}                                   # G: unknown, not zero models
    assert got["coverage"] == {"works_in_set": 4, "works_with_model_record": 3}
    cover = [n for n in got["notes"] if n.startswith("Model use covers part of the library")]
    assert cover and "3 of 4 works have a model record" in cover[0] and "3 works in full and 1 from the abstract only" in cover[0]
    assert "is not a work that uses no model" in cover[0]
    # the same statement comes with a result that only filtered by model
    assert any(n.startswith("Model use covers part") for n in lib.count_works({"models": ["Qwen3"]})["notes"])
    assert not any(n.startswith("Model use covers part") for n in lib.count_works({"topics": ["Jailbreaks"]})["notes"])
    # a model whose openness is not known leaves the work unknown on that dimension
    got = lib.count_works({"ids": ["B", "G"]}, group_by=["open_weights"])
    assert got["rows"] == [{"open_weights": True, "n": 1}] and got["unknown"] == {"open_weights": 1}


def test_group_by_model_dimensions_recount_from_the_file(made, lib):
    works = lines(made["data"] / WORK_MODELS_NAME)
    catalogue = {m["id"]: m for m in lines(made["data"] / MODELS_NAME)}
    got = lib.count_works(group_by=["model"])
    assert {r["model"]: r["n"] for r in got["rows"]} == dict(collections.Counter(
        m for w in works for m in {e["model"] for e in w["models"]}))
    assert got["rows"][0] == {"model": "qwen3", "model_label": "Qwen3", "n": 2}     # the most used first
    assert {r["model"]: r["n"] for r in got["rows"]} == {m: catalogue[m]["works"] for m in catalogue}
    roles = lib.count_works(group_by=["model_role"])
    assert {r["model_role"]: r["n"] for r in roles["rows"]} == {
        "subject": 3, "agent": 1, "judge": 1, "trained": 1, "guard": 1, "baseline": 1}
    # with model filters in force, the model dimensions count only the models that satisfy them
    got = lib.count_works({"model_roles": ["subject"]}, group_by=["model_family"])
    assert {r["model_family"]: r["n"] for r in got["rows"]} == {"GPT": 1, "Llama": 1, "Qwen": 1}
    assert any("count only the models of each work that satisfy the model filters" in n for n in got["notes"])
    cross = lib.count_works(group_by=["research_team", "model_family"])
    assert {(r["lead"], r["model_family"]): r["n"] for r in cross["rows"]}[("Ann Lee", "Qwen")] == 2


def test_get_shows_research_teams_and_models_and_null_for_no_record(lib):
    a, g = lib.get_works(["A", "G"])["items"]
    assert [t["lead"] for t in a["research_teams"]] == ["Bo Chen", "Ann Lee"]
    assert a["models"][0] == {"model": "gpt4o", "label": "GPT-4o", "name": "GPT-4o", "roles": ["subject", "agent"]}
    assert g["models"] is None and [t["id"] for t in g["research_teams"]] == ["A100"]
    info = lib.dataset_info()
    assert info["research_teams"]["total"] == 2 and info["model_use"]["works_without_record"] == 1
    assert info["model_use"]["quotes_in_this_data"] is True and "model_use" in info["definitions"]


def test_model_quotes_returns_the_sentences_of_the_source(made, lib):
    from atlas_query import QueryError
    got = lib.model_quotes(["A", "G", "nope"])
    assert [i["id"] for i in got["items"]] == ["A"] and got["no_record"] == ["G"] and got["missing"] == ["nope"]
    assert [(q["model"], q["name"], q["roles"], q["quote"], q["verbatim"]) for q in got["items"][0]["quotes"]] == [
        (r[0], r[1], [k for k, v in LETTERS.items() if v in r[2]], r[3], bool(r[4])) for r in SITE_USES["A"]]
    assert got["items"][0]["quotes"][0]["label"] == "GPT-4o" and got["items"][0]["url"] == "https://x/A"
    assert any("no_record" in n and "not 'uses no model'" in n and "3 of 4 works" in n for n in got["notes"])
    one = lib.model_quotes(["A", "C"], model="Qwen3")
    assert [[q["quote"] for q in i["quotes"]] for i in one["items"]] == [
        ["We fine-tune Qwen3-8B."], ["Qwen3 is the subject.", "Qwen3 as a baseline."]]
    assert lib.model_quotes("G")["items"] == []                                     # empty, with the coverage note
    with pytest.raises(QueryError, match="at most 20"):
        lib.model_quotes(["A"] * 21)
    with pytest.raises(QueryError, match="no model has the id or label"):
        lib.model_quotes(["A"], model="GPT-9")


def test_without_the_quotes_file_model_quotes_says_so_and_the_rest_works(made, tmp_path):
    import shutil
    from atlas_query import QueryError, Workspace, check_data
    from atlas_query.commands import run
    data = tmp_path / "data"
    shutil.copytree(made["data"], data)
    (data / MODEL_QUOTES_NAME).unlink()                         # a release that leaves the sentences out
    assert check_data(data)["files"][MODEL_QUOTES_NAME]         # still a valid data directory
    args = dict(data_dir=data, work_dir=tmp_path / "work", cache_root=tmp_path / "cache")
    with pytest.raises(QueryError, match="quoted sentences are not in this data.*read the paper at its url"):
        run("model_quotes", {"ids": ["A"]}, **args)
    got = run("match_tags", {"filters": {"model_families": ["Qwen"], "model_roles": ["subject"]}}, **args)
    assert got["total"] == 1 and any(n.startswith("Model use covers part") for n in got["notes"])
    assert run("get", {"ids": ["A"]}, **args)["items"][0]["models"][2]["name"] == "Qwen3-8B"
    assert run("info", {}, **args)["model_use"]["quotes_in_this_data"] is False
    (data / WORK_MODELS_NAME).unlink()                          # the other fact files are not optional
    with pytest.raises(Exception, match="work_models.jsonl is missing"):
        run("info", {}, **args)


def test_workspace_commands_over_the_facts(lib, tmp_path):
    from atlas_query import Workspace
    ws = Workspace(lib, tmp_path / "run")
    got = ws.match_tags({"research_teams": ["Ann Lee"]}, name="ann")
    assert got["total"] == 3 and any(n.startswith("Research teams: 2 leads") for n in got["notes"])
    over = ws.overview("ann", group_by=["model_family"])
    assert over["coverage"] == {"works_in_set": 3, "works_with_model_record": 3}
    assert over["row_limits"]["model_family"] == {"values": 4, "shown": 4}
    quotes = ws.model_quotes(["A"], model="GPT-4o")
    assert (quotes["total"], quotes["shown"]) == (1, 1) and len(quotes["items"][0]["quotes"]) == 2
    steps = ws.ledger()["steps"]
    assert [s["op"] for s in steps] == ["match_tags", "overview", "model_quotes"]
    assert steps[-1]["params"] == {"ids": ["A"], "model": "GPT-4o"}


def test_overview_filters_decide_which_models_are_counted(lib, tmp_path):
    from atlas_query import QueryError, Workspace
    ws = Workspace(lib, tmp_path / "run")
    ws.match_tags({"model_roles": ["subject"]}, name="studied")              # A, B, C
    # a set does not remember the filter that made it: every model of its works is counted
    plain = ws.overview("studied", group_by=["model_family"])
    assert {r["model_family"]: r["n"] for r in plain["rows"]} == {"GPT": 1, "Qwen": 2, "Llama": 1, "TinyGuard": 1}
    # with the role in the overview's filters, only the models that are subjects are counted
    got = ws.overview("studied", group_by=["model_family"], filters={"model_roles": ["subject"]})
    assert {r["model_family"]: r["n"] for r in got["rows"]} == {"GPT": 1, "Qwen": 1, "Llama": 1}
    assert got["denominator"] == 3 and got["total"] == 3
    judges = ws.overview("studied", group_by=["model"], filters={"model_roles": ["judge"]})
    assert [(r["model_label"], r["n"]) for r in judges["rows"]] == [("GPT-4o", 1)] and judges["denominator"] == 1
    assert any("kept 1 of the set's 3 works" in n for n in judges["notes"])
    assert ws.ledger()["steps"][-1]["params"]["filters"] == {"model_roles": ["judge"]}
    with pytest.raises(QueryError, match="need group_by or time_bin"):
        ws.overview("studied", filters={"model_roles": ["judge"]})
    with pytest.raises(QueryError, match="other than 'ids'"):
        ws.overview("studied", group_by=["model"], filters={"ids": ["A"]})


def test_grouped_rows_are_limited_to_the_most_used_values(lib, monkeypatch):
    import atlas_query.core as core
    monkeypatch.setattr(core, "TEAM_ROWS", 2)
    got = lib.count_works(group_by=["model_family"])
    assert [r["model_family"] for r in got["rows"]] == ["Qwen", "GPT"]
    assert got["row_limits"] == {"model_family": {"values": 4, "shown": 2}}
    assert any("2 model families with the most works in this set, out of 4 model families" in n
               and "model_families filter" in n for n in got["notes"])


# ---- the real release: counts against the site ------------------------------------------------

@pytest.fixture(scope="session")
def real_lib(real_facts, real_snapshot_dir):
    from atlas_query import Snapshot
    return Snapshot(real_snapshot_dir, facts_dir=real_facts[0])


def test_team_sets_are_the_site_team_pages_r078(real_lib, site_tree):
    site = json.loads((site_tree / TEAMS_SOURCE).read_text())
    gone = {"REC-C01-R057-00a3a2b8066d8d"}
    for t in site["teams"]:
        assert ids(real_lib, {"research_teams": [t["id"]]}) == sorted(set(t["papers"]) - gone)
    dawn = ids(real_lib, {"research_teams": ["Dawn Song"]})
    assert len(dawn) == 44 == site["teams"][0]["n"]
    got = real_lib.count_works(group_by=["research_team"])
    assert got["row_limits"]["research_team"] == {"values": 237, "shown": 50}
    assert got["unknown"]["research_team"] == 6686 - 1799
    assert (got["rows"][0]["lead"], got["rows"][0]["n"]) == ("Dawn Song", 44)


def test_model_counts_against_the_site_board_r078(real_lib, site_tree):
    board = json.loads((site_tree / MODEL_USE_SOURCE).read_text())
    got = real_lib.count_works(group_by=["model_family"])
    mine = {r["model_family"]: r["n"] for r in got["rows"]}
    assert got["unknown"]["model_family"] == 1652 and got["coverage"]["works_with_model_record"] == 5034
    # the board counts works read in full; the files also hold 112 works read from the abstract only
    assert all(0 <= mine[f["family"]] - f["papers"] <= 112 for f in board["families"])
    assert (mine["GPT"], mine["Qwen"], mine["Claude"]) == (3428, 2311, 2055)
    assert [f["family"] for f in board["families"]][:6] == list(mine)[:6]           # the same order at the top
    # judges: the three leading models have exactly the board's numbers
    judges = real_lib.count_works({"model_roles": ["judge"]}, group_by=["model"])
    assert [(r["model_label"], r["n"]) for r in judges["rows"][:3]] == [
        (x["label"], x["papers"]) for x in board["leaders"]["judge"][:3]] == [("GPT-4o", 294), ("GPT-5.4", 139), ("GPT-5", 130)]
    assert real_lib.count_works({"models": ["GPT-4o"]})["denominator"] == 1284       # board: 1,277 read in full


# ---- packages ---------------------------------------------------------------------------

def test_packages_carry_the_fact_files_and_the_documents_explain_them(made, tmp_path):
    import filecmp
    import os
    import subprocess
    import sys
    from pathlib import Path
    import numpy
    from atlas_query.packaging import build_packages
    out = tmp_path / "pkg"
    listing = build_packages(made["snap"], out, facts_dir=made["facts"])
    cmp = filecmp.dircmp(out / "skill/data", out / "raw/data")
    assert not cmp.left_only and not cmp.right_only and set(FACT_FILES) <= set(cmp.common_files)
    for name in cmp.common_files:                                    # byte-identical data in both packages
        assert (out / "skill/data" / name).read_bytes() == (out / "raw/data" / name).read_bytes()
    assert {f"data/{n}" for n in FACT_FILES} <= set(listing["skill"]) and "playbook/models.md" in listing["skill"]
    assert not list(out.rglob("__pycache__"))

    skill = (out / "skill/SKILL.md").read_text()
    for text in ("`data/research_teams.jsonl`", "`data/work_models.jsonl`", "`model_quotes`", "`playbook/models.md`",
                 "2 research teams", "model-use records", "Model use and research teams cover part of the library"):
        assert text in skill, text
    fields = (out / "skill/reference/fields.md").read_text()
    for section in ("## research_teams.jsonl", "## work_models.jsonl", "## models.jsonl", "## model_quotes.jsonl"):
        assert section in fields and section in (out / "raw/README.md").read_text()
    assert "3 of the 4 works have a model record" in fields and "at least 4 works" in fields
    assert "{{" not in skill + fields
    models_page = (out / "skill/playbook/models.md").read_text()
    assert "## Two steps" in models_page and "model_quotes" in models_page
    teams_page = (out / "skill/playbook/teams.md").read_text()
    assert "research_teams" in teams_page and "team_institutions" in teams_page

    # the skill runs in a clean directory with numpy only
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"), "PYTHONPATH": str(Path(numpy.__file__).parents[1]),
           "PYTHONDONTWRITEBYTECODE": "1"}

    def atlas(*args):
        r = subprocess.run([sys.executable, "-S", str(out / "skill/scripts/atlas"), *args], env=env, cwd=tmp_path,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    got = atlas("match_tags", '{"filters": {"model_families": ["Qwen"]}, "name": "qwen"}')
    assert got["total"] == 2
    got = atlas("overview", '{"set_name": "qwen", "group_by": ["research_team", "model_role"]}')
    assert {(r["lead"], r["model_role"]) for r in got["rows"]} >= {("Ann Lee", "subject"), ("Bo Chen", "trained")}
    got = atlas("model_quotes", '{"ids": ["C", "G"]}')
    assert got["items"][0]["quotes"][0]["quote"] == "Qwen3 is the subject." and got["no_record"] == ["G"]
    assert atlas("info")["research_teams"]["total"] == 2


def test_packages_without_fact_files_do_not_mention_counts_of_them(made, tmp_path):
    from atlas_query.packaging import build_packages
    out = tmp_path / "pkg"
    build_packages(made["snap"], out)
    skill = (out / "skill/SKILL.md").read_text()
    assert "research teams (a lead" not in skill and "{{" not in skill
    assert "## work_models.jsonl" not in (out / "skill/reference/fields.md").read_text()
