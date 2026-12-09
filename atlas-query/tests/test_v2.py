"""Query core v2: any-word keyword ranking, matching by a question's text, search, long lists."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atlas_query import QueryError, Snapshot, Workspace, build
from atlas_query import workspace as W
from atlas_query import DataError, check_data, export_data
from atlas_query.build import sha256_file
from atlas_query.commands import COMMANDS, command_table, run
from atlas_query.packaging import build_packages
from atlas_query.textenc import TEXT_FILES, TextEncoder, build_text_index, work_text
from conftest import paper, write_source, write_text_model

TEXTS = {
    "A": ("Monitoring GUI agents at runtime",
          "We propose a runtime monitor for GUI agents. It blocks unsafe clicks before they run."),
    "B": ("A benchmark for GUI agent safety",
          "GUI agents are evaluated on risky tasks. Monitor quality is not studied here."),
    "C": ("Jailbreak roleplay attacks", "Roleplay prompts jailbreak chat models. " + "Very long sentence " * 20),
    "G": ("Guardrails for web agents", None),
    "H": ("Provenance labels for tool calls", "Signed provenance labels let an executor check authorization."),
}
CITES = [("A", "B"), ("C", "A"), ("G", "A"), ("H", "G")]
VECTORS = {"A": [1, 0, 0], "B": [0.9, 0.1, 0], "C": [0, 1, 0], "G": [0.5, 0, 0.5], "H": [0, 0, 1]}


def library(root, **kw):
    """Five works with real words in title and abstract, so that rankings differ between queries."""
    papers = [paper(i, f"2025-0{n}-01", title=t) for n, (i, (t, _)) in enumerate(TEXTS.items(), 1)]
    topics = {"A": ["Prompt injection"], "B": ["Prompt injection"], "C": ["Jailbreaks"], "H": ["Other topics"]}
    src = write_source(root / "src", papers, paper_topics=topics, cites=CITES, vectors=VECTORS, **kw)
    (src / "research-paths/starmap/texts.jsonl").write_text("".join(
        json.dumps({"id": i, "title": t, "text": a, "source": "test"}) + "\n" for i, (t, a) in TEXTS.items()))
    build(src, root / "snap")
    return root / "snap"


@pytest.fixture(scope="module")
def lib_dir(tmp_path_factory):
    return library(tmp_path_factory.mktemp("lib"))


@pytest.fixture(scope="module")
def lib(lib_dir):
    return Snapshot(lib_dir)


WORDS = sorted({w for t, a in TEXTS.values() for w in f"{t} {a or ''}".replace(".", " ").split()})


@pytest.fixture(scope="module")
def text_dir(lib_dir, tmp_path_factory):
    """The text files of the five works, made with a tiny random model."""
    tmp = tmp_path_factory.mktemp("text")
    build_text_index(lib_dir, write_text_model(tmp / "model", WORDS), tmp / "index")
    return tmp / "index"


@pytest.fixture(scope="module")
def tlib(lib_dir, text_dir):
    return Snapshot(lib_dir, text_dir=text_dir)


@pytest.fixture
def tws(tlib, tmp_path):
    return Workspace(tlib, tmp_path / "run")


@pytest.fixture
def ws(lib, tmp_path):
    return Workspace(lib, tmp_path / "run")


def stored(ws, name):
    return json.loads((ws.path / "sets" / f"{name}.json").read_text())


# ---- 1. keywords: any word, ranked ---------------------------------------------------------------

def test_keyword_ranked_takes_any_word_and_orders_by_relevance(lib):
    got = lib.keyword_ranked("GUI monitor guardrails")
    ids, scores = [i for i, _ in got], [s for _, s in got]
    assert set(ids) == {"A", "B", "G"}                       # G has only one of the three words
    assert ids.index("A") < ids.index("B")                   # A has two of the words, B one of them less often
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0
    assert lib.keyword_ranked("GUI monitor guardrails", k=2) == got[:2]
    assert lib.count_works(query="GUI monitor guardrails")["denominator"] == 0      # the same words AND-ed: none


def test_keyword_ranked_reads_operators_as_plain_alternatives(lib):
    plain = lib.keyword_ranked("GUI guardrails")
    assert lib.keyword_ranked("GUI AND (guardrails OR NOT the)") == plain          # operators and stopwords dropped
    assert {i for i, _ in lib.keyword_ranked('"GUI agents" provenance')} == {"A", "B", "H"}
    assert {i for i, _ in lib.keyword_ranked('"agents GUI"')} == set()             # a quoted phrase stays a phrase
    assert {i for i, _ in lib.keyword_ranked("guard*")} == {"G"}
    assert [i for i, _ in lib.keyword_ranked("GUI monitor", filters={"ids": ["B", "C"]})] == ["B"]
    for bad in ("the of", "  ", "()"):
        with pytest.raises(QueryError, match="no searchable words|non-empty"):
            lib.keyword_ranked(bad)
    with pytest.raises(QueryError, match="k must be"):
        lib.keyword_ranked("GUI", k=0)


def test_match_keyword_default_is_a_ranking_cut_at_k(ws, lib):
    got = ws.match_keyword("GUI monitor guardrails")
    assert (got["set"], got["total"], got["mode"], got["ranking"], got["k"]) == ("s1", 3, "any", True, 1000)
    assert got["by_match"] == {"keyword_any": 3}
    assert any("ranking" in n and "count" in n and '"all"' in n for n in got["notes"])
    assert [r.split("\t")[0] for r in ws.list("s1")["rows"]] == [i for i, _ in lib.keyword_ranked("GUI monitor guardrails")]
    cut = ws.match_keyword("GUI monitor guardrails", k=2)
    assert cut["total"] == 2 and cut["cut"] is True and got["cut"] is False
    assert stored(ws, cut["set"])["params"] == {"query": "GUI monitor guardrails", "filters": {}, "mode": "any", "k": 2}
    assert any("ranking" in n for n in ws.overview(cut["set"])["notes"])


def test_match_keyword_all_mode_is_the_old_meaning_and_counts(ws, lib):
    for q in ("GUI agents", "GUI OR guardrails", '"GUI agents" NOT benchmark', "GUI monitor guardrails"):
        got = ws.match_keyword(q, mode="all")
        assert got["total"] == lib.count_works(query=q)["denominator"]
        assert got["mode"] == "all" and "ranking" not in got and "fts_query" in got
    assert ws.match_keyword("GUI agents", mode="all")["by_match"] == {"keyword": 2}
    with pytest.raises(QueryError, match="mode must be"):
        ws.match_keyword("GUI", mode="some")
    with pytest.raises(QueryError, match="k must be"):
        ws.match_keyword("GUI", k=0)


# ---- 2. matching by a question's text ------------------------------------------------------------

def test_text_index_rows_follow_the_works_and_the_recipe(lib, text_dir):
    info = json.loads((text_dir / "text_model.json").read_text())
    assert sorted(p.name for p in text_dir.iterdir()) == sorted(TEXT_FILES + ["text_model.json"])
    assert (info["name"], info["revision"], info["rows"], info["dim"]) == ("test/tiny-bert", "r1", 5, 8)
    matrix, enc = np.load(text_dir / "text_vectors.npy"), TextEncoder(text_dir)
    assert matrix.shape == (5, 8) and np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    for row, wid in enumerate(sorted(lib.works)):            # row i is work i, encoded as "<title>. <abstract>"
        title, abstract = TEXTS[wid]
        assert work_text(title, abstract) == f"{title}. {abstract or ''}".strip()
        assert np.allclose(matrix[row], enc.encode(work_text(title, abstract)), atol=1e-6)


def test_similar_to_text_ranks_by_cosine_with_the_encoded_question(tlib, text_dir):
    matrix, enc = np.load(text_dir / "text_vectors.npy"), TextEncoder(text_dir)
    question = "runtime monitor for GUI agents"
    scores = matrix @ enc.query(question)
    expected = sorted(zip(sorted(tlib.works), scores), key=lambda p: (-round(float(p[1]), 4), p[0]))
    got = tlib.similar_to_text(question, k=3)
    assert [i for i, _ in got] == [i for i, _ in expected[:3]]
    assert [s for _, s in got] == pytest.approx([float(s) for _, s in expected[:3]], abs=1e-4)
    assert tlib.similar_to_text(question, k=10, filters={"ids": ["C", "H"]})[0][0] in ("C", "H")
    assert len(tlib.similar_to_text(question, k=10, filters={"ids": ["C", "H"]})) == 2
    assert not np.allclose(enc.query(question), enc.encode(question))     # a question gets the retrieval instruction
    with pytest.raises(QueryError, match="non-empty"):
        tlib.similar_to_text("  ", k=2)


def test_match_text_makes_a_ranked_set(tws, tlib):
    got = tws.match_text("runtime monitor for GUI agents", k=3)
    assert (got["set"], got["total"], got["ranking"], got["k"], got["pool"]) == ("s1", 3, True, 3, 5)
    assert got["by_match"] == {"text": 3} and any("ranking" in n and "count" in n for n in got["notes"])
    listed = [r.split("\t")[0] for r in tws.list("s1")["rows"]]
    assert listed == [i for i, _ in tlib.similar_to_text("runtime monitor for GUI agents", k=3)]
    assert stored(tws, "s1")["op"] == "match_text"
    assert tws.match_text("anything at all")["total"] == 5 and tws.match_text("x", name="t")["k"] == 300
    assert tws.match_similar(k=2, text="runtime monitor")["by_match"] == {"text": 2}   # the old spelling still works


def test_without_the_text_files_match_text_fails_clearly_and_the_rest_works(ws):
    with pytest.raises(QueryError, match="matching by text is not available.*text_vectors.npy"):
        ws.match_text("runtime monitor for GUI agents")
    assert ws.ledger()["steps"] == [] and not list((ws.path / "sets").glob("*.json"))
    assert ws.match_keyword("GUI")["total"] == 2 and ws.match_similar(k=2, seeds=["A"])["total"] == 2


# ---- 3. search: several phrasings, several routes ------------------------------------------------

def routes_of(ws, name):
    return {i["id"]: {v["match"]: v["rank"] for v in i["via"]} for i in stored(ws, name)["items"]}


def test_search_sizes_are_the_agreed_ones():
    assert W.SEARCH_DEPTH == {"quick": 200, "standard": 300, "full": 1000} and W.QUICK_TOP == 100
    assert W.rrf([["a", "b"], ["b", "c"]])[0] == ["b", "a", "c"]


def test_search_merges_the_top_of_each_route_and_records_the_routes(tws, tlib, monkeypatch):
    monkeypatch.setattr(W, "SEARCH_DEPTH", {"quick": 3, "standard": 1, "full": 2})
    monkeypatch.setattr(W, "QUICK_TOP", 2)
    phrasings = ["provenance labels", "who signs authorization records for tool calls"]
    keyword = W.rrf([[i for i, _ in tlib.keyword_ranked(p, k=5)] for p in phrasings])[0]
    text = W.rrf([[i for i, _ in tlib.similar_to_text(p, k=5)] for p in phrasings])[0]

    std = tws.search(phrasings)                                         # standard: top 1 of each route, merged
    assert (std["size"], std["expand"], std["route_depth"]) == ("standard", False, 1)
    got = routes_of(tws, std["set"])
    assert set(got) == {keyword[0], text[0]} and std["total"] == std["merged"] == len(got)
    assert got[keyword[0]]["keyword_any"] == 1 and got[text[0]]["text"] == 1
    assert set(std["routes"]) == {"keyword_any", "text"}
    assert all(r["ranked"] == r["in_set"] == 1 for r in std["routes"].values())
    assert any("not a set of relevant works" in n and "count" in n for n in std["notes"])

    full = tws.search(phrasings, size="full")                           # top 2 of each route
    got = routes_of(tws, full["set"])
    assert set(got) == set(keyword[:2]) | set(text[:2])
    assert all(got[i]["keyword_any"] == n for n, i in enumerate(keyword[:2], 1))
    assert all(got[i]["text"] == n for n, i in enumerate(text[:2], 1))
    only = sum(1 for v in got.values() if list(v) == ["text"])
    assert full["routes"]["text"] == {"ranked": 2, "in_set": 2, "only_this_route": only}

    quick = tws.search(phrasings, size="quick")                         # the routes fused (depth 3), top 2
    assert quick["total"] == 2 and quick["route_depth"] == 3
    assert set(routes_of(tws, quick["set"])) == set(W.rrf([keyword[:3], text[:3]])[0][:2])
    listed = [r.split("\t")[0] for r in tws.list(quick["set"])["rows"]]
    assert listed == W.rrf([keyword[:3], text[:3]])[0][:2]              # list shows the fused order
    assert stored(tws, quick["set"])["params"] == {"phrasings": phrasings, "size": "quick", "expand": False,
                                                    "filters": {}}


def test_search_expand_adds_similar_works_and_citation_neighbours(tws, tlib, monkeypatch):
    monkeypatch.setattr(W, "SEARCH_DEPTH", {"quick": 3, "standard": 1, "full": 2})
    plain = tws.search(["provenance labels"])
    wide = tws.search(["provenance labels"], expand=True)
    assert set(wide["routes"]) == {"keyword_any", "text", "similar", "citations"}
    got = routes_of(tws, wide["set"])
    assert tlib.keyword_ranked("provenance labels")[0][0] == "H"         # H cites G, and nothing else links to H
    assert got["H"]["keyword_any"] == 1 and got["H"]["similar"] == 1     # the seed is nearest to itself
    assert got["G"]["citations"] == 1 and wide["routes"]["citations"]["ranked"] == 1
    assert set(routes_of(tws, plain["set"])) <= set(got) and wide["total"] >= plain["total"]
    assert any("expand was off" in n for n in plain["notes"]) and not any("expand was off" in n for n in wide["notes"])
    limited = tws.search(["provenance labels"], expand=True, filters={"ids": ["H", "A", "B"]})
    assert "G" not in routes_of(tws, limited["set"])                     # filters bound every route


def test_search_expand_without_citation_data_says_why(tws, tlib, monkeypatch):
    monkeypatch.setattr(W, "SEARCH_DEPTH", {"quick": 3, "standard": 1, "full": 2})
    with_cites = tws.search(["provenance labels"], expand=True)
    assert not any("no citation data" in n for n in with_cites["notes"])
    monkeypatch.setattr(tlib, "refs", {})
    monkeypatch.setattr(tlib, "cited_by", {})
    wide = tws.search(["provenance labels"], expand=True)
    assert wide["routes"]["citations"]["ranked"] == 0
    assert any(n.startswith("This release has no citation data, so the citations route added nothing") for n in wide["notes"])
    plain = tws.search(["provenance labels"])
    assert not any("no citation data" in n for n in plain["notes"])     # said only when expand asked for it


def test_search_arguments_and_missing_text_model(tws, lib, tmp_path):
    for bad in ([], [""], [f"phrasing {n}" for n in range(13)], [1], None):
        with pytest.raises(QueryError, match="phrasings must be"):
            tws.search(bad)
    with pytest.raises(QueryError, match="size must be"):
        tws.search(["GUI"], size="huge")
    with pytest.raises(QueryError, match="expand must be"):
        tws.search(["GUI"], expand="yes")
    one = tws.search("monitor for GUI agents")                           # one phrasing may be given as a string
    assert one["total"] >= 2 and stored(tws, one["set"])["params"]["phrasings"] == ["monitor for GUI agents"]
    wordless = tws.search(["what is it", "GUI"])
    assert any("no searchable word" in n and "what is it" in n for n in wordless["notes"])
    bare = Workspace(lib, tmp_path / "no-model")                         # the same library without the text files
    with pytest.raises(QueryError, match="matching by text is not available"):
        bare.search(["GUI agents"])
    assert bare.ledger()["steps"] == [] and bare.match_keyword("GUI agents")["total"] == 3


# ---- 4. list: one sentence per line, and whole lists in a file ----------------------------------

def test_list_brief_adds_one_sentence_to_every_line(ws):
    ws.match_tags({"ids": list(TEXTS)}, name="all")
    got = ws.list("all", sort="id", brief=True)
    assert got["columns"] == ["id", "date", "topics", "title", "brief"] and got["shown"] == 5
    rows = [r.split("\t") for r in got["rows"]]
    assert all(len(r) == 5 and r[4] for r in rows)                       # every line has its sentence
    brief = {r[0]: r[4] for r in rows}
    assert brief["A"] == "We propose a runtime monitor for GUI agents."
    assert brief["B"] == "GUI agents are evaluated on risky tasks."
    assert brief["C"] == "Roleplay prompts jailbreak chat models."
    assert brief["G"] == "(no abstract)"
    assert any("says what the work does" in n for n in got["notes"])
    assert ws.list("all", sort="id")["columns"] == ["id", "date", "topics", "title"]      # unchanged without brief
    assert W.one_sentence("x " * 200) == ("x " * 200)[:159].rstrip() + "…" and len(W.one_sentence("x " * 200)) <= 160
    assert W.one_sentence(None, "An editorial note. More.") == "An editorial note."
    assert W.one_sentence("Scores rose by 3.5 points on v1.2 tasks. Then more.") == "Scores rose by 3.5 points on v1.2 tasks."


# Real abstracts (beginnings) from release R078 whose first sentence is background.
REAL_ABSTRACTS = [
    # REC-C01-R057-c2d8620bc77047
    ("Computer-use agents are increasingly evaluated by whether they complete realistic desktop and web tasks. However, task success alone can miss failures in which an agent reaches the nominal goal through an unsafe shortcut. We introduce OSGuard, a dual-granularity benchmark suite for evaluating safety in computer-use agents under benign, unchanged user instructions. OSGuard contains an action-level benchmark for local guardrail decisions and a risk-augmented execution suite for end-to-end evaluation.",
     "Computer-use agents are increasingly evaluated by whether they complete realistic desktop and web tasks.",
     "We introduce OSGuard, a dual-granularity benchmark suite for evaluating safety in computer-use agents under benign, unchanged user instructions."),
    # REC-C01-R057-6c7e292cb8dab3
    ("As AI agents powered by Large Language Models (LLMs) become increasingly versatile and capable of addressing a broad spectrum of tasks, ensuring their security has become a critical challenge. Among the most pressing threats are prompt injection attacks, which exploit the agent's resilience on natural language inputs -- an especially dangerous threat when agents are granted tool access or handle sensitive information. In this work, we propose a set of principled design patterns for building AI agents with provable resistance to prompt injection. We systematically analyze these patterns, discuss their trade-offs in terms of utility and security, and illustrate their real-world applicability through a series of case studies.",
     "As AI agents powered by Large Language Models (LLMs) become increasingly versatile and capable of addressing a broad spectrum of tasks, ensuring their security has become a critical challenge.",
     "In this work, we propose a set of principled design patterns for building AI agents with provable resistance to prompt injection."),
    # REC-C01-R057-d0aca362c9ab3a
    ("Mobile agents powered by vision-language models (VLMs) are increasingly adopted for tasks such as UI automation and camera-based assistance. These agents are typically fine-tuned using small-scale, user-collected data, making them susceptible to stealthy training-time threats. This work introduces VIBMA, the first clean-text backdoor attack targeting VLM-based mobile agents. The attack injects malicious behaviors into the model by modifying only the visual input while preserving textual prompts and instructions, achieving stealth through the complete absence of textual anomalies.",
     "Mobile agents powered by vision-language models (VLMs) are increasingly adopted for tasks such as UI automation and camera-based assistance.",
     "This work introduces VIBMA, the first clean-text backdoor attack targeting VLM-based mobile agents."),
]


def test_brief_prefers_the_sentence_that_says_what_the_work_does():
    for abstract, first, wanted in REAL_ABSTRACTS:
        assert abstract.startswith(first) and W.one_sentence(abstract) == wanted != first
    # no such sentence: the first sentence, as before
    assert W.one_sentence("GUI agents are evaluated on risky tasks. Monitor quality is not studied here.") \
        == "GUI agents are evaluated on risky tasks."
    # the first of several such sentences, not the last
    assert W.one_sentence("Agents fail. We propose X. We also show Y.") == "We propose X."
    # "we" without a verb of contribution does not count
    assert W.one_sentence("As we know, agents fail. This paper presents X.") == "This paper presents X."
    # the editorial summary is used the same way when there is no abstract
    assert W.one_sentence(None, "Background first. This work introduces a monitor.") == "This work introduces a monitor."
    # the limit holds for a long contribution sentence too
    long = "Agents fail. We propose " + "a very long name " * 20 + "."
    got = W.one_sentence(long)
    assert got.startswith("We propose") and got.endswith("…") and len(got) <= W.BRIEF_MAX


def test_list_to_file_writes_the_whole_set_and_the_ledger_knows(ws, monkeypatch):
    monkeypatch.setattr(W, "TO_FILE_HEAD", 2)
    ws.match_tags({"ids": list(TEXTS)}, name="all")
    got = ws.list("all", sort="id", brief=True, to_file=True)
    path = ws.path / "lists" / "all.id.brief.tsv"
    assert got["file"] == str(path.resolve()) and got["file_lines"] == 5 == got["total"]
    lines = path.read_text().splitlines()
    assert len(lines) == 5 and [x.split("\t")[0] for x in lines] == ["A", "B", "C", "G", "H"]
    assert got["rows"] == lines[:2] and (got["shown"], got["remaining"], got["next_cursor"]) == (2, 0, None)
    assert any("Read the file" in n for n in got["notes"])
    assert sorted(p.name for p in (ws.path / "lists").iterdir()) == ["all.id.brief.tsv"]   # no temporary file left
    led = ws.ledger()
    assert led["listed"] == 5 and led["sets"][0]["listed"] == 5
    step = led["steps"][-1]
    assert step["op"] == "list" and step["shown"] == 5 and step["params"]["to_file"] == str(path)
    plain = ws.list("all", sort="date", to_file=True)                    # without brief: the four usual columns
    assert len((ws.path / "lists" / "all.date.tsv").read_text().splitlines()) == 5 and len(plain["columns"]) == 4
    with pytest.raises(QueryError, match="takes no cursor"):
        ws.list("all", to_file=True, cursor="2")
    with pytest.raises(QueryError, match="true or false"):
        ws.list("all", brief="yes")


def test_a_long_search_list_goes_to_a_file_in_fused_order(tws):
    got = tws.search(["GUI agents monitor", "guardrails for web agents"], size="full")
    page = tws.list(got["set"], brief=True, to_file=True)
    assert page["file_lines"] == got["total"] and any("fused rank" in n for n in page["notes"])
    assert tws.ledger()["sets"][0]["listed"] == got["total"]


# ---- 5. packages that carry the text model ------------------------------------------------------

@pytest.fixture(scope="module")
def tpackages(lib_dir, text_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("tpkg")
    return out, build_packages(lib_dir, out, text_dir=text_dir)


def tree(root):
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_packages_carry_the_text_files_and_name_the_model(tpackages, text_dir):
    out, listing = tpackages
    skill, raw = tree(out / "skill/data"), tree(out / "raw/data")
    assert skill == raw and len(skill) == 14 and set(TEXT_FILES) <= set(skill)           # byte-identical data
    manifest = check_data(out / "skill/data")
    assert manifest["data_format"] == 3 and set(TEXT_FILES) <= set(manifest["files"])
    model = manifest["text_model"]
    assert (model["name"], model["revision"], model["rows"], model["dim"]) == ("test/tiny-bert", "r1", 5, 8)
    assert model["weights_sha256"] == skill["text_model.safetensors"] == sha256_file(text_dir / "text_model.safetensors")
    assert listing["text_model"] == model == json.loads((out / "PACKAGES.json").read_text())["text_model"]
    # row i of the text vectors is the work on line i of works.jsonl, encoded as "<title>. <abstract>"
    data = out / "raw/data"
    ids = json.loads((data / "vector_ids.json").read_text())
    works = [json.loads(x) for x in (data / "works.jsonl").read_text().splitlines()]
    abstracts = {a["id"]: a["abstract"] for a in map(json.loads, (data / "abstracts.jsonl").read_text().splitlines())}
    matrix, enc = np.load(data / "text_vectors.npy"), TextEncoder(data)
    assert [w["id"] for w in works] == ids and matrix.shape[0] == len(ids)
    for row, w in enumerate(works):
        assert np.allclose(matrix[row], enc.encode(work_text(w["title"], abstracts[w["id"]])), atol=1e-6)


def test_a_text_index_of_other_works_is_refused(lib_dir, text_dir, tmp_path):
    wrong = tmp_path / "wrong"
    shutil.copytree(text_dir, wrong)
    np.save(wrong / "text_vectors.npy", np.load(text_dir / "text_vectors.npy")[::-1])    # rows in another order
    with pytest.raises(DataError, match="does not follow this snapshot's works"):
        export_data(lib_dir, tmp_path / "out1", wrong)
    info = json.loads((text_dir / "text_model.json").read_text())
    (wrong / "text_model.json").write_text(json.dumps({**info, "release": "R001"}))
    with pytest.raises(DataError, match="is for release R001"):
        export_data(lib_dir, tmp_path / "out2", wrong)
    (wrong / "text_vocab.txt").unlink()
    with pytest.raises(DataError, match="lacks"):
        export_data(lib_dir, tmp_path / "out3", wrong)


def test_data_without_text_files_is_format_2_and_search_says_what_is_missing(lib_dir, tmp_path):
    manifest = export_data(lib_dir, tmp_path / "data")
    assert manifest["data_format"] == 2 and "text_model" not in manifest and not set(TEXT_FILES) & set(manifest["files"])
    with pytest.raises(QueryError, match="matching by text is not available"):
        run("search", {"phrasings": ["GUI agents"]}, tmp_path / "data", tmp_path / "work", cache_root=tmp_path / "cache")
    got = run("match_keyword", {"query": "GUI agents"}, tmp_path / "data", tmp_path / "work", cache_root=tmp_path / "cache")
    assert got["total"] == 3


def test_a_changed_text_file_is_refused(tpackages, tmp_path):
    out, _ = tpackages
    shutil.copytree(out / "raw/data", tmp_path / "data")
    with open(tmp_path / "data/text_vocab.txt", "a") as f:
        f.write("extra\n")
    with pytest.raises(DataError, match="text_vocab.txt does not match"):
        check_data(tmp_path / "data")


def test_search_runs_in_a_clean_directory_with_only_numpy(tpackages, tmp_path):
    out, listing = tpackages
    clean = tmp_path / "clean"
    clean.mkdir()
    # -S: no site-packages, so the editable install of atlas-query is not importable; numpy comes from PYTHONPATH.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           "PYTHONPATH": str(Path(np.__file__).parents[1])}

    def atlas(*args):
        r = subprocess.run([sys.executable, "-S", str(out / "skill/scripts/atlas"), *args], env=env, cwd=clean,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    got = atlas("search", '{"phrasings": ["monitor for GUI agents", "guardrails"], "size": "full", "expand": true}')
    assert (got["snapshot"], got["set"], got["size"], got["expand"]) == ("R002", "s1", "full", True)
    assert set(got["routes"]) == {"keyword_any", "text", "similar", "citations"} and got["total"] == 5
    page = atlas("list", '{"set_name": "s1", "brief": true, "to_file": true}')
    assert page["file_lines"] == 5 and Path(page["file"]).parent == clean / "atlas-work/lists"
    assert len(Path(page["file"]).read_text().splitlines()) == 5
    assert atlas("match_text", '{"text": "who signs tool calls", "k": 2}')["total"] == 2
    assert atlas("match_keyword", '{"query": "GUI agents", "mode": "all"}')["total"] == 2
    assert [s["op"] for s in atlas("ledger")["steps"]] == ["search", "list", "match_text", "match_keyword"]
    assert tree(out / "skill") == listing["skill"]                        # the package is left unchanged
    cache = next((tmp_path / "home/.cache/atlas-skill").iterdir())
    assert not set(TEXT_FILES) & {p.name for p in cache.iterdir()}        # the model is read from data/, not copied


# ---- 6. the skill's documents ---------------------------------------------------------------------

def test_skill_document_starts_with_the_choice_of_use_and_its_default(tpackages):
    out, _ = tpackages
    text = (out / "skill/SKILL.md").read_text()
    assert "@@" not in text and "{{" not in text
    head, rest = text.split("## What this is")
    assert "## Choose how to use it first" in head                       # before anything else
    for option in ("| How many candidates to screen (`size` of `search`) | `quick` |", "| | `standard` (default) |",
                   "| | `full` |", "| Add the web | no |", "| | yes (default) |",
                   "| What to deliver | a short review (default) |", "| | a complete list |",
                   "| | numbers with their definition |"):
        assert option in head, option
    assert "**`standard`, with the web, a short review**" in head
    assert "say in the first lines of your answer which options you used" in head and "ask them" in head
    assert "About 45% more cost and time" in head
    assert "3 questions" in head and "34 core" in head and "not a measure of the final answer" in head
    for line in ('**"No code" does not mean there is none.**', "**Topic labels are broad.**",
                 "**Team names contain noise.**", "## Writing queries", "Do not chain every condition with AND",
                 "## Using the web with the Atlas", "Mark every piece of evidence with its source",
                 "say in one sentence what it does"):
        assert line in rest, line
    assert command_table() in text                                        # still generated from one definition
    assert [c["name"] for c in COMMANDS][:3] == ["search", "match_keyword", "match_text"]
    numeric = (out / "skill/playbook/numeric.md").read_text()
    assert '`mode` "all"' in numeric and "must not be counted" in numeric


def test_raw_readme_gets_only_the_known_problems_and_the_text_files(tpackages):
    out, _ = tpackages
    readme = (out / "raw/README.md").read_text()
    fields = (out / "skill/reference/fields.md").read_text()
    assert readme.endswith(fields) and "## text_vectors.npy and the text model" in fields
    assert "test/tiny-bert, revision r1 (8 dimensions)" in fields
    head = readme[:-len(fields)]
    assert '**"No code" does not mean there is none.**' in head and "**Team names contain noise.**" in head
    for absent in ("Choose how to use it first", "Using the web", "Writing queries", "scripts/atlas", "`search`"):
        assert absent not in head, absent


def test_text_index_workers_compute_with_one_thread_each_and_give_the_same_vectors(lib_dir, tmp_path, monkeypatch):
    import multiprocessing
    import numpy as np
    from atlas_query import textenc
    model = write_text_model(tmp_path / "model", WORDS)
    build_text_index(lib_dir, model, tmp_path / "one")
    seen = {}
    real = multiprocessing.get_context

    def spy(method):
        seen["method"] = method
        seen["env"] = {v: os.environ.get(v) for v in textenc.BLAS_THREAD_VARS}
        return real(method)
    monkeypatch.setattr(multiprocessing, "get_context", spy)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    build_text_index(lib_dir, model, tmp_path / "two", workers=2)
    assert seen == {"method": "spawn", "env": {v: "1" for v in textenc.BLAS_THREAD_VARS}}
    assert os.environ["OMP_NUM_THREADS"] == "7" and "MKL_NUM_THREADS" not in os.environ      # restored afterwards
    assert np.allclose(np.load(tmp_path / "one/text_vectors.npy"), np.load(tmp_path / "two/text_vectors.npy"), atol=1e-6)
