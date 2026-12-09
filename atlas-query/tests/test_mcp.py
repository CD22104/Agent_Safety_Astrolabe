"""The local MCP server: tools from the one command table, pages under a length limit, one state per process."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from atlas_query import QueryError, Snapshot, Workspace
from atlas_query import mcp as M
from atlas_query.cli import main as cli_main
from atlas_query.commands import ARGS, COMMANDS, FILTERS_HELP, PLAYBOOK, command_args, command_table, input_schema
from atlas_query.facts import build_facts
from atlas_query.packaging import build_packages
from atlas_query.textenc import build_text_index
from conftest import write_text_model
from test_facts import real_facts, real_lib, site_files, site_tree, snapshot   # noqa: F401 (fixtures)
from test_v2 import library


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return Snapshot(library(tmp_path_factory.mktemp("mcp-lib")))


@pytest.fixture
def ws(lib, tmp_path):
    return Workspace(lib, tmp_path / "run")


def row_chars(rows):
    """What max_chars counts: each row as a JSON string, plus two characters of separator."""
    return sum(len(json.dumps(r, ensure_ascii=False)) + 2 for r in rows)


# ---- the one command table ----------------------------------------------------------------------

def test_every_argument_has_one_json_type():
    named = {a for c in COMMANDS for a, _ in command_args(c)}
    assert named == set(ARGS)                                   # no argument without a type, no type unused
    for c in COMMANDS:
        schema = input_schema(c)
        args = command_args(c)
        assert list(schema["properties"]) == [a for a, _ in args]
        assert schema.get("required", []) == [a for a, optional in args if not optional]
        assert schema["additionalProperties"] is False
    assert input_schema(next(c for c in COMMANDS if c["name"] == "ledger")) == {
        "type": "object", "properties": {}, "additionalProperties": False}
    listing = next(c for c in COMMANDS if c["name"] == "list")
    assert "to_file" not in input_schema(listing, listing["mcp_drop"])["properties"]


def test_the_skill_table_keeps_to_file_and_leaves_out_what_only_the_server_says():
    table = command_table()
    assert "`to_file` true writes the whole list to a file" in table
    assert "{result_chars" not in table and "{head}" not in table and "not_fetched" not in table
    assert {c["name"] for c in COMMANDS if "mcp" in c} == {"search", "list", "get", "model_quotes"}


# ---- list pages under a length limit ------------------------------------------------------------

def test_list_pages_under_max_chars_cover_the_set_once(ws):
    s = ws.match_tags({"date_from": "2020"})["set"]
    whole = ws.list(s, sort="id", brief=True)["rows"]
    assert len(whole) == 5
    one = row_chars(whole[:1])
    budget = one + row_chars(whole[1:2])                        # two short rows fit, or fewer
    seen, cursor, pages = [], None, 0
    while True:
        page = ws.list(s, sort="id", brief=True, cursor=cursor, max_chars=budget)
        assert page["rows"] and (row_chars(page["rows"]) <= budget or len(page["rows"]) == 1)
        assert page["remaining"] == 5 - len(seen) - len(page["rows"])
        seen += page["rows"]
        pages += 1
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == whole and pages >= 3                         # every line once, in the same order
    cut = [p for p in ws.ledger()["steps"] if p["op"] == "list" and p["params"].get("max_chars")]
    assert len(cut) == pages and sum(p["shown"] for p in cut) == 5
    tiny = ws.list(s, sort="id", max_chars=1)                   # a page holds at least one line
    assert tiny["shown"] == 1 and any("ends after 1 line," in n for n in tiny["notes"])
    assert ws.list(s, sort="id", max_chars=10**6)["shown"] == 5  # a large budget changes nothing
    assert not any("ends after" in n for n in ws.list(s, sort="id", max_chars=10**6)["notes"])


def test_list_checks_max_chars(ws):
    s = ws.match_tags({"date_from": "2020"})["set"]
    for bad in (0, -5, True, "100"):
        with pytest.raises(QueryError, match="max_chars must be a positive integer"):
            ws.list(s, max_chars=bad)
    with pytest.raises(QueryError, match="does not apply to to_file"):
        ws.list(s, to_file=True, max_chars=1000)


# ---- the server: a package with text files and facts, run as a process ---------------------------
# Works A, B, C, G (test_facts.snapshot): research teams, model records for A, B and C, quoted sentences,
# and text vectors from a tiny random model, so that every command can run.

@pytest.fixture(scope="module")
def package(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mcp-pkg")
    snap = snapshot(tmp)
    build_facts(site_files(tmp / "site"), snap, tmp / "facts")
    build_text_index(snap, write_text_model(tmp / "model", ["title", "agent", "monitor"]), tmp / "text")
    build_packages(snap, tmp / "out", text_dir=tmp / "text", facts_dir=tmp / "facts")
    return tmp / "out"


class Client:
    """An MCP client over stdio, as Claude Code talks to the server: one JSON-RPC message per line."""

    def __init__(self, data, tmp, *extra, argv=None, pythonpath=None):
        tmp.mkdir(parents=True, exist_ok=True)
        self.home = tmp / "home"
        env = {"PATH": os.environ["PATH"], "HOME": str(self.home), "ATLAS_CACHE_DIR": str(tmp / "cache"),
               "TMPDIR": str(tmp), "PYTHONPATH": pythonpath or os.pathsep.join(sys.path)}
        argv = argv or [sys.executable, "-m", "atlas_query.cli", "mcp", "--data", str(data), *extra]
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env=env, cwd=tmp)
        self.n = 0

    def send(self, msg):
        self.p.stdin.write((msg if isinstance(msg, str) else json.dumps(msg)) + "\n")
        self.p.stdin.flush()

    def rpc(self, method, params=None):
        self.n += 1
        self.send({"jsonrpc": "2.0", "id": self.n, "method": method, **({"params": params} if params else {})})
        return json.loads(self.p.stdout.readline())

    def start(self, version="2025-11-25"):
        got = self.rpc("initialize", {"protocolVersion": version, "capabilities": {},
                                      "clientInfo": {"name": "test", "version": "0"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return got["result"]

    def tool(self, name, args=None):
        """(text, isError) of one tool call."""
        got = self.rpc("tools/call", {"name": name, "arguments": args or {}})["result"]
        assert [c["type"] for c in got["content"]] == ["text"]
        return got["content"][0]["text"], got["isError"]

    def ok(self, name, args=None):
        text, err = self.tool(name, args)
        assert not err, text
        return json.loads(text) if text.startswith("{") else text

    def stop(self):
        self.p.stdin.close()
        code = self.p.wait(timeout=60)
        self.stderr = self.p.stderr.read()
        return code


@pytest.fixture
def client(package, tmp_path):
    c = Client(package / "skill/data", tmp_path)
    c.start()
    yield c
    if c.p.poll() is None:
        c.stop()


def table_rows(skill_md):
    """(name, args) of every row of the command table in a SKILL.md."""
    return re.findall(r"^\| `(\w+)` \| `(\{.*?\})` \|", skill_md, re.M)


def test_the_tools_are_the_command_table_of_the_package_plus_two(package, client):
    tools = client.rpc("tools/list")["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == ["how_to_use", *[c["name"] for c in COMMANDS], "playbook"]
    table = table_rows((package / "skill/SKILL.md").read_text())
    assert [n for n, _ in table] == names[1:-1]                    # the package's table, row by row
    by_name = {t["name"]: t for t in tools}
    for (name, args), c in zip(table, COMMANDS):
        tool = by_name[name]
        assert args == c["args"]
        offered = [a for a, _ in command_args(c) if a not in c.get("mcp_drop", ())]
        assert list(tool["inputSchema"]["properties"]) == offered
        assert tool["inputSchema"] == input_schema(c, c.get("mcp_drop", ()))
        assert tool["description"].startswith(c["does"])
        assert tool["description"].endswith(FILTERS_HELP) == ("filters" in offered)
        assert "{" not in tool["description"].replace(FILTERS_HELP, "").replace(c["does"], "")   # all filled in
        assert tool["annotations"] == {"readOnlyHint": True, "openWorldHint": False}
    assert "to_file" not in by_name["list"]["inputSchema"]["properties"]
    assert "20,000 characters" in by_name["list"]["description"] and "not_fetched" in by_name["get"]["description"]
    assert by_name["playbook"]["inputSchema"]["properties"]["page"]["enum"] == [p["page"] for p in PLAYBOOK]
    assert max(len(t["description"]) for t in tools) < 2048        # clients shorten longer descriptions


def test_every_tool_answers_once(client):
    got = client.ok("search", {"phrasings": ["Title A agent", "monitor"], "size": "quick"})
    s = got["set"]
    assert got["total"] == 4 and got["first_lines"]["rows"][0].count("\t") == 4      # brief lines
    assert got["first_lines"]["remaining"] == 0 and got["next"].startswith("These are all 4 lines")
    assert client.ok("match_keyword", {"query": "Title"})["total"] == 4
    assert client.ok("match_text", {"text": "an agent monitor", "k": 2})["total"] == 2
    assert client.ok("match_similar", {"k": 2, "seeds": ["A"]})["total"] == 2
    tags = client.ok("match_tags", {"filters": {"topics": ["Jailbreaks"]}})["set"]
    assert client.ok("expand_citations", {"source": tags})["op"] == "expand_citations"
    assert client.ok("combine", {"op": "union", "sets": [s, tags]})["total"] == 4
    assert client.ok("keep", {"source": s, "ids": ["A"], "note": "test"})["kept"] == 1
    assert client.ok("overview", {"set_name": s})["by_year"]
    assert client.ok("list", {"set_name": s, "sort": "id"})["rows"][0].startswith("A\t")
    assert client.ok("get", {"ids": ["A", "B"]})["items"][1]["id"] == "B"
    assert client.ok("model_quotes", {"ids": ["A"]})["items"][0]["quotes"][0]["quote"] == "We evaluate GPT-4o as the agent."
    assert client.ok("info")["release"] == "R002"
    assert client.ok("threads")["total"] == 3
    assert [step["op"] for step in client.ok("ledger")["steps"]][:2] == ["search", "list"]   # search lists its head
    guide = client.ok("how_to_use")
    assert guide.startswith("# Agent Safety Atlas, release R002") and "## Differences in this server" in guide
    assert client.ok("playbook", {"page": "numeric"}).startswith("# ")


def test_how_to_use_is_skill_md_without_its_command_table(package, client):
    skill_md = (package / "skill/SKILL.md").read_text()
    guide = client.ok("how_to_use")
    body = skill_md.split("\n---\n", 1)[1].lstrip("\n")
    sections = re.split(r"(?m)^(?=## )", body)
    assert sections[1].startswith("## Choose how to use it first") and sections[1] in guide   # word for word
    for section in sections:
        assert (section in guide) != section.startswith("## Commands\n")
    assert not table_rows(guide)
    assert guide.endswith(M.NOTE.format(result_chars=20000, head=20,
                                        lifetime="They are kept only while this server runs, and removed when it "
                                                 "stops.").rstrip("\n") + "\n")
    assert client.rpc("tools/list")["result"]["tools"][0]["name"] == "how_to_use"
    for p in PLAYBOOK:
        assert client.ok("playbook", {"page": p["page"]}) == (package / f"skill/playbook/{p['page']}.md").read_text()
    text, err = client.tool("playbook", {"page": "nope"})
    assert err and text.startswith("error: page must be one of")


def test_documents_from_the_templates_are_those_of_the_package(package):
    """Started on the raw package's data (no SKILL.md next to it), the server renders the repository's
    templates for that data: the same text as the skill package carries."""
    raw = M.Documents.find(package / "raw/data")
    skill = M.Documents.find(package / "skill/data")
    assert raw.source.endswith("(templates)") and skill.source == str((package / "skill").resolve())
    assert (raw.description, raw.body, raw.pages) == (skill.description, skill.body, skill.pages)


def test_the_protocol(client):
    for asked, answered in [("2025-06-18", "2025-06-18"), ("2024-11-05", "2024-11-05"), ("2099-01-01", "2025-11-25")]:
        got = client.rpc("initialize", {"protocolVersion": asked, "capabilities": {}})["result"]
        assert got["protocolVersion"] == answered
    assert got["capabilities"] == {"tools": {"listChanged": False}}
    assert got["serverInfo"] == {"name": "atlas", "title": "Agent Safety Atlas R002", "version": "R002"}
    assert got["instructions"].startswith("Query the Agent Safety Atlas") and "call `how_to_use`" in got["instructions"]
    assert len(got["instructions"]) < 4096
    assert client.rpc("ping")["result"] == {}
    assert client.rpc("server/discover")["error"]["code"] == -32601    # the stateless revision: not here
    assert client.rpc("resources/list")["error"] == {"code": -32601, "message": "Method not found: resources/list"}
    assert client.rpc("tools/call", {"name": "nope"})["error"] == {"code": -32602, "message": "Unknown tool: nope"}
    assert client.rpc("tools/call", {"name": "info", "arguments": [1]})["error"]["code"] == -32602
    client.send("{not json")
    assert json.loads(client.p.stdout.readline()) == {"jsonrpc": "2.0", "id": None,
                                                     "error": {"code": -32700, "message": "Parse error"}}
    client.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 3}})   # no reply
    client.send([{"jsonrpc": "2.0", "id": "a", "method": "ping"}, {"jsonrpc": "2.0", "method": "x/note"},
                 {"jsonrpc": "2.0", "id": "b", "method": "tools/list"}])
    batch = json.loads(client.p.stdout.readline())
    assert [r["id"] for r in batch] == ["a", "b"] and len(batch[1]["result"]["tools"]) == len(COMMANDS) + 2
    text, err = client.tool("list", {"set_name": "s1", "to_file": True})                 # errors go to the model
    assert err and text.startswith("error: to_file is not available here")
    text, err = client.tool("get", {"ids": ["A"], "mode": "x"})
    assert err and text == "error: get does not take ['mode']; it takes ['ids']"
    text, err = client.tool("list", {"set_name": "nope"})
    assert err and text.startswith("error: no set named 'nope'")
    assert client.ok("info")["release"] == "R002"                                      # and the server goes on
    assert client.stop() == 0 and "Traceback" not in client.stderr


def test_two_servers_do_not_see_each_others_sets(package, tmp_path):
    a, b = Client(package / "skill/data", tmp_path / "a"), Client(package / "skill/data", tmp_path / "b")
    a.start(), b.start()
    assert a.ok("match_tags", {"filters": {"topics": ["Jailbreaks"]}, "name": "mine"})["set"] == "mine"
    text, err = b.tool("list", {"set_name": "mine"})
    assert err and "no set named 'mine'; existing sets: (none yet)" in text
    assert b.ok("match_tags", {"filters": {"topics": ["Prompt injection"]}})["set"] == "s1"
    assert a.ok("ledger")["sets"][0]["name"] == "mine" and [s["name"] for s in b.ok("ledger")["sets"]] == ["s1"]
    dirs = [Path(re.search(r"sets and ledger in (\S+)", c.p.stderr.readline()).group(1)) for c in (a, b)]
    assert dirs[0] != dirs[1] and all(d.is_dir() and d.name.startswith("atlas-mcp-") for d in dirs)
    assert a.stop() == 0 and b.stop() == 0
    assert not any(d.exists() for d in dirs)                         # removed when the servers stopped

    kept = tmp_path / "kept"                                         # --work: a new subdirectory each time, kept
    c, d = Client(package / "skill/data", tmp_path / "a", "--work", str(kept)), \
        Client(package / "skill/data", tmp_path / "b", "--work", str(kept))
    c.start(), d.start()
    c.ok("match_tags", {"filters": {"topics": ["Jailbreaks"]}})
    assert c.stop() == 0 and d.stop() == 0
    runs = sorted(kept.iterdir())
    assert len(runs) == 2 and re.fullmatch(r"\d{8}T\d{6}Z-\d+", runs[0].name)
    assert sorted(len(list((r / "sets").iterdir())) for r in runs) == [0, 1]


def test_a_signal_also_removes_the_temporary_directory(package, tmp_path):
    c = Client(package / "skill/data", tmp_path)
    c.start()
    folder = Path(re.search(r"sets and ledger in (\S+)", c.p.stderr.readline()).group(1))
    assert folder.is_dir()
    c.p.terminate()
    assert c.p.wait(timeout=60) == 0 and not folder.exists()


def test_without_the_quotes_file_model_quotes_says_so_and_the_rest_works(package, tmp_path):
    copy = tmp_path / "pkg"
    shutil.copytree(package / "skill", copy)
    (copy / "data/model_quotes.jsonl").unlink()
    c = Client(copy / "data", tmp_path)
    c.start()
    text, err = c.tool("model_quotes", {"ids": ["A", "B"]})
    assert err and text.startswith("error: the quoted sentences are not in this data: model_quotes.jsonl was left out")
    assert c.ok("get", {"ids": ["A"]})["items"][0]["models"][0]["name"] == "GPT-4o"
    assert c.ok("info")["model_use"]["quotes_in_this_data"] is False
    assert c.ok("match_tags", {"filters": {"model_roles": ["judge"]}})["total"] == 1
    assert c.stop() == 0


def test_the_package_serves_itself_without_atlas_query_installed(package, tmp_path):
    """scripts/atlas-mcp needs python3 with numpy, nothing else; the package is left as it was."""
    import numpy
    from atlas_query.build import sha256_file
    tree = lambda: {str(p): sha256_file(p) for p in sorted((package / "skill").rglob("*")) if p.is_file()}
    before = tree()
    numpy_only = str(Path(numpy.__file__).parents[1])
    # -S: no site-packages, so the editable install of atlas-query is not importable; numpy comes from PYTHONPATH.
    probe = subprocess.run([sys.executable, "-S", "-c", "import numpy, atlas_query"], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"], "PYTHONPATH": numpy_only}, cwd=tmp_path)
    assert probe.returncode != 0 and "No module named 'atlas_query'" in probe.stderr
    c = Client(None, tmp_path, argv=[sys.executable, "-S", str(package / "skill/scripts/atlas-mcp")],
               pythonpath=numpy_only)
    assert c.start()["serverInfo"]["version"] == "R002"
    s = c.ok("search", {"phrasings": ["monitor"], "size": "quick"})["set"]
    assert c.ok("list", {"set_name": s})["total"] == 4
    assert c.ok("how_to_use").startswith("# Agent Safety Atlas, release R002")
    assert c.stop() == 0 and "documents " + str((package / "skill").resolve()) in c.stderr
    assert tree() == before                                         # no __pycache__, nothing written


def test_startup_errors_are_said_on_stderr(package, tmp_path, monkeypatch):
    c = Client(tmp_path / "nowhere", tmp_path)
    assert c.stop() == 2 and c.stderr.startswith("atlas mcp: error:")
    assert c.p.stdout.read() == ""                                   # nothing on the protocol's stream
    lone = tmp_path / "lone"                                         # data with no documents anywhere
    shutil.copytree(package / "raw/data", lone / "data")
    monkeypatch.setattr("atlas_query.packaging.SKILL_SOURCE", tmp_path / "no-templates")
    with pytest.raises(M.ServerError, match="point --data at the data/ directory of the skill package"):
        M.Documents.find(lone / "data")
    assert cli_main(["mcp", "--data", str(tmp_path / "nowhere")]) == 2


# ---- the length limit on the real release ------------------------------------------------------

@pytest.fixture
def real(real_lib, package, tmp_path):
    """The server over R078 (research teams and model use, no text files), in process."""
    return M.AtlasServer(Workspace(real_lib, tmp_path / "run"), M.Documents.find(package / "skill/data"))


def reply(server, name, args):
    text, err = server.call_tool(name, args)
    assert not err, text
    assert len(text) <= M.RESULT_CHARS, (name, len(text))
    return json.loads(text)


def test_list_pages_of_a_real_set_hold_every_work_once_and_stay_under_the_limit(real):
    s = reply(real, "match_keyword", {"query": "agent monitor guardrail oversight runtime", "k": 1000})["set"]
    order = []
    for offset in range(0, 1000, 500):                              # the order of list, without a length limit
        order += [r.split("\t")[0] for r in real.ws.list(s, limit=500, cursor=str(offset) if offset else None)["rows"]]
    for brief in (True, False):
        seen, cursor, pages = [], None, 0
        while True:
            page = reply(real, "list", {"set_name": s, "brief": brief, **({"cursor": cursor} if cursor else {})})
            assert page["remaining"] == 1000 - len(seen) - page["shown"]
            seen += [r.split("\t")[0] for r in page["rows"]]
            pages += 1
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert seen == order                                        # none twice, none left out, same order
        assert pages == (21 if brief else 12)                       # about 48 brief lines, or 90 plain, a page
    for sort in ("date", "citations", "id"):
        assert reply(real, "list", {"set_name": s, "sort": sort, "brief": True, "limit": 500})["shown"] < 60


def test_get_returns_what_fits_and_names_the_rest(real):
    s = reply(real, "match_keyword", {"query": "agent", "k": 20})["set"]
    ids = [r.split("\t")[0] for r in reply(real, "list", {"set_name": s})["rows"]]
    fetched, ask = [], ids
    while ask:
        got = reply(real, "get", {"ids": ask})
        assert got["items"] and [i["id"] for i in got["items"]] == ask[:len(got["items"])]
        fetched += [i["id"] for i in got["items"]]
        ask = got.get("not_fetched", [])
        assert ask == ids[len(fetched):]
    assert fetched == ids and real.ws.ledger()["opened"] == 20          # the ledger counts what was shown
    calls = [st for st in real.ws.ledger()["steps"] if st["op"] == "get"]
    assert len(calls) > 2 and sum(st["shown"] for st in calls) == 20
    quotes = reply(real, "model_quotes", {"ids": ids})
    assert len(quotes["items"]) + len(quotes["no_record"]) + len(quotes.get("not_fetched", [])) == 20


def test_other_long_replies_are_cut_and_say_so(real):
    got = reply(real, "threads", {})
    assert got["cut"]["field"] == "threads" and got["cut"]["shown"] == len(got["threads"]) < got["cut"]["of"] == got["total"]
    assert "Pass `topic`" in got["notes"][-1]
    assert "cut" not in reply(real, "threads", {"topic": "Prompt injection"})
    s = reply(real, "match_tags", {"filters": {"date_from": "2025"}})["set"]
    got = reply(real, "overview", {"set_name": s, "group_by": ["topic", "form"], "time_bin": "quarter"})
    assert got["cut"]["field"] == "rows" and got["cut"]["shown"] < got["cut"]["of"]
    for _ in range(300):                                               # a long ledger keeps its latest steps
        real.call_tool("info", {})
    got = reply(real, "ledger", {})
    assert got["cut"]["field"] == "steps" and got["steps"][-1]["step"] == got["total"]
    assert "cut" not in reply(real, "info", {}) and "cut" not in reply(real, "overview", {"set_name": s})
