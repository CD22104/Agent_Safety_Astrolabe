"""Command line: each call is a separate process step, state lives in the workspace directory."""

import json

import pytest

from atlas_query import build
from atlas_query.cli import main
from test_build_v2 import source


@pytest.fixture
def snap_dir(tmp_path):
    build(source(tmp_path), tmp_path / "out")
    return str(tmp_path / "out")


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, (json.loads(out.out) if code == 0 else out.err)


def test_workspace_steps_across_calls(capsys, snap_dir, tmp_path):
    ws = ["ws", "--snapshot", snap_dir, "--dir", str(tmp_path / "run")]
    code, got = run(capsys, *ws, "match_keyword", '{"query": "Title", "filters": {"topics": ["Prompt injection"]}}')
    assert code == 0 and (got["set"], got["total"]) == ("s1", 2)
    code, got = run(capsys, *ws, "expand_citations", '{"source": "s1"}')
    assert code == 0 and (got["set"], got["total"]) == ("s2", 4)
    code, got = run(capsys, *ws, "list", '{"set_name": "s2", "limit": 3, "sort": "id"}')
    assert code == 0 and (got["shown"], got["remaining"]) == (3, 1) and got["rows"][0].startswith("A\t2025-03-04\t")
    code, got = run(capsys, *ws, "ledger")
    assert code == 0 and [s["op"] for s in got["steps"]] == ["match_keyword", "expand_citations", "list"]


def test_query_tools_and_errors(capsys, snap_dir, tmp_path):
    code, got = run(capsys, "query", "--snapshot", snap_dir, "similar_to_works", '{"ids": ["A"], "k": 1}')
    assert code == 0 and got == [["B", 0.9939]]
    code, got = run(capsys, "query", "--snapshot", snap_dir, "citation_neighbors", '{"ids": ["A"], "direction": "refs"}')
    assert code == 0 and got == {"B": ["A"]}
    ws = ["ws", "--snapshot", snap_dir, "--dir", str(tmp_path / "run")]
    code, err = run(capsys, *ws, "list", '{"set_name": "nope"}')
    assert code == 2 and "no set named" in err
    code, err = run(capsys, *ws, "match_similar", '{"seeds": ["A"]}')
    assert code == 2 and "match_similar" in err and "k" in err          # k is required
    code, err = run(capsys, *ws, "match_similar", '{"k": 2, "text": "tool poisoning"}')
    assert code == 2 and "matching by text is not available" in err
    code, err = run(capsys, *ws, "match_tags", "not json")
    assert code == 2 and "JSON object" in err


def test_export_command(capsys, snap_dir, tmp_path):
    code, got = run(capsys, "export", "--snapshot", snap_dir, "--out", str(tmp_path / "data"))
    assert code == 0 and got["release"] == "R002" and got["works"] == 4
    assert (tmp_path / "data" / "works.jsonl").is_file() and "works.jsonl" in got["files"]
