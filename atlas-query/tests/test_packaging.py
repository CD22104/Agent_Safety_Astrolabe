"""The two packages handed to agents: same data, with and without scripts and playbook."""

import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy
import pytest

from atlas_query import Workspace, build
from atlas_query.build import sha256_file
from atlas_query.cli import main
from atlas_query.commands import COMMANDS, PLAYBOOK, command_table, run
from atlas_query.packaging import PackageError, build_packages
from test_build_v2 import source


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pkg")
    build(source(tmp), tmp / "snap")
    listing = build_packages(tmp / "snap", tmp / "out")
    return tmp / "out", listing, tmp / "snap"


def tree(root):
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_both_packages_have_byte_identical_data(packages):
    out, listing, _ = packages
    skill, raw = tree(out / "skill" / "data"), tree(out / "raw" / "data")
    assert skill == raw and len(skill) == 10
    for name in skill:
        assert (out / "skill/data" / name).read_bytes() == (out / "raw/data" / name).read_bytes()
    assert listing == json.loads((out / "PACKAGES.json").read_text())
    assert listing["skill"] == tree(out / "skill") and listing["raw"] == tree(out / "raw")


def test_package_contents(packages):
    out, listing, _ = packages
    assert sorted(listing["raw"]) == sorted(["README.md"] + [f"data/{n}" for n in tree(out / "raw/data")])
    rest = sorted(f for f in listing["skill"] if not f.startswith(("data/", "scripts/atlas_query/")))
    assert rest == sorted(["SKILL.md", "reference/fields.md", "scripts/atlas", "scripts/atlas-mcp"]
                          + [f"playbook/{p['page']}.md" for p in PLAYBOOK])
    assert len(PLAYBOOK) == 11 and [p["page"] for p in PLAYBOOK][-3:] == ["teams", "models", "resources"]
    assert "scripts/atlas_query/core.py" in listing["skill"] and "scripts/atlas_query/commands.py" in listing["skill"]
    assert os.access(out / "skill/scripts/atlas", os.X_OK) and os.access(out / "skill/scripts/atlas-mcp", os.X_OK)
    assert sorted(p.name for p in out.iterdir()) == ["PACKAGES.json", "raw", "skill"]      # no staging leftovers
    for f in list(listing["skill"]) + list(listing["raw"]):
        if f.endswith(".md"):
            assert "{{" not in (out / ("skill" if f in listing["skill"] and f != "README.md" else "raw") / f).read_text()


def test_skill_document_has_the_command_table_and_points_to_every_page(packages):
    out, _, _ = packages
    text = (out / "skill/SKILL.md").read_text()
    assert text.startswith("---\nname: atlas\ndescription: ")
    assert command_table() in text
    for p in PLAYBOOK:
        assert f"`playbook/{p['page']}.md`" in text
    assert "release R002" in text and "2026-01-31" in text
    assert "What this public release leaves out" in text          # the public release: some abstracts, ...
    assert "come from test, fetched 2026-01-01, licence not stated in the data" in text    # citations source
    assert "| `match_text` |" in text and '`mode` "any" (default)' in text     # v2: matching by text, keyword modes
    assert "## What to look at for which question" in text
    for where in ("`data/works.jsonl`", "`data/teams.jsonl`", "`data/resources.jsonl`", "the `authors` filter"):
        assert where in text
    assert {"info", "threads"} <= {c["name"] for c in COMMANDS}
    for page, words in (("teams", ["`teams` filter", "counted once under each"]),
                        ("resources", ["`has_code`", "`resource_kinds`", "lower bound"])):
        page_text = (out / f"skill/playbook/{page}.md").read_text()
        assert all(w in page_text for w in words)


def test_commands_are_the_workspace_functions(packages):
    public = [n for n, f in inspect.getmembers(Workspace, inspect.isfunction) if not n.startswith("_")]
    assert sorted(c["name"] for c in COMMANDS) == sorted(public)
    for c in COMMANDS:   # every argument named in the table exists in the signature
        params = inspect.signature(getattr(Workspace, c["name"])).parameters
        named = set(re.findall(r'"(\w+)"', c["args"]))
        assert named <= set(params), c["name"]
        required = {n for n, p in params.items() if n != "self" and p.default is p.empty}
        assert required <= {n for n in named if f'"{n}"?' not in c["args"]}, c["name"]


def test_raw_readme_is_fields_plus_scope_cutoff_and_reminders(packages):
    out, _, _ = packages
    readme = (out / "raw/README.md").read_text()
    fields = (out / "skill/reference/fields.md").read_text()
    assert readme.endswith(fields)
    head = readme[:-len(fields)]
    assert "**Scope.**" in head and "2026-01-31" in head
    assert "What this public release leaves out" in head and "Similarity is a ranking, not a count" in head
    assert "scripts/atlas" not in readme and "playbook" not in readme
    assert "What to look at for which question" not in readme
    for section in ("## teams.jsonl", "## resources.jsonl", "| `authors` |", "| `has_code` |"):
        assert section in fields
    assert "Prompt injection; Jailbreaks" in fields and "`method`" in fields


def test_packages_are_not_overwritten(packages, tmp_path):
    out, _, snap = packages
    with pytest.raises(PackageError, match="never overwritten"):
        build_packages(snap, out)
    assert main(["package", "--snapshot", str(snap), "--out", str(out)]) == 2
    assert main(["package", "--snapshot", str(snap), "--out", str(tmp_path / "again")]) == 0
    assert tree(tmp_path / "again") == tree(out)                         # building twice gives the same packages


def test_run_is_what_a_tool_runner_calls(packages, tmp_path):
    out, _, _ = packages
    got = run("match_tags", {"filters": {"topics": ["Jailbreaks"]}}, out / "skill/data", tmp_path / "work",
              cache_root=tmp_path / "cache")
    assert (got["set"], got["total"]) == ("s1", 2)


def test_skill_runs_in_a_clean_directory_without_atlas_query_installed(packages, tmp_path):
    out, listing, _ = packages
    clean = tmp_path / "clean"
    clean.mkdir()
    # -S: no site-packages, so the editable install of atlas-query is not importable; numpy comes from PYTHONPATH.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           "PYTHONPATH": str(Path(numpy.__file__).parents[1])}
    py = [sys.executable, "-S"]
    probe = subprocess.run([*py, "-c", "import numpy, atlas_query"], env=env, cwd=clean, capture_output=True, text=True)
    assert probe.returncode != 0 and "No module named 'atlas_query'" in probe.stderr

    def atlas(*args):
        r = subprocess.run([*py, str(out / "skill/scripts/atlas"), *args], env=env, cwd=clean,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    got = atlas("match_keyword", '{"query": "Title", "filters": {"topics": ["Prompt injection"]}}')
    assert (got["snapshot"], got["set"], got["total"]) == ("R002", "s1", 2)
    got = atlas("expand_citations", '{"source": "s1"}')
    assert (got["set"], got["total"]) == ("s2", 4)
    got = atlas("list", '{"set_name": "s2", "sort": "id", "limit": 3}')
    assert (got["shown"], got["remaining"]) == (3, 1) and got["rows"][0].startswith("A\t2025-03-04\t")
    got = atlas("ledger")
    assert [s["op"] for s in got["steps"]] == ["match_keyword", "expand_citations", "list"]

    got = atlas("info")                                                    # the two read-only commands
    assert (got["release"], got["cutoff"], got["counts"]["works"]) == ("R002", "2026-01-31", 4)
    assert got["teams"]["total"] == 0 and "scope" in got and got["known_limits"]
    got = atlas("threads")
    assert got["total"] == 3 and [t["id"] for t in got["threads"]] == ["00-00", "00-01", "01-01"]
    assert "examples" not in got["threads"][1]
    got = atlas("threads", '{"topic": "Jailbreaks"}')
    assert got["total"] == 1 and got["threads"][0]["examples"] == [] and got["threads"][0]["label"] == "roleplay"
    assert [s["op"] for s in atlas("ledger")["steps"]][-3:] == ["info", "threads", "threads"]

    assert sorted(p.name for p in (clean / "atlas-work").iterdir()) == ["ledger.jsonl", "sets", "workspace.json"]
    assert (tmp_path / "home/.cache/atlas-skill").is_dir()               # the database is built outside the package
    assert tree(out / "skill") == listing["skill"]                       # and the package is left unchanged
    bad = subprocess.run([*py, str(out / "skill/scripts/atlas"), "match_similar", '{"k": 2, "text": "x"}'],
                         env=env, cwd=clean, capture_output=True, text=True)
    assert bad.returncode == 2 and "matching by text is not available" in bad.stderr
