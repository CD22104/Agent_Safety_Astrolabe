"""Command line: build a snapshot, export its data files, call one query, or run one workspace step. Output is JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .build import BuildError, build
from .core import QueryError, Snapshot, SnapshotError
from .datafiles import DataError, export_data
from .facts import FactsError, build_facts
from .packaging import PackageError, build_packages
from .textenc import build_text_index
from .workspace import Workspace

QUERY_TOOLS = ["dataset_info", "list_facets", "count_works", "search_works", "get_works", "model_quotes",
               "keyword_ranked", "similar_to_works", "similar_to_text", "citation_neighbors", "list_threads"]
WORKSPACE_TOOLS = ["search", "match_keyword", "match_text", "match_similar", "match_tags", "expand_citations", "combine", "keep",
                   "overview", "list", "get", "model_quotes", "ledger", "info", "threads"]
FACTS_HELP = "fact files of the snapshot (made by facts): research teams and model use"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atlas-query")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build a snapshot from a platform checkout")
    b.add_argument("--source", required=True, help="platform checkout (contains dist/data)")
    b.add_argument("--out", required=True, help="output directory for the snapshot")
    b.add_argument("--expect-release", help="fail unless the inputs are this release, e.g. R078")
    b.add_argument("--citations", help="citations file (JSON: source, fetched, license, licenseUrl, edges, "
                                       "citedByCount) to take the citation links and counts from, instead of "
                                       "the star map's Semantic Scholar data")

    e = sub.add_parser("export", help="write the text data files of a snapshot (works.jsonl, citations.csv, ...)")
    e.add_argument("--snapshot", required=True)
    e.add_argument("--out", required=True, help="output directory for the data files")
    e.add_argument("--text", help="text index of the snapshot (made by textindex), to include matching by text")
    e.add_argument("--facts", help=FACTS_HELP)

    f = sub.add_parser("facts", help="write the fact files of a snapshot (research teams, model use) from the "
                                     "site's files at the snapshot's source commit")
    f.add_argument("--source", required=True,
                   help="directory with the platform repository's files exported at the snapshot's source commit "
                        "(git archive <commit> dist/data/research-teams.json dist/data/research-teams-index.json "
                        "living/data-extra/model-use-papers.json living/data-extra/model-use.json | tar -x -C <dir>)")
    f.add_argument("--snapshot", required=True)
    f.add_argument("--out", required=True, help="output directory for the fact files and facts.json")

    t = sub.add_parser("textindex", help="encode every work of a snapshot with a small text model (CPU, numpy)")
    t.add_argument("--snapshot", required=True)
    t.add_argument("--model", required=True, help="directory with config.json, vocab.txt, model.safetensors")
    t.add_argument("--out", required=True, help="output directory for the text files and text_model.json")
    t.add_argument("--workers", type=int, default=1, help="processes to encode with; with more than one, each computes with a single thread")

    p = sub.add_parser("package", help="build the skill package and the raw-files package for a snapshot")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--out", required=True, help="output directory; gets skill/, raw/ and PACKAGES.json")
    p.add_argument("--skill-source", help="directory of the skill templates (default: atlas-skill/ in this repository)")
    p.add_argument("--text", help="text index of the snapshot (made by textindex), to include matching by text")
    p.add_argument("--facts", help=FACTS_HELP)

    q = sub.add_parser("query", help="run one stateless query against a snapshot")
    q.add_argument("--snapshot", required=True)
    q.add_argument("--text", help="text index of the snapshot (made by textindex), for similar_to_text")
    q.add_argument("--facts", help=FACTS_HELP)
    q.add_argument("tool", choices=QUERY_TOOLS)
    q.add_argument("args", nargs="?", default="{}", help="tool arguments as a JSON object")

    w = sub.add_parser("ws", help="run one step in a workspace: candidate sets and a ledger kept in --dir")
    w.add_argument("--snapshot", required=True)
    w.add_argument("--dir", required=True, help="workspace directory of this run (created if missing)")
    w.add_argument("--text", help="text index of the snapshot (made by textindex), for match_text and search")
    w.add_argument("--facts", help=FACTS_HELP)
    w.add_argument("tool", choices=WORKSPACE_TOOLS)
    w.add_argument("args", nargs="?", default="{}", help="tool arguments as a JSON object")

    s = sub.add_parser("mcp", help="serve the data as a local MCP server over stdio (an MCP client starts it)")
    s.add_argument("--data", required=True, help="the data/ directory of the skill package")
    s.add_argument("--work", help="keep this server's sets and ledger in a new subdirectory of this directory "
                                  "(default: a temporary directory, removed when the server stops)")

    a = ap.parse_args(argv)
    if a.cmd == "mcp":
        from .mcp import serve
        return serve(a.data, a.work)
    try:
        if a.cmd == "build":
            m = build(a.source, a.out, a.expect_release, Path(a.citations) if a.citations else None)
            keys = ("release", "cutoff", "content_hash", "counts", "files")
            if "citations_file" in m:   # built from a citations file: say what it was and what was kept
                keys += ("citations_source", "citations_observed", "citations_licence", "citations_file")
            print(json.dumps({k: m[k] for k in keys}, indent=1))
            return 0
        if a.cmd == "textindex":
            print(json.dumps(build_text_index(a.snapshot, a.model, a.out, workers=a.workers), indent=1))
            return 0
        if a.cmd == "facts":
            print(json.dumps(build_facts(a.source, a.snapshot, a.out), ensure_ascii=False, indent=1))
            return 0
        if a.cmd == "export":
            m = export_data(a.snapshot, a.out, a.text, a.facts)
            print(json.dumps({k: m[k] for k in ("release", "cutoff", "works", "files")}, indent=1))
            return 0
        if a.cmd == "package":
            listing = build_packages(a.snapshot, a.out, a.skill_source, a.text, a.facts)
            print(json.dumps({**listing, "skill": len(listing["skill"]), "raw": len(listing["raw"])}, indent=1))
            return 0
        try:
            args = json.loads(a.args)
            assert isinstance(args, dict)
        except (ValueError, AssertionError):
            raise QueryError("arguments must be one JSON object, e.g. '{\"query\": \"GUI monitor\"}'")
        snap = Snapshot(a.snapshot, text_dir=a.text, facts_dir=a.facts)
        target = snap if a.cmd == "query" else Workspace(snap, a.dir)
        try:
            result = getattr(target, a.tool)(**args)
        except TypeError as e:   # wrong or missing argument names
            raise QueryError(f"{a.tool}: {e}")
        print(json.dumps(result, ensure_ascii=False, indent=1))
    except (BuildError, DataError, FactsError, PackageError, QueryError, SnapshotError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
