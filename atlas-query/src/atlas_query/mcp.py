"""A local MCP server over stdio: the Atlas commands as tools, for clients that cannot run the skill's script.

    atlas-query mcp --data <data dir> [--work <dir>]
    python3 <skill package>/scripts/atlas-mcp [--work <dir>]      (the copy bundled in the skill package)

Tools: every command of commands.COMMANDS, with the same names, arguments and descriptions as the skill's
command table (what only the server says is kept next to each command there), plus two: `how_to_use`
(SKILL.md without its command table, then what differs here) and `playbook` (one playbook page). The
documents are those of the skill package the data directory belongs to, or else the templates of this
repository rendered for the data.

Protocol: the MCP specification 2025-11-25 and the three revisions before it, tools only: newline-delimited
JSON-RPC 2.0 on stdin and stdout, the initialize handshake. Clients that first try the stateless revision
(2026-07-28, `server/discover`) get "method not found" and fall back to initialize. Standard library only.

Length: no reply is meant to pass RESULT_CHARS characters (MCP.md says why this value). `list` pages under
it, `search` adds the first lines of its list, `get` and `model_quotes` return the works that fit and name
the others, and any other reply that would be longer has its longest list cut and says so.

State: one workspace per server process: a temporary directory removed when the process ends, or a new
subdirectory of --work, which is kept.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .commands import COMMANDS, FILTERS_HELP, PLAYBOOK, call, input_schema, open_workspace
from .core import MAX_GET, QueryError, SnapshotError
from .datafiles import DataError, check_data
from .workspace import Workspace

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")    # newest first
RESULT_CHARS = 20_000     # the longest text of one tool result; see MCP.md for the clients' own limits
LIST_ROOM = 3_000         # characters of a list reply left for everything but its rows
FETCH_ROOM = 3_000        # the same for get and model_quotes
SEARCH_HEAD = 20          # lines of the candidate list shown with a search result
ANNOTATIONS = {"readOnlyHint": True, "openWorldHint": False}

GUIDE = {"name": "how_to_use",
         "does": "Read this first, before searching: the three choices to settle with the user (how many candidates "
                 "to screen, whether to add the web, what to deliver), what each costs, and the default; then what "
                 "the library is and its known problems, how to work with these tools, how to write queries, and "
                 "which playbook page fits which kind of question."}
PAGES = {"name": "playbook",
         "does": "One playbook page: how to proceed for one kind of question. `page`: "
                 + "; ".join(f"\"{p['page']}\" ({p['asks']})" for p in PLAYBOOK) + "."}

NOTE = """## Differences in this server

The guide above was written for the skill, which runs a script and can read files. Here there are only these tools, and the following differs:

- **No files.** You cannot read `data/` or `reference/fields.md`; the tools give what they hold. `list` has no `to_file`: it returns one page at a time, each under {result_chars:,} characters, and says how many lines remain. To read a whole list, call `list` again with `next_cursor` until it is null.
- **`search`** also shows the first {head} lines of its list.
- **`get` and `model_quotes`** return as many works as fit in one reply; the others are named in `not_fetched`: ask for them again.
- **Any other reply** that would be longer than that is cut: `cut` says which part and how much is left out, and the notes say how to ask for less.
- **Sets and the ledger** are kept by the server, not in `./atlas-work/`. {lifetime} A client can keep one server for several conversations: set names then continue from one to the next.
- **Playbook pages** are read with the `playbook` tool: `page` is the file name without `.md`, e.g. "numeric".
"""

INSTRUCTIONS = ("{description}\n\nBefore the first search, call `how_to_use`: it sets out the three choices to settle "
                "with the user (how many candidates to screen, whether to add the web, what to deliver), what each "
                "costs and the default, and how to work with these tools. Then read the `playbook` page for the "
                "kind of question.")

CUT_HINTS = {
    "threads": "Pass `topic` (one of the topics in `info`) for the threads of one topic.",
    "overview": "Group by one dimension at a time, use a coarser `time_bin`, or narrow with `filters`.",
    "ledger": "The latest steps are shown; the earliest are left out.",
}
CUT_FROM_END = {"ledger"}   # replies whose list is cut at its start, keeping the latest entries


class ServerError(RuntimeError):
    """The server cannot start: its documents are missing."""


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def dumps(obj) -> str:
    """The text of a reply as it is sent: JSON on one line (the length limit counts its characters)."""
    return json.dumps(obj, ensure_ascii=False)


# ---- documents -----------------------------------------------------------------------------------

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


class Documents:
    """SKILL.md and the playbook pages, as a skill package holds them."""

    def __init__(self, skill_md: str, pages: dict[str, str], source: str):
        m = FRONT_MATTER.match(skill_md)
        description = re.search(r"^description: (.+)$", m.group(1), re.M) if m else None
        if description is None:
            raise ServerError(f"SKILL.md from {source} has no front matter with a description")
        self.description = description.group(1).strip()
        self.body = skill_md[m.end():].lstrip("\n")
        self.pages = pages
        self.source = source

    @classmethod
    def from_package(cls, skill_dir: str | Path) -> "Documents":
        skill_dir = Path(skill_dir)
        return cls((skill_dir / "SKILL.md").read_text(encoding="utf-8"), cls._pages(skill_dir), str(skill_dir))

    @classmethod
    def from_templates(cls, data_dir: str | Path, template_dir: str | Path) -> "Documents":
        """The templates rendered for this data, as the package build renders them."""
        from .packaging import _date_precision_text, render, template_values
        data_dir, template_dir = Path(data_dir), Path(template_dir)
        values = template_values({**check_data(data_dir), "date_precision_text": _date_precision_text(data_dir)})
        pages = {k: render(v, values) for k, v in cls._pages(template_dir).items()}
        return cls(render((template_dir / "SKILL.md").read_text(encoding="utf-8"), values), pages,
                   f"{template_dir} (templates)")

    @staticmethod
    def _pages(root: Path) -> dict[str, str]:
        missing = [p["page"] for p in PLAYBOOK if not (root / "playbook" / f"{p['page']}.md").is_file()]
        if missing:
            raise ServerError(f"{root / 'playbook'} lacks the pages {missing}")
        return {p["page"]: (root / "playbook" / f"{p['page']}.md").read_text(encoding="utf-8") for p in PLAYBOOK}

    @classmethod
    def find(cls, data_dir: str | Path) -> "Documents":
        """The skill package around the data directory, else this repository's templates (a source checkout)."""
        from .packaging import SKILL_SOURCE
        package = Path(data_dir).resolve().parent
        if (package / "SKILL.md").is_file():
            return cls.from_package(package)
        if (SKILL_SOURCE / "SKILL.md").is_file():
            return cls.from_templates(data_dir, SKILL_SOURCE)
        raise ServerError(f"no SKILL.md next to {data_dir}, and no templates at {SKILL_SOURCE}: point --data at the "
                          "data/ directory of the skill package")

    def guide(self, note: str) -> str:
        """SKILL.md without its front matter and its command table (the tools replace it), then note."""
        sections = re.split(r"(?m)^(?=## )", self.body)
        kept = [s for s in sections if not s.startswith("## Commands\n")]
        return "".join(kept).rstrip("\n") + "\n\n" + note


# ---- tools ---------------------------------------------------------------------------------------

def tools(result_chars: int = RESULT_CHARS, head: int = SEARCH_HEAD) -> list[dict]:
    """The tool list: `how_to_use`, every command of the command table, then `playbook`."""
    out = [{"name": GUIDE["name"], "description": GUIDE["does"], "annotations": ANNOTATIONS,
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}}]
    for c in COMMANDS:
        schema = input_schema(c, c.get("mcp_drop", ()))
        description = c["does"]
        if "mcp" in c:
            description += " " + c["mcp"].format(result_chars=result_chars, head=head)
        if "filters" in schema["properties"]:
            description += "\n\n" + FILTERS_HELP
        out.append({"name": c["name"], "description": description, "inputSchema": schema,
                    "annotations": ANNOTATIONS})
    out.append({"name": PAGES["name"], "description": PAGES["does"], "annotations": ANNOTATIONS,
                "inputSchema": {"type": "object", "additionalProperties": False, "required": ["page"],
                                "properties": {"page": {"type": "string", "enum": [p["page"] for p in PLAYBOOK]}}}})
    return out


class AtlasServer:
    """Answers MCP messages for one workspace. One instance per server process."""

    def __init__(self, workspace: Workspace, docs: Documents, result_chars: int = RESULT_CHARS,
                 lifetime: str = "They are kept only while this server runs."):
        self.ws, self.docs, self.limit = workspace, docs, result_chars
        self.tools = tools(result_chars)
        self.schemas = {t["name"]: t["inputSchema"] for t in self.tools}
        self.note = NOTE.format(result_chars=result_chars, head=SEARCH_HEAD, lifetime=lifetime)
        self.instructions = INSTRUCTIONS.format(description=docs.description)

    # ---- one tool call ---------------------------------------------------------------------------

    def call_tool(self, name: str, args: dict) -> tuple[str, bool]:
        """The text of the reply and whether it is an error. Errors are told to the model, as the CLI prints them."""
        try:
            extra = sorted(set(args) - set(self.schemas[name]["properties"]))
            if extra:
                if name == "list" and "to_file" in extra:
                    raise QueryError("to_file is not available here: there are no files. Page through the list "
                                     "with cursor (next_cursor of the previous page) until next_cursor is null")
                raise QueryError(f"{name} does not take {extra}; it takes {list(self.schemas[name]['properties'])}")
            if name == GUIDE["name"]:
                return self.docs.guide(self.note), False
            if name == PAGES["name"]:
                if args.get("page") not in self.docs.pages:
                    raise QueryError(f"page must be one of {list(self.docs.pages)}; got {args.get('page')!r}")
                return self.docs.pages[args["page"]], False
            if name == "list":
                got = call(self.ws, "list", {**args, "max_chars": self.limit - LIST_ROOM})
            elif name == "search":
                got = self._search(args)
            elif name in ("get", "model_quotes"):
                got = self._fetch(name, args)
            else:
                got = self._fit(name, call(self.ws, name, args))
            return dumps(got), False
        except (DataError, QueryError, SnapshotError) as e:
            return f"error: {e}", True
        except Exception as e:   # a bug: tell the model the call failed, and keep serving
            traceback.print_exc(file=sys.stderr)
            return f"error: the server failed on this call ({type(e).__name__}: {e})", True

    def _search(self, args: dict) -> dict:
        """search, then the first lines of its list (recorded in the ledger as listed)."""
        got = call(self.ws, "search", args)
        room = max(1, self.limit - LIST_ROOM - len(dumps(got)))
        head = call(self.ws, "list", {"set_name": got["set"], "brief": True, "limit": SEARCH_HEAD, "max_chars": room})
        got["first_lines"] = {k: head[k] for k in ("columns", "rows", "remaining", "next_cursor")}
        if head["next_cursor"] is None:
            got["next"] = f"These are all {got['total']} lines of {got['set']}; keep the works that matter."
        else:
            got["next"] = (f"list('{got['set']}', brief=true, cursor='{head['next_cursor']}') gives the next page; read "
                           "every page until next_cursor is null, then keep the works that matter.")
        return got

    def _fetch(self, name: str, args: dict) -> dict:
        """get or model_quotes for the first ids whose records fit in one reply; the others are named."""
        ids, rest = args.get("ids"), []
        if isinstance(ids, list) and 1 < len(ids) <= MAX_GET and all(isinstance(i, str) for i in ids):
            snap = self.ws.snap
            one = ((lambda ref: snap.get_works([ref])) if name == "get"
                   else (lambda ref: snap.model_quotes([ref], args.get("model"))))
            try:
                sizes = [len(dumps(one(ref)["items"])) for ref in ids]
            except QueryError:
                sizes = None   # the call below reports the problem
            if sizes:
                used, fit = 0, 0
                for size in sizes:
                    used += size
                    if fit and used > self.limit - FETCH_ROOM:
                        break
                    fit += 1
                ids, rest = ids[:fit], ids[fit:]
        got = call(self.ws, name, {**args, "ids": ids} if rest else args)
        if rest:
            got["not_fetched"] = rest
            got["notes"] = [*got.get("notes", []), f"{len(rest)} of the {len(ids) + len(rest)} ids asked for were not "
                            f"fetched, to keep this reply under {self.limit:,} characters: call {name} again with "
                            "not_fetched."]
        return self._fit(name, got)

    def _fit(self, name: str, result: dict) -> dict:
        """The reply itself when it is short enough; else its longest list cut until it is, and said so."""
        if len(dumps(result)) <= self.limit:
            return result
        lists = [(len(dumps(v)), k) for k, v in result.items() if k != "notes" and isinstance(v, list) and len(v) > 1]
        if not lists:
            return result
        field = max(lists)[1]
        full = result[field]

        def cut(n: int) -> dict:
            part = (full[len(full) - n:] if n else []) if name in CUT_FROM_END else full[:n]
            note = (f"Cut to stay under {self.limit:,} characters, the length limit of one reply: `{field}` shows "
                    f"{n} of its {len(full)} entries. " + CUT_HINTS.get(name, "Ask for less at a time."))
            return {**result, field: part, "cut": {"field": field, "shown": n, "of": len(full)},
                    "notes": [*result.get("notes", []), note]}

        lo, hi = 0, len(full) - 1                # the most entries that fit
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(dumps(cut(mid))) <= self.limit:
                lo = mid
            else:
                hi = mid - 1
        return cut(lo)

    # ---- JSON-RPC --------------------------------------------------------------------------------

    def handle(self, msg) -> dict | list | None:
        """The reply to one message (None for notifications and for responses)."""
        if isinstance(msg, list):   # a batch, allowed by the 2025-03-26 revision
            replies = [r for r in map(self.handle, msg) if r is not None]
            return replies or None
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                return None          # a response: this server sends no requests, so there is nothing to match
            return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
        if "id" not in msg:
            return None              # a notification (initialized, cancelled, ...): nothing to answer
        try:
            result = self.dispatch(msg["method"], msg.get("params"))
        except RpcError as e:
            return _error(msg["id"], e.code, e.message)
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result}

    def dispatch(self, method: str, params) -> dict:
        params = params if isinstance(params, dict) else {}
        if method == "initialize":
            asked = params.get("protocolVersion")
            release = self.ws.snap.release
            return {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "atlas", "title": f"Agent Safety Atlas {release}", "version": release},
                    "instructions": self.instructions}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tools}
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments")
            if name not in self.schemas:
                raise RpcError(-32602, f"Unknown tool: {name}")
            if args is None:
                args = {}
            if not isinstance(args, dict):
                raise RpcError(-32602, "arguments must be a JSON object")
            text, is_error = self.call_tool(name, args)
            return {"content": [{"type": "text", "text": text}], "isError": is_error}
        raise RpcError(-32601, f"Method not found: {method}")

    def serve(self, instream, outstream) -> None:
        """Answer one message per line until instream ends."""
        while True:
            line = instream.readline()
            if not line:
                return
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply = _error(None, -32700, "Parse error")
            else:
                reply = self.handle(msg)
            if reply is not None:
                outstream.write(dumps(reply) + "\n")
                outstream.flush()


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


# ---- the process ---------------------------------------------------------------------------------

def open_server(data_dir: str | Path, work: str | Path | None = None,
                cache_root: str | Path | None = None) -> tuple[AtlasServer, Path, bool]:
    """The server over a data directory, its workspace directory, and whether that is temporary."""
    docs = Documents.find(data_dir)
    if work is None:
        path, temporary = Path(tempfile.mkdtemp(prefix="atlas-mcp-")), True
        lifetime = "They are kept only while this server runs, and removed when it stops."
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path, temporary = Path(work) / f"{stamp}-{os.getpid()}", False
        lifetime = "They are kept while this server runs, and stay on disk after it stops."
    try:
        workspace = open_workspace(data_dir, path, cache_root)
    except BaseException:
        if temporary:
            shutil.rmtree(path, ignore_errors=True)
        raise
    return AtlasServer(workspace, docs, lifetime=lifetime), path, temporary


def _stop(signum, frame):
    raise SystemExit(0)


def serve(data_dir: str | Path, work: str | Path | None = None, cache_root: str | Path | None = None) -> int:
    """Run the server on stdin and stdout until stdin closes (or a signal ends it); returns the exit code."""
    try:
        server, path, temporary = open_server(data_dir, work, cache_root)
    except (DataError, QueryError, SnapshotError, ServerError, OSError) as e:
        print(f"atlas mcp: error: {e}", file=sys.stderr)
        return 2
    print(f"atlas mcp: release {server.ws.snap.release}, data {Path(data_dir).resolve()}, documents {server.docs.source}; "
          f"sets and ledger in {path}" + (" (removed when the server stops)" if temporary else ""), file=sys.stderr)
    # The protocol owns stdout: anything else printed while serving goes to stderr.
    proto_in = open(sys.stdin.fileno(), encoding="utf-8", errors="replace", closefd=False)
    proto_out = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="\n", closefd=False)
    saved_stdout, sys.stdout = sys.stdout, sys.stderr
    stops = [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if s is not None]
    saved_handlers = {s: signal.signal(s, _stop) for s in stops}
    try:
        server.serve(proto_in, proto_out)
    except (KeyboardInterrupt, SystemExit, BrokenPipeError):
        pass
    finally:
        sys.stdout = saved_stdout
        for s, handler in saved_handlers.items():
            signal.signal(s, handler)
        if temporary:
            shutil.rmtree(path, ignore_errors=True)
    return 0


def main(argv: list[str] | None = None, data_dir: str | Path | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atlas-mcp", description="Serve the Agent Safety Atlas data as a local MCP "
                                 "server over stdio (for an MCP client to start, not to type into).")
    if data_dir is None:
        ap.add_argument("--data", required=True, help="the data/ directory of the skill package")
    ap.add_argument("--work", help="keep this server's sets and ledger in a new subdirectory of this directory "
                                   "(default: a temporary directory, removed when the server stops)")
    a = ap.parse_args(argv)
    return serve(data_dir if data_dir is not None else a.data, a.work)
