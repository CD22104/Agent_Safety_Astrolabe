# The Agent Safety Atlas as a local MCP server

The Atlas skill's commands, served to an MCP client by a process on your own computer. Nothing is
hosted and nothing goes over the network: the server reads the data files of one release and answers
from them. It speaks MCP over standard input and output (stdio), so the client starts it.

## What you need

- **The skill package of a release** (the `skill/` directory, for example of `R078`, from the release
  assets of this repository), with the text model fetched into `skill/data/` (see the README): about
  190 MB, almost all of it `skill/data/` (the text model alone is 133 MB). Put it on a local disk,
  anywhere. The server serves `skill/data/` and reads `SKILL.md` and `playbook/` next to it.
- **On first start** the server checks the data files against their manifest and builds a database from
  them in `~/.cache/atlas-skill/` (85 MB for R078; `ATLAS_CACHE_DIR` puts it elsewhere). That takes a few
  seconds once; later starts take one to three seconds.
- **Python 3.10 or later with numpy.** No other package: the protocol is implemented with the standard
  library. If your `python3` has no numpy, [uv](https://docs.astral.sh/uv/) can supply it (below).

## The command that starts the server

Use absolute paths: the client starts the command itself, often without your shell's `PATH`. Each of
these was run as the server of Claude Code 2.1.340 (see "What was tried" at the end).

| You have | Command |
|---|---|
| The skill package and `uv` | `/abs/path/to/uv run --no-project --with numpy python /abs/path/to/skill/scripts/atlas-mcp` |
| The skill package and a Python that has numpy | `/abs/path/to/python /abs/path/to/skill/scripts/atlas-mcp` |
| A checkout of this repository and `uv` | `/abs/path/to/uv run --directory /abs/path/to/atlas-query atlas-query mcp --data /abs/path/to/skill/data` |

`--work <dir>` (on any of them) keeps the server's sets and ledger in a new subdirectory of `<dir>`
after it stops; by default they live in a temporary directory that is removed when the server stops.

The server is not for typing into: run by hand, it waits for JSON-RPC messages on its input. It writes
one line to standard error when it starts (release, data directory, where the sets are kept), and its
errors there too.

## Claude Code

Add it once for all your projects (`--scope user`; the default scope, `local`, is the current project
only):

```bash
claude mcp add --scope user atlas -- /abs/path/to/uv run --no-project --with numpy python /abs/path/to/skill/scripts/atlas-mcp
```

Everything after `--` is the start command from the table. Or put the server in a JSON file and pass it
to one session:

```json
{"mcpServers": {"atlas": {"command": "/abs/path/to/uv",
                          "args": ["run", "--no-project", "--with", "numpy", "python",
                                   "/abs/path/to/skill/scripts/atlas-mcp"]}}}
```

```bash
claude --mcp-config atlas.json
```

The tools appear as `mcp__atlas__search`, `mcp__atlas__list`, and so on. With `claude -p`, allow the
ones the task needs, e.g. `--allowedTools mcp__atlas__search mcp__atlas__list mcp__atlas__get`.

## Claude Desktop

Not tried yet. Claude Desktop reads the same `mcpServers` block from its `claude_desktop_config.json`
(on macOS in `~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`, according to
the MCP documentation). This section will give a tried configuration once one has been run there.

## The tools

17 tools: `how_to_use`, the 15 commands of the skill's command table (same names, arguments and
descriptions, from `src/atlas_query/commands.py`), and `playbook`.

- **`how_to_use` first.** It returns `SKILL.md` without its command table: the three choices to settle with
  the user (how many candidates to screen, whether to add the web, what to deliver), what the library is
  and its known problems, how to work, how to write queries; then a section on what differs here. The
  server's instructions to the client say to call it before the first search.
- **`playbook`** returns one playbook page (`page`: `numeric`, `list`, `teams`, `models`, ...).
- **`model_quotes`** needs `data/model_quotes.jsonl`. A package shipped without that file still works;
  `model_quotes` then answers with an error that says the sentences were left out, and every other tool
  works as before.

## Long replies

No reply passes **20,000 characters**. Clients limit what a tool may return, and the agent cannot read
files instead:

| Client | Its limit on one tool result |
|---|---|
| Claude Code | Warns above 10,000 tokens; the default maximum is 25,000 tokens (`MAX_MCP_OUTPUT_TOKENS`); a text result longer than 50,000 characters is saved to a file and replaced by its path |
| Claude Desktop, claude.ai | A result longer than about 150,000 characters is written to the sandbox's files instead of the conversation |
| Cursor | No published limit for MCP results; forum reports put its cut-off for command output at about 20,000 characters |

(From the clients' documentation and, for Cursor, its forum, as of December 2026.) Under that limit:

- **`list`** pages: a page holds `limit` lines (200 by default, 500 at most), fewer when it would pass the
  limit, and says how many lines remain. With `brief` (one sentence per work) a page holds about 48 lines,
  without it about 85; a `standard` search list of about 500 works takes about 11 pages, a `full` one of
  about 1,500 works about 32. Pass `next_cursor` back as `cursor` until it is null. `to_file` does not
  exist here.
- **`search`** also returns the first 20 lines of its list.
- **`get`** and **`model_quotes`** return the first works that fit (about 4 full records per reply) and
  name the others in `not_fetched`.
- **Any other reply** that would be longer (the whole thread list, a large cross count, a long ledger) has
  its longest list cut; `cut` says which and how much, and a note says how to ask for less.

## Sets and the ledger

One workspace per server process: the sets a session makes, and the ledger of its steps, belong to that
process and no other. Claude Code starts one server per session. A client that keeps one server running
for several conversations shares the set names between them (`s1`, `s2`, ... continue).

## Protocol

MCP revision 2025-11-25 (and 2025-06-18, 2025-03-26, 2024-11-05), tools only, newline-delimited JSON-RPC
over stdio with the `initialize` handshake. The stateless revision 2026-07-28 (`server/discover`) is not
implemented; Claude Code 2.1.340 tries it first and falls back to `initialize`.

## What was tried

On Linux (Ubuntu, Python 3.10), with the R078 skill package as it was before the cuts of the public
release (the server code is the same) and Claude Code 2.1.340:

- each start command in the table, as the only MCP server of `claude -p` (`--mcp-config`,
  `--strict-mcp-config`): `search` → `list` → `get` with the first and the third command, `info` with the
  second;
- `claude mcp add --scope user` as above: it stores the same `command` and `args`;
- the tests in `tests/test_mcp.py`: every tool, the paging of real R078 lists under the limit, two servers
  side by side, a package without `model_quotes.jsonl`, the start without atlas-query installed.

With the public R078 skill package, on Linux, from the release assets only: the first start command,
driven by a minimal stdio JSON-RPC client (`initialize`, `tools/list`, then `search` → `list` → `get`);
`expand_citations` answers with an empty set and a note that this release has no citation data, and
`model_quotes` says that its file was left out. Claude Code 2.1.340 was then run with the same public
package, once with the MCP server and once with the skill, on one question with size `quick`; both runs
finished.

With the R078.1 skill package (R078 with citation links from OpenAlex), the same client and steps:
`expand_citations` returns the works linked by citation, and `search` with `expand` takes the citations
route as well.
