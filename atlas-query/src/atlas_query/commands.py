"""The command set handed to an agent: one command per public Workspace function, over a data directory.

This is the single description of the commands. The skill's `scripts/atlas` entry point runs
`main`; SKILL.md prints `command_table()`; the MCP server (mcp.py) builds its tools from `COMMANDS`
and `input_schema`, and calls `call`. The playbook index (`PLAYBOOK`) is kept here for the same reason.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .core import DIMENSIONS, DIRECTIONS, TIME_BINS, QueryError, Snapshot, SnapshotError
from .datafiles import DataError, load_data
from .workspace import (COMBINE_OPS, KEYWORD_MODES, LIST_MAX, LIST_SORTS, SEARCH_DEPTH, SEARCH_PHRASINGS_MAX,
                        Workspace)

WORK_DIR = "atlas-work"

FILTERS_HELP = (
    "`filters` is an object with any of: `topics` (list; `topics_mode` \"any\" or \"all\"), `themes`, `threads` "
    "(thread ids), `forms`, `published` (true/false), `has_code` (true/false), `teams` (affiliations: team ids, "
    "or names exactly as recorded), `research_teams` (the lead's name, or the team id), `team_institutions` "
    "(the institution of research teams), `models` (labels or ids of `models.jsonl`, e.g. \"GPT-4o\"), "
    "`model_families` (e.g. \"GPT\", \"Qwen\"), `open_weights` (true/false), `model_roles` (e.g. \"judge\", "
    "\"subject\"), `resource_kinds` (e.g. \"repository\", \"dataset\", \"model\"), `authors` (names; "
    "every word you give must be a word of the recorded name), `date_from`, `date_to` (YYYY, YYYY-MM or "
    "YYYY-MM-DD), `ids`. A list matches a work that has any of its values. The four model filters apply "
    "together to one model of the work, and select only among the works that have a model record. Valid "
    "values are listed in the field reference; a wrong value is answered with the valid or nearby ones.")

# name: a public method of Workspace. args: its JSON arguments (? marks optional ones). does: what it does,
# in both the skill and the MCP server. Optional: skill (said only in the skill's table), mcp (said only by the
# MCP server; {result_chars} and {head} are filled in there), mcp_drop (arguments the MCP server does not offer).
COMMANDS = [
    {"name": "search", "args": '{"phrasings", "size"?, "expand"?, "filters"?, "name"?}',
     "does": "New set: the coarse first pass in one call. `phrasings`: a list of several ways of saying what you "
             "are looking for (questions, descriptions, term lists). Two routes, each fused over the phrasings: "
             "keywords (any word matches, ranked) and meaning (the phrasing as a text, as `match_text`). `size` "
             "\"quick\": the two routes fused, top 100; \"standard\" (default): the top 300 of each route, merged; "
             "\"full\": the top 1000 of each route, merged. `expand` true adds two routes: works similar to the best "
             "keyword hits, and citation neighbours of the best works. Each work records which routes brought "
             "it in. A candidate list to screen, not a count.",
     "mcp": "The reply also shows the first {head} lines of the candidate list, with one sentence of content "
            "each; `list` with `brief` pages through the rest."},
    {"name": "match_keyword", "args": '{"query", "filters"?, "name"?, "mode"?, "k"?}',
     "does": "New set: works whose title, abstract or summary contain the words. `mode` \"any\" (default): a "
             "work matches when it has any of the words (or \"quoted phrases\", `prefix*`); the `k` most relevant "
             "are taken (default 1000). That is a ranking cut at `k`: its size is not a count. `mode` \"all\": "
             "every word must match, `OR` and `NOT` are honoured; the result is the complete set and its size "
             "is a count. Lexical either way: other wordings are missed. Author names are not searched: use "
             "the `authors` filter."},
    {"name": "match_text", "args": '{"text", "k"?, "filters"?, "name"?}',
     "does": "New set: the `k` works (default 300) whose title and abstract are nearest in meaning to `text`: a "
             "question as you would ask it, or a description of what you are looking for. Finds works that use "
             "other words than yours. A ranking cut at `k`, not a count."},
    {"name": "match_similar", "args": '{"k", "seeds", "filters"?, "name"?}',
     "does": "New set: the `k` works nearest in embedding space to the seed works (`seeds`: a set name or a list "
             "of ids). A ranking cut at `k`, not a count. To match a text instead of seed works, use `match_text`."},
    {"name": "match_tags", "args": '{"filters", "name"?}',
     "does": "New set: works selected by filters alone (topics, themes, threads, forms, dates, published, "
             "has_code, teams, research_teams, team_institutions, models, model_families, open_weights, "
             "model_roles, resource_kinds, authors)."},
    {"name": "expand_citations", "args": '{"source", "direction"?, "min_links"?, "name"?}',
     "does": "New set: works linked by citation to the source works (`source`: a set name or a list of ids). "
             "`direction`: \"refs\" (cited by the source), \"cited_by\" (citing the source) or \"both\" (default). "
             "`min_links`: keep works linked to at least this many source works."},
    {"name": "combine", "args": '{"op", "sets", "name"?}',
     "does": "New set from existing sets. `op`: \"union\", \"intersect\" or \"subtract\" (in the first set and in "
             "none of the others). Each work keeps the record of which matching brought it in."},
    {"name": "keep", "args": '{"source", "ids", "note"?, "name"?}',
     "does": "New set with the listed works of `source`: how you record a screening decision. Say in `note` "
             "what the criterion was."},
    {"name": "overview", "args": '{"set_name", "group_by"?, "time_bin"?, "filters"?}',
     "does": "The whole picture of a set without listing it: size, which matching brought works in, breakdown "
             "by year, topic and form. Or a cross count: `group_by` up to two of \"topic\", \"theme\", \"form\", "
             "\"published\", \"has_code\", \"team\", \"resource_kind\", \"research_team\", \"team_institution\", "
             "\"model\", \"model_family\", \"open_weights\", \"model_role\"; `time_bin` \"year\", \"half\", "
             "\"quarter\" or \"month\". Counts are distinct works; by team, research team, institution, model or "
             "family, the 50 values with the most works are listed. Works without a model record (or a research "
             "team) are in `unknown`, not counted as having none. `filters` (with `group_by` or `time_bin`) "
             "counts only the works of the set that pass them; model filters also restrict which models are "
             "counted, e.g. `group_by` [\"model\"] with `filters` {\"model_roles\": [\"judge\"]} counts the judges."},
    {"name": "list", "args": '{"set_name", "sort"?, "limit"?, "cursor"?, "brief"?, "to_file"?}',
     "does": "One page of a set, one line per work (id, date, topics, title), 200 lines by default, 500 at most. "
             "`sort`: \"score\", \"date\", \"citations\" or \"id\". Pass `next_cursor` back as `cursor` for the next "
             "page. `brief` true adds one sentence of content to each line (the first sentence of the abstract that "
             "says what the work does, else its first sentence).",
     "skill": "`to_file` true writes the whole list to a file under the work directory, however long, and prints "
              "its path and first 20 lines: the way to read a list of hundreds or thousands of works.",
     "mcp": "A page also ends early when it would pass {result_chars:,} characters, the length limit of one reply; "
            "`remaining` says how many lines are left. To read a whole list, pass `next_cursor` back until it is "
            "null.",
     "mcp_drop": ["to_file"]},
    {"name": "get", "args": '{"ids"}',
     "does": "Full records of up to 20 works: abstract, summary, authors, venue, citation count, topics, "
             "teams, research teams, the models the authors use with their roles, open resources with their "
             "links.",
     "mcp": "When the records would pass {result_chars:,} characters, the length limit of one reply, the first ones "
            "that fit are returned and the others are named in `not_fetched`: ask for them again."},
    {"name": "model_quotes", "args": '{"ids", "model"?}',
     "does": "The second step for model use: for up to 20 works, the sentence each model record was read from, "
             "with the model, the name as written, the roles, and `verbatim` (whether the sentence was found "
             "word for word in the paper's text). `model`: only the records of one model (a label or id). Use "
             "it to quote or to check a few works after filtering and counting; works without a model record "
             "come back under `no_record`.",
     "mcp": "When the sentences would pass {result_chars:,} characters, the length limit of one reply, the first "
            "works that fit are returned and the others are named in `not_fetched`: ask for them again."},
    {"name": "ledger", "args": "{}",
     "does": "Every step of this run, every set and its size, and how many works were listed and opened."},
    {"name": "info", "args": "{}",
     "does": "The library itself: release, cutoff, scope, sizes (works, citations, threads, teams, resources), "
             "the topics and forms, definitions of the fields, known limits."},
    {"name": "threads", "args": '{"topic"?}',
     "does": "The list of threads (clusters of works inside a topic): id, topic, keywords, sizes. With `topic`, "
             "only that topic's threads, with example titles. Thread ids are what the `threads` filter takes."},
]

# page: file name under playbook/ (without .md), in the order of the method table.
PLAYBOOK = [
    {"page": "numeric", "kind": "Numeric", "asks": "How many, what share, how a number changed"},
    {"page": "list", "kind": "List", "asks": "All the works that do X; a complete list with reasons"},
    {"page": "status-direction", "kind": "Status: a direction", "asks": "Where a research direction stands"},
    {"page": "status-recent", "kind": "Status: recent progress", "asks": "What happened in a time window"},
    {"page": "gap-technique", "kind": "Gap: a technical point", "asks": "Has anyone done this specific thing"},
    {"page": "gap-area", "kind": "Gap: an area or direction", "asks": "Where the field has little work"},
    {"page": "insight", "kind": "Insight", "asks": "What follows from putting related works side by side"},
    {"page": "judgement", "kind": "Judgement", "asks": "An assessment or forecast, with its grounds"},
    {"page": "teams", "kind": "About teams and institutions",
     "asks": "Who works on something; what a team, a lead or an institution has done"},
    {"page": "models", "kind": "About model use",
     "asks": "Which models the papers use and what for; shares by model, family or open weights"},
    {"page": "resources", "kind": "About open resources",
     "asks": "Whether code, datasets or models exist; which works release them, and what share"},
]


_STR = {"type": "string"}
_STRS = {"type": "array", "items": _STR}
_SET_OR_IDS = {"anyOf": [_STR, {**_STRS, "minItems": 1}]}
# The JSON type of every argument named in COMMANDS: an argument name means the same in every command.
ARGS = {
    "phrasings": {**_STRS, "minItems": 1, "maxItems": SEARCH_PHRASINGS_MAX},
    "size": {"type": "string", "enum": list(SEARCH_DEPTH)},
    "expand": {"type": "boolean"},
    "filters": {"type": "object"},
    "name": _STR,
    "query": _STR,
    "mode": {"type": "string", "enum": list(KEYWORD_MODES)},
    "k": {"type": "integer", "minimum": 1},
    "text": _STR,
    "seeds": _SET_OR_IDS,
    "source": _SET_OR_IDS,
    "direction": {"type": "string", "enum": list(DIRECTIONS)},
    "min_links": {"type": "integer", "minimum": 1},
    "op": {"type": "string", "enum": list(COMBINE_OPS)},
    "sets": {**_STRS, "minItems": 2},
    "ids": {**_STRS, "minItems": 1},
    "note": _STR,
    "set_name": _STR,
    "group_by": {"type": "array", "items": {"type": "string", "enum": list(DIMENSIONS)}, "minItems": 1,
                 "maxItems": 2},
    "time_bin": {"type": "string", "enum": list(TIME_BINS)},
    "sort": {"type": "string", "enum": list(LIST_SORTS)},
    "limit": {"type": "integer", "minimum": 1, "maximum": LIST_MAX},
    "cursor": _STR,
    "brief": {"type": "boolean"},
    "to_file": {"type": "boolean"},
    "model": _STR,
    "topic": _STR,
}
_ARG = re.compile(r'"(\w+)"(\?)?')


def command_args(command: dict) -> list[tuple[str, bool]]:
    """The arguments of a command as (name, optional), in the order of its `args`."""
    return [(name, bool(optional)) for name, optional in _ARG.findall(command["args"])]


def input_schema(command: dict, drop: tuple[str, ...] | list[str] = ()) -> dict:
    """JSON schema of a command's arguments, without the ones in drop."""
    args = [(a, optional) for a, optional in command_args(command) if a not in drop]
    schema = {"type": "object", "properties": {a: ARGS[a] for a, _ in args}, "additionalProperties": False}
    required = [a for a, optional in args if not optional]
    if required:
        schema["required"] = required
    return schema


def command_table() -> str:
    """The command table as Markdown, followed by the description of filters."""
    rows = ["| Command | Arguments (one JSON object) | What it does |", "|---|---|---|"]
    rows += [f"| `{c['name']}` | `{c['args']}` | {c['does']}{' ' + c['skill'] if 'skill' in c else ''} |"
             for c in COMMANDS]
    return "\n".join(rows) + "\n\n" + FILTERS_HELP


def playbook_table() -> str:
    rows = ["| Kind of question | It asks | Read |", "|---|---|---|"]
    rows += [f"| {p['kind']} | {p['asks']} | `playbook/{p['page']}.md` |" for p in PLAYBOOK]
    return "\n".join(rows)


def _check(command: str, args) -> None:
    if command not in {c["name"] for c in COMMANDS}:
        raise QueryError(f"unknown command {command!r}; commands: {', '.join(c['name'] for c in COMMANDS)}")
    if not isinstance(args, dict):
        raise QueryError("arguments must be one JSON object, e.g. '{\"query\": \"GUI monitor\"}'")


def call(workspace: Workspace, command: str, args: dict) -> dict:
    """Run one command on an open workspace (what run does after opening it; the MCP server keeps one open)."""
    _check(command, args)
    try:
        return getattr(workspace, command)(**args)
    except TypeError as e:   # wrong or missing argument names
        raise QueryError(f"{command}: {e}")


def open_workspace(data_dir: str | Path, work_dir: str | Path = WORK_DIR,
                   cache_root: str | Path | None = None) -> Workspace:
    """The workspace over a data directory: the data checked against its manifest, the database rebuilt once."""
    return Workspace(Snapshot(load_data(data_dir, cache_root), text_dir=data_dir), work_dir)


def run(command: str, args: dict, data_dir: str | Path, work_dir: str | Path = WORK_DIR,
        cache_root: str | Path | None = None) -> dict:
    """Run one command against the data directory; state (sets, ledger) is kept in work_dir."""
    _check(command, args)
    return call(open_workspace(data_dir, work_dir, cache_root), command, args)


def main(argv: list[str] | None = None, data_dir: str | Path | None = None) -> int:
    lines = [f"  {c['name']:<17}{c['args']}" for c in COMMANDS]
    ap = argparse.ArgumentParser(
        prog="atlas", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Query the Agent Safety Atlas data in this package. Output is JSON.",
        epilog="commands and their JSON arguments (? = optional):\n" + "\n".join(lines)
               + "\n\nexample: atlas match_keyword '{\"query\": \"GUI monitor*\"}'")
    ap.add_argument("command", choices=[c["name"] for c in COMMANDS], metavar="command")
    ap.add_argument("args", nargs="?", default="{}", help="arguments as one JSON object")
    ap.add_argument("--dir", default=WORK_DIR,
                    help=f"where this run's sets and ledger are kept (default: ./{WORK_DIR})")
    if data_dir is None:
        ap.add_argument("--data", required=True, help="directory of the data files")
    a = ap.parse_args(argv)
    try:
        try:
            args = json.loads(a.args)
        except ValueError:
            args = None
        result = run(a.command, args, data_dir if data_dir is not None else a.data, a.dir)
        print(json.dumps(result, ensure_ascii=False, indent=1))
    except (DataError, QueryError, SnapshotError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0
