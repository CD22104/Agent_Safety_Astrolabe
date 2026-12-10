# atlas-query

Read-only query core over release-pinned Agent Safety Atlas data, for LLM agents.
No network access and no model calls at query time; every answer carries its release,
denominator, unknowns and caveats.

It reads the data files of a release (the `data/` directory of the release assets; see the README at
the top of this repository), checks them against their manifest and rebuilds a local SQLite snapshot
from them on first use, in `$ATLAS_CACHE_DIR` (default `~/.cache/atlas-skill`).

```bash
uv sync
# the agent-facing commands over a data directory (the same commands as the skill and the MCP server)
uv run python -c 'import sys; from atlas_query.commands import main; sys.exit(main())' \
  search '{"phrasings": ["monitoring GUI agents at runtime"]}' --data <data dir>
# a local MCP server over stdio (see MCP.md)
uv run atlas-query mcp --data <data dir>
# tests: unit tests on small synthetic data; integration tests on the public data when ATLAS_DATA_DIR
# points at the data/ directory of the release (with the text model fetched); otherwise they are skipped
ATLAS_DATA_DIR=<data dir> uv run pytest -q
```

A snapshot (format 2) is a directory:

| file | content |
|---|---|
| `atlas.sqlite` | works, topics, citations between works (`citations(src, dst)`: src cites dst), threads |
| `vectors.npy` | one L2-normalised embedding per work; row order is `works.id` ascending |
| `outside.jsonl` | records pending review or out of scope: not works, in no table and no count |
| `manifest.json` | release, cutoff, hashes of every input file and of the files above |

Building a snapshot from scratch (`atlas-query build`, `facts`, `textindex`, `export`, `package`) needs
the Atlas platform's own data files, which are not part of this repository; the public release ships
the data files instead. `build --citations <file>` takes the citation links and counts from a citations
file instead of the platform's own (Semantic Scholar) data: one JSON object
`{"source", "fetched": "YYYY-MM-DD", "license", "licenseUrl", "edges": [[citing id, cited id], ...],
"citedByCount": {id: count}}` with Atlas work ids. Links with an end outside the snapshot are dropped and
counted (`citations_file` in the snapshot manifest); the source, fetch date and licence go into the
snapshot and into `MANIFEST.json` of the data files (`citations_source`, `citations_observed`,
`citations_licence`). Release R078.1 was built this way from OpenAlex.

## Three ways to match, named candidate sets, a ledger

`Snapshot` (core.py) is read-only and stateless. `Workspace` (workspace.py) keeps the state of
one run in a directory: `sets/<name>.json` (ids, and for each work which matching brought it in)
and `ledger.jsonl` (one appended line per step, including which works were shown). Sets are
never changed; every step makes a new one, named `s1`, `s2`, ... unless `name` is given.

```bash
W="uv run atlas-query ws --snapshot <snapshot dir> --text <data dir> --dir <run dir>"
$W match_keyword    '{"query": "GUI monitor*", "mode": "all"}'     # -> s1: every word must match; a count
$W expand_citations '{"source": "s1"}'                             # -> s2: cited by s1, or citing s1
$W match_similar    '{"k": 200, "seeds": ["<id>", "<id>"]}'        # -> s3: a ranking cut at k, not a count
$W combine          '{"op": "union", "sets": ["s1", "s2", "s3"]}'  # -> s4
$W overview '{"set_name": "s4"}'                                   # the whole picture first
$W list     '{"set_name": "s4"}'                                   # then titles, 200 lines a page
$W keep     '{"source": "s4", "ids": ["<id>", "..."], "note": "after reading titles"}'   # -> s5
$W ledger                                                          # every step, and how much was read
```

Also: `match_tags` (filters only: topics, themes, threads, forms, dates), `get` (full records),
`combine` with `intersect` or `subtract`. Stateless counterparts on `Snapshot`: `similar_to_works`,
`similar_to_text`, `citation_neighbors`, `list_threads`, and a `threads` filter on every query.

Version 2 of the matching (AND-ing words loses the most works):

- `match_keyword` has two modes. `"any"` (default): a work matches when it has any of the words, and
  the `k` most relevant are taken (`Snapshot.keyword_ranked`); a ranking, not a count. `"all"`: the
  first version's meaning, a complete set whose size is a count.
- `match_text` (`Snapshot.similar_to_text`) ranks works by the meaning of a question or description.
  It uses a small text model (BAAI/bge-small-en-v1.5) run in plain numpy (`textenc.py`) and one text
  vector per work, kept in four files next to the data (`text_vectors.npy`, `text_model.safetensors`,
  `text_vocab.txt`, `text_config.json`). `atlas-query textindex --snapshot S --model M --out T` makes
  them (CPU, a few minutes with `--workers`); `Snapshot(path, text_dir=T)` or `ws --text T` uses them.
  Without the files these calls fail with a clear error and everything else works.
- `search` takes several phrasings and runs both routes, each fused over the phrasings by reciprocal
  rank: `quick` fuses the two routes and keeps the top 100; `standard` merges the top 300 of each;
  `full` the top 1000 of each. `expand` adds works similar to the best keyword hits and the citation
  neighbours of the best works. Every work of the set records the routes that brought it in.
- `list` takes `brief` (one sentence of content per line) and `to_file` (the whole list in a file
  under the workspace, any length).

Snapshots are opened with SQLite `immutable=1`, and the build writes the database locally before
copying it: SQLite file locks hang on NFS mounts.

## Data files and the two packages handed to agents

```bash
uv run atlas-query export  --snapshot <snapshot dir> --out <data dir>           # text data files only
uv run atlas-query package --snapshot <snapshot dir> --out <packages dir>       # skill/ and raw/, same data/
# with --text <text index>, export and package also carry the text model (data format 3, about 145 MB more)
```

`export` (datafiles.py) writes `works.jsonl` (basic fields only), `abstracts.jsonl`, `citations.csv`,
`threads.json`, `vectors.npy` with `vector_ids.json`, `outside.jsonl` and `MANIFEST.json` (release,
cutoff, vocabulary, sha256 of every file). The same snapshot always gives byte-identical files.
The text files are the reference: `load_data` checks them against the manifest and rebuilds a
snapshot from them on first use, in a local cache (`$ATLAS_CACHE_DIR`, default `~/.cache/atlas-skill`).
Fields of a full snapshot that the data files do not carry (`datafiles.ABSENT_FIELDS`: code links,
authors, identifiers, screening records) are refused by queries on a rebuilt snapshot and left out
of its results, never reported blank.

`package` (packaging.py) builds the skill from the templates in `../atlas-skill/` plus a copy of
this package under `scripts/atlas_query/`, and a raw package with only `data/` and a README.
`commands.py` is the one description of the agent-facing commands (one per `Workspace` function):
the skill's `scripts/atlas`, the command table in `SKILL.md` and a tool-calling runner
(`commands.COMMANDS`, `commands.run`) all use it.

## A local MCP server

`atlas-query mcp --data <skill package>/data` (mcp.py), or `scripts/atlas-mcp` inside the skill
package, serves the same commands as MCP tools over stdio, plus `how_to_use` (SKILL.md without its
command table) and `playbook`. Standard library only; replies stay under 20,000 characters (`list`
pages, `get` names what did not fit); one workspace per server process. Client settings:
[MCP.md](MCP.md).

Population and field definitions mirror the Atlas website's own builders; with the full snapshot, the
tests check the counts against the website's data for the same release.
