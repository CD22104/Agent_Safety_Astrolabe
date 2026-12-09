# atlas-skill

Sources of the Atlas skill handed to agents. This directory is not the skill itself: the skill
package of a release (in the release assets of this repository) is built from these templates, with
the `{{...}}` placeholders filled from the release's data manifest, a copy of the query core under
`scripts/atlas_query/` and the data files under `data/`.

A release has two packages with byte-identical `data/`:

- `skill/`: `SKILL.md`, `playbook/` (11 pages), `reference/fields.md`, `scripts/atlas`, `scripts/atlas-mcp`, `scripts/atlas_query/`, `data/`
- `raw/`: `README.md` (from `README.raw.md`: scope, cutoff, what the public release leaves out, a reminder, then `reference/fields.md`) and `data/`

The command table in `SKILL.md` and the playbook index come from `atlas_query/commands.py`.
`scripts/atlas-mcp` serves the same commands as a local MCP server over stdio (`atlas_query/mcp.py`;
client settings in `../atlas-query/MCP.md`).
The playbook pages describe how to proceed for each kind of question; they are not fixed command
sequences.

`SKILL.md`, the playbook and `reference/fields.md` are written for the model and are in English only.
