English | [中文](README.zh-CN.md)

# Agent Safety Astrolabe

A fixed, query-ready release of the [Agent Safety Atlas](https://xtra-agent-safety-atlas.pages.dev/),
a curated library of research papers on the safety and security of AI agents, packaged for LLM agents
and for people who want the data.

**Release R078.1**: 6,686 works first recorded up to **2026-11-25**, labelled with 19 topics in 8 themes and
6 paper forms, grouped into 248 threads (clusters inside a topic), linked to 2,489 open resources (code,
datasets, models, project pages), 237 research teams and the models 5,034 of the works use. R078.1 is Atlas
release R078 (the same works and labels) with 55,641 citation links between the works and per-work
citation counts from [OpenAlex](https://openalex.org) added.
Scope: research on the safety and security of AI agents, digital agents and embodied or physical-world
agents driven by a learned policy or foundation model; broad LLM-safety work is included only when it has
a concrete agentic setting, capability, risk, evaluation or mitigation.

This repository holds the code and the documents. The data is in the
[release assets](https://github.com/CD22104/Agent_Safety_Astrolabe/releases), not in git.

## Three ways to use it

| Use | Good for | You need |
|---|---|---|
| **Skill** (`astrolabe-R078.1-skill.tar.gz`) | An agent that can run commands, such as Claude Code: it reads `SKILL.md`, picks a playbook page for the kind of question, and runs `scripts/atlas <command> '<json>'`. The most detailed instructions: they tell the agent how to search, read and cite. | Python 3.10+ with numpy |
| **Local MCP server** (the same skill package) | An MCP client that should call the Atlas as tools (`search`, `list`, `get`, ...) instead of running commands. Runs on your computer over stdio; nothing is hosted. Tried with Claude Code; Claude Desktop not tried yet. | Python 3.10+ with numpy |
| **Raw files** (`astrolabe-R078.1-raw.tar.gz`) | Your own code or analysis: JSON lines, CSV and NumPy files, joined by work id, with a README that explains every field. No query engine. | anything that reads JSON |

All three carry the same `data/` directory. In our tests the three ways did not differ clearly in how well
the questions were answered.

## What it changes for an agent

These numbers were measured with one model (Claude Opus 5.5) on a small number of questions: read them
as indications, not as a benchmark.

- **Citations that match their sources.** 8 research questions, each answered once in each setting;
  every citation and number in the answers was checked against its source. With the web only, 85%
  (144/169) matched the source exactly; in the three settings that used the Atlas, 90% to 95%. Clearly
  wrong citations: 2 with the web only, 0 with the Atlas.
- **More claims, with sources.** 4 open questions (last week's progress; password leaks;
  counter-intuitive findings; incident scenarios). A model, without being told which setting wrote each
  answer, split each answer into separate claims: about 90 with the web only, 113 to 126 with the Atlas.
  In each of the three Atlas settings, 80 to 94 claims were not in the web-only answer; of those, about
  70 to 80 give a source.
- **More core papers found, most with the web added.** For four literature questions we took
  human-written surveys or SoKs (9 in all) and picked each question's core papers from the works they
  cite: 49 core papers. On three of these questions (34 of the 49 core papers), each setting answered
  twice, 68 chances in all: the web only found 16, the Atlas only 24, the Atlas with the web 27.
- **The library itself.** Of the 49 core papers of the four questions, the library holds 47 (96%). In
  a random check of 100 records against the papers, titles, dates and abstracts were each wrong in 1 or
  2 records.
- **Judged quality.** Another model ranked the four answers to each of the 8 research questions, without
  being told which setting wrote each answer: the web-only answer came last on 6 of the 8.

## Install

1. Download the assets of the release and check them:

   ```bash
   sha256sum -c SHA256SUMS
   ```

2. Unpack, then fetch the small text model that `search` uses to match by meaning
   ([BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT, 133 MB). It is not in
   the assets; the script downloads it from its original release at the pinned revision and checks it
   against the hashes in `data/MANIFEST.json`:

   ```bash
   tar -xzf astrolabe-R078.1-skill.tar.gz          # -> atlas/
   python3 atlas/scripts/fetch_text_model.py atlas/data
   ```

   For the raw files: `tar -xzf astrolabe-R078.1-raw.tar.gz` and
   `python3 atlas-R078.1-raw/fetch_text_model.py atlas-R078.1-raw/data` (only needed if you want to encode
   new text with the same model).

3. **Skill.** Put `atlas/` where your agent looks for skills, for Claude Code `~/.claude/skills/atlas/`
   (all projects) or `.claude/skills/atlas/` (one project). Check that it runs:

   ```bash
   python3 ~/.claude/skills/atlas/scripts/atlas info
   ```

   The first call checks the data files and builds a local database in `~/.cache/atlas-skill/`
   (`ATLAS_CACHE_DIR` moves it); this takes a few seconds once.

4. **Local MCP server.** With the skill package in place (absolute paths; `uv` can supply numpy if your
   Python has none):

   ```bash
   claude mcp add --scope user atlas -- /abs/path/to/python3 /abs/path/to/atlas/scripts/atlas-mcp
   # or: claude mcp add --scope user atlas -- /abs/path/to/uv run --no-project --with numpy python /abs/path/to/atlas/scripts/atlas-mcp
   ```

   Other clients and details: [atlas-query/MCP.md](atlas-query/MCP.md).

5. **From this repository** (for development): `cd atlas-query && uv sync`, then
   `ATLAS_DATA_DIR=/abs/path/to/atlas/data uv run pytest -q` runs the tests on the public data.

## How many candidates to screen

The skill's `search` takes several phrasings of what you are looking for and returns a candidate list
to read. Its `size` decides how long the list is. Measured on this public data:

| `size` | Works in the list | Core papers in the list | Brief list to read |
|---|---|---|---|
| `quick` | 100 | 37% (15% to 59%) | about 34 KB |
| `standard` (default) | about 490 | 81% (62% to 88%) | about 165 KB |
| `full` | about 1,540 | 96% (91% to 100%) | about 520 KB |

How this was measured, and what it does not say: the three literature questions and their 34 core papers
described above (picked from the works that human-written surveys cite), and for each question 12 sets of
phrasings that agents had written before seeing any result (408 paper-and-query-set pairs). A share says
whether a core paper is **in the candidate list**, not whether a final answer cites it: the agent still
has to read the list and pick the paper out, and a short review cites 20 to 30 works whatever the list
holds. The range in brackets is over the query sets. `expand` adds the works most similar to the best
keyword hits and the works linked by citation to the best works: 44%, 90% and 98% with lists of about
100, 840 and 2,160 works.

The skill's `SKILL.md` asks the agent (or you) three things before starting: how many candidates to
screen, whether to add the web, and what to deliver (a short review, a complete list, or numbers with
their definition). The default is `standard`, with the web, a short review.

## Licence

- Code (`atlas-query/`, `atlas-skill/`, `scripts/`): [MIT](LICENSE).
- Data: the Atlas's own content under CC BY 4.0; each included abstract under the licence of its source
  (CC0 1.0 for arXiv metadata, CC BY 4.0 for the ACL Anthology and PMLR), and each summary that repeats
  an abstract under the abstract's licence; the citation links and counts from OpenAlex (fetched
  2026-12-11) under CC0 1.0 ([About OpenAlex](https://openalex.org/about)). 374 abstracts are the text
  of the work's arXiv record or PMLR page in place of a text the Atlas could not publish; one author's
  e-mail address is removed. See [DATA_LICENSE.md](DATA_LICENSE.md); `ABSTRACT_LICENSES.csv` in each
  package lists every work.

This is not an official arXiv project and is not endorsed by arXiv, Semantic Scholar or any other source
named here.

## How to cite

```bibtex
@misc{agent_safety_astrolabe_r078_1,
  title        = {Agent Safety Astrolabe R078.1: release R078 of the Agent Safety Atlas, with OpenAlex citations},
  author       = {{Agent Safety Atlas contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/CD22104/Agent_Safety_Astrolabe}},
  note         = {Data cutoff 2026-11-25; citations fetched from OpenAlex on 2026-12-11}
}
```

## Acknowledgements

The Atlas is built on public scholarly metadata. Thank you to [arXiv](https://arxiv.org) for its open
metadata, to [OpenAlex](https://openalex.org) for the citation links and counts of this release, to
[Semantic Scholar](https://www.semanticscholar.org) for the citation data the Atlas website uses (not
redistributed here), to the [ACL Anthology](https://aclanthology.org) and
[PMLR](https://proceedings.mlr.press), and to the authors of
[SPECTER2](https://huggingface.co/allenai/specter2) and [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5).
