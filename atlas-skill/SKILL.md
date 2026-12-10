---
name: atlas
description: Query the Agent Safety Atlas, a curated, release-pinned library of research papers on the safety and security of AI agents ({{works}} works, release {{release}}, cutoff {{cutoff}}). Use it for literature questions in this field - counts, paper lists, the state of a direction, recent progress, gaps, comparisons, judgements.
---

# Agent Safety Atlas, release {{release}}

## Choose how to use it first

Three choices decide what an answer costs and what it is good for. No option is best everywhere. If you can talk to the user, ask them these three things before you start. If you cannot, use the default: **`standard`, with the web, a short review**. Either way, say in the first lines of your answer which options you used.

| Choice | Option | What you get, and what it costs |
|---|---|---|
| How many candidates to screen (`size` of `search`) | `quick` | About 100 works: the two routes fused, the best 100 kept. In the test below 37% of the core papers were in the list (15% to 59% across query sets). Cheapest to read: the list with one sentence per work is about 34 KB, roughly 8,500 tokens. With `expand`: 44%, same size. |
| | `standard` (default) | About 500 works: the top 300 of each route, merged. 81% of the core papers were in the list (62% to 88%). The list is about 165 KB, roughly 40,000 tokens. With `expand`: about 840 works, 90% (76% to 97%), about 280 KB. |
| | `full` | About 1,500 works: the top 1,000 of each route, merged. 96% of the core papers were in the list (91% to 100%). The list is about 520 KB, roughly 130,000 tokens: read it from the file in parts. With `expand`: about 2,160 works, 98%, about 720 KB. |
| Add the web | no | Paper-level evidence only: what the library's works say, how many there are, who wrote them. |
| | yes (default) | Adds what papers do not carry: industry news, real incidents, vendors' own statements, and a check of key numbers. About 45% more cost and time per answer. |
| What to deliver | a short review (default) | A few paragraphs that cite 20 to 30 works. Good for understanding where things stand; it will not name every relevant paper, however many were screened. |
| | a complete list | Every relevant work, one line each with one sentence of reason. For finding all the papers; long. This form has not been tested end to end yet. |
| | numbers with their definition | For "how many" and "what share": the number, the exact definition that produced it, and the denominator, so that it can be recomputed. |

How the shares were measured, and what they do not say. They come from running this release's `search` on 3 questions with 34 core papers taken from independent reference lists, with 12 sets of phrasings per question that agents had written before seeing any result. They say whether a core paper is in the candidate list, which is not a measure of the final answer: you still have to read the list and pick the paper out, and a short review cites 20 to 30 works whatever the list holds. They also depend on the phrasings: with a single phrasing made only of the question's own words, the same three sizes gave 21%, 53% and 65% (35%, 74% and 88% with `expand`). The two routes find different works: at `standard` 60% (keywords) and 63% (text) of the core papers against 81% together, at `full` 89% and 84% against 96%; with the single bare phrasing, 35% and 41% against 53%, and 44% and 59% against 65%. All these shares were measured on this public release, where `expand` adds the works similar to the best keyword hits and the citation neighbours of the best works (the OpenAlex links).

The default exists so that the Atlas and the web fill each other's gaps while the cost stays moderate; `full` and a complete list are for when missing a paper matters more than the cost.

## What this is

A fixed, read-only copy of one release of the Agent Safety Atlas.

- **Scope.** {{scope}}
- **Cutoff.** Works first recorded up to {{cutoff}}. Nothing later is here.
- **Size.** {{works}} works, {{threads}} threads (clusters inside a topic). {{teams}} affiliation names (organizations and research groups, as recorded) and {{resources}} open resources (code repositories, datasets, models, project pages) are linked to the works.{{facts_size}}
- **Not here does not mean not written.** Only papers screened into this scope are present.
- **Citations.** The {{citations}} citation links between works of the library and the per-work citation counts come from {{citations_source}}, fetched {{citations_observed}}, licence {{citations_licence}}. Only links between two works of the library are kept. A work that could not be matched to a record at {{citations_source}} has no links and a `null` count: unknown, not zero. Some reference lists are missing at the source, so a missing link is not evidence that one work does not cite another.
- **What this public release leaves out.** Some works have no abstract (`abstract` is `null`) because the source of the text does not license redistribution; their title, link, topics, threads and vectors are here, and some have a `summary`. For some other works the abstract is the text of the work's arXiv record or PMLR page, in place of a text that could not be published. Keyword matching cannot see the missing abstracts; matching by meaning still finds these works, since the vectors were made from the recorded text. The sentences behind the model-use records (`model_quotes`) are not included either.

A reminder that applies to everything below:

- Similarity is a ranking, not a count. A similarity result has exactly the size `k` you asked for. The same holds for `search` and for keywords in the default mode: they return the best candidates, cut at a depth.

Known problems of the data (from an accuracy audit of this library):

- **"No code" does not mean there is none.** `has_code` false, or no repository among a work's resources, means none was recorded. Check the paper before saying it released nothing.
- **Topic labels are broad.** A work that carries a topic is possibly relevant to it, not certainly about it; and a relevant work can lack the label. Use topics to narrow and to count under a stated definition, and read before you conclude.
- **Team names contain noise.** Some recorded "teams" are address lines or country names, and one institution appears under several spellings. Check a team name before you report it.{{facts_problems}}

The files are in `data/`; every field is explained in `reference/fields.md`. You can also read the files directly and write your own code.

## What to look at for which question

Things are kept in separate files, one kind of thing per file, joined by work id.

| The question is about | Look at | With the commands |
|---|---|---|
| Papers: what exists, how many, what they say | `data/works.jsonl` (one line per work), `data/abstracts.jsonl` | the matching commands, `overview`, `list`, `get` |
| Research groups: the group of a lead, which groups work on something, a group's institution, country, years and directions | `data/research_teams.jsonl` (one line per research team: a lead and the works the lead signs). Covers part of the works | the `research_teams` and `team_institutions` filters; `overview` with `group_by` `["research_team"]` or `["team_institution"]`; `get` shows a work's research teams |
| Institutions as written on the papers: every work that carries an affiliation | `data/teams.jsonl` (one line per affiliation name, with the ids of its works). Names are not merged | the `teams` filter; `overview` with `group_by` `["team"]`; `get` shows a work's affiliations |
| Model use: which models the papers use and what for, shares by model, family, open weights or role | `data/work_models.jsonl` (one line per work with a model record: model, name as written, roles), `data/models.jsonl` (one line per model: family, open weights, release month). Covers part of the works | the `models`, `model_families`, `open_weights` and `model_roles` filters; `overview` with `group_by` `["model"]`, `["model_family"]`, `["open_weights"]` or `["model_role"]`; `get` shows a work's models. Then `model_quotes` for the sentences behind the records of a few works (`data/model_quotes.jsonl`) |
| Code, datasets, released models: whether they exist, where they are | `data/resources.jsonl` (one line per resource, with its kind, link and the ids of its works); `has_code` in `works.jsonl` | the `has_code` and `resource_kinds` filters; `overview` with `group_by` `["has_code"]` or `["resource_kind"]`; `get` gives the links |
| Authors: the works of a person | the `authors` field of `data/works.jsonl` | the `authors` filter. Keyword matching does not search author names |
{{facts_absent}}
## How to work

Every question is the same four moves: circle the works that could matter, screen them, read the ones that remain, write. The commands keep this honest in three layers:

1. **The whole picture first.** A matching command does not print works. It makes a named set and tells you how many works it holds; `overview` shows how they are distributed.
2. **Then a compact list.** `list` prints one line per work, a page at a time, and says how many lines it showed and how many remain.
3. **Details last.** `get` returns full records, for the few works you decided to read.

Sets are never changed: every step makes a new set (`s1`, `s2`, ... or the `name` you give). Sets and a ledger of every step are files in `./atlas-work/`, in the directory you run from. `ledger` shows the steps, the size of every set, and how much of it you actually looked at. When you answer, say what you searched, how much you read, and what you left unread. For every work you cite, say in one sentence what it does and why it matters for the question: a list of titles and numbers alone does not help the reader.

## Writing queries

- **Start with `search`.** Give it several phrasings of what you are looking for, then read the whole list it makes (`list` with `brief` and `to_file`), then `keep` what matters.
- **Write several wordings for each concept.** The same thing is called by different names (GUI agent, computer-use agent, web agent, mobile agent; monitor, guardrail, oversight). A phrasing can be a question as you would ask it, a description of the work you hope exists, or a list of terms.
- **Do not chain every condition with AND.** Requiring all conditions at once is the most common way to lose relevant works: a paper that says "computer-use agent" and "guardrail" has neither "GUI" nor "monitor". Cast wide, then screen by reading.
- **To count, use a complete set.** `search`, `match_text`, `match_similar` and `match_keyword` in its default mode return rankings cut at a depth: their sizes say nothing. Count with `match_keyword` in `mode` "all", with `match_tags`, and with `overview`.

## Using the web with the Atlas

When the web is part of the task:

1. **Atlas first**: use it to set the range (what counts, how many works, which directions) and to find the papers.
2. **Then the web**: check the key numbers and claims you are about to rely on, and look for relevant work and events that are not in the library (after the cutoff, outside its scope, or not papers at all).
3. **Mark every piece of evidence with its source**: "Atlas" (with the work's id or title) or "web" (with the link). Do not merge the two into one unmarked statement, and say so when they disagree.

## Commands

```
python3 <this skill's directory>/scripts/atlas <command> '<arguments as one JSON object>'
```

Needs Python 3.10 or later with `numpy`. Output is JSON. The first call checks `data/` against `data/MANIFEST.json` and builds a local database from it, which takes a few seconds.

{{command_table}}

## Playbook: read the one page for your kind of question

{{playbook_table}}

The same kind of question changes with its granularity: a gap in a whole area is found by counting, a gap at one technical point by looking for a counterexample. The last three pages are about what is asked for (teams, model use, open resources) rather than the kind of question: read them in addition to the page for the kind. The pages describe how to proceed; they are not fixed command sequences.
