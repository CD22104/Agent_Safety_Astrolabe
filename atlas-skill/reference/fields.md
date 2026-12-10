# Data files and fields

Release {{release}}, cutoff {{cutoff}}. All files are in `data/`. Work ids are the same in every file.

## works.jsonl

One work per line, {{works}} lines, ordered by id. A work is one included record whose first date is not after the cutoff.

| Field | Meaning |
|---|---|
| `id` | Work id. |
| `title` | Title. |
| `authors` | Author names as recorded, in the order of the paper; an empty list when none are recorded. Different people can share a name, and one person can be written in several ways. |
| `date` | First recorded date: usually the first arXiv submission, otherwise the earliest official date. It is not the formal publication date. Written as `YYYY-MM-DD`, `YYYY-MM` or `YYYY`, as precise as it is known ({{date_precision}}). |
| `form` | Paper form, one of the forms below; `null` when unknown. |
| `venue` | Venue name, recorded only when there is official evidence of publication or acceptance. `null` means unverified, not unpublished. |
| `citations` | A citation count: how many works anywhere cite this one, as {{citations_source}} recorded it on {{citations_observed}}; licence {{citations_licence}}. `null` means unknown, not zero: the work could not be matched to a record at {{citations_source}}. |
| `url` | Link to the work. |
| `has_code` | `true` when at least one code repository is linked to the work in `resources.jsonl` ({{works_with_code}} works). `false` means none recorded, not that no code exists. |
| `topics` | Topics of the work, from the list below. A work can have several or none. Topics are not an exhaustive classification: a relevant work can lack the topic. |
| `threads` | Ids of the threads the work belongs to (see `threads.json`). |

Topics, grouped into themes:

{{topics_table}}

Forms:

{{forms_table}}

## abstracts.jsonl

One line per work, same order as `works.jsonl`.

| Field | Meaning |
|---|---|
| `id` | Work id. |
| `abstract` | The abstract. For a few works without a usable abstract it is an editorial summary. `null` in the public release when the source of the text does not license redistribution; for some works the text is the work's arXiv record or PMLR page instead (see `ABSTRACT_LICENSES.csv`). E-mail addresses are removed. |
| `summary` | The Atlas's short text for the work: the abstract itself, a shortened abstract, or an editorial note. `null` in the public release when it repeated an abstract that is left out, or was an internal screening note. |

## teams.jsonl

One team per line, {{teams}} lines, ordered by id: {{teams_by_type}}. A team here is an affiliation recorded for a work, as written; the research groups the site identifies are in `research_teams.jsonl`.

| Field | Meaning |
|---|---|
| `id` | Team id. |
| `name` | Name as recorded. Names are not merged: one institution can appear under several names (a short form, a department or lab of it, a spelling variant), each a separate team; a few names are recorded twice under different ids. `Independent Researcher` is recorded as a team. |
| `type` | `organization` (a university, company or institute) or `research_group` (a named lab or group); a rare other value, such as `program`, is kept as recorded. Most labs and departments are recorded as `organization`, so the type does not separate groups from institutions. |
| `works` | Ids of the works the team is recorded for. |

A work can have several teams, and {{works_without_team}} works have none recorded. The link is between a team and a work, not between a team and an author: the files do not say which author belongs to which team. There is no country and no sector (university, company) field.

## resources.jsonl

One open resource per line, {{resources}} lines, ordered by id: {{resources_by_kind}}.

| Field | Meaning |
|---|---|
| `id` | Resource id. |
| `kind` | `repository` (code), `dataset`, `model`, `project_page`, `artifact` (an archived release or supplementary material); a few are `benchmark` or `demo`. |
| `title` | Name of the resource; for a repository usually `owner/name`. |
| `url` | Link to the resource. Links were recorded when found and are not re-checked. |
| `works` | Ids of the works the resource belongs to (almost always one). |

Resources are recorded when found and are not complete: a work without a resource here may still have released code or data. A work can have several resources, so the number of resources of a kind is not the number of works that have one. The files say nothing about licence, activity or quality of a resource.

## citations.csv

Columns `citing,cited`: the work `citing` cites the work `cited`. {{citations}} links, taken from the reference lists recorded by {{citations_source}} on {{citations_observed}}; licence {{citations_licence}}. Only citations between two works of this library are recorded; references to papers outside it are not. A work that could not be matched to a record at {{citations_source}} has no links here, and some reference lists are missing at the source: a missing link says nothing about what a work cites.

## threads.json

A list of {{threads}} threads. A thread is a cluster of works inside one topic, finer than the topic, computed from the vectors.

| Field | Meaning |
|---|---|
| `id` | Thread id, such as `07-03`. |
| `topic` | The topic the thread is in. A work can be in threads of several topics. |
| `label` | Keywords of the cluster. They are not a name: read a thread's works before describing it. |
| `median_year` | Median year of its works. |
| `unclustered` | `true` for the rest of a topic that fell in no cluster; such a thread is not a research line. |
| `members` | Ids of the works clustered into the thread. |
| `attached` | Ids of works assigned to the nearest thread afterwards. |
| `bright` | Ids of the thread's highlighted works. |

## vectors.npy and vector_ids.json

`vectors.npy` is a float32 array of {{works}} rows and {{vector_dim}} columns: one embedding per work ({{embedding_model}}, computed from title and abstract), L2-normalised, so the dot product of two rows is their cosine similarity. Row `i` belongs to the work `vector_ids.json[i]`; the order is that of `works.jsonl`.

{{text_section}}{{facts_section}}## outside.jsonl

In the public release this file is empty: the screening records are not published.

{{outside}} records that were screened but are not part of the library: {{outside_by_status}}. They are not works and are in no count. Look here when checking whether something is absent: a record here was seen and left out, or is still waiting for review.

Fields: `id`, `status` (`needs_review` or `out_of_scope`), `title`, `url`, `date`, `status_note`, `scope_reason`, `summary`, `authors`, `venue_reported`, `arxiv_id`, `doi`, `raw_tags` (screening-stage labels, not the topics above).

## MANIFEST.json

Release, cutoff, number of works, the source of the citation data with the date it was fetched and its licence, the themes with their topics, the forms, the number of teams by type and of resources by kind, the text model (when the text files are present), what the research team and model files were made from and what they cover (`facts`, when they are present), and the sha256 and record count of every file above.
