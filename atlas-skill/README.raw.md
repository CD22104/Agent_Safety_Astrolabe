# Agent Safety Atlas, release {{release}}: data files

A fixed copy of one release of the Agent Safety Atlas, a curated library of research papers.

- **Scope.** {{scope}}
- **Cutoff.** Works first recorded up to {{cutoff}}. Nothing later is here.
- **Size.** {{works}} works, {{threads}} threads (clusters inside a topic). {{teams}} affiliation names (organizations and research groups, as recorded) and {{resources}} open resources (code repositories, datasets, models, project pages) are linked to the works.{{facts_size}}
- **Not here does not mean not written.** Only papers screened into this scope are present.
- **Citations.** The {{citations}} citation links between works of the library (`citations.csv`) and the per-work citation counts (`citations` in `works.jsonl`) come from {{citations_source}}, fetched {{citations_observed}}, licence {{citations_licence}}. Only links between two works of the library are kept. A work that could not be matched to a record at {{citations_source}} has no links and a `null` count: unknown, not zero.
- **What this public release leaves out.** Some works have no abstract (`abstract` is `null` in `abstracts.jsonl`) because the source of the text does not license redistribution; their title, link, topics, threads and vectors are here, and some have a `summary`. For some other works the abstract is the text of the work's arXiv record or PMLR page, in place of a text that could not be published. `outside.jsonl` is empty, and the sentences behind the model-use records (`model_quotes.jsonl`) are not included. `ABSTRACT_LICENSES.csv` gives the licence and source of every abstract and summary.

A reminder:

- Similarity is a ranking, not a count. The nearest `k` works to something are a list whose length you chose.

Known problems of the data (from an accuracy audit of this library):

- **"No code" does not mean there is none.** `has_code` false, or no repository among a work's resources, means none was recorded. Check the paper before saying it released nothing.
- **Topic labels are broad.** A work that carries a topic is possibly relevant to it, not certainly about it; and a relevant work can lack the label.
- **Team names contain noise.** Some recorded "teams" are address lines or country names, and one institution appears under several spellings.{{facts_problems}}

{{fields}}
