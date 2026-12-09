# Questions about model use

"Which models do the papers on X evaluate", "what share of works use an open-weight model", "which models serve as judges", "what does team T run its agents on". Read this page together with the page for the kind of question (numeric, list, status, ...).

A model record says that the authors of a work use a model, under which name they write it, and in which roles: `subject` (studied), `agent` (drives the agent), `judge`, `attacker`, `guard` (guard or monitor), `trained`, `data` (generates data), `embed` (retrieval vectors), `baseline`, `other`. The records were listed by a language model from each paper's text; they are not checked by hand.

## Two steps

1. **Filter and count on the records.** The filters `models`, `model_families`, `open_weights`, `model_roles` and `overview` with `group_by` `"model"`, `"model_family"`, `"open_weights"` or `"model_role"` work on the records alone: model, name as written, roles. This is what sets, counts and lists show.
2. **Fetch the sentences for the few works you quote or doubt.** `model_quotes` with up to 20 work ids (and optionally one model) returns, for each record, the sentence it was read from and whether that sentence was found word for word in the paper (`verbatim`). Use it before you state what a particular paper did with a model. The sentence is a fragment noted at extraction time: to cite the paper, or when the sentence does not settle it, read the paper at its `url`. If the package was shipped without the sentences, `model_quotes` says so; go to the paper instead.

## Which matching

- **A named model or family: the model filters** (`match_tags`, or the same filters inside any matching command). `models` takes a label or id of `data/models.jsonl`; a label is a generation and covers its variants (`"GPT-4o"` includes GPT-4o-mini; the name each paper wrote is in the record). `model_families` takes a family (`"GPT"`, `"Claude"`, `"Qwen"`, `"Llama"`, ...). An unknown name is answered with the names that contain it.
- **The model filters apply together to one model of the work.** `{"model_families": ["GPT"], "model_roles": ["judge"]}` selects works where a GPT model is the judge, not works that have some GPT model and some judge. For "uses A and also B", make two sets and `combine` them with `intersect`.
- **Which models a set of works uses: circle the works first, then group them.** `overview` with `group_by` `["model_family"]` or `["model"]` on a set made by the usual matching; add `"model_role"` or a `time_bin` for a cross count.
- **Which models play a given role: put the role in the `filters` of `overview`.** A set does not remember the model filters that made it: `overview` of a set of "works with a judge" grouped by model counts every model of those works, judges or not. `overview` with `group_by` `["model"]` and `filters` `{"model_roles": ["judge"]}` counts only the models that are judges. The same holds for families and for open weights.
- Keywords are a different thing: `match_keyword` with a model's name finds works whose title or abstract mention it, whether or not they use it.

## Steps

1. **Fix what "uses" means for the question**: any role, or one of them (evaluated as subject, used as judge, fine-tuned). State it.
2. **Fix the denominator: works with a model record.** Model use covers part of the library; every result that used it states how many works have a record. A work without a record is not a work that uses no model: it may not have been read in full, or the reader may have found no model named. It is left out by a model filter and reported as `unknown` when grouping. Give shares over the works with a record, give the number without a record beside them, and say so. Which works were read in full and which from the abstract only is not recorded per work.
3. **Circle and count** as above. A work with several models, families or roles is counted once under each, so rows sum to more than the set. `overview` lists the 50 models or families with the most works; count another one with its filter.
4. **Check by reading.** `get` shows a work's models with their roles; `model_quotes` shows the sentences. Check a sample before reporting a number about a role: roles are the reader's reading of the paper.
5. **Report how it was counted**: the model names or families used, the roles, the release and cutoff, the denominator (works with a record) and the number of works without one.

## What to keep in mind

- **A record is "the authors use it", as read by a model.** It is not "mentioned", and it is not a verified experiment log. Most quoted sentences were found word for word in the paper, some were not (`verbatim` false): treat those records with more doubt.
- **`open_weights` is known for part of the models only.** It is recorded for the generations of the registry and for many other names, and is `null` for the rest; a work whose models all lack it is `unknown` on that dimension. `{"open_weights": true}` means "uses at least one open-weight model", `false` "at least one API-only model"; a work can be in both. "Only open-weight models" needs a `subtract`.
- **Family, release month and openness are reliable for registry generations** (`listing` `generation` in `data/models.jsonl`), partial for a family whose version the paper does not state (`family_only`), and often missing for the other names the reader found (`other`), where the family is frequently the name itself. Rankings of families are dominated by the registry families; a long tail of one-work names follows.
- **Counts here can differ slightly from the site's "model use" board**, which counts only the works it read in full; these files also carry the works read from the abstract only.
- A model's `release` is the month of its first public listing or announcement, not when a paper used it. Not being used in this library says nothing about use elsewhere.
- If you read the files directly: `data/work_models.jsonl` (one line per work with a record), `data/models.jsonl` (one line per model), `data/model_quotes.jsonl` (the sentences).
