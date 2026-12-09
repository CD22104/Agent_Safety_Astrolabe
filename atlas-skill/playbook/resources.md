# Questions about open resources: code, datasets, models

"Is there code for X", "which works on X release a dataset", "what share of the benchmarks have code", "where is the repository of this paper". Read this page together with the page for the kind of question (numeric, list, gap, ...).

A resource is something linked to a work: a code repository, a dataset, a model, a project page or another artifact, each with a kind, a title and a link.

## Which matching

- **Circle works, not resources.** A resource has only a kind, a title and a link; what it is about is known through its work. Make the set of works the question is about in the usual way.
- **Then narrow by filter**: `has_code` (`true`: a code repository is linked) or `resource_kinds` (for example `["dataset"]`, `["model"]`), in `match_tags` or inside any matching command.
- **Or count by group**: `overview` with `group_by` `["has_code"]` or `["resource_kind"]`, alone or crossed with a topic, a form or a `time_bin`.

## Steps

1. **Circle the works** the question is about, following the page for its kind of question.
2. **Narrow or count.** For "which works have ...", `combine` with `"intersect"` the set and a `match_tags` set made with the filter, or put the filter in the matching call. For "how many" and "what share", `overview` with `group_by`: the counts are numbers of works, and the denominator is the set.
3. **Get the links.** `get` returns the resources of each work with their kind and link, 20 works per call. Look at each resource you report: its kind and title say little, so check that it is what the question asks for.
4. **Report with the caveat below**: the definition of the set, the release and cutoff, the denominator, and that resources are those recorded.

## What to keep in mind

- **Recorded when found, not complete.** `has_code` false, or no resource of a kind, means none recorded. A share of works with code is a lower bound: say "at least". "No work on X released code" cannot be concluded from this data alone.
- `has_code` looks only at code repositories. A work with a dataset or a model but no repository has `has_code` false: use `resource_kinds` for those.
- A work with resources of several kinds is counted once under each kind. A work with several repositories is one work with code: the number of repositories in the library is larger than the number of works with code.
- The resource kind `benchmark` is almost unused. To find benchmark papers use the form `benchmark` (the `forms` filter), then look at their resources.
- Links were recorded when found and are not re-checked; the data says nothing about licence, activity, stars or quality of a resource.
- If you read the files directly, `data/resources.jsonl` has every resource with the ids of its works.
