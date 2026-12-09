# Numeric questions

"How many works ...", "what share of ...", "how did the number change over time".

## Which matching

- **Tags and dates first** (`match_tags`): topics, themes, threads, forms, a date range.
- **Keywords for things that have a name** (`match_keyword` with `mode` "all"): a benchmark, a system, a method, a term. In this mode every word must match (`OR` between alternatives, "quoted phrases", `prefix*`) and the result is the complete set, so its size is a count. The default mode ("any") is a ranking cut at `k` and must not be counted.
- **`search`, `match_text` and `match_similar` only to look for what was missed**, never to produce the number: their results have the size you asked for.

## Steps

1. **Define the set.** Decide which works count, and express that as filters and, where needed, a keyword query in `mode` "all". Use `combine` when the definition has several parts: one set per concept, each with its alternative wordings joined by `OR`, then `intersect`. A single long AND of every condition loses works.
2. **Count.** `overview` gives the total and the breakdown; `group_by` and `time_bin` give cross counts. Read the notes that come back: works with an unknown value are reported separately, and the last time bin is incomplete.
3. **Spot-check.** `list` the set and read titles; `get` a few. Do the members fit the definition? To see what the definition missed, run `search` with a few phrasings of the same idea (or `match_similar` with the set as seeds), `combine` (`subtract`) the counted set from it, and read the top of what is left. If the check shows the definition is off, fix the definition and count again.
4. **Report the number and how it was counted**: the definition (filters, query), the release and cutoff, the denominator, and what was unknown.
