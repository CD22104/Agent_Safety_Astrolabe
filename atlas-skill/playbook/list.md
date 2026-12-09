# List questions

"Which works do X", "give me all the papers on Y": the answer is a list that should be complete, with a reason for each entry.

## Which matching

- **Keywords plus similarity to circle candidates**: `search` with several phrasings (size "full" and `expand` when completeness matters), or `match_keyword` with the terms and their alternatives, then `match_similar` seeded with the good matches.
- **Then expand along citations** (`expand_citations`): what the candidates cite and what cites them.
- **Tags to remove noise**: filters on topics, forms or dates narrow a set that drifted.

## Steps

1. **Circle candidates.** Keyword and similarity sets, joined with `combine` (`union`). Look at `overview` before listing.
2. **Screen one by one.** `list` every page of the candidate set, not just the first; `get` the works whose title does not settle it. Record the outcome with `keep` and say the criterion in `note`.
3. **Expand along citations and screen again.** Run `expand_citations` from the kept set, `combine` (`subtract`) what you already screened, and screen the new works the same way.
4. **Give the list and the screening ledger.** For each entry, why it is in. From `ledger`: what was searched, how many candidates each step produced, how many were read, how many were kept.
