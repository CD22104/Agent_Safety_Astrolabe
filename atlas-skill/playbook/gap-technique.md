# Gap questions: a technical point

"Has anyone done X under condition Y", "is there work that combines A and B". The claim "nobody has" is refuted by one counterexample, so the work is to look for it.

## Which matching

- **Similarity first** (`match_similar`). It needs seed works: find the nearest works you can by keyword, then use them as seeds.
- **Several wordings** (`search`, or `match_keyword`): the same idea under different terms, as separate phrasings.
- **Then citations, to see follow-up work** (`expand_citations` with `direction` "cited_by").

## Steps

1. **Break the point into conditions.** Which separate properties must a work have to count as "already done"?
2. **Search several ways.** A similarity set and keyword sets in different wordings; `combine` them.
3. **Fix the closest few.** Screen the candidates and `keep` the works that come nearest to meeting all conditions.
4. **See who followed up on them.** `expand_citations` from the closest works, `cited_by`: a later work may have closed the gap.
5. **Judge one by one.** `get` each close work and each follow-up, and state for each which conditions it meets and which it does not.
6. **State the range that was searched.** The release and cutoff, the queries and seeds, how many candidates were screened. A gap is only claimed within that range.
