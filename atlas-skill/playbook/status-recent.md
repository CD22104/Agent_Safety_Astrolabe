# Status questions: recent progress

"What is new in X since ...", "what happened in the last months".

## Which matching

**Dates and tags** (`match_tags`): a date range, with the topics, themes, threads or forms the question is about.

## Steps

1. **List everything in the time window.** `match_tags` with `date_from` and `date_to` (and the tags). Check the window against the cutoff of this release: nothing after the cutoff is here. Works whose date is recorded only to the year or month are left out of a finer window, and the note says how many.
2. **Group by topic.** `overview` with `group_by` shows how the window's works are distributed.
3. **Pick the important ones and read them.** `list` the window, choose the works that matter in each group, and `get` them. Recent works have few citations yet, so citation counts say little here.
4. **Write.** By group: what appeared, which works you read, and how many works of the window you did not read.
