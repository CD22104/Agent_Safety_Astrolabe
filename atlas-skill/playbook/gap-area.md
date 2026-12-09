# Gap questions: an area or a direction

"Where is the field thin", "which combinations have little work".

## Which matching

**Tags** (`match_tags`, and the cross counts of `overview`).

## Steps

1. **Cross-count by tags and find the cells with few works.** `overview` with `group_by` (two of topic, theme, form, published) and `time_bin` gives the table for a set; `match_tags` with two topics and `topics_mode` "all" gives the size of one topic-by-topic cell. Cells that are not listed have zero works.
2. **Check each thin cell as a technical point.** A small count under a tag is not yet a gap: tags are not exhaustive, and a relevant work can lack the tag. For each cell you want to report, do the check in `playbook/gap-technique.md`.
