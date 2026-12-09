# Questions about teams and institutions

"Who works on X", "what has the group of L done on agent safety", "how many works on X come from institution T", "which institutions work on X". Read this page together with the page for the kind of question (numeric, list, status, ...).

The data has two different things, and the first decision is which one the question needs.

| | Research teams (`data/research_teams.jsonl`) | Affiliations as recorded (`data/teams.jsonl`) |
|---|---|---|
| What one is | A lead (a person who is the last author of at least four works of the library) and every work of the library the lead signs | A name written as an affiliation on a work: a university, a company, a lab |
| How many | A few hundred, cleaned by the site: one lead, one main institution, a country | Thousands of names as written, not merged; some are address lines or country names |
| Covers | About a quarter of the works. Most works belong to no research team | Most works; a work has several |
| Use it for | "The group of L", "which groups work on X", the main institution and country of a group, a group's directions and years | "All works with institution T on them", "which institutions appear on works about X" |
| Filters and grouping | `research_teams` (lead's name or team id), `team_institutions`; `group_by` `"research_team"`, `"team_institution"` | `teams` (names exactly as recorded, or ids); `group_by` `"team"` |

## Which matching

- **A named lead or group: the `research_teams` filter** (`match_tags`, or the same filter inside any matching command). It takes the lead's whole name as recorded, a recorded spelling variant, or the team id; an unknown name is answered with the leads whose names contain it.
- **Who works on something: circle the works first, then group them.** `overview` with `group_by` `["research_team"]` on a set made by the usual matching gives the groups; `["team_institution"]` gives the main institutions of those groups; `["team"]` gives every affiliation name on the works.
- **A named institution.** `team_institutions` selects the works of the research teams whose main institution it is: clean, but only the works of leads who qualify as a team there. For every work that carries the institution, use `teams` with all the recorded spellings of its name. The two answers differ: say which one you give.
- Keywords do not find teams: team and lead names are not part of the text that `match_keyword` searches. The `authors` filter finds a person's works whether or not the person leads a team.

## Steps

1. **Fix which teams are meant, and which of the two kinds.** For affiliations, names are not merged: one institution appears under several names (a short form, a department or lab of it, a spelling variant). Give the `teams` filter a distinctive part of the name: an unknown name is answered with the recorded names that contain it; choose the ones you mean and pass them all in one list.
2. **Circle.** For one team, `match_tags` with the filter, plus any other filters (topics, dates). For "who works on X", make the set for X as its own kind of question requires, then `overview` with the `group_by` that fits; add a second dimension or `time_bin` for a cross count.
3. **Read the counts as numbers of works.** A work of several teams is counted once under each, so the rows sum to more than the set; the denominator counts each work once. Works with no team are reported as `unknown`: give that number with any share. For research teams `unknown` is large by construction (the lead rule found no team), so a share "of all works" understates every group; prefer counts, or shares among the works that have a research team, and say which. `overview` lists the 50 teams with the most works in the set; count another one with its filter. Do not sum rows to add up teams or name variants: make one set with a filter that names them all, or shared works are counted twice.
4. **Check by reading.** `list` the set, `get` a few works: each record shows the work's affiliations and its research teams.
5. **Report how it was counted**: which kind of team, the exact names used and which variants were put together, the release and cutoff, the denominator, how many works had no team.

## What to keep in mind

- **A research team's works are the works its lead signs, in any position**, including works led elsewhere on which the lead is a co-author. `works_as_last_author` in `data/research_teams.jsonl` is the narrower list. A work can belong to several research teams (their leads are co-authors).
- **No research team does not mean no group.** A lead with three works, a new group, or a group whose head does not sign last is simply not there. Never report "no team works on X" from this layer alone.
- **The institution and country of a research team are those of its lead** (the most frequent one on the lead's works); `institutions` lists the others with their counts. The country is missing for some teams. The site's ranking scores of teams are not part of this data: do not rank groups by quality from it.
- **`directions` are the site's research directions** a team's works fall in, with the works in each. A team's per-year counts use the first recorded dates of the works, as everywhere in this data; the site's team pages date a few works by another year.
- For affiliations: the link is between a name and a work, not between a name and an author; there is no country or sector field; `Independent Researcher` is recorded as a team and is not an institution.
- A number of works is not a measure of quality or influence, and this library holds only works in its scope: a team's count here is not its whole output.
- If you read the files directly, `data/research_teams.jsonl` has every research team with its works, years and directions, and `data/teams.jsonl` every affiliation name with the ids of its works.
