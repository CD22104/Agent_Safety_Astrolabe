# Insight questions

"What do these works together show", "do the results of A and B agree": the answer comes from putting related works side by side.

## Which matching

- **Citations and similarity** (`expand_citations`, `match_similar`): they find works that are related to each other.
- **Tags to set the range** (`match_tags`): the topics, forms and dates the question is about.

## Steps

1. **Set the range.** Which topics, forms and period the question covers.
2. **Circle the set.** Build it within that range.
3. **Find pairs of works that are connected.** For a work of the set, `expand_citations` with that work as `source` gives the works it cites and is cited by, and `match_similar` with it as the seed gives its nearest works. Keep the pairs that address the same thing.
4. **Compare their results.** `get` both works of a pair and set what each reports side by side.
5. **Check whether they can be compared.** Do the two measure the same thing under the same conditions? If the records do not settle this, say so rather than drawing the conclusion.
