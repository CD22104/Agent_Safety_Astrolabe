# Data licence

This file covers the data of the release assets (`data/` of the skill and raw packages, release R078.1:
the works of Atlas release R078 with citation links and counts from OpenAlex).
The code in this repository is under the MIT licence (`LICENSE`).

The data mixes the Atlas's own work with material from other sources, so different parts carry
different terms. In short: the Atlas's own content is CC BY 4.0; abstracts, and the summaries that repeat
them, are included only where their source licenses redistribution, each with the licence of its source;
the citation links and counts come from OpenAlex and are CC0 1.0.

## The Atlas's own content: CC BY 4.0

Licensed under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/):

- the selection of works into the library and its scope decisions;
- topics, themes, paper forms and threads (`works.jsonl`, `threads.json`);
- the summaries the Atlas wrote itself (457 works: `summary` in `abstracts.jsonl` where
  `ABSTRACT_LICENSES.csv` says "Atlas's own text"), and the 43 editorial texts that stand in for a missing
  abstract;
- the records of which models a work uses and in which role (`work_models.jsonl`, `models.jsonl`);
- the research teams and the affiliation names as compiled (`research_teams.jsonl`, `teams.jsonl`), and
  the links to code, datasets and project pages (`resources.jsonl`). Institution names taken from
  [OpenAlex](https://openalex.org/about) or the [ROR registry](https://ror.readme.io/docs/data-dump) are
  CC0 1.0 at their source;
- the vectors computed by the Atlas from each work's title and recorded abstract (`vectors.npy` with
  `allenai/specter2_base` and the `allenai/specter2` proximity adapter, Apache 2.0; `text_vectors.npy`
  with `BAAI/bge-small-en-v1.5`, MIT).

Attribute it as: *Agent Safety Atlas, release R078* with a link to this repository.

Titles, author names, venues, dates and links are bibliographic facts about the papers, compiled from
the papers' own pages and public indexes.

## Abstracts: the licence of their source

`ABSTRACT_LICENSES.csv` (next to `data/` in each package) gives, for every work, whether its abstract is
included, its licence and its source, the page its text was taken from when that text replaced the one
the Atlas had recorded, what its summary is and under which licence, and any edit made. An abstract is
included only when its source licenses redistribution:

| Source of the abstract | Works | Licence | Terms read |
|---|---|---|---|
| arXiv (the work's arXiv metadata) | 6,238 | CC0 1.0 | [arXiv API Terms of Use](https://info.arxiv.org/help/api/tou.html): descriptive metadata, which includes the abstract, is CC0 1.0; [arXiv licences](https://info.arxiv.org/help/license/index.html) |
| PMLR (the paper's page on proceedings.mlr.press) | 43 | CC BY 4.0 | [PMLR publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.pdf) |
| ACL Anthology (ACL events, 2016 or later) | 31 | CC BY 4.0 | [ACL Anthology FAQ](https://aclanthology.org/faq/) |
| Atlas editorial text in place of an abstract | 43 | CC BY 4.0 | the Atlas's own content |
| Not included (`abstract` is `null`) | 331 | | see below |

For 374 of these works the text the Atlas had recorded could not be published, and the abstract is
instead the text of the work's arXiv record (337, fetched through the arXiv API) or of its PMLR page
(37); `text_url` in `ABSTRACT_LICENSES.csv` gives the page. That text was used only when its title
matches the work's title.

For the CC BY abstracts, attribute the paper: its title, its authors and its link (`title`, `authors`
and `url` in `works.jsonl`); for PMLR the link is to the paper's page on proceedings.mlr.press. Using
arXiv metadata does not mean this project is endorsed by arXiv.

The 331 abstracts left out are those whose text came through the Semantic Scholar API and has no openly
licensed replacement (126), those taken from conference, publisher or index pages that state no open
licence (191: NeurIPS, ICLR, COLM, AAMAS, USENIX, JMLR, Crossref, OpenAlex and others), five from ACL
workshops or sister-society events, for which the ACL licence may not apply, and nine for which an arXiv
or PMLR text was found but its title differs from the work's. These works keep their title, link, topics,
threads, vectors and, for some, a summary.

## Summaries: their own licence or the abstract's

Most summaries (`summary` in `abstracts.jsonl`) repeat the work's abstract: the whole of it, its first
sentences, or another version of it. Such a summary is not the Atlas's text: it carries the licence of
the abstract it repeats and follows the same rule. It is included with the abstract (5,996 works) and
left out with it (229 works; `summary` is `null`). Only the 457 summaries the Atlas wrote itself are its
own content (CC BY 4.0, above). Four summaries that were internal screening notes are left out.

## Citation links and counts: CC0 1.0 (OpenAlex)

`citations.csv` (55,641 links, each between two works of the library) and the per-work citation counts
(`citations` in `works.jsonl`, 6,568 of the 6,686 works) come from [OpenAlex](https://openalex.org),
fetched on 2026-12-11 through the OpenAlex works API. OpenAlex data is CC0 1.0
([About OpenAlex](https://openalex.org/about)). `MANIFEST.json` records the source, the fetch date and
the licence (`citations_source`, `citations_observed`, `citations_licence`). Credit it as: citation data
from [OpenAlex](https://openalex.org/about).

Each work was matched to its OpenAlex record by DOI, then by arXiv id, then by a nearly identical title
(with the year within one and a shared author surname); when a paper's arXiv preprint and its published
version are separate records there, both are used. A link is kept when one work's OpenAlex reference list
names another work of the library; references to papers outside the library are not kept. A count is the
number of citing works in all of OpenAlex on the fetch date (the larger count when a work has two
records). 24 OpenAlex records are each matched by two works of the library; both works carry that
record's links and count. The 118 works that could not be matched have no links, and their count is
`null`: unknown, not zero.

## Edits

E-mail addresses are removed from every published text and replaced by `[email removed]` (one abstract,
an author's contact address); the `edits` column of `ABSTRACT_LICENSES.csv` names the works changed.
No other wording is changed.

## Not included

- **Semantic Scholar's citation data.** The Atlas website's citation links and counts come from the
  [Semantic Scholar Academic Graph API](https://www.semanticscholar.org/product/api), whose
  [licence](https://api.semanticscholar.org/license) limits use of the data to the licensee and does not
  allow sharing it with third parties. They are not in this release; the OpenAlex links and counts above
  take their place, so links and counts here can differ from the website's.
- **Internal screening records** (pending review or out of scope): `outside.jsonl` is empty.
- **Sentences quoted from the papers' full text** behind the model-use records (`model_quotes.jsonl`).
- **The text model.** `text_model.safetensors`, `text_vocab.txt` and `text_config.json` are the files of
  [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT licence), fetched from
  their original release at install time (`fetch_text_model.py`).

## No endorsement

This project is not affiliated with or endorsed by arXiv, Semantic Scholar, the ACL, PMLR, OpenAlex, ROR
or any other source named here.
