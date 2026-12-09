"""Read-only queries over an Atlas snapshot.

Every function returns plain JSON-serialisable dicts. Nothing here contacts the
network or calls a model: what an agent gets back is data from the snapshot,
with denominators, unknowns and caveats stated explicitly.
"""

from __future__ import annotations

import calendar
import itertools
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .build import DB_NAME, MANIFEST_NAME, VECTORS_NAME, content_hash, date_parts, sha256_file
from .textenc import TEXT_FILES, TEXT_VECTORS_NAME, TextEncoder

# The fact files (see facts.py): research teams and model use, next to the data files.
RESEARCH_TEAMS_NAME = "research_teams.jsonl"
WORK_MODELS_NAME = "work_models.jsonl"
MODELS_NAME = "models.jsonl"
MODEL_QUOTES_NAME = "model_quotes.jsonl"     # optional: a package may leave the quoted sentences out
FACTS_INFO_NAME = "facts.json"
# What a model does in a work, in the order the site lists the roles.
MODEL_ROLES = ["subject", "agent", "judge", "attacker", "guard", "trained", "data", "embed", "baseline", "other"]

MODEL_FILTERS = ("models", "model_families", "open_weights", "model_roles")
FILTER_KEYS = {"ids", "topics", "topics_mode", "themes", "threads", "date_from", "date_to",
               "forms", "published", "has_code", "authors", "teams", "resource_kinds",
               "research_teams", "team_institutions", *MODEL_FILTERS}
DIRECTIONS = ("refs", "cited_by", "both")
MODEL_DIMENSIONS = ("model", "model_family", "open_weights", "model_role")
DIMENSIONS = ("topic", "theme", "form", "published", "has_code", "team", "resource_kind",
              "research_team", "team_institution", *MODEL_DIMENSIONS)
# Grouping by a dimension with many values lists only the values with the most works in the counted set.
TEAM_ROWS = 50
CAPPED_DIMENSIONS = ("team", "research_team", "team_institution", "model", "model_family")
TIME_BINS = ("year", "half", "quarter", "month")
FACETS = ("topic", "theme", "form", "year", "published", "has_code")

SCOPE = ("Research on the safety and security of AI agents: digital agents and, from scope policy v4, "
         "embodied or physical-world agents driven by a learned policy or foundation model. Broad LLM-safety "
         "work is included only when it has a concrete agentic setting, capability, risk, evaluation or "
         "mitigation.")

DEFINITIONS = {
    "work": "One included, non-withdrawn record whose exact first date (if known) is not after the cutoff; "
            "the same population as the site's topic guides.",
    "date": "First recorded date (usually arXiv v1 submission, otherwise the earliest official date); "
            "precision is day, month or year. It is not the formal publication date.",
    "topic": "Canonical topics (19, grouped into 8 themes) derived from screening-stage tags by the "
             "topic-taxonomy mapping. A work can have several topics or none.",
    "form": "Paper form: survey, position, benchmark, method, empirical, theory.",
    "published": "True when the record has official evidence of publication or acceptance (proceedings "
                 "catalogue or publisher record). False means unverified, not unpublished.",
    "has_code": "True when at least one linked resource is a code repository. False means none recorded.",
    "authors": "Author names as recorded, in the order of the paper. They are not searched by keyword "
               "queries; use the authors filter.",
    "team": "An affiliation recorded for a work: an organization (university, company, institute) or a "
            "research group. Names are as recorded and are not merged: one institution can appear under "
            "several names, and a group and its institution are separate teams. A work can have several "
            "teams or none recorded.",
    "resource": "An open resource linked to a work: a code repository, dataset, model, project page or other "
                "artifact. Recorded when found, not checked to be complete; a work can have several or none.",
}
# Given only when the data has the fact files.
FACT_DEFINITIONS = {
    "research_team": "A lead and the works of the library the lead signs. A lead is the last author of at least "
                     "four works (the exact rule is in research_teams.lead_rule). Most works belong to no research "
                     "team: that says the lead rule found none, not that nobody leads the work. This is the "
                     "site's team analysis; 'team' above is the affiliation written on the paper.",
    "model_use": "The models a work's authors use and what for (roles), as a language model listed them from the "
                 "paper's text: read in full for most works, from the abstract only for some. Not checked by "
                 "hand. A work without a record is not a work without models. The roles: subject (studied), "
                 "agent (drives the agent), judge, attacker, guard (guard or monitor), trained, data (generates "
                 "data), embed (retrieval vectors), baseline, other.",
}

KNOWN_LIMITS = [
    "Topic labels are not an exhaustive classification: a relevant work can lack the topic you filter on. "
    "Combine topic filters with text search, and check titles.",
    "Only papers screened into the agent-safety scope are present; absence here is not absence in the "
    "literature. Use outside search for adjacent fields or very recent work.",
    "Pending (needs review) and out-of-scope records are not included.",
    "Records come from automated screening and enrichment with recorded evidence; inclusion decisions by "
    "models are not manual reviews, and reported results are not reproduced.",
]

_DATE_ARG = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
_QUERY_TOKEN = re.compile(r'"([^"]*)"|(\()|(\))|([^\s()"]+)')
SORTS = ("relevance", "date", "citations")
MAX_LIMIT = 100
MAX_GET = 20
_WORD = re.compile(r"\w+")
# Words too common to tell works apart; any-word matching leaves them out of a phrasing.
STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how in into is it its of on or that the "
    "their there these this those to was were what when which who why with".split())


def name_words(name: str) -> frozenset[str]:
    """Words of a person's name, lower-cased and without accents, for comparing names."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return frozenset(_WORD.findall(plain.casefold()))
# bm25 column weights for works_fts(id, title, abstract, summary, aliases); title counts most.
_BM25 = "bm25(works_fts, 0.0, 3.0, 1.0, 1.0, 2.0)"


def fts_expression(query: str) -> str:
    """Turn a plain query into a safe FTS5 expression.

    Words are AND-ed; "quoted phrases", OR, NOT, parentheses and a trailing * (prefix) are kept.
    Punctuation inside a word (prompt-injection, gpt-4o) becomes a phrase of its parts.
    """
    toks = []
    for phrase, lp, rp, word in _QUERY_TOKEN.findall(query):
        if lp or rp:
            toks.append(lp or rp)
        elif word in ("OR", "AND", "NOT"):
            toks.append(word)
        else:
            text = phrase if phrase else word
            parts = re.findall(r"\w+", text)
            if parts:
                star = "*" if text.rstrip().endswith("*") else ""
                toks.append('"' + " ".join(parts) + '"' + star)
    # FTS5 only allows implicit AND between plain phrases; make every AND explicit.
    out = []
    for t in toks:
        if out and (out[-1] == ")" or out[-1].startswith('"')) and (t == "(" or t.startswith('"')):
            out.append("AND")
        out.append(t)
    return " ".join(out)


def any_expression(query: str) -> str:
    """A phrasing as an FTS5 expression that any one of its words (or "quoted phrases") satisfies.

    Operators (AND, OR, NOT, parentheses) and stopwords are dropped; a trailing * (prefix) is kept.
    Empty when nothing searchable is left.
    """
    parts = []
    for phrase, lp, rp, word in _QUERY_TOKEN.findall(query):
        if lp or rp or word in ("OR", "AND", "NOT"):
            continue
        text = phrase if phrase else word
        words = re.findall(r"\w+", text)
        if not words or (not phrase and len(words) == 1 and words[0].lower() in STOPWORDS):
            continue
        star = "*" if text.rstrip().endswith("*") else ""
        parts.append('"' + " ".join(words) + '"' + star)
    return " OR ".join(dict.fromkeys(parts))


class QueryError(ValueError):
    """Invalid arguments. The message is written for the calling agent."""


class SnapshotError(RuntimeError):
    """The snapshot is missing, incomplete or does not match its manifest."""


class Snapshot:
    def __init__(self, path: str | Path, verify: bool = True, text_dir: str | Path | None = None,
                 facts_dir: str | Path | None = None):
        path = Path(path)
        if not (path / DB_NAME).is_file() or not (path / MANIFEST_NAME).is_file():
            raise SnapshotError(f"no snapshot at {path}")
        self.path = path
        self.manifest = json.loads((path / MANIFEST_NAME).read_text())
        # immutable: a snapshot never changes, and taking file locks hangs on the shared NFS mount
        self.conn = sqlite3.connect(f"file:{quote(str(path / DB_NAME))}?immutable=1", uri=True)
        self.conn.row_factory = sqlite3.Row
        if verify and content_hash(self.conn) != self.manifest["content_hash"]:
            raise SnapshotError(f"snapshot at {path} does not match its manifest content hash")
        for name, rec in self.manifest.get("files", {}).items():
            if verify and (not (path / name).is_file() or sha256_file(path / name) != rec["sha256"]):
                raise SnapshotError(f"snapshot at {path}: {name} is missing or does not match its manifest hash")
        self.release = self.manifest["release"]
        # Fields a snapshot rebuilt from the text data files does not carry (see datafiles.py).
        # Queries refuse them and results leave them out, instead of answering with blanks.
        self.absent = set(self.manifest.get("absent_fields", []))
        q = self.conn.execute
        self.themes = [dict(r) for r in q("SELECT theme, label FROM themes ORDER BY position")]
        self.topic_theme = {r["topic"]: r["theme"] for r in q("SELECT topic, theme FROM topics")}
        self.topics = [r["topic"] for r in q(
            "SELECT t.topic FROM topics t JOIN themes h ON t.theme = h.theme ORDER BY h.position, t.position")]
        self.forms = [dict(r) for r in q("SELECT form, label FROM forms ORDER BY position")]
        self.works = {r["id"]: dict(r) for r in q(
            "SELECT id, title, url, date, date_precision, date_start, date_end, year, half, quarter, month, "
            "form, published, has_code, venue, citations, arxiv_id, doi FROM works")}
        self.by_arxiv = {w["arxiv_id"]: i for i, w in self.works.items() if w["arxiv_id"]}
        self.by_doi = {w["doi"]: i for i, w in self.works.items() if w["doi"]}
        self.work_topics: dict[str, list[str]] = {i: [] for i in self.works}
        for r in q("SELECT id, topic FROM work_topics ORDER BY id, topic"):
            self.work_topics[r["id"]].append(r["topic"])
        # Format 2 data: citations, threads, vectors. Absent from format 1 snapshots.
        self.format = self.manifest.get("format", 1)
        self.refs: dict[str, list[str]] = {}       # work -> works it cites
        self.cited_by: dict[str, list[str]] = {}   # work -> works citing it
        self.threads: dict[str, dict] = {}
        self.thread_works: dict[str, dict[str, str]] = {}   # thread -> {work: role}
        if self.format >= 2:
            for r in q("SELECT src, dst FROM citations ORDER BY src, dst"):
                self.refs.setdefault(r["src"], []).append(r["dst"])
                self.cited_by.setdefault(r["dst"], []).append(r["src"])
            for r in q("SELECT id, topic, label, median_year, unclustered FROM threads ORDER BY id"):
                self.threads[r["id"]] = dict(r)
                self.thread_works[r["id"]] = {}
            for r in q("SELECT thread, id, role FROM work_threads ORDER BY thread, id"):
                self.thread_works[r["thread"]][r["id"]] = r["role"]
        # Authors, teams and open resources of each work. The links are kept in the work's record.
        self.teams = {r["id"]: dict(r) for r in q("SELECT id, name, type FROM teams ORDER BY id")}
        self.resources = {r["id"]: dict(r) for r in q("SELECT id, kind, title, url FROM resources ORDER BY id")}
        self.work_authors: dict[str, list[str]] = {}
        self.work_teams: dict[str, list[str]] = {}
        self.work_resources: dict[str, list[str]] = {}
        self.team_works: dict[str, list[str]] = {t: [] for t in self.teams}
        self.resource_works: dict[str, list[str]] = {r: [] for r in self.resources}
        for r in q("SELECT id, json_extract(record, '$.authors') AS a, json_extract(record, '$.teams') AS t, "
                   "json_extract(record, '$.resources') AS r FROM works ORDER BY id"):
            wid = r["id"]
            self.work_authors[wid] = [a for a in json.loads(r["a"] or "[]") if isinstance(a, str)]
            self.work_teams[wid] = sorted({t for t in json.loads(r["t"] or "[]") if t in self.teams})
            self.work_resources[wid] = sorted({x for x in json.loads(r["r"] or "[]") if x in self.resources})
            for t in self.work_teams[wid]:
                self.team_works[t].append(wid)
            for x in self.work_resources[wid]:
                self.resource_works[x].append(wid)
        self.team_names: dict[str, list[str]] = {}     # case-folded name -> ids of the teams recorded under it
        for tid, t in self.teams.items():
            self.team_names.setdefault((t["name"] or "").casefold(), []).append(tid)
        self.resource_kinds = sorted({x["kind"] for x in self.resources.values() if x["kind"]})
        self._author_words: dict[str, list[frozenset[str]]] | None = None
        self.row = {wid: i for i, wid in enumerate(sorted(self.works))}   # row of each work in the vector file
        self._vectors = None
        # Where the text model and the works' text vectors are (see textenc.py): next to the data files
        # the snapshot was rebuilt from, else in the snapshot directory. Only matching by text needs them.
        self.text_dir = Path(text_dir) if text_dir is not None else path
        self._text = None
        # Where the fact files are (see facts.py): given, else where the text files are looked for, which
        # is the data directory when the snapshot was rebuilt from data files.
        self.facts_dir = Path(facts_dir) if facts_dir is not None else self.text_dir
        self._load_facts()

    def _load_facts(self) -> None:
        """Research teams and model use, when the fact files are there; empty otherwise."""
        self.facts: dict | None = None
        self.research_teams: dict[str, dict] = {}
        self.work_research_teams: dict[str, list[str]] = {i: [] for i in self.works}
        self.models: dict[str, dict] = {}
        self.work_models: dict[str, list[dict]] = {}     # only works with a model record
        self._research_team_names: dict[str, list[str]] = {}
        self._institution_teams: dict[str, list[str]] = {}
        self._model_names: dict[str, list[str]] = {}
        self._model_families: dict[str, str] = {}        # case-folded family -> family as written
        self._quotes: dict[str, list[dict]] | None = None
        d = self.facts_dir
        names = [RESEARCH_TEAMS_NAME, WORK_MODELS_NAME, MODELS_NAME]
        if not any((d / n).is_file() for n in names):
            return
        missing = [n for n in names if not (d / n).is_file()]
        if missing:
            raise SnapshotError(f"the fact files at {d} are incomplete: {missing} missing")

        def rows(name: str) -> list[dict]:
            with open(d / name, encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]

        info = self.manifest.get("facts")
        if info is None and (d / FACTS_INFO_NAME).is_file():
            info = json.loads((d / FACTS_INFO_NAME).read_text(encoding="utf-8"))
        if not info or info.get("release") != self.release:
            raise SnapshotError(f"the fact files at {d} are for release {(info or {}).get('release')}; the snapshot "
                                f"is {self.release}")
        self.facts = info
        for t in rows(RESEARCH_TEAMS_NAME):
            self.research_teams[t["id"]] = t
            for name in [t["lead"], *t["lead_aliases"]]:
                self._research_team_names.setdefault(name.casefold(), []).append(t["id"])
            if t["institution"]:
                self._institution_teams.setdefault(t["institution"].casefold(), []).append(t["id"])
            for wid in t["works"]:
                if wid not in self.works:
                    raise SnapshotError(f"{RESEARCH_TEAMS_NAME}: team {t['id']} lists {wid}, which is not a work")
                self.work_research_teams[wid].append(t["id"])
        for m in rows(MODELS_NAME):
            self.models[m["id"]] = m
            self._model_names.setdefault(m["label"].casefold(), []).append(m["id"])
            self._model_families.setdefault(m["family"].casefold(), m["family"])
        for w in rows(WORK_MODELS_NAME):
            if w["id"] not in self.works or any(e["model"] not in self.models for e in w["models"]):
                raise SnapshotError(f"{WORK_MODELS_NAME}: {w['id']} is not a work, or names a model not in "
                                    f"{MODELS_NAME}")
            self.work_models[w["id"]] = w["models"]

    # ---- helpers -------------------------------------------------------

    def _envelope(self, body: dict) -> dict:
        return {"snapshot": self.release, **body}

    @property
    def has_citations(self) -> bool:
        """True when the library holds at least one citation link between its works.

        A public release can leave the citation data out (its source does not allow sharing it); then
        citation commands return nothing, and say why."""
        return bool(self.refs)

    def _need_format_2(self, what: str) -> None:
        if self.format < 2:
            raise QueryError(f"{what} is not available: snapshot {self.release} is format 1, built before "
                             "citations, threads and vectors were added. Use a snapshot rebuilt with the "
                             "current atlas-query.")

    def _refuse_absent(self, field: str) -> None:
        if field in self.absent:
            raise QueryError(f"'{field}' is not available: the data files of this package do not record it "
                             f"(fields left out: {sorted(self.absent)})")

    def _present(self, item: dict) -> dict:
        return {k: v for k, v in item.items() if k not in self.absent}

    def _vector_matrix(self) -> np.ndarray:
        if self._vectors is None:
            self._need_format_2("semantic similarity")
            vec = np.load(self.path / VECTORS_NAME, allow_pickle=False)
            if vec.shape[0] != len(self.works):
                raise SnapshotError(f"{VECTORS_NAME} has {vec.shape[0]} rows for {len(self.works)} works")
            self._vectors = vec
        return self._vectors

    def _resolve_all(self, ids, what: str = "ids") -> list[str]:
        """Work ids for a list of work ids, arXiv ids or DOIs, without duplicates, in the given order."""
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise QueryError(f"{what} must be a non-empty list of work ids")
        resolved = [self._resolve(i) for i in ids]
        missing = [i for i, r in zip(ids, resolved) if r is None]
        if missing:
            raise QueryError(f"{len(missing)} of {len(ids)} {what} are not in this snapshot (pending review, out of "
                             f"scope, newer than the cutoff, or never collected): {missing[:10]}")
        return list(dict.fromkeys(resolved))

    def _text_index(self) -> tuple[np.ndarray, TextEncoder]:
        """The works' text vectors and the encoder that places a text among them; loaded on first use."""
        if self._text is None:
            missing = [n for n in TEXT_FILES if not (self.text_dir / n).is_file()]
            if missing:
                raise QueryError(
                    "matching by text is not available: the text model files are not in this data "
                    f"({', '.join(missing)} missing from {self.text_dir}). Everything else works: use "
                    "match_keyword to find a few relevant papers, then match_similar with them as seeds.")
            matrix = np.load(self.text_dir / TEXT_VECTORS_NAME, allow_pickle=False)
            if matrix.ndim != 2 or matrix.shape[0] != len(self.works):
                raise SnapshotError(f"{TEXT_VECTORS_NAME} has shape {matrix.shape} for {len(self.works)} works")
            self._text = (matrix, TextEncoder(self.text_dir))
        return self._text

    def _rank(self, query: np.ndarray, k: int, filters: dict | None, exclude: set[str],
              matrix: np.ndarray | None = None) -> tuple[list, dict, int]:
        """Top k of the filtered pool by dot product with query: (pairs, dropped date counts, pool size).

        matrix: the vectors to rank in, one row per work; default is the works' embedding vectors."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryError("k must be a positive integer: similarity is a ranking, so say how many to take")
        pool, dropped = self._select(self._normalize_filters(filters))
        pool = [i for i in pool if i not in exclude]
        if matrix is None:
            matrix = self._vector_matrix()
        scores = matrix[[self.row[i] for i in pool]] @ query if pool else np.zeros(0)
        pairs = sorted(((i, round(float(s), 4)) for i, s in zip(pool, scores)), key=lambda p: (-p[1], p[0]))
        return pairs[:k], dropped, len(pool)

    def _similar_to_works(self, ids, k: int, filters: dict | None) -> tuple[list, dict, int, list[str]]:
        seeds = self._resolve_all(ids, "seed ids")
        # Mean of the seeds' vectors: the score of a work is its mean cosine similarity to the seeds.
        query = self._vector_matrix()[[self.row[i] for i in seeds]].mean(axis=0)
        return (*self._rank(query, k, filters, set(seeds)), seeds)

    def _similar_to_text(self, text: str, k: int, filters: dict | None) -> tuple[list, dict, int]:
        if not isinstance(text, str) or not text.strip():
            raise QueryError("text must be a non-empty string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryError("k must be a positive integer: similarity is a ranking, so say how many to take")
        matrix, encoder = self._text_index()
        return self._rank(encoder.query(text), k, filters, set(), matrix)

    def _check_values(self, key: str, values, allowed: list[str]) -> list[str]:
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise QueryError(f"filter '{key}' must be a list of strings")
        bad = [v for v in values if v not in allowed]
        if bad:
            raise QueryError(f"unknown {key} {bad}; valid values: {allowed}")
        return values

    def _team_ids(self, value: str) -> list[str]:
        """Ids of the teams a filter value names: a team id, or a name as recorded (case-insensitive)."""
        if value in self.teams:
            return [value]
        found = self.team_names.get(value.strip().casefold())
        if found:
            return found
        near = sorted({t["name"] for t in self.teams.values() if value.strip().casefold() in t["name"].casefold()})
        hint = (f"; {len(near)} recorded names contain it, e.g. {near[:10]}" if near and value.strip() else
                "; team names are matched whole, as recorded (see overview with group_by ['team'])")
        raise QueryError(f"no team is recorded under the id or name {value!r}{hint}")

    def _need_facts(self, what: str) -> None:
        if self.facts is None:
            raise QueryError(f"{what} is not available: this data has no research team and model files "
                             f"({RESEARCH_TEAMS_NAME}, {WORK_MODELS_NAME}, {MODELS_NAME})")

    @staticmethod
    def _near(value: str, names) -> str:
        near = sorted({n for n in names if n and value.strip().casefold() in n.casefold()})
        return f"; {len(near)} recorded names contain it, e.g. {near[:10]}" if near and value.strip() else ""

    def _research_team_ids(self, value: str) -> list[str]:
        """Ids of the research teams a filter value names: a team id, or the lead's name (or a recorded alias)."""
        if value in self.research_teams:
            return [value]
        found = self._research_team_names.get(value.strip().casefold())
        if found:
            return found
        hint = self._near(value, [t["lead"] for t in self.research_teams.values()])
        raise QueryError(f"no research team has the id or the lead {value!r}{hint}; leads are matched by their whole "
                         f"name (see {RESEARCH_TEAMS_NAME}, or overview with group_by ['research_team'])")

    def _institution_team_ids(self, value: str) -> list[str]:
        found = self._institution_teams.get(value.strip().casefold())
        if found:
            return found
        hint = self._near(value, [t["institution"] for t in self.research_teams.values()])
        raise QueryError(f"no research team has {value!r} as its institution{hint}; institutions are matched by "
                         "their whole name (see overview with group_by ['team_institution'])")

    def _model_ids(self, value: str) -> list[str]:
        """Ids of the models a value names: an id of models.jsonl, or a label (case-insensitive)."""
        if value in self.models:
            return [value]
        found = self._model_names.get(value.strip().casefold())
        if found:
            return found
        hint = self._near(value, [m["label"] for m in self.models.values()])
        raise QueryError(f"no model has the id or label {value!r}{hint}; a model is one line of {MODELS_NAME} (a "
                         "generation such as 'GPT-4o', which covers GPT-4o-mini), see overview with group_by ['model']")

    def _model_filter(self, filters: dict):
        """A test of one model entry of a work against the model filters, or None when there are none.

        The model filters apply together to one entry: {"model_families": ["GPT"], "model_roles": ["judge"]}
        selects works where a GPT model is the judge, not works with some GPT model and some judge.
        """
        if not set(MODEL_FILTERS) & set(filters):
            return None
        ids = ({m for v in filters["models"] for m in self._model_ids(v)} if "models" in filters else None)
        families = ({self._model_families[v.casefold()] for v in filters["model_families"]}
                    if "model_families" in filters else None)
        roles = set(filters.get("model_roles", []))
        is_open = filters.get("open_weights")

        def ok(entry: dict) -> bool:
            model = self.models[entry["model"]]
            return ((ids is None or entry["model"] in ids) and (families is None or model["family"] in families)
                    and (not roles or bool(roles & set(entry["roles"])))
                    and (is_open is None or model["open_weights"] is is_open))
        return ok

    def _coverage_notes(self, filters: dict, dims=()) -> list[str]:
        """What the fact files cover, for a result that used them."""
        notes = []
        if self.facts is None:
            return notes
        if {"research_teams", "team_institutions"} & set(filters) or {"research_team", "team_institution"} & set(dims):
            t = self.facts["research_teams"]
            notes.append(f"Research teams: {t['teams']} leads, with {t['works_with_team']:,} of the library's "
                         f"{len(self.works):,} works. A team is a lead and the works the lead signs; a work with no "
                         "research team is a work for which the lead rule found none (in 'unknown' when grouping, "
                         "left out by these filters), not a work that nobody leads.")
        if set(MODEL_FILTERS) & set(filters) or set(MODEL_DIMENSIONS) & set(dims):
            u = self.facts["model_use"]
            years = u.get("years") or []
            notes.append(f"Model use covers part of the library: {u['works_with_models']:,} of {len(self.works):,} "
                         f"works have a model record ({years[0] if years else '?'} to {years[-1] if years else '?'}; "
                         f"the reader read {u['works_read_in_full']:,} works in full and "
                         f"{u['works_read_from_abstract_only']:,} from the abstract only, and which is not recorded "
                         "per work). A work without a record is not a work that uses no model: it is left out "
                         "by a model filter and counted in 'unknown' when grouping by a model dimension. Shares "
                         "should use the works with a record as the denominator, and say so.")
            notes.append("A model record says the authors use the model in the role given, as a language model "
                         "listed it from the paper's text; it is not checked by hand. `model_quotes` gives the "
                         "sentence it was read from.")
        if len(set(MODEL_FILTERS) & set(filters)) > 1:
            notes.append("The model filters apply together to one model of a work: a work matches when one of "
                         "its models satisfies all of them.")
        return notes

    def _author_match(self, wid: str, wanted: list[frozenset[str]]) -> bool:
        if self._author_words is None:
            self._author_words = {w: [name_words(a) for a in names] for w, names in self.work_authors.items()}
        return any(want <= have for want in wanted for have in self._author_words[wid])

    def _normalize_filters(self, filters: dict | None) -> dict:
        filters = dict(filters or {})
        unknown = set(filters) - FILTER_KEYS
        if unknown:
            raise QueryError(f"unknown filter keys {sorted(unknown)}; valid keys: {sorted(FILTER_KEYS)}")
        for key in sorted(set(filters) & self.absent):
            self._refuse_absent(key)
        out = {}
        if "ids" in filters:
            ids = filters["ids"]
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise QueryError("filter 'ids' must be a list of work ids")
            out["ids"] = ids
        if "topics" in filters:
            out["topics"] = self._check_values("topics", filters["topics"], self.topics)
            mode = filters.get("topics_mode", "any")
            if mode not in ("any", "all"):
                raise QueryError("topics_mode must be 'any' or 'all'")
            out["topics_mode"] = mode
        elif "topics_mode" in filters:
            raise QueryError("topics_mode needs topics")
        if "themes" in filters:
            out["themes"] = self._check_values("themes", filters["themes"], [t["theme"] for t in self.themes])
        if "threads" in filters:
            self._need_format_2("the threads filter")
            threads = filters["threads"]
            if isinstance(threads, str):
                threads = [threads]
            if not isinstance(threads, list) or not all(isinstance(t, str) for t in threads):
                raise QueryError("filter 'threads' must be a list of thread ids")
            bad = [t for t in threads if t not in self.threads]
            if bad:
                raise QueryError(f"unknown threads {bad}; thread ids look like '00-01', see list_threads")
            out["threads"] = threads
        if "forms" in filters:
            out["forms"] = self._check_values("forms", filters["forms"], [f["form"] for f in self.forms])
        if "resource_kinds" in filters:
            out["resource_kinds"] = self._check_values("resource_kinds", filters["resource_kinds"],
                                                       self.resource_kinds)
        for key in ("authors", "teams"):
            if key in filters:
                values = [filters[key]] if isinstance(filters[key], str) else filters[key]
                if (not isinstance(values, list) or not values
                        or not all(isinstance(v, str) and name_words(v) for v in values)):
                    raise QueryError(f"filter '{key}' must be a non-empty list of names"
                                     + (" or team ids" if key == "teams" else ""))
                if key == "teams":
                    for v in values:
                        self._team_ids(v)   # an unknown team is refused here, with the names near it
                out[key] = values
        for key, resolve in (("research_teams", self._research_team_ids),
                             ("team_institutions", self._institution_team_ids), ("models", self._model_ids)):
            if key in filters:
                self._need_facts(f"the {key} filter")
                values = [filters[key]] if isinstance(filters[key], str) else filters[key]
                if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
                    raise QueryError(f"filter '{key}' must be a non-empty list of names or ids")
                for v in values:
                    resolve(v)      # an unknown name is refused here, with the names near it
                out[key] = values
        if "model_families" in filters:
            self._need_facts("the model_families filter")
            values = [filters["model_families"]] if isinstance(filters["model_families"], str) else filters["model_families"]
            if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
                raise QueryError("filter 'model_families' must be a non-empty list of family names")
            for v in values:
                if v.casefold() not in self._model_families:
                    raise QueryError(f"no model family is named {v!r}{self._near(v, self._model_families.values())}; "
                                     "see overview with group_by ['model_family']")
            out["model_families"] = [self._model_families[v.casefold()] for v in values]
        if "model_roles" in filters:
            self._need_facts("the model_roles filter")
            out["model_roles"] = self._check_values("model_roles", filters["model_roles"], MODEL_ROLES)
        if "open_weights" in filters:
            self._need_facts("the open_weights filter")
        for key in ("published", "has_code", "open_weights"):
            if key in filters:
                if not isinstance(filters[key], bool):
                    raise QueryError(f"filter '{key}' must be true or false")
                out[key] = filters[key]
        for key in ("date_from", "date_to"):
            if key in filters:
                v = filters[key]
                if not isinstance(v, str) or not _DATE_ARG.match(v):
                    raise QueryError(f"{key} must be YYYY, YYYY-MM or YYYY-MM-DD")
                out[key] = v
        return out

    @staticmethod
    def _bound(value: str, end: bool) -> str:
        """Expand YYYY or YYYY-MM to the first or last day it covers."""
        if len(value) == 10:
            return value
        if len(value) == 4:
            return f"{value}-12-31" if end else f"{value}-01-01"
        return f"{value}-31" if end else f"{value}-01"  # string comparison only needs an upper bound

    def _match(self, query: str) -> tuple[str, dict[str, float]]:
        """FTS expression and {id: relevance score} for a text query (higher is better)."""
        if not isinstance(query, str) or not query.strip():
            raise QueryError("query must be a non-empty string")
        expr = fts_expression(query)
        if not expr:
            raise QueryError("query has no searchable words")
        try:
            rows = self.conn.execute(
                f"SELECT id, {_BM25} AS s FROM works_fts WHERE works_fts MATCH ?", (expr,)).fetchall()
        except sqlite3.OperationalError as e:
            raise QueryError(f"could not parse query {query!r} (as {expr!r}): {e}. Words are AND-ed; "
                             "use OR between alternatives, double quotes for phrases, * for a prefix.")
        return expr, {r["id"]: round(-r["s"], 4) for r in rows}

    def _keyword_ranked(self, query: str, k: int, filters: dict | None) -> tuple[list, dict, int, str]:
        """Any-word matches of the filtered pool, best first: (top k pairs, dropped date counts, matches, expression)."""
        if not isinstance(query, str) or not query.strip():
            raise QueryError("query must be a non-empty string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryError("k must be a positive integer: any-word matching is a ranking, so say how many to take")
        expr = any_expression(query)
        if not expr:
            raise QueryError(f"query {query!r} has no searchable words (operators and very common words are "
                             "left out when any word may match)")
        f = self._normalize_filters(filters)
        try:
            rows = self.conn.execute(
                f"SELECT id, {_BM25} AS s FROM works_fts WHERE works_fts MATCH ?", (expr,)).fetchall()
        except sqlite3.OperationalError as e:
            raise QueryError(f"could not search for {query!r} (as {expr!r}): {e}")
        pool, dropped = self._select(f) if f else (None, {"date_unknown": 0, "date_too_coarse": 0})
        keep = set(pool) if pool is not None else None
        pairs = sorted(((r["id"], round(-r["s"], 4)) for r in rows if keep is None or r["id"] in keep),
                       key=lambda p: (-p[1], p[0]))
        return pairs[:k], dropped, len(pairs), expr

    def _select(self, filters: dict, query: str | None = None) -> tuple[list[str], dict]:
        """Ids of works matching normalized filters, and counts of works dropped for unclear dates."""
        lo = self._bound(filters["date_from"], False) if "date_from" in filters else None
        hi = self._bound(filters["date_to"], True) if "date_to" in filters else None
        id_set = set(filters["ids"]) if "ids" in filters else None
        topics = set(filters.get("topics", []))
        themes = set(filters.get("themes", []))
        forms = set(filters.get("forms", []))
        # a work matches a thread as a member or as an attached work
        in_threads = ({w for t in filters["threads"] for w in self.thread_works[t]}
                      if "threads" in filters else None)
        # a work matches when any of the named teams is recorded for it, however many of them are
        in_teams = ({w for v in filters["teams"] for t in self._team_ids(v) for w in self.team_works[t]}
                    if "teams" in filters else None)
        kinds = set(filters.get("resource_kinds", []))
        authors = [name_words(a) for a in filters.get("authors", [])]
        # a work matches when it belongs to any of the named research teams (or teams of the named institutions)
        in_research = None
        for key, resolve in (("research_teams", self._research_team_ids),
                             ("team_institutions", self._institution_team_ids)):
            if key in filters:
                got = {w for v in filters[key] for t in resolve(v) for w in self.research_teams[t]["works"]}
                in_research = got if in_research is None else in_research & got
        model_ok = self._model_filter(filters)
        dropped = {"date_unknown": 0, "date_too_coarse": 0, "coverage": self._coverage_notes(filters)}
        matched = self._match(query)[1] if query is not None else None
        keep = []
        for wid, w in self.works.items():
            if id_set is not None and wid not in id_set:
                continue
            if matched is not None and wid not in matched:
                continue
            if in_threads is not None and wid not in in_threads:
                continue
            if in_teams is not None and wid not in in_teams:
                continue
            if in_research is not None and wid not in in_research:
                continue
            if model_ok is not None and not any(model_ok(e) for e in self.work_models.get(wid, ())):
                continue
            if kinds and not kinds & {self.resources[r]["kind"] for r in self.work_resources[wid]}:
                continue
            if authors and not self._author_match(wid, authors):
                continue
            wt = set(self.work_topics[wid])
            if topics:
                if filters["topics_mode"] == "all" and not topics <= wt:
                    continue
                if filters["topics_mode"] == "any" and not topics & wt:
                    continue
            if themes and not themes & {self.topic_theme[t] for t in wt}:
                continue
            if forms and w["form"] not in forms:
                continue
            if "published" in filters and bool(w["published"]) != filters["published"]:
                continue
            if "has_code" in filters and bool(w["has_code"]) != filters["has_code"]:
                continue
            if lo or hi:
                if not w["date_start"]:
                    dropped["date_unknown"] += 1
                    continue
                if (lo and w["date_end"] < lo) or (hi and w["date_start"] > hi):
                    continue
                if (lo and w["date_start"] < lo) or (hi and w["date_end"] > hi):
                    dropped["date_too_coarse"] += 1
                    continue
            keep.append(wid)
        keep.sort()
        return keep, dropped

    def _values(self, wid: str, dim: str, model_ok=None) -> list:
        """Values of a work on a dimension. model_ok: the model filters in force (see _model_filter); the
        model dimensions then count only the models of the work that satisfy them."""
        w = self.works[wid]
        if dim == "research_team":
            return list(self.work_research_teams[wid])
        if dim == "team_institution":
            return sorted({self.research_teams[t]["institution"] for t in self.work_research_teams[wid]} - {None})
        if dim in MODEL_DIMENSIONS:
            entries = [e for e in self.work_models.get(wid, ()) if model_ok is None or model_ok(e)]
            if dim == "model":
                return sorted({e["model"] for e in entries})
            if dim == "model_family":
                return sorted({self.models[e["model"]]["family"] for e in entries})
            if dim == "model_role":
                found = {r for e in entries for r in e["roles"]}
                return [r for r in MODEL_ROLES if r in found]
            return sorted({self.models[e["model"]]["open_weights"] for e in entries} - {None})
        if dim == "topic":
            return list(self.work_topics[wid])
        if dim == "theme":
            return sorted({self.topic_theme[t] for t in self.work_topics[wid]})
        if dim == "form":
            return [w["form"]] if w["form"] else []
        if dim in ("published", "has_code"):
            return [bool(w[dim])]
        if dim == "team":
            return list(self.work_teams[wid])
        if dim == "resource_kind":
            return sorted({self.resources[r]["kind"] for r in self.work_resources[wid]} - {None})
        if dim in TIME_BINS:
            return [w[dim]] if w[dim] is not None else []
        raise AssertionError(dim)

    def _partial_bin_note(self, time_bin: str, present: set) -> list[str]:
        """Warn when the bin that contains the cutoff is listed but not complete."""
        cutoff = self.manifest["cutoff"]
        parts = date_parts(cutoff, cutoff)
        key = parts[time_bin]
        y, mo = int(cutoff[:4]), int(cutoff[5:7])
        last_month = {"year": 12, "half": 6 if mo <= 6 else 12, "quarter": ((mo - 1) // 3 + 1) * 3, "month": mo}[time_bin]
        bin_end = f"{y}-{last_month:02d}-{calendar.monthrange(y, last_month)[1]:02d}"
        if key in present and cutoff < bin_end:
            return [f"The {key} bin is incomplete: data run only to the cutoff {cutoff}. "
                    "Do not compare it directly with complete bins."]
        return []

    @staticmethod
    def _date_notes(dropped: dict) -> list[str]:
        notes = []
        if dropped["date_too_coarse"]:
            notes.append(f"{dropped['date_too_coarse']} works were left out because their recorded date "
                         "(year or month only) cannot be placed relative to date_from/date_to.")
        if dropped["date_unknown"]:
            notes.append(f"{dropped['date_unknown']} works were left out because they have no recorded date.")
        return notes + list(dropped.get("coverage", []))     # what the fact files cover, when a filter used them

    # ---- tools ---------------------------------------------------------

    def dataset_info(self) -> dict:
        m = self.manifest
        return self._envelope({
            "release": m["release"],
            "cutoff": m["cutoff"],
            "scope_policy": m["scope_policy"],
            "scope": SCOPE,
            "content_hash": m["content_hash"][:16],
            "counts": m["counts"],
            "themes": [{"theme": t["theme"], "label": t["label"],
                        "topics": [x for x in self.topics if self.topic_theme[x] == t["theme"]]}
                       for t in self.themes],
            "forms": self.forms,
            **self._teams_and_resources(),
            **self._facts_summary(),
            "definitions": {**self._present(DEFINITIONS), **(FACT_DEFINITIONS if self.facts else {})},
            "known_limits": KNOWN_LIMITS,
        })

    def _teams_and_resources(self) -> dict:
        """Sizes of the team and resource lists, for dataset_info; nothing for a field the data lacks."""
        def tally(values) -> dict:
            counts: dict[str, int] = {}
            for v in values:
                counts[v or "unknown"] = counts.get(v or "unknown", 0) + 1
            return dict(sorted(counts.items()))
        return self._present({
            "teams": {"total": len(self.teams), "by_type": tally(t["type"] for t in self.teams.values())},
            "resources": {"total": len(self.resources),
                          "by_kind": tally(r["kind"] for r in self.resources.values())}})

    def _facts_summary(self) -> dict:
        """What the fact files hold and cover, for dataset_info; nothing when the data has none."""
        if self.facts is None:
            return {}
        t, u = self.facts["research_teams"], self.facts["model_use"]
        return {
            "research_teams": {"total": t["teams"], "works_with_team": t["works_with_team"],
                               "works_without_team": t["works_without_team"], "lead_rule": t["lead_rule"]},
            "model_use": {"works_with_models": u["works_with_models"],
                          "works_without_record": u["works_without_record"],
                          "works_read_in_full": u["works_read_in_full"],
                          "works_read_from_abstract_only": u["works_read_from_abstract_only"],
                          "years": u.get("years"), "reader": u.get("reader"), "extracted": u.get("extracted"),
                          "uses": u["uses"], "models": u["models"], "models_by_listing": u["models_by_listing"],
                          "roles": MODEL_ROLES,
                          "quotes_in_this_data": (self.facts_dir / MODEL_QUOTES_NAME).is_file()}}

    def list_facets(self, facet: str, filters: dict | None = None, query: str | None = None) -> dict:
        if facet not in FACETS:
            raise QueryError(f"unknown facet '{facet}'; valid facets: {list(FACETS)}")
        self._refuse_absent(facet)
        f = self._normalize_filters(filters)
        ids, dropped = self._select(f, query)
        dim = facet
        counts: dict = {}
        unknown = 0
        for wid in ids:
            vals = self._values(wid, dim)
            if not vals:
                unknown += 1
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
        if facet == "topic":
            vocab = self.topics
        elif facet == "theme":
            vocab = [t["theme"] for t in self.themes]
        elif facet == "form":
            vocab = [x["form"] for x in self.forms]
        elif facet in ("published", "has_code"):
            vocab = [True, False]
        else:
            vocab = sorted(counts)
        values = [{"value": v, "n": counts.get(v, 0)} for v in vocab]
        if facet != "year":
            values.sort(key=lambda r: -r["n"])  # stable: ties keep vocabulary order
        notes = []
        if facet in ("topic", "theme"):
            notes.append("Memberships overlap: value counts can sum to more than the denominator.")
        if unknown:
            notes.append(f"{unknown} works have no {facet}; they are counted in 'unknown', not as zero.")
        if facet == "year":
            notes += self._partial_bin_note("year", {v["value"] for v in values})
        notes += self._date_notes(dropped)
        return self._envelope({"facet": facet, "filters": f, "query": query, "denominator": len(ids),
                               "values": values, "unknown": unknown, "notes": notes})

    def count_works(self, filters: dict | None = None, query: str | None = None,
                    group_by: list[str] | None = None, time_bin: str | None = None) -> dict:
        group_by = list(group_by or [])
        if len(group_by) > 2:
            raise QueryError("group_by takes at most 2 dimensions (time_bin adds a third)")
        bad = [d for d in group_by if d not in DIMENSIONS]
        if bad or len(set(group_by)) != len(group_by):
            raise QueryError(f"group_by must be distinct values from {list(DIMENSIONS)}")
        if time_bin is not None and time_bin not in TIME_BINS:
            raise QueryError(f"time_bin must be one of {list(TIME_BINS)}")
        for d in group_by:
            self._refuse_absent({"team": "teams", "resource_kind": "resources"}.get(d, d))
            if d in ("research_team", "team_institution", *MODEL_DIMENSIONS):
                self._need_facts(f"grouping by {d}")
        f = self._normalize_filters(filters)
        ids, dropped = self._select(f, query)
        dims = group_by + ([time_bin] if time_bin else [])
        model_ok = self._model_filter(f)
        dropped["coverage"] = self._coverage_notes(f, dims)
        values_of = {wid: [self._values(wid, d, model_ok) for d in dims] for wid in ids} if dims else {}

        cells: dict[tuple, int] = {}
        unknown = {d: 0 for d in dims}
        for wid in ids:
            value_lists = values_of[wid] if dims else []
            for d, vals in zip(dims, value_lists):
                if not vals:
                    unknown[d] += 1
            if dims and not all(value_lists):
                continue
            for combo in itertools.product(*value_lists):
                cells[combo] = cells.get(combo, 0) + 1
        rows = [{**dict(zip(dims, k)), "n": n} for k, n in sorted(cells.items(), key=lambda kv: kv[0])]

        notes = []
        extra = {}
        if {"team", "resource_kind"} & set(dims):
            extra["unit"] = "distinct works"
            notes.append("Every n is a number of distinct works. A work with several teams, or with resources of "
                         "several kinds, is counted once under each (and once only, however many of its resources "
                         "are of that kind), so rows can sum to more than the denominator. The denominator counts "
                         "each work once.")
            notes.append("Works with no team (or no resource) recorded are in 'unknown': none recorded, which is "
                         "not the same as none existing.")
        if set(dims) & {"research_team", "team_institution", *MODEL_DIMENSIONS}:
            extra["unit"] = "distinct works"
            notes.append("Every n is a number of distinct works. A work of several research teams, or with several "
                         "models, families or roles, is counted once under each, so rows can sum to more than the "
                         "denominator. The denominator counts each work once.")
        if model_ok is not None and set(dims) & set(MODEL_DIMENSIONS):
            notes.append("The model dimensions count only the models of each work that satisfy the model filters.")
        if set(dims) & set(MODEL_DIMENSIONS):
            extra["coverage"] = {"works_in_set": len(ids),
                                 "works_with_model_record": sum(1 for wid in ids if wid in self.work_models)}
        ranks: dict[str, dict] = {}
        for at, d in enumerate(dims):
            if d not in CAPPED_DIMENSIONS:
                continue
            per: dict = {}
            for wid in ids:
                if all(values_of[wid]):
                    for v in values_of[wid][at]:
                        per[v] = per.get(v, 0) + 1
            ranked = sorted(per, key=lambda v: (-per[v], self._dimension_label(d, v).casefold(), v))
            ranks[d] = {v: i for i, v in enumerate(ranked[:TEAM_ROWS])}
            rows = [r for r in rows if r[d] in ranks[d]]
            what = d.replace("_", " ")
            extra.setdefault("row_limits", {})[d] = {"values": len(ranked), "shown": len(ranks[d])}
            if d == "team":
                extra["team_rows"] = {"teams": len(ranked), "shown": len(ranks[d])}
            if len(ranked) > len(ranks[d]):
                plural = {"model_family": "model families"}.get(d, what + "s")
                notes.append(f"Rows are given for the {len(ranks[d])} {plural} with the most works in this set, out of "
                             f"{len(ranked)} {plural}; narrow the set, or use the {self._dimension_filter(d)} filter, "
                             "to count the others.")
        if ranks:
            rows = [{k: v for d in dims for k, v in [(d, r[d]), *self._dimension_extras(d, r[d])]} | {"n": r["n"]}
                    for r in rows]
            rows.sort(key=lambda r: (*[ranks[d][r[d]] for d in dims if d in ranks],
                                     *[str(r[d]) for d in dims if d not in ranks]))
        if "team" in dims:
            notes.append("Team names are as recorded and are not merged: one institution can appear under several "
                         "names (short forms, departments, spelling variants), each with its own row.")
        if {"topic", "theme"} & set(dims):
            notes.append("Topic memberships overlap: a work with several topics (or themes) is counted once "
                         "under each, so row totals can exceed the denominator.")
        if any(unknown.values()):
            notes.append("Works with no value on a grouped dimension are left out of rows and counted in "
                         "'unknown' for that dimension; unknown is not zero.")
        if time_bin in ("half", "quarter", "month"):
            notes.append("Bins finer than a year use only works whose first date is recorded to the month "
                         "or day.")
        if dims:
            notes.append("Cells not listed have n = 0.")
        if time_bin:
            notes += self._partial_bin_note(time_bin, {r[time_bin] for r in rows})
        notes += self._date_notes(dropped)
        if query is not None:
            notes.append("Text matching is exact-word (with stemming) over title, abstract and summary; "
                         "it misses works that use other words. Check a sample with search_works.")
        return self._envelope({"filters": f, "query": query, "dimensions": dims, "denominator": len(ids),
                               "rows": rows, "unknown": unknown, **extra, "notes": notes})

    def _dimension_label(self, dim: str, value) -> str:
        if dim == "team":
            return self.teams[value]["name"] or ""
        if dim == "research_team":
            return self.research_teams[value]["lead"]
        if dim == "model":
            return self.models[value]["label"]
        return str(value)

    def _dimension_extras(self, dim: str, value) -> list[tuple]:
        """Readable columns added next to an id in grouped rows."""
        if dim == "team":
            return [("team_name", self.teams[value]["name"])]
        if dim == "research_team":
            t = self.research_teams[value]
            return [("lead", t["lead"]), ("institution", t["institution"])]
        if dim == "model":
            return [("model_label", self.models[value]["label"])]
        return []

    @staticmethod
    def _dimension_filter(dim: str) -> str:
        return {"team": "teams", "research_team": "research_teams", "team_institution": "team_institutions",
                "model": "models", "model_family": "model_families"}[dim]

    def _brief(self, wid: str) -> dict:
        w = self.works[wid]
        return self._present({
            "id": wid, "title": w["title"], "url": w["url"], "date": w["date"],
            "date_precision": w["date_precision"], "topics": self.work_topics[wid], "form": w["form"],
            "published": bool(w["published"]), "venue": w["venue"], "has_code": bool(w["has_code"]),
            "citations": w["citations"]})

    def search_works(self, query: str | None = None, filters: dict | None = None,
                     sort: str = "relevance", limit: int = 20, cursor: str | None = None) -> dict:
        if sort not in SORTS:
            raise QueryError(f"sort must be one of {list(SORTS)}")
        if not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
            raise QueryError(f"limit must be an integer from 1 to {MAX_LIMIT}")
        try:
            offset = int(cursor) if cursor is not None else 0
            assert offset >= 0
        except (ValueError, AssertionError):
            raise QueryError("cursor must be a next_cursor value returned by a previous call")
        f = self._normalize_filters(filters)
        notes = []
        expr, scores = self._match(query) if query is not None else (None, {})
        if sort == "relevance" and query is None:
            sort = "date"
            notes.append("No query given, so results are sorted by date (newest first).")
        ids, dropped = self._select(f, query)

        if sort == "relevance":
            ids.sort(key=lambda i: (-scores[i], i))
        elif sort == "date":
            # newest first; ties keep id order (stable sort); unknown dates ('') land last
            ids.sort(key=lambda i: self.works[i]["date_end"] or "", reverse=True)
        else:
            ids.sort(key=lambda i: (self.works[i]["citations"] is None, -(self.works[i]["citations"] or 0), i))
            unknown = sum(1 for i in ids if self.works[i]["citations"] is None)
            if unknown:
                notes.append(f"{unknown} works have no citation count (unknown, not zero); they are listed last.")
            notes.append(f"Citation counts: {self.manifest.get('citations_source')}, observed "
                         f"{self.manifest.get('citations_observed')}; counts are not quality.")
        page = ids[offset:offset + limit]
        snippets = {}
        if query is not None and page:
            marks = ",".join("?" * len(page))
            for r in self.conn.execute(
                    f"SELECT id, snippet(works_fts, 2, '[', ']', '…', 24) AS s FROM works_fts "
                    f"WHERE works_fts MATCH ? AND id IN ({marks})", (expr, *page)):
                snippets[r["id"]] = r["s"]
        items = []
        for i in page:
            item = self._brief(i)
            if query is not None:
                item["score"] = scores[i]
                item["snippet"] = snippets.get(i) or None
            items.append(item)
        if query is not None and not ids:
            notes.append("No match. Words are AND-ed: try fewer words, OR between alternatives, or prefix*.")
        if query is not None:
            notes.append("Search covers title, abstract (an editorial summary for a few works), summary"
                         + (". " if "aliases" in self.absent else " and aliases (authors, venue names). ")
                         + "It is lexical: synonyms are not expanded.")
        notes += self._date_notes(dropped)
        nxt = offset + limit
        return self._envelope({"query": query, "fts_query": expr, "filters": f, "sort": sort,
                               "total": len(ids), "offset": offset, "items": items,
                               "next_cursor": str(nxt) if nxt < len(ids) else None, "notes": notes})

    def _resolve(self, ref: str) -> str | None:
        if ref in self.works:
            return ref
        r = ref.strip()
        a = re.sub(r"^(arxiv:|https?://arxiv\.org/(abs|pdf)/)", "", r, flags=re.I)
        a = re.sub(r"(v\d+)?(\.pdf)?$", "", a)
        if a in self.by_arxiv:
            return self.by_arxiv[a]
        d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", r, flags=re.I).lower()
        return self.by_doi.get(d)

    def get_works(self, ids: list[str]) -> dict:
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise QueryError("ids must be a non-empty list of work ids, arXiv ids or DOIs")
        if len(ids) > MAX_GET:
            raise QueryError(f"at most {MAX_GET} ids per call")
        items, missing = [], []
        for ref in ids:
            wid = self._resolve(ref)
            if wid is None:
                missing.append(ref)
                continue
            row = self.conn.execute("SELECT * FROM works WHERE id = ?", (wid,)).fetchone()
            rec = json.loads(row["record"])
            attrs = rec.get("attributes") or {}
            resources = [self.resources[r] for r in self.work_resources[wid]]
            teams = [self.teams[t] for t in self.work_teams[wid]]
            facts = {}
            if self.facts is not None:
                facts["research_teams"] = [
                    {k: self.research_teams[t][k] for k in ("id", "lead", "institution", "country")}
                    for t in self.work_research_teams[wid]]
                # None: no model record for this work, which is not "uses no model"
                facts["models"] = ([{"model": e["model"], "label": self.models[e["model"]]["label"],
                                     "name": e["name"], "roles": e["roles"]} for e in self.work_models[wid]]
                                   if wid in self.work_models else None)
            items.append(self._present({
                **self._brief(wid),
                "requested_as": ref if ref != wid else None,
                "authors": self.work_authors[wid],
                "date_basis": row["date_basis"],
                "venue_reported": row["venue_reported"],
                "arxiv_id": row["arxiv_id"], "doi": row["doi"],
                "summary": row["summary"],
                "abstract": row["abstract"], "abstract_source": row["abstract_source"],
                "scope_reason": rec.get("scope"),
                "claim_status": attrs.get("claim_status"),
                "status_note": rec.get("statusNote"),
                "raw_tags": rec.get("tags") or [],
                "resources": resources,
                "teams": teams,
                **facts,
                "evidence": [{"excerpt": e.get("excerpt"), "locator": e.get("locator"),
                              "url": e.get("evidence_url"), "supports": e.get("supports")}
                             for e in rec.get("evidence") or []],
            }))
        notes = []
        if missing:
            notes.append("Ids not found are not in this snapshot: they may be pending review, out of scope, "
                         "withdrawn, newer than the cutoff, or never collected. Absence here is not absence "
                         "from the literature.")
        if "raw_tags" not in self.absent:
            notes.append("raw_tags are screening-stage labels; filter with the canonical topics instead.")
        if self.facts is not None:
            notes.append("research_teams: the site's research teams the work belongs to (often none). models: the "
                         "models the authors use, as a language model listed them from the paper; null means no "
                         "model record, not that no model is used. `model_quotes` gives the sentences.")
        return self._envelope({"items": items, "missing": missing, "notes": notes})

    def model_quotes(self, ids: list[str], model: str | None = None) -> dict:
        """The sentences the model records of a few works were read from, optionally for one model only."""
        self._need_facts("model_quotes")
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise QueryError("ids must be a non-empty list of work ids, arXiv ids or DOIs")
        if len(ids) > MAX_GET:
            raise QueryError(f"at most {MAX_GET} ids per call")
        if model is not None and not isinstance(model, str):
            raise QueryError("model must be one model id or label")
        wanted = set(self._model_ids(model)) if model is not None else None
        if self._quotes is None:
            path = self.facts_dir / MODEL_QUOTES_NAME
            if not path.is_file():
                raise QueryError(f"the quoted sentences are not in this data: {MODEL_QUOTES_NAME} was left out of "
                                 "the package. The model records themselves (model, name as written, roles) are "
                                 f"still available: `get`, the model filters, and {WORK_MODELS_NAME}. To check a "
                                 "record, read the paper at its url.")
            with open(path, encoding="utf-8") as f:
                self._quotes = {r["id"]: r["quotes"] for r in map(json.loads, f)}
        items, no_record, missing = [], [], []
        for ref in ids:
            wid = self._resolve(ref)
            if wid is None:
                missing.append(ref)
            elif wid not in self._quotes:
                no_record.append(wid)
            else:
                w = self.works[wid]
                quotes = [{**q, "label": self.models[q["model"]]["label"]} for q in self._quotes[wid]
                          if wanted is None or q["model"] in wanted]
                items.append({"id": wid, "title": w["title"], "url": w["url"], "quotes": quotes})
        notes = ["Each quote is the sentence the reader (a language model) gave as the place where the paper "
                 "names the model in that role. verbatim true: the site found the sentence word for word in the "
                 "text it read; false: it did not, so the wording may be the reader's. A quote is a fragment: "
                 "to cite the paper or to settle a doubt, read the paper at its url."]
        if no_record:
            u = self.facts["model_use"]
            notes.append(f"no_record: works without a model record. That is not 'uses no model': model use covers "
                         f"{u['works_with_models']:,} of {len(self.works):,} works (the reader read "
                         f"{u['works_read_in_full']:,} in full and {u['works_read_from_abstract_only']:,} from the "
                         "abstract only; which is not recorded per work).")
        if missing:
            notes.append("missing: ids that are not works of this snapshot.")
        return self._envelope({"model": model, "items": items, "no_record": no_record, "missing": missing,
                               "notes": notes})

    # ---- matching primitives (format 2) ----------------------------------

    def keyword_ranked(self, query: str, k: int = 1000, filters: dict | None = None) -> list[tuple[str, float]]:
        """The k works that best match any word of the query: (id, bm25 relevance), best first.

        A work matches when it contains at least one of the words or "quoted phrases"; AND, OR, NOT and
        parentheses are ignored. This is a ranking cut at k, not a set: its length is not a count. To
        count, use count_works (words AND-ed, operators honoured) or filters.
        """
        return self._keyword_ranked(query, k, filters)[0]

    def similar_to_works(self, ids: list[str], k: int, filters: dict | None = None) -> list[tuple[str, float]]:
        """The k works closest to the seed works in embedding space, seeds excluded: (id, score), best first.

        The score is the mean cosine similarity to the seeds. This is a ranking, not a set: where it is cut
        is the caller's choice of k, so its length must not be reported as a count of relevant works.
        """
        return self._similar_to_works(ids, k, filters)[0]

    def similar_to_text(self, text: str, k: int, filters: dict | None = None) -> list[tuple[str, float]]:
        """The k works whose title and abstract are closest in meaning to a text (a question, a description):
        (id, cosine similarity), best first. A ranking cut at k, not a set.

        Uses the small text model shipped with the data (manifest text_model), not the embedding space of
        similar_to_works. Raises QueryError when the text model files are not there.
        """
        return self._similar_to_text(text, k, filters)[0]

    def citation_neighbors(self, ids: list[str], direction: str = "both") -> dict[str, list[str]]:
        """Works linked to the seeds by a citation inside the library: {neighbor: seeds it is linked to}.

        direction 'refs': works the seeds cite; 'cited_by': works citing the seeds; 'both': either.
        A seed appears as a neighbor when another seed cites it or is cited by it.
        """
        if direction not in DIRECTIONS:
            raise QueryError(f"direction must be one of {list(DIRECTIONS)}")
        self._need_format_2("the citation graph")
        out: dict[str, set[str]] = {}
        for seed in self._resolve_all(ids, "seed ids"):
            linked = []
            if direction in ("refs", "both"):
                linked += self.refs.get(seed, [])
            if direction in ("cited_by", "both"):
                linked += self.cited_by.get(seed, [])
            for n in linked:
                out.setdefault(n, set()).add(seed)
        return {n: sorted(seeds) for n, seeds in sorted(out.items())}

    def list_threads(self, topic: str | None = None) -> dict:
        """Threads: clusters of works inside one topic, finer than topics."""
        self._need_format_2("threads")
        if topic is not None:
            self._check_values("topic", [topic], self.topics)
        bright: dict[str, list[str]] = {}
        for r in self.conn.execute("SELECT thread, id FROM work_threads WHERE bright = 1 ORDER BY thread, id"):
            bright.setdefault(r["thread"], []).append(r["id"])
        rows = []
        for tid, t in self.threads.items():
            if topic is not None and t["topic"] != topic:
                continue
            roles = list(self.thread_works[tid].values())
            rows.append({"id": tid, "topic": t["topic"], "label": t["label"], "median_year": t["median_year"],
                         "unclustered": bool(t["unclustered"]), "members": roles.count("member"),
                         "attached": roles.count("attached"),
                         "examples": [self.works[i]["title"] for i in bright.get(tid, [])[:3]]})
        notes = [
            "Threads are clusters computed per topic from the embedding vectors; labels are keywords, not names. "
            "Read a thread's works before describing it.",
            "A work can be in threads of several topics. 'members' were clustered into the thread, 'attached' "
            "were assigned to the nearest thread afterwards; the threads filter matches both.",
            "An unclustered thread holds the works of a topic that fell in no cluster; it is not a research line.",
        ]
        return self._envelope({"topic": topic, "total": len(rows), "threads": rows, "notes": notes})
