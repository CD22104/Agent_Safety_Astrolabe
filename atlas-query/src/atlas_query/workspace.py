"""Named candidate sets and a ledger, for one run of an agent against one snapshot.

Snapshot stays read-only and stateless; all state of a run lives in the workspace
directory:

    workspace.json      which snapshot the run is bound to
    sets/<name>.json    one candidate set: ids, how each got in (match kind, set, score)
    ledger.jsonl        one appended line per operation, including what was shown

Sets are immutable: every operation writes a new set. Every return value carries
the snapshot release, the set name, its total, how many works this call showed
and how many remain.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from .core import QueryError, Snapshot, any_expression

SET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
AUTO_NAME = re.compile(r"^s(\d+)$")
COMBINE_OPS = ("union", "intersect", "subtract")
LIST_SORTS = ("score", "date", "citations", "id")
LIST_COLUMNS = ["id", "date", "topics", "title"]
LIST_MAX = 500
BRIEF_MAX = 160           # characters of the one sentence of content in a brief list line
NO_BRIEF = "(no abstract)"
TO_FILE_HEAD = 20         # lines shown on screen when the whole list goes to a file

RANKING_NOTE = ("This is a ranking cut at k, not a set of all relevant works: its size is your choice of k. "
                "Do not report it as a count of anything.")
KEYWORD_MODES = ("any", "all")
KEYWORD_ANY_NOTE = ("Any word of the query was enough to match (mode \"any\"): this is a ranking by relevance cut "
                    "at k, not a set of all relevant works. Its size cannot be used as a count; to count, use "
                    "mode \"all\" or filters (match_tags).")
# Kinds of matching whose result is a ranking cut at some depth, not a complete set.
RANKED_KINDS = ("keyword_any", "similar", "text")
PARTLY_RANKED_NOTE = ("Part of this set comes from a ranking cut at a chosen depth (any-word keywords or "
                      "similarity); its size is not a count of relevant works.")
# search: how deep each route's ranking is taken, per size. "quick" fuses the routes and keeps the top QUICK_TOP;
# "standard" and "full" keep every work of every route (their union).
SEARCH_DEPTH = {"quick": 200, "standard": 300, "full": 1000}
QUICK_TOP = 100
SEARCH_PHRASINGS_MAX = 12
RRF_K = 60                # the usual constant of reciprocal rank fusion
SEEDS_PER_PHRASING = 5    # expand: top keyword hits of each phrasing, whose mean vector is the similarity query
CITATION_SEEDS = 20       # expand: top works of keyword + seed similarity, whose citation neighbours are added
ROUTES = {"keyword_any": "any word of a phrasing matches, ranked by relevance",
          "text": "nearest in meaning to the phrasing itself (small text model over title and abstract)",
          "similar": "nearest in embedding space to the best keyword hits of each phrasing",
          "citations": "cites or is cited by the best works of the keyword and similar routes, most links first"}
CITATION_NOTE = ("Only citations between works inside the library are known; a work's references to papers "
                 "outside it are not followed.")
NO_CITATIONS_NOTE = ("This release has no citation data (the citation links were left out), so nothing can be "
                     "found by citation: an empty result here says nothing about which works cite each other.")
NO_CITATIONS_SEARCH_NOTE = ("This release has no citation data, so the citations route added nothing: expand "
                            "added only the similar route.")


def rrf(rankings: list[list[str]]) -> tuple[list[str], dict[str, float]]:
    """Reciprocal rank fusion of several rankings (each best first): the fused order and the fused scores."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, wid in enumerate(ranking, 1):
            score[wid] = score.get(wid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(score, key=lambda i: (-score[i], i)), score


# A sentence that says what the work itself does: "we / our / this paper ..." followed by a verb of contribution.
BRIEF_CUE = re.compile(r"\b(we|our|this (paper|work|study|article))\b.*\b(propose|present|introduce|develop|design|"
                       r"build|show|find|study|evaluate|investigate|analy[sz]e|demonstrate|examine|formali[sz]e)",
                       re.I)


def one_sentence(abstract: str | None, summary: str | None = None) -> str:
    """One sentence of content for a list line: the first sentence of the abstract that says what the work
    does (see BRIEF_CUE), else its first sentence; of the editorial summary when there is no abstract. Cut at
    BRIEF_MAX characters."""
    text = re.sub(r"\s+", " ", abstract or "").strip() or re.sub(r"\s+", " ", summary or "").strip()
    if not text:
        return NO_BRIEF
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    line = next((x for x in sentences if BRIEF_CUE.search(x)), sentences[0])
    return line if len(line) <= BRIEF_MAX else line[:BRIEF_MAX - 1].rstrip() + "…"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Workspace:
    def __init__(self, snapshot: Snapshot, path: str | Path):
        self.snap = snapshot
        self.path = Path(path)
        (self.path / "sets").mkdir(parents=True, exist_ok=True)
        binding = {"release": snapshot.release, "content_hash": snapshot.manifest["content_hash"]}
        marker = self.path / "workspace.json"
        if marker.is_file():
            found = json.loads(marker.read_text())
            if {k: found.get(k) for k in binding} != binding:
                raise QueryError(
                    f"workspace {self.path} belongs to a different snapshot ({found.get('release')}, "
                    f"{str(found.get('content_hash'))[:12]}); this one is {snapshot.release}, "
                    f"{binding['content_hash'][:12]}. Use a new workspace directory.")
        else:
            self._write(marker, {**binding, "created": _now()})

    # ---- storage ---------------------------------------------------------

    @staticmethod
    def _write(path: Path, obj: dict) -> None:
        """Write to a temporary name, then rename (the shared disk is a soft mount)."""
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
        os.replace(tmp, path)

    def _names(self) -> list[str]:
        """Existing set names, in the order they were created."""
        sets = [json.loads(p.read_text()) for p in (self.path / "sets").glob("*.json")]
        return [s["name"] for s in sorted(sets, key=lambda s: s["step"])]

    def _load(self, name: str) -> dict:
        path = self.path / "sets" / f"{name}.json"
        if not isinstance(name, str) or not SET_NAME.match(name) or not path.is_file():
            names = self._names()
            raise QueryError(f"no set named {name!r}; existing sets: {', '.join(names) if names else '(none yet)'}")
        return json.loads(path.read_text())

    def _steps(self) -> list[dict]:
        path = self.path / "ledger.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def _new_name(self, name: str | None) -> str:
        names = self._names()
        if name is None:
            taken = [int(m.group(1)) for m in map(AUTO_NAME.match, names) if m]
            return f"s{max(taken, default=0) + 1}"
        if not isinstance(name, str) or not SET_NAME.match(name):
            raise QueryError("a set name is 1-64 letters, digits, '_', '-' or '.', starting with a letter or digit")
        if name in names:
            raise QueryError(f"set {name!r} already exists; sets are never overwritten, choose another name "
                             f"(existing: {', '.join(names)})")
        return name

    def _record(self, op: str, params: dict, inputs: list[str], output: str | None, n: int,
                shown_ids: list[str] | None = None) -> int:
        """Append one ledger line; returns its step number."""
        step = len(self._steps()) + 1
        line = {"step": step, "at": _now(), "op": op, "params": params, "inputs": inputs, "output": output, "n": n}
        if shown_ids is not None:
            line["shown_ids"] = shown_ids
        with open(self.path / "ledger.jsonl", "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return step

    def _out(self, set_name: str | None, total: int, shown: int, remaining: int, body: dict) -> dict:
        return {"snapshot": self.snap.release, "set": set_name, "total": total, "shown": shown,
                "remaining": remaining, **body}

    @staticmethod
    def _by_match(items: list[dict]) -> dict[str, int]:
        """How many works each kind of matching brought in (a work can count under several)."""
        counts: dict[str, int] = {}
        for item in items:
            for kind in {v["match"] for v in item["via"]}:
                counts[kind] = counts.get(kind, 0) + 1
        return dict(sorted(counts.items()))

    def _create(self, name: str, op: str, params: dict, inputs: list[str], items: list[dict],
                notes: list[str], extra: dict | None = None, next_step: str | None = None) -> dict:
        """Store a new set, record the step, and return the summary given to the caller."""
        items = sorted(items, key=lambda i: i["id"])
        step = len(self._steps()) + 1
        self._write(self.path / "sets" / f"{name}.json", {
            "name": name, "release": self.snap.release, "op": op, "params": params, "inputs": inputs,
            "step": step, "created": _now(), "n": len(items), "items": items})
        self._record(op, params, inputs, name, len(items))
        by_match = self._by_match(items)
        notes = list(notes)
        if set(RANKED_KINDS) & set(by_match) and not {RANKING_NOTE, KEYWORD_ANY_NOTE} & set(notes) and op != "search":
            notes.append(PARTLY_RANKED_NOTE)
        return self._out(name, len(items), 0, len(items), {
            "op": op, "inputs": inputs, "by_match": by_match, **(extra or {}), "notes": notes,
            "next": next_step or f"overview('{name}') for the whole picture, then list('{name}') to read titles."})

    def _source_ids(self, source, what: str) -> tuple[list[str], list[str], object]:
        """Ids, input set names and the ledger form of an argument that is a set name or a list of ids."""
        if isinstance(source, str):
            return [i["id"] for i in self._load(source)["items"]], [source], source
        ids = self.snap._resolve_all(source, what)
        return ids, [], ids

    # ---- matching: each call creates a set --------------------------------

    def match_keyword(self, query: str, filters: dict | None = None, name: str | None = None,
                      mode: str = "any", k: int = 1000) -> dict:
        """Works whose title, abstract or summary match a keyword query (and the filters).

        mode "any" (default): a work matches when it has any of the words; the k most relevant are taken.
        A ranking, not a count. mode "all": every word must match (OR, NOT, quotes, prefix* honoured);
        the result is the complete set, and its size is a count.
        """
        if mode not in KEYWORD_MODES:
            raise QueryError(f"mode must be one of {list(KEYWORD_MODES)}: \"any\" ranks the works that have any "
                             "of the words, \"all\" returns exactly the works that have all of them")
        f = self.snap._normalize_filters(filters)
        if mode == "any":
            pairs, dropped, matched, expr = self.snap._keyword_ranked(query, k, f)
            name = self._new_name(name)
            items = [{"id": i, "via": [{"match": "keyword_any", "set": name, "score": s}]} for i, s in pairs]
            notes = [KEYWORD_ANY_NOTE]
            if matched > k:
                notes.append(f"More than {k} works have at least one of the words; the list stops at the {k} "
                             "most relevant.")
            notes += self.snap._date_notes(dropped)
            return self._create(name, "match_keyword", {"query": query, "filters": f, "mode": mode, "k": k}, [],
                                items, notes, {"mode": mode, "ranking": True, "k": k, "cut": matched > k,
                                               "fts_query": expr})
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryError("k must be a positive integer")
        expr, scores = self.snap._match(query)
        ids, dropped = self.snap._select(f, query)
        name = self._new_name(name)
        items = [{"id": i, "via": [{"match": "keyword", "set": name, "score": scores[i]}]} for i in ids]
        notes = ["Every word had to match (mode \"all\"): this is the complete set for the query, and its size is "
                 "a count. Matching is lexical (exact words, with stemming): works that use other words are "
                 "missed, so the count is a lower bound for the idea behind the words."]
        notes += self.snap._date_notes(dropped)
        return self._create(name, "match_keyword", {"query": query, "filters": f, "mode": mode}, [], items, notes,
                            {"mode": mode, "fts_query": expr})

    def match_similar(self, k: int, text: str | None = None, seeds: str | list[str] | None = None,
                      filters: dict | None = None, name: str | None = None) -> dict:
        """The k works nearest in embedding space to seed works (a set name or ids) or to a text."""
        if (text is None) == (seeds is None):
            raise QueryError("give exactly one of text (a question or description) or seeds (a set name or work ids)")
        if text is not None:      # kept for callers of the first version: the same as match_text
            return self.match_text(text, k, filters, name)
        f = self.snap._normalize_filters(filters)
        seed_ids, inputs, seeds_param = self._source_ids(seeds, "seed ids")
        if not seed_ids:
            raise QueryError(f"set {seeds!r} is empty: there is nothing to take as seeds")
        pairs, dropped, pool, seed_ids = self.snap._similar_to_works(seed_ids, k, f)
        params = {"k": k, "seeds": seeds_param, "filters": f}
        notes = [RANKING_NOTE, f"Scores are the mean cosine similarity to the {len(seed_ids)} seed works; "
                               "the seeds themselves are not in the result."]
        if len(pairs) < k:
            notes.append(f"Only {len(pairs)} of {k} requested works exist in the pool the filters leave.")
        notes += self.snap._date_notes(dropped)
        name = self._new_name(name)
        items = [{"id": i, "via": [{"match": "similar", "set": name, "score": s}]} for i, s in pairs]
        return self._create(name, "match_similar", params, inputs, items, notes,
                            {"ranking": True, "k": k, "pool": pool,
                             "score_range": [pairs[-1][1], pairs[0][1]] if pairs else None})

    def match_text(self, text: str, k: int = 300, filters: dict | None = None, name: str | None = None) -> dict:
        """The k works whose title and abstract are nearest in meaning to a text: a question as you would ask
        it, or a description of what you are looking for."""
        f = self.snap._normalize_filters(filters)
        pairs, dropped, pool = self.snap._similar_to_text(text, k, f)
        notes = [RANKING_NOTE, "Scores are the cosine similarity between the text and each work's title and "
                               "abstract, from a small general-purpose text model: good at wording that differs "
                               "from the papers', weak on exact names and identifiers (use keywords for those)."]
        if len(pairs) < k:
            notes.append(f"Only {len(pairs)} of {k} requested works exist in the pool the filters leave.")
        notes += self.snap._date_notes(dropped)
        name = self._new_name(name)
        items = [{"id": i, "via": [{"match": "text", "set": name, "score": s}]} for i, s in pairs]
        return self._create(name, "match_text", {"text": text, "k": k, "filters": f}, [], items, notes,
                            {"ranking": True, "k": k, "pool": pool,
                             "score_range": [pairs[-1][1], pairs[0][1]] if pairs else None})

    def _routes(self, phrasings: list[str], depth: int, expand: bool, f: dict) -> tuple[dict[str, list[str]], list[str]]:
        """Each route's ranking (best first, at most depth works) within the works the filters leave, and
        the phrasings that had no searchable word for the keyword route."""
        snap = self.snap
        text = [[i for i, _ in snap._similar_to_text(p, depth, f)[0]] for p in phrasings]   # fails first if no model
        wordless = [p for p in phrasings if not any_expression(p)]
        keyword = [[i for i, _ in snap._keyword_ranked(p, depth, f)[0]] for p in phrasings if p not in wordless]
        routes = {"keyword_any": rrf(keyword)[0][:depth], "text": rrf(text)[0][:depth]}
        if expand:
            similar = []
            for hits in keyword:
                if hits:
                    seed = snap._vector_matrix()[[snap.row[i] for i in hits[:SEEDS_PER_PHRASING]]].mean(axis=0)
                    similar.append([i for i, _ in snap._rank(seed, depth, f, set())[0]])
            routes["similar"] = rrf(similar)[0][:depth]
            seeds = rrf([routes["keyword_any"], routes["similar"]])[0][:CITATION_SEEDS]
            links = snap.citation_neighbors(seeds, "both") if seeds else {}
            pool = set(snap._select(f)[0]) if f else None
            works = snap.works
            cited = [n for n in links if pool is None or n in pool]
            cited.sort(key=lambda n: (-len(links[n]), works[n]["citations"] is None, -(works[n]["citations"] or 0), n))
            routes["citations"] = cited[:depth]
        return routes, wordless

    def search(self, phrasings: list[str], size: str = "standard", expand: bool = False,
               filters: dict | None = None, name: str | None = None) -> dict:
        """The coarse first pass in one call: several phrasings of what you are looking for, matched by
        keywords (any word) and by meaning (the phrasing as a text), each route fused over the phrasings.

        size "quick": the two routes fused, top 100. "standard": the top 300 of each route, merged.
        "full": the top 1000 of each route, merged. expand adds two routes that catch what both missed:
        works similar to the best keyword hits, and citation neighbours of the best works.
        """
        if isinstance(phrasings, str):
            phrasings = [phrasings]
        if (not isinstance(phrasings, list) or not 1 <= len(phrasings) <= SEARCH_PHRASINGS_MAX
                or not all(isinstance(p, str) and p.strip() for p in phrasings)):
            raise QueryError(f"phrasings must be a list of 1 to {SEARCH_PHRASINGS_MAX} non-empty strings: several "
                             "ways of saying what you are looking for, e.g. [\"monitoring GUI agents\", "
                             "\"guardrail that checks a computer-use agent's actions\"]")
        phrasings = list(dict.fromkeys(phrasings))
        if size not in SEARCH_DEPTH:
            raise QueryError(f"size must be one of {list(SEARCH_DEPTH)}")
        if not isinstance(expand, bool):
            raise QueryError("expand must be true or false")
        f = self.snap._normalize_filters(filters)
        depth = SEARCH_DEPTH[size]
        routes, wordless = self._routes(phrasings, depth, expand, f)
        order, fused = rrf(list(routes.values()))
        chosen = order[:QUICK_TOP] if size == "quick" else order
        rank = {r: {wid: n for n, wid in enumerate(ids, 1)} for r, ids in routes.items()}
        name = self._new_name(name)
        items = [{"id": i, "score": round(fused[i], 6),
                  "via": [{"match": r, "set": name, "score": None, "rank": rank[r][i]} for r in routes if i in rank[r]]}
                 for i in chosen]
        report = {r: {"ranked": len(ids), "in_set": sum(1 for i in items if any(v["match"] == r for v in i["via"])),
                      "only_this_route": sum(1 for i in items if [v["match"] for v in i["via"]] == [r])}
                  for r, ids in routes.items()}
        if size == "quick":
            how = (f"The routes were fused by reciprocal rank (each taken to depth {depth}) and the top {QUICK_TOP} "
                   "kept.")
        else:
            how = f"The top {depth} of each route were merged; nothing was dropped from them."
        notes = [
            "Routes: " + "; ".join(f"{r}: {ROUTES[r]}" for r in routes) + ". For each work, 'via' records the routes "
            "that brought it in and its rank in each.",
            how + " This is a candidate list to screen, not a set of relevant works: its size follows from the "
            "size you chose and cannot be used as a count.",
        ]
        if wordless:
            notes.append(f"{len(wordless)} phrasing(s) had no searchable word for the keyword route (only very "
                         f"common words): {wordless}; they took part in the text route only.")
        if expand and not self.snap.has_citations:
            notes.append(NO_CITATIONS_SEARCH_NOTE)
        if not expand:
            notes.append("expand was off: works that neither route ranks high are not here. \"expand\": true adds "
                         "works similar to the best keyword hits and citation neighbours of the best works.")
        return self._create(
            name, "search", {"phrasings": phrasings, "size": size, "expand": expand, "filters": f}, [], items,
            notes, {"size": size, "expand": expand, "route_depth": depth, "routes": report, "merged": len(items)},
            next_step=f"list('{name}', brief=true, to_file=true) writes the whole list to a file, one line per "
                      "work with one sentence of content; read all of it, then keep the works that matter.")

    def match_tags(self, filters: dict, name: str | None = None) -> dict:
        """Works selected by filters alone: topics, themes, threads, forms, dates, published, has_code, authors,
        teams, resource kinds, research teams and their institutions, models, ids."""
        if not isinstance(filters, dict) or not filters:
            raise QueryError("match_tags needs at least one filter, e.g. {'topics': [...]} or {'threads': [...]}")
        f = self.snap._normalize_filters(filters)
        ids, dropped = self.snap._select(f)
        name = self._new_name(name)
        items = [{"id": i, "via": [{"match": "tags", "set": name, "score": None}]} for i in ids]
        notes = []
        if {"topics", "themes", "threads"} & set(f):
            notes.append("Topic and thread labels are not exhaustive: a relevant work can lack the label. "
                         "Combine with keyword or similarity matching.")
        if "teams" in f:
            notes.append("Team names are matched whole, as recorded: the same institution under another name "
                         "(a short form, a department, a spelling variant) is a different team and is not in "
                         "this set.")
        if "authors" in f:
            notes.append("An author matches when every word of the name you gave is a word of the recorded name; "
                         "different people can share a name, and initials are not expanded.")
        if {"has_code", "resource_kinds"} & set(f):
            notes.append("Resources are recorded when found: a work without a recorded repository may still "
                         "have released code.")
        notes += self.snap._date_notes(dropped)
        return self._create(name, "match_tags", {"filters": f}, [], items, notes)

    def expand_citations(self, source: str | list[str], direction: str = "both",
                         min_links: int = 1, name: str | None = None) -> dict:
        """Works linked by citation to the source works (a set name or ids): cited by them, citing them, or both."""
        if isinstance(min_links, bool) or not isinstance(min_links, int) or min_links < 1:
            raise QueryError("min_links must be a positive integer: the number of source works a result is linked to")
        seed_ids, inputs, source_param = self._source_ids(source, "source ids")
        neighbors = self.snap.citation_neighbors(seed_ids, direction) if seed_ids else {}
        name = self._new_name(name)
        items = [{"id": n, "via": [{"match": "citations", "set": name, "score": len(seeds)}]}
                 for n, seeds in neighbors.items() if len(seeds) >= min_links]
        seed_set = set(seed_ids)
        inside = sum(1 for i in items if i["id"] in seed_set)
        notes = [CITATION_NOTE if self.snap.has_citations else NO_CITATIONS_NOTE,
                 "The score of a work is the number of source works it is linked to."]
        if inside:
            notes.append(f"{inside} of the results are source works themselves (linked to another source work); "
                         "combine('subtract', ...) leaves only the new ones.")
        return self._create(name, "expand_citations",
                            {"source": source_param, "direction": direction, "min_links": min_links}, inputs,
                            items, notes, {"sources": len(seed_ids), "already_in_source": inside})

    # ---- set algebra and screening ----------------------------------------

    def combine(self, op: str, sets: list[str], name: str | None = None) -> dict:
        """union: in any set; intersect: in every set; subtract: in the first set and in none of the others."""
        if op not in COMBINE_OPS:
            raise QueryError(f"op must be one of union, intersect, subtract; got {op!r}")
        if not isinstance(sets, list) or len(sets) < 2 or len(set(sets)) != len(sets):
            raise QueryError("combine needs at least two different set names")
        loaded = [{i["id"]: i["via"] for i in self._load(s)["items"]} for s in sets]
        if op == "union":
            ids = set().union(*loaded)
        elif op == "intersect":
            ids = set(loaded[0]).intersection(*loaded[1:])
        else:
            ids = set(loaded[0]).difference(*loaded[1:])
        sources = loaded[:1] if op == "subtract" else loaded
        items = []
        for i in ids:
            via, seen = [], set()
            for members in sources:   # keep every way the work got in, once each
                for v in members.get(i, []):
                    if (v["match"], v["set"]) not in seen:
                        seen.add((v["match"], v["set"]))
                        via.append(v)
            items.append({"id": i, "via": via})
        name = self._new_name(name)
        return self._create(name, "combine", {"op": op, "sets": sets}, list(sets), items, [],
                            {"sizes": {s: len(m) for s, m in zip(sets, loaded)}})

    def keep(self, source: str, ids: list[str], note: str | None = None, name: str | None = None) -> dict:
        """A new set with the listed works of source: the record of a screening decision."""
        members = {i["id"]: i for i in self._load(source)["items"]}
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise QueryError("ids must be a non-empty list of work ids from the source set")
        if note is not None and not isinstance(note, str):
            raise QueryError("note must be a string")
        ids = list(dict.fromkeys(ids))
        bad = [i for i in ids if i not in members]
        if bad:
            raise QueryError(f"{len(bad)} of {len(ids)} ids are not in set {source!r}: {bad[:10]}")
        name = self._new_name(name)
        return self._create(name, "keep", {"source": source, "ids": ids, "note": note}, [source],
                            [members[i] for i in ids], [],
                            {"kept": len(ids), "dropped": len(members) - len(ids), "note": note})

    # ---- reading: overview first, then the list, then details -------------

    def overview(self, set_name: str, group_by: list[str] | None = None, time_bin: str | None = None,
                 filters: dict | None = None) -> dict:
        """What a set contains, without listing it: by matching kind, year and topic, or a custom breakdown.

        filters (with group_by or time_bin): count only the works of the set that pass them. The model
        filters also decide which models of a work the model dimensions count, so "which models are the
        judges in this set" is group_by ["model"] with filters {"model_roles": ["judge"]}.
        """
        s = self._load(set_name)
        ids = [i["id"] for i in s["items"]]
        if filters is not None:
            if not isinstance(filters, dict) or not filters or "ids" in filters:
                raise QueryError("overview filters must be a non-empty object of filters other than 'ids'")
            if not (group_by or time_bin):
                raise QueryError("overview filters need group_by or time_bin: they narrow a cross count. To make "
                                 "a narrower set, use a matching command with filters and combine")
        by_match = self._by_match(s["items"])
        body = {"by_match": by_match,
                "created_by": {"step": s["step"], "op": s["op"], "params": s["params"], "inputs": s["inputs"]}}
        notes = []
        if group_by or time_bin:
            counts = self.snap.count_works({**(filters or {}), "ids": ids}, group_by=group_by, time_bin=time_bin)
            if filters is not None:
                notes.append(f"The filters kept {counts['denominator']} of the set's {len(ids)} works for this count; "
                             "the set itself is unchanged.")
            body.update({k: counts[k] for k in ("dimensions", "denominator", "rows", "unknown", "unit", "team_rows",
                                                "row_limits", "coverage") if k in counts})
            notes += counts["notes"]
        else:
            for facet in ("year", "topic", "form"):
                got = self.snap.list_facets(facet, {"ids": ids})
                body[f"by_{facet}"] = [v for v in got["values"] if v["n"]]
                body[f"unknown_{facet}"] = got["unknown"]
                notes += [n for n in got["notes"] if n not in notes]
        if set(RANKED_KINDS) & set(by_match):
            notes.append(PARTLY_RANKED_NOTE)
        self._record("overview", {"set": set_name, "group_by": group_by, "time_bin": time_bin,
                                  **({"filters": filters} if filters is not None else {})}, [set_name], None, len(ids))
        return self._out(set_name, len(ids), 0, len(ids), {**body, "notes": notes})

    @staticmethod
    def _score_kind(items: list[dict]) -> str | None:
        """The one kind of score a set can be ordered by, or None when scores are absent or mixed."""
        kinds = {v["match"] for i in items for v in i["via"]}
        if len(kinds) != 1 or any(len(i["via"]) != 1 or i["via"][0]["score"] is None for i in items):
            return None
        return kinds.pop()

    def list(self, set_name: str, sort: str = "score", limit: int = 200, cursor: str | None = None,
             brief: bool = False, to_file: bool = False, *, max_chars: int | None = None) -> dict:
        """One page of a set, one line per work: id, date, topics, title (tab separated).

        brief adds one sentence of content to each line. to_file writes the whole list, in the same order,
        to a file in the workspace directory and shows only its first lines here.

        max_chars (for callers whose replies have a length limit, such as the MCP server; not offered to agents
        as an argument): the page also ends before its rows, each counted as a JSON string plus a separator of
        two characters, would take more than max_chars characters. A page holds at least one row.
        """
        if sort not in LIST_SORTS:
            raise QueryError(f"sort must be one of {LIST_SORTS}")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= LIST_MAX:
            raise QueryError(f"limit must be an integer from 1 to {LIST_MAX}")
        if not isinstance(brief, bool) or not isinstance(to_file, bool):
            raise QueryError("brief and to_file must be true or false")
        if to_file and cursor is not None:
            raise QueryError("to_file writes the whole list at once: it takes no cursor")
        if max_chars is not None and (isinstance(max_chars, bool) or not isinstance(max_chars, int)
                                      or max_chars < 1 or to_file):
            raise QueryError("max_chars must be a positive integer, and it does not apply to to_file")
        try:
            offset = int(cursor) if cursor is not None else 0
            assert offset >= 0
        except (ValueError, AssertionError):
            raise QueryError("cursor must be a next_cursor value returned by a previous call")
        items = self._load(set_name)["items"]
        works = self.snap.works
        notes = []
        if sort == "score" and items and all("score" in i for i in items):
            order = sorted(items, key=lambda i: (-i["score"], i["id"]))
            notes.append("Sorted by the fused rank of search: works ranked high by several routes come first.")
        elif sort == "score":
            kind = self._score_kind(items)
            if kind is None:
                sort = "date"
                notes.append("This set has no single score to order by (it has none, or mixes kinds of "
                             "matching), so it is sorted by date, newest first.")
            else:
                order = sorted(items, key=lambda i: (-i["via"][0]["score"], i["id"]))
                notes.append({"keyword": "Sorted by keyword relevance (bm25), best first.",
                              "keyword_any": "Sorted by keyword relevance (bm25), best first.",
                              "text": "Sorted by similarity to the text, nearest first.",
                              "similar": "Sorted by similarity, nearest first.",
                              "citations": "Sorted by number of links to the source works, most first."}[kind])
        if sort == "date":
            order = sorted(items, key=lambda i: i["id"])
            order.sort(key=lambda i: works[i["id"]]["date_end"] or "", reverse=True)
        elif sort == "citations":
            order = sorted(items, key=lambda i: (works[i["id"]]["citations"] is None,
                                                 -(works[i["id"]]["citations"] or 0), i["id"]))
            notes.append("Citation counts are not quality; works without a count are listed last.")
        elif sort == "id":
            order = sorted(items, key=lambda i: i["id"])
        ordered = [i["id"] for i in order]
        page = ordered if to_file else ordered[offset:offset + limit]
        clean = lambda text: re.sub(r"\s+", " ", text or "").strip()
        sentence = {}
        if brief and page:
            wanted = set(page)
            sentence = {r["id"]: one_sentence(r["abstract"], r["summary"])
                        for r in self.snap.conn.execute("SELECT id, abstract, summary FROM works") if r["id"] in wanted}
            notes.append(f"brief: the first sentence of the abstract that says what the work does (\"we propose\", "
                         f"\"this paper presents\", ...), else its first sentence; of the editorial summary when "
                         f"there is no abstract. At most {BRIEF_MAX} characters. It tells what a work is about, not "
                         "what it found: get the works you rely on.")
        rows = ["\t".join([i, works[i]["date"] or "", "; ".join(self.snap.work_topics[i]), clean(works[i]["title"])]
                           + ([sentence[i]] if brief else [])) for i in page]
        if max_chars is not None:
            used, fit = 0, 0
            for row in rows:
                used += len(json.dumps(row, ensure_ascii=False)) + 2
                if fit and used > max_chars:
                    break
                fit += 1
            if fit < len(rows):
                rows, page = rows[:fit], page[:fit]
                notes.append(f"This page ends after {fit} line{'s' if fit != 1 else ''}, before the length limit of one reply; the next "
                             "page starts at next_cursor.")
        columns = LIST_COLUMNS + (["brief"] if brief else [])
        params = {"set": set_name, "sort": sort, "limit": limit, "offset": offset}
        if brief:
            params["brief"] = True
        if max_chars is not None:
            params["max_chars"] = max_chars
        if to_file:
            folder = self.path / "lists"
            folder.mkdir(exist_ok=True)
            path = folder / f"{set_name}.{sort}{'.brief' if brief else ''}.tsv"
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
            os.replace(tmp, path)
            head = rows[:min(limit, TO_FILE_HEAD)]
            notes.append(f"The whole list ({len(rows)} lines, no header line, columns as given here) is in the "
                         f"file; the {len(head)} rows here are only its beginning. Read the file.")
            self._record("list", {**params, "to_file": str(path)}, [set_name], None, len(items), shown_ids=page)
            return self._out(set_name, len(items), len(head), 0, {
                "sort": sort, "columns": columns, "file": str(path.resolve()), "file_lines": len(rows),
                "rows": head, "next_cursor": None, "notes": notes})
        end = offset + len(page)
        self._record("list", params, [set_name], None, len(items), shown_ids=page)
        return self._out(set_name, len(items), len(page), len(items) - end, {
            "sort": sort, "offset": offset, "columns": columns, "rows": rows,
            "next_cursor": str(end) if end < len(items) else None, "notes": notes})

    def get(self, ids: list[str]) -> dict:
        """Full records of a few works (see Snapshot.get_works); recorded in the ledger as opened."""
        got = self.snap.get_works(ids)
        shown = [i["id"] for i in got["items"]]
        asked = [ids] if isinstance(ids, str) else list(ids)
        self._record("get", {"ids": asked}, [], None, len(asked), shown_ids=shown)
        return self._out(None, len(asked), len(shown), 0,
                         {"items": got["items"], "missing": got["missing"], "notes": got["notes"]})

    def model_quotes(self, ids: list[str], model: str | None = None) -> dict:
        """The sentences the model records of a few works were read from (see Snapshot.model_quotes)."""
        got = self.snap.model_quotes(ids, model)
        asked = [ids] if isinstance(ids, str) else list(ids)
        self._record("model_quotes", {"ids": asked, "model": model}, [], None, len(asked))
        return self._out(None, len(asked), len(got["items"]), 0,
                         {k: got[k] for k in ("model", "items", "no_record", "missing", "notes")})

    # ---- the library itself: read-only, no set is made -----------------------

    def info(self) -> dict:
        """What the library is: release, cutoff, scope, sizes, the topics and forms, definitions, known limits."""
        self._record("info", {}, [], None, 0)
        return self.snap.dataset_info()

    def threads(self, topic: str | None = None) -> dict:
        """The threads (clusters of works inside a topic): ids, keywords, sizes; example titles for one topic."""
        got = self.snap.list_threads(topic)
        if topic is None:   # the whole list is long: titles are given when one topic is asked for
            for t in got["threads"]:
                del t["examples"]
            got["notes"].append("Pass a topic to also get example titles of each of its threads.")
        self._record("threads", {"topic": topic}, [], None, got["total"])
        return self._out(None, got["total"], got["total"], 0,
                         {"topic": topic, "threads": got["threads"], "notes": got["notes"]})

    def ledger(self) -> dict:
        """Every step of this run, the sets it produced, and how much of them has been read."""
        raw = self._steps()
        listed = {i for s in raw if s["op"] == "list" for i in s["shown_ids"]}
        opened = {i for s in raw if s["op"] == "get" for i in s["shown_ids"]}
        steps = []
        for s in raw:
            step = {k: v for k, v in s.items() if k != "shown_ids"}
            if "shown_ids" in s:
                step["shown"] = len(s["shown_ids"])
            steps.append(step)
        sets = []
        for name in self._names():
            s = self._load(name)
            sets.append({"name": name, "step": s["step"], "op": s["op"], "inputs": s["inputs"], "n": s["n"],
                         "listed": sum(1 for i in s["items"] if i["id"] in listed)})
        return self._out(None, len(steps), len(steps), 0, {
            "steps": steps, "sets": sets, "listed": len(listed), "opened": len(opened),
            "notes": ["'listed' counts works whose line was shown by list, or written by list to a file (to_file); "
                      "'opened' counts works fetched by get. A work that was never listed has not been looked "
                      "at; a work written to a file has been looked at only if you read the file."]})
