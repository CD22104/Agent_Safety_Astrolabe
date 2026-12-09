"""Facts about works that the site computes outside the paper records: research teams and model use.

The snapshot holds what the paper records say. The site also publishes analyses built on top of them;
this module turns two of those into plain files that go with the data files:

    research_teams.jsonl   one research team per line (a lead and the works the lead signs)
    work_models.jsonl      one work per line: the models its authors use, as written, with their roles
    models.jsonl           one model per line: label, family, kind, open weights, release month
    model_quotes.jsonl     one work per line: for each use, the sentence the site's reader quoted from the paper

They are made from the site's own data files as they were at the snapshot's source commit, exported
from git into a directory (never from a checkout that may be in the middle of an update):

    git -C <platform> archive <commit> dist/data/research-teams.json dist/data/research-teams-index.json \
        living/data-extra/model-use-papers.json living/data-extra/model-use.json | tar -x -C <dir>

Nothing is computed again here: the files restate the site's data per team, per work and per model,
keep the works that are in the snapshot, and leave out the site's ranking scores. The quoted sentences
are fragments of the papers' own text: they are kept in a file of their own, which a package may leave
out (see datafiles.OPTIONAL_FILES); everything else works without it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .build import _replace_into, sha256_file
from .core import (FACTS_INFO_NAME, MODEL_QUOTES_NAME, MODEL_ROLES, MODELS_NAME, RESEARCH_TEAMS_NAME, WORK_MODELS_NAME,
                   Snapshot)

# written by build_facts, with facts.json (whose content goes into the data manifest)
FACT_FILES = [RESEARCH_TEAMS_NAME, WORK_MODELS_NAME, MODELS_NAME, MODEL_QUOTES_NAME]

TEAMS_SOURCE = "dist/data/research-teams.json"
TEAMS_INDEX_SOURCE = "dist/data/research-teams-index.json"

MODEL_USE_PAPERS_SOURCE = "living/data-extra/model-use-papers.json"
MODEL_USE_SOURCE = "living/data-extra/model-use.json"

# The fields of one line of each file, in order.
WORK_MODEL_FIELDS = ["id", "models"]
MODEL_USE_FIELDS = ["model", "name", "roles"]
MODEL_QUOTE_FIELDS = ["model", "name", "roles", "quote", "verbatim"]
MODEL_FIELDS = ["id", "label", "family", "kind", "open_weights", "release", "listing", "works"]
# How a model is listed: a generation of the site's registry (family, openness and release month known),
# a known family whose version the work does not state, or any other name the reader found.
MODEL_LISTINGS = ("generation", "family_only", "other")

RESEARCH_TEAM_FIELDS = ["id", "lead", "lead_aliases", "institution", "country", "institutions", "works",
                        "works_as_last_author", "works_by_year", "directions"]

LEAD_RULE = ("A research team is identified by its lead: a person who is the last author of at least "
             "{min_last} works of the library ({min_known} for a widely known figure; a few widely known figures "
             "who rarely sign last lead a team from five works in any position). The team's works are the works "
             "of the library the lead signs, in any position.")


class FactsError(RuntimeError):
    """The site files are missing, are for another release, or disagree with each other."""


def _load(source_dir: Path, rel: str):
    path = source_dir / rel
    if not path.is_file():
        raise FactsError(f"{path} is missing: export {rel} from the platform repository at the snapshot's "
                         "source commit into the source directory")
    return json.loads(path.read_text(encoding="utf-8"))


def research_team_rows(site: dict, index: dict, works: dict[str, dict]) -> tuple[list[dict], dict]:
    """Rows of research_teams.jsonl from the site's team file, and what was left out.

    works: the snapshot's works by id (each with its 'year'). Works of a team that are not in the snapshot
    are dropped and counted; the per-year counts are recounted from the snapshot's dates.
    """
    teams, directions = site["teams"], site["lines"]
    listed = [t["id"] for t in teams]
    if len(set(listed)) != len(listed):
        raise FactsError(f"{TEAMS_SOURCE}: team ids are not unique")
    if [t[0] for t in index["teams"]] != listed:
        raise FactsError(f"{TEAMS_INDEX_SOURCE} does not list the teams of {TEAMS_SOURCE} in the same order")
    of_paper: dict[str, set[int]] = {}
    for n, t in enumerate(teams):
        for wid in t["papers"]:
            of_paper.setdefault(wid, set()).add(n)
    if {p: set(v) for p, v in index["papers"].items()} != of_paper:
        raise FactsError(f"{TEAMS_INDEX_SOURCE} and {TEAMS_SOURCE} disagree on which works belong to which team")

    rows, dropped = [], set()
    for t in teams:
        mine = sorted(w for w in t["papers"] if w in works)
        dropped.update(w for w in t["papers"] if w not in works)
        if not set(t["lastOf"]) <= set(t["papers"]) or not set(t["paperLine"]) <= set(t["papers"]):
            raise FactsError(f"{TEAMS_SOURCE}: team {t['id']} has last-author or direction works outside its works")
        by_year: dict[str, int] = {}
        for w in mine:
            year = works[w]["year"]
            key = str(year) if year is not None else "unknown"
            by_year[key] = by_year.get(key, 0) + 1
        by_direction: dict[int, list[str]] = {}
        for w, d in t["paperLine"].items():
            if w in works:
                by_direction.setdefault(d, []).append(w)
        row = {
            "id": t["id"],
            "lead": t["name"],
            "lead_aliases": sorted(t.get("aliases") or []),
            "institution": t.get("inst") or None,
            "country": t.get("cc") or None,
            # every institution recorded on the team's works, with the number of works that carry it
            "institutions": [{"name": name, "works": n} for name, n in t.get("insts") or []],
            "works": mine,
            "works_as_last_author": sorted(w for w in t["lastOf"] if w in works),
            "works_by_year": dict(sorted(by_year.items())),
            # the site's research directions the team's works fall in, the largest first
            "directions": [{"direction": directions[d], "works": sorted(ws)}
                           for d, ws in sorted(by_direction.items(), key=lambda kv: (-len(kv[1]), directions[kv[0]]))],
        }
        rows.append({k: row[k] for k in RESEARCH_TEAM_FIELDS})
    rows.sort(key=lambda r: r["id"])
    return rows, {"works_not_in_snapshot": sorted(dropped)}


def model_rows(papers: dict, works: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Rows of work_models.jsonl, models.jsonl and model_quotes.jsonl from the site's per-work model-use file.

    A work has a line when the site's reader listed at least one model for it. work_models.jsonl has one
    entry per model and name as written, without the quoted sentences; model_quotes.jsonl has every row
    of the site's file with its sentence. Works that are not in the snapshot are dropped and counted.
    """
    letters = {letter: role for role, letter in papers["meta"]["letters"].items()}
    if sorted(letters.values()) != sorted(MODEL_ROLES):
        raise FactsError(f"{MODEL_USE_PAPERS_SOURCE}: the roles are {sorted(letters.values())}, "
                         f"not the ones this version knows ({MODEL_ROLES})")
    catalogue = papers["gens"]
    used: dict[str, set[str]] = {key: set() for key in catalogue}
    work_rows, quote_rows, dropped = [], [], []
    for wid in sorted(papers["papers"]):
        if wid not in works:
            dropped.append(wid)
            continue
        uses: dict[tuple[str, str], set[str]] = {}
        quotes = []
        for key, name, roles, quote, verbatim in papers["papers"][wid]:
            if key not in catalogue or not set(roles) <= set(letters):
                raise FactsError(f"{MODEL_USE_PAPERS_SOURCE}: {wid} names the unknown model or role {key!r}, {roles!r}")
            uses.setdefault((key, name), set()).update(letters[c] for c in roles)
            used[key].add(wid)
            # verbatim: the site found the sentence word for word in the text it read
            quotes.append({"model": key, "name": name, "roles": [r for r in MODEL_ROLES if r in {letters[c] for c in roles}],
                           "quote": quote, "verbatim": bool(verbatim)})
        quote_rows.append({"id": wid, "quotes": quotes})
        work_rows.append({"id": wid, "models": [
            {"model": key, "name": name, "roles": [r for r in MODEL_ROLES if r in roles]}
            for (key, name), roles in uses.items()]})
    models = []
    for key in sorted(catalogue):
        label, family, kind, is_open, release = catalogue[key]
        listing = "other" if key.startswith("n:") else "family_only" if key.startswith("any-") else "generation"
        row = {"id": key, "label": label, "family": family, "kind": kind, "open_weights": is_open,
               "release": release, "listing": listing, "works": len(used[key])}
        models.append({k: row[k] for k in MODEL_FIELDS})
    return work_rows, models, quote_rows, {"works_not_in_snapshot": dropped}


def build_facts(source_dir: str | Path, snapshot_dir: str | Path, out_dir: str | Path) -> dict:
    """Write the fact files of a snapshot into out_dir from the site's files in source_dir; returns facts.json.

    source_dir: a directory holding the platform repository's files at the snapshot's source commit
    (see the module description). The files must be for the snapshot's release.
    """
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    snap = Snapshot(snapshot_dir)
    site = _load(source_dir, TEAMS_SOURCE)
    index = _load(source_dir, TEAMS_INDEX_SOURCE)
    release = (site.get("meta") or {}).get("release")
    if release != snap.release:
        raise FactsError(f"{TEAMS_SOURCE} in {source_dir} is for release {release}; the snapshot is {snap.release}")
    rows, left_out = research_team_rows(site, index, snap.works)
    out_dir.mkdir(parents=True, exist_ok=True)
    use = _load(source_dir, MODEL_USE_PAPERS_SOURCE)
    use_meta = _load(source_dir, MODEL_USE_SOURCE)["meta"]
    if use_meta.get("through") != snap.manifest["cutoff"]:
        raise FactsError(f"{MODEL_USE_SOURCE} in {source_dir} runs through {use_meta.get('through')}; the snapshot's "
                         f"cutoff is {snap.manifest['cutoff']}")
    work_models, models, quotes, models_left_out = model_rows(use, snap.works)

    def jsonl(name: str, lines: list[dict]) -> None:
        _replace_into(out_dir, name, lambda p: p.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines), encoding="utf-8"))

    jsonl(RESEARCH_TEAMS_NAME, rows)
    jsonl(WORK_MODELS_NAME, work_models)
    jsonl(MODELS_NAME, models)
    jsonl(MODEL_QUOTES_NAME, quotes)
    meta = site["meta"]
    with_team = {w for r in rows for w in r["works"]}
    info = {
        "release": snap.release,
        "source_commit": snap.manifest.get("source_commit"),
        "research_teams": {
            "source": {TEAMS_SOURCE: sha256_file(source_dir / TEAMS_SOURCE),
                       TEAMS_INDEX_SOURCE: sha256_file(source_dir / TEAMS_INDEX_SOURCE)},
            "built": meta.get("built"),
            "teams": len(rows),
            "works_with_team": len(with_team),
            "works_without_team": len(snap.works) - len(with_team),
            "works_not_in_snapshot": left_out["works_not_in_snapshot"],
            "lead_rule": LEAD_RULE.format(min_last=meta.get("advisorMinLast"),
                                          min_known=meta.get("advisorMinLastKnownFigure")),
            "left_out": "the site's ranking scores, members, collaboration and reuse links, and editorial notes",
        },
        "model_use": {
            "source": {MODEL_USE_PAPERS_SOURCE: sha256_file(source_dir / MODEL_USE_PAPERS_SOURCE),
                       MODEL_USE_SOURCE: sha256_file(source_dir / MODEL_USE_SOURCE)},
            "extracted": use_meta.get("extracted"),
            "through": use_meta.get("through"),
            "reader": use_meta.get("reader"),
            "years": use_meta.get("years"),
            # what the site's reader covered; which works were read in full is not recorded per work
            "works_read": use_meta.get("papersRead"),
            "works_read_in_full": use_meta.get("analysed"),
            "works_read_from_abstract_only": use_meta.get("abstractOnly"),
            "works_with_models": len(work_models),
            "works_without_record": len(snap.works) - len(work_models),
            "works_not_in_snapshot": models_left_out["works_not_in_snapshot"],
            "uses": sum(len(r["models"]) for r in work_models),
            "models": len(models),
            "models_by_listing": {k: sum(1 for m in models if m["listing"] == k) for k in MODEL_LISTINGS},
            "roles": MODEL_ROLES,
            "quotes": sum(len(r["quotes"]) for r in quotes),
            "quotes_verbatim": sum(1 for r in quotes for x in r["quotes"] if x["verbatim"]),
        },
        "files": {RESEARCH_TEAMS_NAME: {"sha256": sha256_file(out_dir / RESEARCH_TEAMS_NAME), "records": len(rows)},
                  WORK_MODELS_NAME: {"sha256": sha256_file(out_dir / WORK_MODELS_NAME), "records": len(work_models)},
                  MODELS_NAME: {"sha256": sha256_file(out_dir / MODELS_NAME), "records": len(models)},
                  MODEL_QUOTES_NAME: {"sha256": sha256_file(out_dir / MODEL_QUOTES_NAME), "records": len(quotes)}},
    }
    _replace_into(out_dir, FACTS_INFO_NAME, lambda p: p.write_text(
        json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"))
    return info
