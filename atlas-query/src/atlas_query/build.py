"""Build a release-pinned, read-only snapshot of the Agent Safety Atlas.

The snapshot is one SQLite file (works, topics, citations, threads), a vector
file whose rows follow the works table, a file of records outside the main
library, and a manifest. It is derived only from the platform's published data
files and the star-map build's caches; it never contacts the network and never calls
a model. Work selection and field definitions mirror the site's own builders
(build_topic_guides.py) so that numbers returned to agents match the site.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SNAPSHOT_FORMAT = 2
DB_NAME = "atlas.sqlite"
MANIFEST_NAME = "manifest.json"
VECTORS_NAME = "vectors.npy"
OUTSIDE_NAME = "outside.jsonl"
# Statuses written to OUTSIDE_NAME: screened records that are not part of the main library.
OUTSIDE_STATUSES = ("needs_review", "out_of_scope")

# Input files, relative to a platform checkout.
INPUTS = {
    "atlas": "dist/data/atlas.json",
    "taxonomy": "dist/data/topic-taxonomy.json",
    "guides": "dist/data/topic-guides.json",
    "updates": "dist/data/updates.json",
    "starmap": "dist/data/starmap.json",
    # Untracked cache written by the star-map build: title + abstract per work (SPECTER2 input).
    "texts": "research-paths/starmap/texts.jsonl",
    # Untracked caches of the same build: one L2-normalised vector per work, and the row order.
    "embeddings": "research-paths/starmap/embeddings.npy",
    "embedding_ids": "research-paths/starmap/embedding-ids.json",
}
# Citation shards; only indices below starmap meta.shards belong to the current release.
REL_SHARD = "dist/data/starmap-rel-{n}.json"
# A citations file given to build() replaces the links and counts of the star map (Semantic Scholar).
# Fields it must have besides "edges" and "citedByCount": where the data comes from, the day it was
# fetched (YYYY-MM-DD), and its licence with a URL. They go into the manifest.
CITATIONS_FILE_FIELDS = ("source", "fetched", "license", "licenseUrl")

DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE themes (theme TEXT PRIMARY KEY, label TEXT NOT NULL, position INTEGER NOT NULL);
CREATE TABLE topics (topic TEXT PRIMARY KEY, theme TEXT NOT NULL, position INTEGER NOT NULL);
CREATE TABLE forms (form TEXT PRIMARY KEY, label TEXT NOT NULL, position INTEGER NOT NULL);
CREATE TABLE works (
    id TEXT PRIMARY KEY,
    work_id TEXT,
    title TEXT NOT NULL,
    url TEXT,
    date TEXT,              -- first recorded date as recorded: YYYY, YYYY-MM or YYYY-MM-DD
    date_precision TEXT,    -- day | month | year | NULL
    date_start TEXT,        -- earliest day the recorded date can mean
    date_end TEXT,          -- latest day the recorded date can mean
    year INTEGER,           -- NULL when unknown or after the cutoff year (site rule)
    half TEXT,              -- YYYY-H1/H2, NULL when precision is year
    quarter TEXT,           -- YYYY-Q1..Q4, NULL when precision is year
    month TEXT,             -- YYYY-MM, NULL when precision is year
    date_basis TEXT,
    form TEXT,
    published INTEGER NOT NULL,   -- publication status published or accepted (official evidence)
    has_code INTEGER NOT NULL,    -- at least one linked resource of kind repository
    venue TEXT,                   -- venue name when published or accepted
    venue_reported TEXT,
    summary TEXT,
    abstract TEXT,                -- title+abstract input of the star map; see abstract_source
    abstract_source TEXT,         -- screening_input_abstract | semantic_scholar_abstract | atlas_editorial_summary | ...
    citations INTEGER,            -- citation count from the meta citations_source; NULL = unknown, not zero
    arxiv_id TEXT,
    doi TEXT,
    record TEXT NOT NULL          -- full source record, JSON
);
CREATE TABLE work_topics (id TEXT NOT NULL, topic TEXT NOT NULL, PRIMARY KEY (id, topic));
CREATE TABLE resources (id TEXT PRIMARY KEY, kind TEXT, title TEXT, url TEXT);
CREATE TABLE teams (id TEXT PRIMARY KEY, name TEXT, type TEXT);
CREATE TABLE citations (src TEXT NOT NULL, dst TEXT NOT NULL, PRIMARY KEY (src, dst));  -- src cites dst
CREATE INDEX citations_dst ON citations (dst);
CREATE TABLE threads (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    label TEXT NOT NULL,          -- keyword label, comma separated; empty for the unclustered rest of a topic
    median_year INTEGER,
    unclustered INTEGER NOT NULL  -- 1: works of the topic that fell in no cluster
);
CREATE TABLE work_threads (
    thread TEXT NOT NULL,
    id TEXT NOT NULL,
    role TEXT NOT NULL,           -- member: clustered into the thread | attached: assigned to it afterwards
    bright INTEGER NOT NULL,      -- 1: one of the thread's highlighted works
    PRIMARY KEY (thread, id)
);
CREATE VIRTUAL TABLE works_fts USING fts5(
    id UNINDEXED, title, abstract, summary, aliases, tokenize = 'porter unicode61');
"""

TABLE_ORDER = ["meta", "themes", "topics", "forms", "works", "work_topics", "resources", "teams",
               "citations", "threads", "work_threads"]


class BuildError(Exception):
    """Inputs are missing or inconsistent; no snapshot is written."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def date_parts(first: str | None, cutoff: str) -> dict:
    """Split a recorded first date into the fields used for filtering and binning."""
    out = dict(date=first or None, date_precision=None, date_start=None, date_end=None,
               year=None, half=None, quarter=None, month=None)
    m = DATE_RE.match(first or "")
    if not m:
        return out
    y, mo, d = m.groups()
    out["date_precision"] = "day" if d else "month" if mo else "year"
    if mo:
        last = calendar.monthrange(int(y), int(mo))[1]
        out["date_start"] = f"{y}-{mo}-{d or '01'}"
        out["date_end"] = f"{y}-{mo}-{d or f'{last:02d}'}"
    else:
        out["date_start"], out["date_end"] = f"{y}-01-01", f"{y}-12-31"
    if y <= cutoff[:4]:  # site rule: a year after the cutoff year is not shown
        out["year"] = int(y)
        if mo:
            out["month"] = f"{y}-{mo}"
            out["quarter"] = f"{y}-Q{(int(mo) - 1) // 3 + 1}"
            out["half"] = f"{y}-H{1 if int(mo) <= 6 else 2}"
    return out


def _git(source: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(source), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _input_record(source: Path, rel: str) -> dict:
    path = source / rel
    if not path.is_file():
        raise BuildError(f"missing input {rel} under {source}")
    tracked = _git(source, "ls-files", "--error-unmatch", rel) is not None
    dirty = bool(_git(source, "status", "--porcelain", "--", rel)) if tracked else None
    return {"path": rel, "sha256": sha256_file(path), "git_tracked": tracked, "dirty": dirty}


def _latest_release(updates: dict) -> str:
    rels = [r.get("release", "") for r in updates.get("releases", [])]
    rels = [r for r in rels if re.fullmatch(r"R\d+", r)]
    if not rels:
        raise BuildError("updates.json lists no release")
    return max(rels, key=lambda r: int(r[1:]))


def _norm_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(), flags=re.I).lower()


def select_works(atlas: dict, taxonomy: dict, cutoff: str) -> list[dict]:
    """Active works and their derived fields, following build_topic_guides.py."""
    canonical = {t for t, v in taxonomy["topics"].items() if v["category"] != "other"}
    repository_ids = {r["id"] for r in atlas["resources"] if r.get("kind") == "repository"}
    rows = []
    for p in atlas["papers"]:
        attrs = p.get("attributes") or {}
        if p.get("status") != "included" or attrs.get("withdrawal"):
            continue
        parts = date_parts(p.get("firstRecordedDate"), cutoff)
        if parts["date_precision"] == "day" and parts["date"] > cutoff:
            continue
        pub = p.get("publication") or {}
        published = pub.get("status") in ("published", "accepted")
        rows.append({
            "id": p["id"],
            "work_id": p.get("workId"),
            "title": p.get("title") or "",
            "url": p.get("url"),
            **parts,
            "date_basis": attrs.get("date_basis") or p.get("yearBasis"),
            "form": taxonomy.get("paperForms", {}).get(p["id"]),
            "published": int(published),
            "has_code": int(bool(repository_ids.intersection(p.get("resources") or []))),
            "venue": pub.get("venueName") if published else None,
            "venue_reported": pub.get("venueReported") or p.get("venueReported"),
            "summary": p.get("summary"),
            "arxiv_id": attrs.get("arxiv_id"),
            "doi": _norm_doi(attrs.get("doi") or pub.get("doi")),
            "record": json.dumps(p, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            "topics": sorted(t for t in taxonomy["paperTopics"].get(p["id"], []) if t in canonical),
        })
    rows.sort(key=lambda r: r["id"])
    return rows


def content_hash(conn: sqlite3.Connection) -> str:
    """Hash of every table's rows in a fixed order; independent of SQLite file layout."""
    h = hashlib.sha256()
    for table in TABLE_ORDER:
        cols = [c[1] for c in conn.execute(f"PRAGMA table_info({table})")]
        if not cols:  # table added by a later snapshot format; older snapshots hash as before
            continue
        h.update(f"#{table}:{','.join(cols)}\n".encode())
        order = ",".join(str(i + 1) for i in range(len(cols)))
        for row in conn.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            h.update(json.dumps(tuple(row), ensure_ascii=False, separators=(",", ":")).encode())
            h.update(b"\n")
    return h.hexdigest()


def read_citations(source: Path, starmap: dict, inputs: dict) -> list[tuple[str, str]]:
    """(src, dst) work-id pairs, src cites dst, from the refs lists of the current shards."""
    ids = starmap["ids"]
    shards = starmap.get("meta", {}).get("shards")
    if not isinstance(shards, int) or shards < 1:
        raise BuildError("starmap.json meta.shards is missing; cannot tell which starmap-rel files are current")
    refs, cited_by, seen = set(), set(), set()
    for n in range(shards):
        rel = REL_SHARD.format(n=n)
        inputs[f"rel-{n}"] = _input_record(source, rel)
        for key, entry in json.loads((source / rel).read_text()).items():
            i = int(key)
            seen.add(i)
            refs.update((i, j) for j in entry.get("refs", []))
            cited_by.update((j, i) for j in entry.get("citedBy", []))
    if seen != set(range(len(ids))):
        raise BuildError(f"starmap-rel shards 0..{shards - 1} cover {len(seen)} works, starmap.json has {len(ids)}")
    if refs != cited_by:
        raise BuildError(f"starmap-rel refs and citedBy disagree on {len(refs ^ cited_by)} links")
    bad = [(i, j) for i, j in refs if not (isinstance(j, int) and 0 <= j < len(ids)) or i == j]
    if bad:
        raise BuildError(f"starmap-rel has {len(bad)} links to itself or outside the works list, e.g. {bad[0]}")
    return sorted((ids[i], ids[j]) for i, j in refs)


def read_citations_file(path: Path, ids: list[str], inputs: dict) -> tuple[list[tuple[str, str]], dict]:
    """(src, dst) work-id pairs, src cites dst, from a citations file; and what the snapshot records about it.

    The file is one JSON object: {"source", "fetched" (YYYY-MM-DD), "license", "licenseUrl",
    "edges": [[citing id, cited id], ...], "citedByCount": {id: int}}, with Atlas record ids.
    Links with an end that is not in ids are dropped and counted; a link from a work to itself is an error.
    The dict returned holds the manifest fields citations_source, citations_observed, citations_licence and
    citations_file (what was kept, dropped, repeated), and cited_by_count: the count of each work of ids
    the file gives one for (a work without one has an unknown count, not zero)."""
    path = Path(path)
    if not path.is_file():
        raise BuildError(f"citations file {path} does not exist")
    inputs["citations"] = {"path": str(path.resolve()), "sha256": sha256_file(path), "git_tracked": None,
                           "dirty": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise BuildError(f"citations file {path} is not JSON: {e}")
    if not isinstance(data, dict):
        raise BuildError(f"citations file {path} is not a JSON object")
    lacking = [k for k in CITATIONS_FILE_FIELDS if not isinstance(data.get(k), str) or not data[k].strip()]
    if lacking:
        raise BuildError(f"citations file {path} lacks {lacking}: a snapshot must say where its citations come "
                         "from, when they were fetched and under which licence")
    if not DAY_RE.match(data["fetched"]):
        raise BuildError(f"citations file {path}: fetched is {data['fetched']!r}, not a day YYYY-MM-DD")
    edges, counts = data.get("edges"), data.get("citedByCount")
    if not isinstance(edges, list) or not isinstance(counts, dict):
        raise BuildError(f"citations file {path} needs 'edges' (a list of [citing, cited] id pairs) and "
                         "'citedByCount' (an object of id: count)")
    pairs = []
    for e in edges:
        if not (isinstance(e, list) and len(e) == 2 and all(isinstance(x, str) for x in e)):
            raise BuildError(f"citations file {path}: edge {e!r} is not a [citing id, cited id] pair")
        pairs.append((e[0], e[1]))
    loops = [p for p in pairs if p[0] == p[1]]
    if loops:
        raise BuildError(f"citations file {path} has {len(loops)} links from a work to itself, e.g. {loops[0]}")
    bad = [k for k, v in counts.items() if isinstance(v, bool) or not isinstance(v, int) or v < 0]
    if bad:
        raise BuildError(f"citations file {path}: citedByCount of {len(bad)} ids is not a count, e.g. {bad[0]}")
    known = set(ids)
    unique = set(pairs)
    kept = sorted(p for p in unique if p[0] in known and p[1] in known)
    cited_by_count = {k: v for k, v in counts.items() if k in known}
    return kept, {
        "citations_source": data["source"],
        "citations_observed": data["fetched"],
        "citations_licence": {"name": data["license"], "url": data["licenseUrl"]},
        # edges: lines of the file; duplicates: lines repeating another; dropped: links with an end that is
        # not a work of this snapshot; kept: the links in the citations table
        "citations_file": {"edges": len(pairs), "duplicates": len(pairs) - len(unique),
                           "dropped": len(unique) - len(kept), "kept": len(kept),
                           "works_with_count": len(cited_by_count)},
        "cited_by_count": cited_by_count,
    }


def read_threads(starmap: dict, topics: set[str]) -> tuple[list[tuple], list[tuple]]:
    """Rows for the threads and work_threads tables."""
    ids = starmap["ids"]
    thread_rows, member_rows = [], []
    for t in starmap.get("threads", []):
        if t["topic"] not in topics:
            raise BuildError(f"thread {t['id']} belongs to unknown topic {t['topic']!r}")
        thread_rows.append((t["id"], t["topic"], ", ".join(t.get("label") or []), t.get("medianYear"),
                            int(bool(t.get("unclustered")))))
        bright = set(t.get("bright") or [])
        members = set(t["members"])
        for i in sorted(members):
            member_rows.append((t["id"], ids[i], "member", int(i in bright)))
        for i in sorted(set(t.get("attached") or []) - members):
            member_rows.append((t["id"], ids[i], "attached", int(i in bright)))
    if len({r[0] for r in thread_rows}) != len(thread_rows):
        raise BuildError("starmap.json has duplicate thread ids")
    return sorted(thread_rows), sorted(member_rows)


def read_vectors(source: Path, ids: list[str]) -> np.ndarray:
    """Embedding matrix with one row per work, in the order of ids."""
    order = json.loads((source / INPUTS["embedding_ids"]).read_text())
    mat = np.load(source / INPUTS["embeddings"], allow_pickle=False)
    if mat.ndim != 2 or mat.shape[0] != len(order) or sorted(order) != sorted(ids):
        raise BuildError(f"{INPUTS['embeddings']} is stale: embeddings {mat.shape} for {len(order)} ids vs "
                         f"{len(ids)} active works; rebuild the star map first")
    row = {w: i for i, w in enumerate(order)}
    mat = np.ascontiguousarray(mat[[row[w] for w in ids]], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    if len(ids) and not np.allclose(norms, 1.0, atol=1e-3):
        raise BuildError(f"{INPUTS['embeddings']}: embeddings are not L2-normalised "
                         f"(norms {norms.min():.4f}..{norms.max():.4f})")
    return mat


def outside_records(atlas: dict) -> list[dict]:
    """Screened records that are not in the main library: pending review or out of scope."""
    rows = []
    for p in atlas["papers"]:
        if p.get("status") not in OUTSIDE_STATUSES:
            continue
        attrs = p.get("attributes") or {}
        pub = p.get("publication") or {}
        rows.append({
            "id": p["id"], "status": p["status"], "title": p.get("title") or "", "url": p.get("url"),
            "date": p.get("firstRecordedDate"), "status_note": p.get("statusNote"),
            "scope_reason": p.get("scope"), "summary": p.get("summary"),
            "authors": p.get("authors") or [], "venue_reported": pub.get("venueReported") or p.get("venueReported"),
            "arxiv_id": attrs.get("arxiv_id"), "doi": _norm_doi(attrs.get("doi") or pub.get("doi")),
            "raw_tags": p.get("tags") or [],
        })
    rows.sort(key=lambda r: r["id"])
    return rows


def _replace_into(out_dir: Path, name: str, write) -> None:
    """Write a file under a temporary name in out_dir, then rename (the shared disk is a soft mount)."""
    tmp = out_dir / f".{name}.tmp"
    try:
        write(tmp)
        os.replace(tmp, out_dir / name)
    finally:
        if tmp.exists():
            tmp.unlink()


def build(source: str | Path, out_dir: str | Path, expect_release: str | None = None,
          citations: Path | None = None) -> dict:
    """Build a snapshot from a platform checkout into out_dir; returns the manifest.

    citations: a citations file (see read_citations_file). The citations table and each work's citation
    count then come from it instead of the star map (Semantic Scholar), and the manifest records its
    source, fetch date and licence. Without it the snapshot is built exactly as before."""
    source, out_dir = Path(source).resolve(), Path(out_dir)
    inputs = {name: _input_record(source, rel) for name, rel in INPUTS.items()}
    data = {}
    for name, rel in INPUTS.items():
        if name in ("embeddings", "embedding_ids"):
            continue
        text = (source / rel).read_text()
        data[name] = ([json.loads(line) for line in text.splitlines() if line.strip()]
                      if rel.endswith(".jsonl") else json.loads(text))
    atlas, taxonomy, guides, updates, starmap, texts = (
        data[k] for k in ("atlas", "taxonomy", "guides", "updates", "starmap", "texts"))

    release = _latest_release(updates)
    cutoff = atlas["meta"]["cutoff"]
    gmeta = guides.get("meta", {})
    if gmeta.get("release") != release or gmeta.get("cutoff") != cutoff:
        raise BuildError(
            f"inputs disagree: updates.json latest release {release}, atlas cutoff {cutoff}, "
            f"topic-guides release {gmeta.get('release')} cutoff {gmeta.get('cutoff')}")
    if expect_release and expect_release != release:
        raise BuildError(f"expected release {expect_release}, inputs are {release}")
    works = select_works(atlas, taxonomy, cutoff)
    ids = [w["id"] for w in works]
    smeta = starmap.get("meta", {})
    if smeta.get("release") != release or sorted(starmap.get("ids", [])) != ids:
        raise BuildError(f"starmap.json is stale: release {smeta.get('release')}, "
                         f"{len(starmap.get('ids', []))} works vs {len(ids)} active works in {release}")
    text_by_id = {t["id"]: t for t in texts}
    if sorted(text_by_id) != ids:
        raise BuildError(f"{INPUTS['texts']} is stale: {len(text_by_id)} works vs {len(ids)} active works; "
                         "rebuild the star map first")
    if citations is None:
        links, cfile = None, None          # links are read from the star map's shards below, as before
        cites = dict(zip(starmap["ids"], starmap["cites"]))
    else:
        links, cfile = read_citations_file(Path(citations), ids, inputs)
        cites = cfile["cited_by_count"]
    for w in works:
        t = text_by_id[w["id"]]
        w["abstract"], w["abstract_source"] = t.get("text"), t.get("source")
        c = cites.get(w["id"])
        w["citations"] = c if isinstance(c, int) and c >= 0 else None
    themes = [c for c in taxonomy["categories"] if c["id"] != "other"]
    topic_rows = [(t, c["id"], i) for c in themes for i, t in enumerate(c["topics"])]
    if links is None:
        links = read_citations(source, starmap, inputs)
    thread_rows, work_thread_rows = read_threads(starmap, {t for t, _, _ in topic_rows})
    vectors = read_vectors(source, ids)
    outside = outside_records(atlas)
    for name, rec in inputs.items():
        if rec["dirty"]:
            raise BuildError(f"input {rec['path']} has uncommitted changes; build from a clean commit")

    meta = {
        "format": SNAPSHOT_FORMAT,
        "release": release,
        "cutoff": cutoff,
        "scope_policy": atlas["meta"].get("scopePolicy"),
        "source_commit": _git(source, "rev-parse", "HEAD"),
        "citations_source": smeta.get("citationSource") if cfile is None else cfile["citations_source"],
        "citations_observed": smeta.get("citationObserved") if cfile is None else cfile["citations_observed"],
        # only with a citations file: a build without one keeps the meta table, and so the content hash, as before
        **({"citations_licence": cfile["citations_licence"]} if cfile is not None else {}),
        "embedding_model": smeta.get("model"),
    }

    # SQLite needs file locks, which hang on the shared NFS mount: build locally, then copy.
    fd, tmp = tempfile.mkstemp(prefix="atlas-", suffix=".sqlite")
    os.close(fd)
    try:
        conn = sqlite3.connect(tmp)
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [(k, json.dumps(v)) for k, v in sorted(meta.items())])
        conn.executemany("INSERT INTO themes VALUES (?, ?, ?)",
                         [(c["id"], c["en"], i) for i, c in enumerate(themes)])
        conn.executemany("INSERT INTO topics VALUES (?, ?, ?)", topic_rows)
        conn.executemany("INSERT INTO forms VALUES (?, ?, ?)",
                         [(f["id"], f["en"], i) for i, f in enumerate(taxonomy["forms"])])
        cols = [c for c in works[0] if c != "topics"] if works else []
        conn.executemany(
            f"INSERT INTO works ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [tuple(w[c] for c in cols) for w in works])
        conn.executemany("INSERT INTO work_topics VALUES (?, ?)",
                         [(w["id"], t) for w in works for t in w["topics"]])
        linked_res = {r for w in works for r in json.loads(w["record"]).get("resources") or []}
        conn.executemany("INSERT INTO resources VALUES (?, ?, ?, ?)", sorted(
            (r["id"], r.get("kind"), r.get("title"), r.get("url")) for r in atlas["resources"] if r["id"] in linked_res))
        linked_teams = {t for w in works for t in json.loads(w["record"]).get("teams") or []}
        conn.executemany("INSERT INTO teams VALUES (?, ?, ?)", sorted(
            (t["id"], t.get("name"), t.get("type")) for t in atlas["teams"] if t["id"] in linked_teams))
        conn.executemany("INSERT INTO citations VALUES (?, ?)", links)
        conn.executemany("INSERT INTO threads VALUES (?, ?, ?, ?, ?)", thread_rows)
        conn.executemany("INSERT INTO work_threads VALUES (?, ?, ?, ?)", work_thread_rows)
        conn.executemany("INSERT INTO works_fts VALUES (?, ?, ?, ?, ?)", [
            (w["id"], w["title"], w["abstract"] or "", w["summary"] or "",
             " ".join(json.loads(w["record"]).get("searchAliases") or [])) for w in works])
        conn.commit()
        digest = content_hash(conn)
        conn.close()

        precision = {}
        for w in works:
            precision[w["date_precision"] or "none"] = precision.get(w["date_precision"] or "none", 0) + 1
        manifest = {
            **meta,
            "content_hash": digest,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_dir": str(source),
            "inputs": inputs,
            **({"citations_file": cfile["citations_file"]} if cfile is not None else {}),
            "counts": {
                "works": len(works),
                "works_without_topic": sum(1 for w in works if not w["topics"]),
                "date_precision": dict(sorted(precision.items())),
                "themes": len(themes),
                "topics": len(topic_rows),
                "forms": len(taxonomy["forms"]),
                "citations": len(links),
                "threads": len(thread_rows),
            },
        }
        out_dir.mkdir(parents=True, exist_ok=True)

        def save_vectors(path: Path) -> None:
            with open(path, "wb") as f:
                np.save(f, vectors, allow_pickle=False)

        _replace_into(out_dir, VECTORS_NAME, save_vectors)
        _replace_into(out_dir, OUTSIDE_NAME, lambda path: path.write_text("".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in outside)))
        by_status: dict[str, int] = {}
        for r in outside:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        # Files next to the database. Records in OUTSIDE_NAME are not works: they are in no table and no count.
        manifest["files"] = {
            VECTORS_NAME: {"sha256": sha256_file(out_dir / VECTORS_NAME), "rows": int(vectors.shape[0]),
                           "dim": int(vectors.shape[1]), "dtype": "float32", "row_order": "works.id ascending"},
            OUTSIDE_NAME: {"sha256": sha256_file(out_dir / OUTSIDE_NAME), "records": len(outside),
                           "by_status": dict(sorted(by_status.items()))},
        }
        _replace_into(out_dir, DB_NAME, lambda path: shutil.copyfile(tmp, path))
        # The manifest goes last: a snapshot without it is not a snapshot.
        _replace_into(out_dir, MANIFEST_NAME, lambda path: path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return manifest
