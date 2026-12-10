"""The text data files of one release: export them from a snapshot, check them, rebuild a snapshot from them.

The data files are what is handed to an agent, with or without scripts. They are
plain text (plus one vector file) and are the reference: the SQLite database the
scripts query is rebuilt from them on first use, into a local cache directory.

    works.jsonl       one work per line: basic fields only (WORK_FIELDS)
    abstracts.jsonl   id, abstract, editorial summary
    teams.jsonl       one team (organization or research group) per line, with the ids of its works
    resources.jsonl   one open resource (repository, dataset, model, ...) per line, with the ids of its works
    citations.csv     citing,cited: one citation between two works of the library per line
    threads.json      threads (clusters inside a topic) with their works
    vectors.npy       one L2-normalised embedding per work
    vector_ids.json   work id of each row of vectors.npy
    text_vectors.npy, text_model.safetensors, text_vocab.txt, text_config.json
                      optional (all four or none): a small text model and one vector per work made with it,
                      rows in the order of vector_ids.json; matching by a question's text needs them (textenc.py)
    outside.jsonl     records pending review or out of scope: not works, in no count
    research_teams.jsonl, work_models.jsonl, models.jsonl, model_quotes.jsonl
                      optional (the fact files, see facts.py): the site's research teams, the models each
                      work uses, the model list, and the sentences the model records were read from.
                      model_quotes.jsonl may be deleted from a data directory (OPTIONAL_FILES)
    MANIFEST.json     release, cutoff, counts, vocabulary, sha256 of every file above

Exporting the same snapshot twice gives byte-identical files: nothing here depends
on the time, the machine or the output path.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from .core import FACTS_INFO_NAME, MODEL_QUOTES_NAME, MODELS_NAME, RESEARCH_TEAMS_NAME, WORK_MODELS_NAME, Snapshot
from .facts import FACT_FILES
from .textenc import (TEXT_FILES, TEXT_INFO_NAME, TEXT_VECTORS_NAME, TEXT_WEIGHTS_NAME, TextEncoder,
                      work_text)
from .build import (DB_NAME, MANIFEST_NAME, OUTSIDE_NAME, SCHEMA, SNAPSHOT_FORMAT, VECTORS_NAME, _replace_into,
                    content_hash, date_parts, sha256_file)

DATA_FORMAT = 2
DATA_FORMAT_TEXT = 3      # format 2 plus the four text files; scripts older than the text model refuse it
DATA_FORMAT_FACTS = 4     # the fact files too; the manifest says whether the text files are there ("text_model")
# Files the manifest lists that a data directory may lack: when present they must match their hash.
# The quoted sentences are fragments of the papers' text; a release can leave them out by deleting the file.
OPTIONAL_FILES = [MODEL_QUOTES_NAME]
WORKS_NAME = "works.jsonl"
ABSTRACTS_NAME = "abstracts.jsonl"
TEAMS_NAME = "teams.jsonl"
RESOURCES_NAME = "resources.jsonl"
CITATIONS_NAME = "citations.csv"
THREADS_NAME = "threads.json"
VECTOR_IDS_NAME = "vector_ids.json"
DATA_MANIFEST_NAME = "MANIFEST.json"
# Every file the manifest lists, in the order they are written.
DATA_FILES = [WORKS_NAME, ABSTRACTS_NAME, TEAMS_NAME, RESOURCES_NAME, CITATIONS_NAME, THREADS_NAME, VECTORS_NAME,
              VECTOR_IDS_NAME, OUTSIDE_NAME]

# The fields of one line of works.jsonl, in order. Changing this list changes what every setting sees.
WORK_FIELDS = ["id", "title", "authors", "date", "form", "venue", "citations", "url", "has_code", "topics", "threads"]
TEAM_FIELDS = ["id", "name", "type", "works"]
RESOURCE_FIELDS = ["id", "kind", "title", "url", "works"]
ABSTRACT_FIELDS = ["id", "abstract", "summary"]
CITATION_COLUMNS = ["citing", "cited"]

# Fields of a full snapshot that the data files do not carry. A snapshot rebuilt from the data
# files lists them in its manifest, and queries refuse them instead of answering with blanks.
ABSENT_FIELDS = ["aliases", "arxiv_id", "doi", "date_basis", "venue_reported", "abstract_source", "scope_reason",
                 "claim_status", "status_note", "raw_tags", "evidence"]

CACHE_ENV = "ATLAS_CACHE_DIR"


class DataError(RuntimeError):
    """The data files are missing, changed or inconsistent with their manifest."""


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_text_dir(text_dir: Path, snap: Snapshot) -> dict:
    """The description of a text index (text_model.json), after checking that it belongs to this snapshot:
    one row per work, and rows that are the encoding of the works at their positions."""
    missing = [n for n in TEXT_FILES + [TEXT_INFO_NAME] if not (text_dir / n).is_file()]
    if missing:
        raise DataError(f"text index at {text_dir} lacks {missing}; build it with build_text_index")
    info = json.loads((text_dir / TEXT_INFO_NAME).read_text(encoding="utf-8"))
    matrix = np.load(text_dir / TEXT_VECTORS_NAME, allow_pickle=False)
    ids = sorted(snap.works)
    if info.get("release") != snap.release or matrix.ndim != 2 or matrix.shape[0] != len(ids):
        raise DataError(f"text index at {text_dir} is for release {info.get('release')} with {matrix.shape[0]} rows; "
                        f"the snapshot is {snap.release} with {len(ids)} works")
    if sha256_file(text_dir / TEXT_WEIGHTS_NAME) != info.get("weights_sha256"):
        raise DataError(f"{TEXT_WEIGHTS_NAME} at {text_dir} is not the model the text vectors were made with")
    encoder = TextEncoder(text_dir)
    for row in sorted({0, len(ids) // 2, len(ids) - 1} - {-1}):      # first, middle and last work
        r = snap.conn.execute("SELECT title, abstract FROM works WHERE id = ?", (ids[row],)).fetchone()
        if float(matrix[row] @ encoder.encode(work_text(r["title"], r["abstract"]))) < 0.999:
            raise DataError(f"{TEXT_VECTORS_NAME} at {text_dir}: row {row} is not the encoding of work {ids[row]}; "
                            "the text index does not follow this snapshot's works")
    return info


def _check_facts_dir(facts_dir: Path, snap: Snapshot) -> dict:
    """The description of the fact files (facts.json), after checking that they are complete, unchanged
    and made for this snapshot."""
    missing = [n for n in FACT_FILES + [FACTS_INFO_NAME] if not (facts_dir / n).is_file()]
    if missing:
        raise DataError(f"fact files at {facts_dir} lack {missing}; build them with build_facts")
    info = json.loads((facts_dir / FACTS_INFO_NAME).read_text(encoding="utf-8"))
    if info.get("release") != snap.release or info.get("source_commit") != snap.manifest.get("source_commit"):
        raise DataError(f"fact files at {facts_dir} are for release {info.get('release')} at commit "
                        f"{info.get('source_commit')}; the snapshot is {snap.release} at "
                        f"{snap.manifest.get('source_commit')}")
    for name in FACT_FILES:
        if sha256_file(facts_dir / name) != info["files"][name]["sha256"]:
            raise DataError(f"{facts_dir / name} does not match the hash in {FACTS_INFO_NAME}")
    return info


def export_data(snapshot_dir: str | Path, out_dir: str | Path, text_dir: str | Path | None = None,
                facts_dir: str | Path | None = None) -> dict:
    """Write the data files of a snapshot into out_dir; returns the data manifest.

    text_dir: a text index made by build_text_index for this snapshot. Its four files are copied in and
    the manifest records the model; without it the data files are as before and matching by text is absent.
    facts_dir: the fact files made by build_facts for this snapshot (research teams, model use). They are
    copied in and the manifest records what they cover; without it the filters over them are absent.
    """
    snap = Snapshot(snapshot_dir)
    snap._need_format_2("exporting data files")
    text_info = _check_text_dir(Path(text_dir), snap) if text_dir is not None else None
    facts_info = _check_facts_dir(Path(facts_dir), snap) if facts_dir is not None else None
    q = snap.conn.execute
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(snap.works)

    work_threads: dict[str, list[str]] = {i: [] for i in ids}
    for tid in sorted(snap.thread_works):
        for wid in snap.thread_works[tid]:
            work_threads[wid].append(tid)
    works = []
    for i in ids:
        w = snap.works[i]
        row = {"id": i, "title": w["title"], "authors": snap.work_authors[i], "date": w["date"], "form": w["form"],
               "venue": w["venue"], "citations": w["citations"], "url": w["url"], "has_code": bool(w["has_code"]),
               "topics": snap.work_topics[i], "threads": work_threads[i]}
        works.append({k: row[k] for k in WORK_FIELDS})
    abstracts = [{"id": r["id"], "abstract": r["abstract"], "summary": r["summary"]}
                 for r in q("SELECT id, abstract, summary FROM works ORDER BY id")]
    teams = [{"id": i, "name": t["name"], "type": t["type"], "works": snap.team_works[i]}
             for i, t in sorted(snap.teams.items())]
    resources = [{"id": i, "kind": r["kind"], "title": r["title"], "url": r["url"], "works": snap.resource_works[i]}
                 for i, r in sorted(snap.resources.items())]

    def tally(values) -> dict:
        counts: dict[str, int] = {}
        for v in values:
            counts[v or "unknown"] = counts.get(v or "unknown", 0) + 1
        return dict(sorted(counts.items()))

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CITATION_COLUMNS)
    n_citations = 0
    for r in q("SELECT src, dst FROM citations ORDER BY src, dst"):
        writer.writerow([r["src"], r["dst"]])
        n_citations += 1

    bright: dict[str, list[str]] = {}
    for r in q("SELECT thread, id FROM work_threads WHERE bright = 1 ORDER BY thread, id"):
        bright.setdefault(r["thread"], []).append(r["id"])
    threads = []
    for tid, t in sorted(snap.threads.items()):
        roles = snap.thread_works[tid]
        threads.append({"id": tid, "topic": t["topic"], "label": t["label"], "median_year": t["median_year"],
                        "unclustered": bool(t["unclustered"]),
                        "members": sorted(w for w, role in roles.items() if role == "member"),
                        "attached": sorted(w for w, role in roles.items() if role == "attached"),
                        "bright": bright.get(tid, [])})

    def text(name: str, content: str) -> None:
        _replace_into(out_dir, name, lambda p: p.write_text(content, encoding="utf-8"))

    text(WORKS_NAME, _jsonl(works))
    text(ABSTRACTS_NAME, _jsonl(abstracts))
    text(TEAMS_NAME, _jsonl(teams))
    text(RESOURCES_NAME, _jsonl(resources))
    text(CITATIONS_NAME, buf.getvalue())
    text(THREADS_NAME, json.dumps(threads, ensure_ascii=False, indent=1) + "\n")
    # The snapshot's vector rows already follow works.id ascending: copy the file unchanged.
    _replace_into(out_dir, VECTORS_NAME, lambda p: shutil.copyfile(snap.path / VECTORS_NAME, p))
    text(VECTOR_IDS_NAME, json.dumps(ids) + "\n")
    _replace_into(out_dir, OUTSIDE_NAME, lambda p: shutil.copyfile(snap.path / OUTSIDE_NAME, p))
    names = list(DATA_FILES)
    if text_info is not None:
        for name in TEXT_FILES:
            _replace_into(out_dir, name, lambda p, name=name: shutil.copyfile(Path(text_dir) / name, p))
        names += TEXT_FILES
    if facts_info is not None:
        for name in FACT_FILES:
            _replace_into(out_dir, name, lambda p, name=name: shutil.copyfile(Path(facts_dir) / name, p))
        names += FACT_FILES

    m = snap.manifest
    vec = m["files"][VECTORS_NAME]
    records = {WORKS_NAME: len(works), ABSTRACTS_NAME: len(abstracts), TEAMS_NAME: len(teams),
               RESOURCES_NAME: len(resources), CITATIONS_NAME: n_citations,
               THREADS_NAME: len(threads), VECTORS_NAME: vec["rows"], VECTOR_IDS_NAME: len(ids),
               OUTSIDE_NAME: m["files"][OUTSIDE_NAME]["records"]}
    if text_info is not None:
        records.update({name: None for name in TEXT_FILES})
        records[TEXT_VECTORS_NAME] = text_info["rows"]
    if facts_info is not None:
        records.update({name: facts_info["files"][name]["records"] for name in FACT_FILES})
    manifest = {
        "data_format": (DATA_FORMAT_FACTS if facts_info is not None else
                        DATA_FORMAT if text_info is None else DATA_FORMAT_TEXT),
        "release": m["release"],
        "cutoff": m["cutoff"],
        "works": len(works),
        "citations_observed": m.get("citations_observed"),
        "citations_source": m.get("citations_source"),
        # only when the snapshot was built from a citations file that states its licence (build --citations);
        # data files of other snapshots stay byte-identical to before
        **({"citations_licence": m["citations_licence"]} if "citations_licence" in m else {}),
        "scope_policy": m.get("scope_policy"),
        "embedding_model": m.get("embedding_model"),
        "vectors": {"rows": vec["rows"], "dim": vec["dim"], "dtype": vec["dtype"],
                    "row_order": f"{VECTOR_IDS_NAME} (work ids ascending, the order of {WORKS_NAME})"},
        "outside_by_status": m["files"][OUTSIDE_NAME].get("by_status", {}),
        "teams_by_type": tally(t["type"] for t in teams),
        "resources_by_kind": tally(r["kind"] for r in resources),
        "works_with_code": sum(1 for w in works if w["has_code"]),
        "works_without_team": sum(1 for i in ids if not snap.work_teams[i]),
        # Vocabulary: themes with their topics, and paper forms, in display order.
        "themes": [{"theme": t["theme"], "label": t["label"],
                    "topics": [x for x in snap.topics if snap.topic_theme[x] == t["theme"]]} for t in snap.themes],
        "forms": snap.forms,
        "source": {"snapshot_content_hash": m["content_hash"], "platform_commit": m.get("source_commit")},
        "files": {name: {"sha256": sha256_file(out_dir / name), "records": records[name]} for name in names},
    }
    if text_info is not None:
        # The model matching by text uses, and how the works were encoded; rows follow vector_ids.json.
        manifest["text_model"] = text_info
    if facts_info is not None:
        # What the fact files are made from and what they cover (facts.json without its file list).
        manifest["facts"] = {k: v for k, v in facts_info.items() if k != "files"}
        manifest["optional_files"] = list(OPTIONAL_FILES)
    # The manifest goes last: a data directory without it is not complete.
    text(DATA_MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    return manifest


def check_data(data_dir: str | Path) -> dict:
    """The data manifest, after checking that every listed file is present and unchanged."""
    data_dir = Path(data_dir)
    path = data_dir / DATA_MANIFEST_NAME
    if not path.is_file():
        raise DataError(f"no {DATA_MANIFEST_NAME} in {data_dir}: this is not an Atlas data directory")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {DATA_FORMAT: DATA_FILES, DATA_FORMAT_TEXT: DATA_FILES + TEXT_FILES,
                DATA_FORMAT_FACTS: DATA_FILES + (TEXT_FILES if "text_model" in manifest else []) + FACT_FILES,
                }.get(manifest.get("data_format"))
    if expected is None or sorted(manifest.get("files", {})) != sorted(expected):
        raise DataError(f"{path} is not a format {DATA_FORMAT}, {DATA_FORMAT_TEXT} or {DATA_FORMAT_FACTS} data "
                        "manifest; these scripts cannot read it")
    for name in expected:
        if not (data_dir / name).is_file():
            if name in OPTIONAL_FILES and name in manifest.get("optional_files", []):
                continue        # left out on purpose; what needs it says so when asked
            raise DataError(f"{data_dir / name} is missing")
        if sha256_file(data_dir / name) != manifest["files"][name]["sha256"]:
            raise DataError(f"{data_dir / name} does not match the hash in {DATA_MANIFEST_NAME}: the file was "
                            "changed or is incomplete. Restore the original data files.")
    return manifest


def _cache_root(cache_root: str | Path | None) -> Path:
    if cache_root is not None:
        return Path(cache_root)
    if os.environ.get(CACHE_ENV):
        return Path(os.environ[CACHE_ENV])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "atlas-skill"


def _build_snapshot(data_dir: Path, manifest: dict, manifest_sha: str, out: Path) -> None:
    """Write a format 2 snapshot (database, vectors, outside records, manifest) from checked data files."""
    cutoff = manifest["cutoff"]
    works = _read_jsonl(data_dir / WORKS_NAME)
    ids = [w["id"] for w in works]
    known = set(ids)
    if ids != sorted(known):
        raise DataError(f"{WORKS_NAME}: ids are not unique and ascending")
    abstracts = {a["id"]: a for a in _read_jsonl(data_dir / ABSTRACTS_NAME)}
    if sorted(abstracts) != ids:
        raise DataError(f"{ABSTRACTS_NAME} and {WORKS_NAME} do not list the same works")
    if json.loads((data_dir / VECTOR_IDS_NAME).read_text()) != ids:
        raise DataError(f"{VECTOR_IDS_NAME} does not follow the order of {WORKS_NAME}")
    with open(data_dir / CITATIONS_NAME, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != CITATION_COLUMNS:
        raise DataError(f"{CITATIONS_NAME}: expected the header {','.join(CITATION_COLUMNS)}")
    citations = [tuple(r) for r in rows[1:]]
    if any(len(c) != 2 or c[0] not in known or c[1] not in known for c in citations):
        raise DataError(f"{CITATIONS_NAME} has a row that does not link two works of {WORKS_NAME}")
    teams = _read_jsonl(data_dir / TEAMS_NAME)
    resources = _read_jsonl(data_dir / RESOURCES_NAME)
    links = {"teams": {i: [] for i in ids}, "resources": {i: [] for i in ids}}
    for key, name, rows_ in (("teams", TEAMS_NAME, teams), ("resources", RESOURCES_NAME, resources)):
        if [r["id"] for r in rows_] != sorted({r["id"] for r in rows_}):
            raise DataError(f"{name}: ids are not unique and ascending")
        for r in rows_:
            for wid in r["works"]:
                if wid not in known:
                    raise DataError(f"{name}: {r['id']} lists {wid}, which is not in {WORKS_NAME}")
                links[key][wid].append(r["id"])
    repositories = {r["id"] for r in resources if r["kind"] == "repository"}
    if any(bool(w["has_code"]) != bool(repositories.intersection(links["resources"][w["id"]])) for w in works):
        raise DataError(f"the has_code field of {WORKS_NAME} and {RESOURCES_NAME} disagree")
    if "facts" in manifest:
        models = {m["id"] for m in _read_jsonl(data_dir / MODELS_NAME)}
        for name, key in ((RESEARCH_TEAMS_NAME, "works"), (WORK_MODELS_NAME, None)):
            for r in _read_jsonl(data_dir / name):
                for wid in (r[key] if key else [r["id"]]):
                    if wid not in known:
                        raise DataError(f"{name}: {r['id']} names {wid}, which is not in {WORKS_NAME}")
                if key is None and not {e["model"] for e in r["models"]} <= models:
                    raise DataError(f"{name}: {r['id']} names a model that is not in {MODELS_NAME}")
    threads = json.loads((data_dir / THREADS_NAME).read_text(encoding="utf-8"))
    topic_rows = [(t, th["theme"], i) for th in manifest["themes"] for i, t in enumerate(th["topics"])]
    thread_rows, work_thread_rows = [], []
    of_work: dict[str, list[str]] = {i: [] for i in ids}
    for t in threads:
        thread_rows.append((t["id"], t["topic"], t["label"], t["median_year"], int(t["unclustered"])))
        bright = set(t["bright"])
        for role, key in (("member", "members"), ("attached", "attached")):
            for wid in t[key]:
                if wid not in known:
                    raise DataError(f"{THREADS_NAME}: thread {t['id']} lists {wid}, which is not in {WORKS_NAME}")
                work_thread_rows.append((t["id"], wid, role, int(wid in bright)))
                of_work[wid].append(t["id"])
    if any(sorted(of_work[w["id"]]) != w["threads"] for w in works):
        raise DataError(f"the threads field of {WORKS_NAME} and {THREADS_NAME} disagree")

    meta = {"format": SNAPSHOT_FORMAT, "release": manifest["release"], "cutoff": cutoff,
            "scope_policy": manifest.get("scope_policy"),
            "source_commit": manifest.get("source", {}).get("platform_commit"),
            "citations_source": manifest.get("citations_source"),
            "citations_observed": manifest.get("citations_observed"),
            # only when the data states the licence of its citations (built with a citations file); data
            # without it rebuilds the same meta table, and so the same content hash, as before
            **({"citations_licence": manifest["citations_licence"]} if "citations_licence" in manifest else {}),
            "embedding_model": manifest.get("embedding_model")}
    work_rows, precision = [], {}
    for w in works:
        a = abstracts[w["id"]]
        parts = date_parts(w["date"], cutoff)
        precision[parts["date_precision"] or "none"] = precision.get(parts["date_precision"] or "none", 0) + 1
        work_rows.append({
            "id": w["id"], "work_id": None, "title": w["title"], "url": w["url"], **parts, "date_basis": None,
            "form": w["form"],
            # the venue is recorded only for works with official evidence of publication or acceptance
            "published": int(w["venue"] is not None),
            "has_code": int(bool(w["has_code"])),
            "venue": w["venue"], "venue_reported": None, "summary": a["summary"], "abstract": a["abstract"],
            "abstract_source": None, "citations": w["citations"], "arxiv_id": None, "doi": None,
            # the record keeps only what the data files give: authors and the links to teams and resources
            "record": json.dumps({"authors": w["authors"], "resources": links["resources"][w["id"]],
                                  "teams": links["teams"][w["id"]]},
                                 ensure_ascii=False, sort_keys=True, separators=(",", ":"))})

    out.mkdir(parents=True)
    # SQLite needs file locks, which hang on NFS mounts: build in the local temp directory, then copy.
    fd, tmp = tempfile.mkstemp(prefix="atlas-", suffix=".sqlite")
    os.close(fd)
    try:
        conn = sqlite3.connect(tmp)
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in sorted(meta.items())])
        conn.executemany("INSERT INTO themes VALUES (?, ?, ?)",
                         [(t["theme"], t["label"], i) for i, t in enumerate(manifest["themes"])])
        conn.executemany("INSERT INTO topics VALUES (?, ?, ?)", topic_rows)
        conn.executemany("INSERT INTO forms VALUES (?, ?, ?)",
                         [(f["form"], f["label"], i) for i, f in enumerate(manifest["forms"])])
        cols = list(work_rows[0]) if work_rows else []
        conn.executemany(f"INSERT INTO works ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [tuple(r[c] for c in cols) for r in work_rows])
        conn.executemany("INSERT INTO work_topics VALUES (?, ?)", [(w["id"], t) for w in works for t in w["topics"]])
        conn.executemany("INSERT INTO resources VALUES (?, ?, ?, ?)",
                         [(r["id"], r["kind"], r["title"], r["url"]) for r in resources])
        conn.executemany("INSERT INTO teams VALUES (?, ?, ?)", [(t["id"], t["name"], t["type"]) for t in teams])
        conn.executemany("INSERT INTO citations VALUES (?, ?)", citations)
        conn.executemany("INSERT INTO threads VALUES (?, ?, ?, ?, ?)", thread_rows)
        conn.executemany("INSERT INTO work_threads VALUES (?, ?, ?, ?)", work_thread_rows)
        conn.executemany("INSERT INTO works_fts VALUES (?, ?, ?, ?, ?)",
                         [(r["id"], r["title"], r["abstract"] or "", r["summary"] or "", "") for r in work_rows])
        conn.commit()
        digest = content_hash(conn)
        conn.close()
        shutil.copyfile(tmp, out / DB_NAME)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    shutil.copyfile(data_dir / VECTORS_NAME, out / VECTORS_NAME)
    shutil.copyfile(data_dir / OUTSIDE_NAME, out / OUTSIDE_NAME)
    vec = np.load(out / VECTORS_NAME, allow_pickle=False)
    if vec.ndim != 2 or vec.shape[0] != len(ids):
        raise DataError(f"{VECTORS_NAME} has shape {vec.shape} for {len(ids)} works")
    if "text_model" in manifest:
        text = np.load(data_dir / TEXT_VECTORS_NAME, allow_pickle=False)
        if text.ndim != 2 or text.shape[0] != len(ids):
            raise DataError(f"{TEXT_VECTORS_NAME} has shape {text.shape} for {len(ids)} works")
    snapshot_manifest = {
        **meta,
        # the text files stay with the data files (they are large); Snapshot is told where with text_dir
        **({"text_model": manifest["text_model"]} if "text_model" in manifest else {}),
        # the fact files stay with the data files too; Snapshot reads them from there
        **({"facts": manifest["facts"]} if "facts" in manifest else {}),
        "content_hash": digest,
        "built_from": "data files",
        "data_manifest_sha256": manifest_sha,
        "absent_fields": ABSENT_FIELDS,
        "counts": {"works": len(works), "works_without_topic": sum(1 for w in works if not w["topics"]),
                   "date_precision": dict(sorted(precision.items())), "themes": len(manifest["themes"]),
                   "topics": len(topic_rows), "forms": len(manifest["forms"]), "citations": len(citations),
                   "threads": len(thread_rows), "teams": len(teams),
                   "resources": len(resources)},
        "files": {VECTORS_NAME: {"sha256": manifest["files"][VECTORS_NAME]["sha256"], "rows": int(vec.shape[0]),
                                 "dim": int(vec.shape[1]), "dtype": str(vec.dtype),
                                 "row_order": "works.id ascending"},
                  OUTSIDE_NAME: {"sha256": manifest["files"][OUTSIDE_NAME]["sha256"],
                                 "records": manifest["files"][OUTSIDE_NAME]["records"],
                                 "by_status": manifest.get("outside_by_status", {})}},
    }
    (out / MANIFEST_NAME).write_text(json.dumps(snapshot_manifest, ensure_ascii=False, indent=1) + "\n")


def load_data(data_dir: str | Path, cache_root: str | Path | None = None) -> Path:
    """Directory of a snapshot rebuilt from the data files; built on first use, then reused.

    The data files are checked against their manifest on every call. The snapshot lives in a
    local cache (cache_root, else $ATLAS_CACHE_DIR, else ~/.cache/atlas-skill), in a directory
    named after the release and the manifest's hash, so changed data never meets an old database.
    """
    data_dir = Path(data_dir)
    manifest = check_data(data_dir)
    manifest_sha = sha256_file(data_dir / DATA_MANIFEST_NAME)
    root = _cache_root(cache_root)
    final = root / f"{manifest['release']}-{manifest_sha[:16]}"
    if (final / MANIFEST_NAME).is_file():
        return final
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{final.name}.", dir=root)) / "snapshot"
    try:
        _build_snapshot(data_dir, manifest, manifest_sha, tmp)
        try:
            os.rename(tmp, final)   # atomic: a cache directory is either absent or complete
        except OSError:
            if not (final / MANIFEST_NAME).is_file():   # not a lost race with another process
                raise
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    return final


def data_hashes(data_dir: str | Path) -> dict[str, str]:
    """sha256 of every file in a data directory, manifest included."""
    data_dir = Path(data_dir)
    return {p.name: sha256_file(p) for p in sorted(data_dir.iterdir()) if p.is_file()}

