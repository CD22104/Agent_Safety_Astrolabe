import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from atlas_query import Snapshot

# Integration tests read release R078. Two sources are accepted:
#   ATLAS_DATA_DIR      the data/ directory of the public release asset (with the text model fetched, see the
#                       README); a snapshot is rebuilt from it. Tests that need what the public data leaves out
#                       (the full snapshot's extra fields, its Semantic Scholar citations, withheld abstracts,
#                       the site's own files) are skipped on it, with the reason.
#   ATLAS_SNAPSHOT_DIR  a full built R078 snapshot (not public; used by the Atlas maintainers).
# Without either, the integration tests are skipped; the unit tests run on small synthetic data.
SNAPSHOT_ENV = "ATLAS_SNAPSHOT_DIR"
DATA_ENV = "ATLAS_DATA_DIR"
SNAPSHOT_RELEASE = "R078"
REPO = Path(__file__).resolve().parents[2]


def _public_data_dir():
    given = os.environ.get(DATA_ENV)
    return Path(given) if given and not os.environ.get(SNAPSHOT_ENV) else None


@pytest.fixture(scope="session")
def real_snapshot_dir(tmp_path_factory):
    """A local copy of an R078 snapshot: the full one, or one rebuilt from the public data files
    (sqlite file locks hang on NFS mounts, so the files are copied to a local temporary directory)."""
    given = os.environ.get(SNAPSHOT_ENV)
    data = _public_data_dir()
    if given:
        source = Path(given)
        if not (source / "manifest.json").is_file():
            pytest.fail(f"{SNAPSHOT_ENV}={given} has no manifest.json: it must be a built snapshot directory")
    elif data is not None:
        from atlas_query.datafiles import load_data
        if not (data / "MANIFEST.json").is_file():
            pytest.fail(f"{DATA_ENV}={data} has no MANIFEST.json: it must be the data/ directory of the release")
        source = load_data(data, cache_root=tmp_path_factory.mktemp("cache"))
    else:
        pytest.skip(f"no R078 data: set {DATA_ENV} to the data/ directory of the release asset to run the "
                    "integration tests")
    release = json.loads((source / "manifest.json").read_text())["release"]
    if release != SNAPSHOT_RELEASE:
        pytest.fail(f"the snapshot at {source} is release {release}; these tests are written for {SNAPSHOT_RELEASE}")
    out = tmp_path_factory.mktemp("snap")
    for f in source.iterdir():
        if f.is_file():
            shutil.copyfile(f, out / f.name)
    return out


@pytest.fixture(scope="session")
def full_snapshot(real_snapshot_dir):
    """For tests that need the full snapshot: skipped on the public data."""
    if _public_data_dir() is not None:
        pytest.skip("needs the full R078 snapshot (fields, Semantic Scholar citations or abstracts that the public "
                    "data leaves out)")
    return real_snapshot_dir


@pytest.fixture(scope="session")
def snap(real_snapshot_dir):
    # on the public data the text model and the fact files stay in the data directory, as in the skill
    return Snapshot(real_snapshot_dir, text_dir=_public_data_dir())


@pytest.fixture(scope="session")
def site_file(snap, full_snapshot):
    """Reads a site data file as it was at the snapshot's source commit, checked against the hash the
    snapshot recorded for it. Skips when this repository does not have that commit."""
    def read(key: str):
        rec = snap.manifest["inputs"][key]
        spec = f"{snap.manifest['source_commit']}:{rec['path']}"
        got = subprocess.run(["git", "-C", str(REPO), "show", spec], capture_output=True)
        if got.returncode != 0:
            pytest.skip(f"cannot read {spec} from git in {REPO}: the site's {SNAPSHOT_RELEASE} data is not available")
        assert hashlib.sha256(got.stdout).hexdigest() == rec["sha256"], f"{spec} is not the file the snapshot was built from"
        return json.loads(got.stdout)
    return read


@pytest.fixture(scope="session")
def site_papers(site_file):
    """The site's own compiled per-work view (topic guides) at R078, used as the reference."""
    return site_file("guides")["papers"]


@pytest.fixture(scope="session")
def atlas(site_file):
    return site_file("atlas")


@pytest.fixture(scope="session")
def taxonomy(site_file):
    return site_file("taxonomy")


def write_source(root: Path, papers, resources=(), release_updates="R002", release_guides="R002",
                 cutoff="2026-01-31", paper_topics=None, paper_forms=None, active_ids=None, starmap_release=None,
                 cites=(), threads=(), vectors=None, shard_size=2, stale_shards=0, embedding_order=None, teams=()):
    """A tiny synthetic platform checkout for build-rule tests."""
    d = root / "dist/data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "atlas.json").write_text(json.dumps({
        "meta": {"cutoff": cutoff, "scopePolicy": "test-policy"},
        "papers": list(papers), "resources": list(resources), "teams": list(teams)}))
    (d / "topic-taxonomy.json").write_text(json.dumps({
        "categories": [{"id": "adv", "en": "Adversarial", "topics": ["Prompt injection", "Jailbreaks"]},
                       {"id": "other", "en": "Other", "topics": ["Other topics"]}],
        "topics": {"Prompt injection": {"category": "adv"}, "Jailbreaks": {"category": "adv"},
                   "Other topics": {"category": "other"}},
        "paperTopics": paper_topics or {}, "paperForms": paper_forms or {},
        "forms": [{"id": "method", "en": "Method / system"}, {"id": "survey", "en": "Survey / review"}]}))
    (d / "topic-guides.json").write_text(json.dumps({"meta": {"release": release_guides, "cutoff": cutoff}}))
    (d / "updates.json").write_text(json.dumps({"releases": [{"release": "R001"}, {"release": release_updates}]}))
    active = sorted(active_ids if active_ids is not None else [p["id"] for p in papers])
    (d / "starmap.json").write_text(json.dumps({
        "meta": {"release": starmap_release or release_updates, "citationSource": "test", "citationObserved": "2026-01-01"},
        "ids": active, "cites": [i for i, _ in enumerate(active)]}))
    write_star_extras(root, active, starmap_release or release_updates, cites, threads, vectors,
                      shard_size, stale_shards, embedding_order)
    t = root / "research-paths/starmap"
    t.mkdir(parents=True, exist_ok=True)
    (t / "texts.jsonl").write_text("".join(
        json.dumps({"id": i, "title": f"Title {i}", "text": f"Abstract of {i}", "source": "test"}) + "\n"
        for i in active))
    return root


def write_star_extras(root, active, release, cites=(), threads=(), vectors=None, shard_size=2,
                      stale_shards=0, embedding_order=None):
    """Citation shards, threads and embeddings in the star-map build's formats.

    cites: (src, dst) id pairs, src cites dst. threads: dicts with id, topic, members and
    optionally attached, bright, label, unclustered (work ids, converted to indices here).
    vectors: {id: list of floats}; default is one deterministic random unit vector per work.
    stale_shards: extra relation files past meta.shards, as left behind by an older release.
    """
    d = root / "dist/data"
    path = d / "starmap.json"
    star = json.loads(path.read_text())
    pos = {w: i for i, w in enumerate(active)}
    rel = {i: {"refs": [], "citedBy": [], "coupling": [], "cocited": [], "similar": [], "background": [],
               "refsOutside": 0} for i in range(len(active))}
    for src, dst in cites:
        rel[pos[src]]["refs"].append(pos[dst])
        rel[pos[dst]]["citedBy"].append(pos[src])
    shards = max(1, -(-len(active) // shard_size))
    for n in range(shards):
        (d / f"starmap-rel-{n}.json").write_text(json.dumps(
            {str(i): rel[i] for i in range(n * shard_size, min((n + 1) * shard_size, len(active)))}))
    for n in range(shards, shards + stale_shards):
        # indices past the current release, and a bogus citation that must never be imported
        (d / f"starmap-rel-{n}.json").write_text(json.dumps(
            {str(n * shard_size): {"refs": [0], "citedBy": [1], "refsOutside": 0}}))
    star["meta"].update({"shards": shards, "shardSize": shard_size, "model": {"base": "test-encoder"}})
    star["threads"] = []
    for t in threads:
        row = {"topic": t["topic"], "id": t["id"], "label": t.get("label", []),
               "members": [pos[w] for w in t["members"]], "bright": [pos[w] for w in t.get("bright", [])],
               "edges": [], "medianYear": t.get("medianYear"), "unclustered": t.get("unclustered", False)}
        if not row["unclustered"]:
            row["attached"] = [pos[w] for w in t.get("attached", [])]
        star["threads"].append(row)
    path.write_text(json.dumps(star))
    order = list(embedding_order if embedding_order is not None else reversed(active))
    if vectors is None:
        rng = np.random.default_rng(0)
        vectors = {w: rng.normal(size=8) for w in sorted(active)}
    mat = np.array([vectors[w] for w in order], dtype=np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    t = root / "research-paths/starmap"
    t.mkdir(parents=True, exist_ok=True)
    np.save(t / "embeddings.npy", mat)
    (t / "embedding-ids.json").write_text(json.dumps(order))


def paper(pid, date, status="included", withdrawal=None, resources=(), publication=None, teams=(), authors=None,
          title=None, aliases=()):
    attrs = {"withdrawal": withdrawal} if withdrawal else {}
    out = {"id": pid, "workId": "W-" + pid, "teams": list(teams), "tags": [], "searchAliases": list(aliases),
           "title": title or f"Title {pid}", "url": f"https://x/{pid}",
           "status": status, "firstRecordedDate": date, "attributes": attrs,
           "resources": list(resources), "publication": publication or {"status": "unverified"}}
    if authors is not None:
        out["authors"] = list(authors)
    return out


def write_text_model(folder: Path, words=(), hidden=8, layers=1, heads=2, positions=64, seed=0) -> Path:
    """A tiny random BERT encoder in the layout of a Hugging Face download (config.json, vocab.txt,
    model.safetensors), for tests of matching by text. Its vectors mean nothing; they are deterministic."""
    folder.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", ".", ":", ",", *dict.fromkeys(w.lower() for w in words)]
    (folder / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({
        "hidden_size": hidden, "num_hidden_layers": layers, "num_attention_heads": heads,
        "intermediate_size": hidden * 2, "max_position_embeddings": positions, "layer_norm_eps": 1e-12}))
    rng = np.random.default_rng(seed)
    t = {"embeddings.word_embeddings.weight": (len(vocab), hidden),
         "embeddings.position_embeddings.weight": (positions, hidden),
         "embeddings.token_type_embeddings.weight": (2, hidden),
         "embeddings.LayerNorm.weight": (hidden,), "embeddings.LayerNorm.bias": (hidden,)}
    for i in range(layers):
        p = f"encoder.layer.{i}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            t[p + name + ".weight"], t[p + name + ".bias"] = (hidden, hidden), (hidden,)
        t[p + "intermediate.dense.weight"], t[p + "intermediate.dense.bias"] = (hidden * 2, hidden), (hidden * 2,)
        t[p + "output.dense.weight"], t[p + "output.dense.bias"] = (hidden, hidden * 2), (hidden,)
        for name in ("attention.output.LayerNorm", "output.LayerNorm"):
            t[p + name + ".weight"], t[p + name + ".bias"] = (hidden,), (hidden,)
    header, blobs, offset = {}, [], 0
    for name, shape in t.items():
        a = (np.ones(shape) if name.endswith("LayerNorm.weight") else rng.normal(size=shape)).astype("<f4")
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + a.nbytes]}
        blobs.append(a.tobytes())
        offset += a.nbytes
    head = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + b"".join(blobs))
    (folder / "SOURCE.json").write_text(json.dumps({"repo": "test/tiny-bert", "revision": "r1", "license": "mit"}))
    return folder
