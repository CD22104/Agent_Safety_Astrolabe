#!/usr/bin/env python3
"""Fetch the small text model that `search` and `match_text` use into a data/ directory of a release.

The release assets carry the text vectors of the works but not the model that encodes your questions:
BAAI/bge-small-en-v1.5 (MIT licence), three files, about 133 MB. This script downloads them from the
model's original release on Hugging Face, at the revision named in data/MANIFEST.json, checks each against
the sha256 listed there, and saves them under the names the data directory expects:

    model.safetensors -> text_model.safetensors
    vocab.txt         -> text_vocab.txt
    config.json       -> text_config.json

Usage:
    python3 fetch_text_model.py <data dir>                      # download from huggingface.co
    python3 fetch_text_model.py <data dir> --from-dir <dir>     # copy from a local copy of the model files

Standard library only. Files already present with the right hash are left alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

# the name in the data directory -> the name in the model's repository
FILES = {"text_model.safetensors": "model.safetensors", "text_vocab.txt": "vocab.txt",
         "text_config.json": "config.json"}
URL = "https://huggingface.co/{name}/resolve/{revision}/{file}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", help="the data/ directory of the skill or raw package")
    ap.add_argument("--from-dir", help="copy the three files from this directory instead of downloading them")
    a = ap.parse_args(argv)
    data = Path(a.data_dir)
    manifest_path = data / "MANIFEST.json"
    if not manifest_path.is_file():
        print(f"error: no MANIFEST.json in {data}: give the data/ directory of a release", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = manifest.get("text_model")
    if not model:
        print(f"error: {manifest_path} names no text model", file=sys.stderr)
        return 2
    for target, source in FILES.items():
        expected = manifest["files"][target]["sha256"]
        dest = data / target
        if dest.is_file() and sha256(dest) == expected:
            print(f"{target}: already present")
            continue
        fd, tmp = tempfile.mkstemp(prefix=f".{target}.", dir=data)
        os.close(fd)
        tmp = Path(tmp)
        try:
            if a.from_dir:
                shutil.copyfile(Path(a.from_dir) / source, tmp)
                origin = str(Path(a.from_dir) / source)
            else:
                origin = URL.format(name=model["name"], revision=model["revision"], file=source)
                req = urllib.request.Request(origin, headers={"User-Agent": "atlas-release-fetch/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            got = sha256(tmp)
            if got != expected:
                print(f"error: {origin} has sha256 {got}, the manifest expects {expected}; nothing was saved",
                      file=sys.stderr)
                return 2
            os.replace(tmp, dest)
            print(f"{target}: saved from {origin}")
        finally:
            if tmp.exists():
                tmp.unlink()
    print(f"text model {model['name']} at revision {model['revision']} is in {data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
