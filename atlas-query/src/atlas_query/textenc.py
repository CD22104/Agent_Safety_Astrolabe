"""A small general-purpose text encoder in plain numpy, and the text vectors of a library made with it.

Matching a question against the library by meaning needs a model that puts a sentence and a work's
title and abstract in the same space. The model is a BERT encoder with [CLS] pooling and
L2-normalised output (BAAI/bge-small-en-v1.5 in the released packages: 12 layers, 384 dimensions,
MIT licence). Only numpy is needed: the tokenizer (BERT WordPiece, lower-cased) and the forward
pass are written out here.

The text files, kept next to the other data files (all four or none):

    text_vectors.npy          one L2-normalised vector per work, rows in the order of works.id ascending
    text_model.safetensors    the model weights
    text_vocab.txt            its WordPiece vocabulary
    text_config.json          its configuration (layers, heads, sizes)

build_text_index writes them, with text_model.json describing the model and the recipe.
"""

from __future__ import annotations

import json
import os
import shutil
import unicodedata
from pathlib import Path

import numpy as np

TEXT_VECTORS_NAME = "text_vectors.npy"
TEXT_WEIGHTS_NAME = "text_model.safetensors"
TEXT_VOCAB_NAME = "text_vocab.txt"
TEXT_CONFIG_NAME = "text_config.json"
TEXT_FILES = [TEXT_VECTORS_NAME, TEXT_WEIGHTS_NAME, TEXT_VOCAB_NAME, TEXT_CONFIG_NAME]
TEXT_INFO_NAME = "text_model.json"     # written by build_text_index; its content goes into the manifests

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        buf = f.read()
    kinds = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt = np.dtype(kinds[meta["dtype"]])
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(buf, dtype=dt, count=(b - a) // dt.itemsize, offset=a).reshape(meta["shape"])
    return out


# ---- tokenizer: BERT basic tokenization, then WordPiece -----------------------------------------------

def _is_whitespace(c: str) -> bool:
    return c in " \t\n\r" or unicodedata.category(c) == "Zs"


def _is_control(c: str) -> bool:
    return c not in "\t\n\r" and unicodedata.category(c) in ("Cc", "Cf")


def _is_punctuation(c: str) -> bool:
    cp = ord(c)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(c).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


class WordPiece:
    def __init__(self, vocab_file: Path):
        self.vocab = {w: i for i, w in enumerate(Path(vocab_file).read_text(encoding="utf-8").splitlines())}
        self.unk, self.cls, self.sep = self.vocab["[UNK]"], self.vocab["[CLS]"], self.vocab["[SEP]"]

    def _basic(self, text: str) -> list[str]:
        chars = []
        for c in text:
            cp = ord(c)
            if cp == 0 or cp == 0xFFFD or _is_control(c):
                continue
            if _is_whitespace(c):
                chars.append(" ")
            elif _is_cjk(cp):
                chars.append(f" {c} ")
            else:
                chars.append(c)
        words = []
        for tok in "".join(chars).split():
            tok = "".join(c for c in unicodedata.normalize("NFD", tok.lower()) if unicodedata.category(c) != "Mn")
            cur = ""
            for c in tok:
                if _is_punctuation(c):
                    if cur:
                        words.append(cur)
                    words.append(c)
                    cur = ""
                else:
                    cur += c
            if cur:
                words.append(cur)
        return words

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > 100:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, piece = len(word), None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in self.vocab:
                    piece = self.vocab[sub]
                    break
                end -= 1
            if piece is None:
                return [self.unk]
            ids.append(piece)
            start = end
        return ids

    def encode(self, text: str, max_tokens: int = MAX_TOKENS) -> list[int]:
        ids = [i for w in self._basic(text) for i in self._wordpiece(w)]
        return [self.cls] + ids[:max_tokens - 2] + [self.sep]


# ---- the model --------------------------------------------------------------------------------------

def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


class TextEncoder:
    """encode(text) -> unit vector of 384 floats; query(text) adds the retrieval instruction first."""

    def __init__(self, folder: str | Path, config: str = TEXT_CONFIG_NAME, vocab: str = TEXT_VOCAB_NAME,
                 weights: str = TEXT_WEIGHTS_NAME):
        folder = Path(folder)
        self.cfg = json.loads((folder / config).read_text())
        self.tok = WordPiece(folder / vocab)
        self.w = _load_safetensors(folder / weights)
        self.max_tokens = min(MAX_TOKENS, self.cfg.get("max_position_embeddings", MAX_TOKENS))

    def encode(self, text: str) -> np.ndarray:
        w, cfg = self.w, self.cfg
        ids = self.tok.encode(text, self.max_tokens)
        n, heads = len(ids), cfg["num_attention_heads"]
        eps = cfg["layer_norm_eps"]
        x = (w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][:n]
             + w["embeddings.token_type_embeddings.weight"][0])
        x = _layer_norm(x, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], eps)
        d = x.shape[1] // heads
        for i in range(cfg["num_hidden_layers"]):
            p = f"encoder.layer.{i}."
            lin = lambda h, name: h @ w[p + name + ".weight"].T + w[p + name + ".bias"]
            q = lin(x, "attention.self.query").reshape(n, heads, d).transpose(1, 0, 2)
            k = lin(x, "attention.self.key").reshape(n, heads, d).transpose(1, 0, 2)
            v = lin(x, "attention.self.value").reshape(n, heads, d).transpose(1, 0, 2)
            s = q @ k.transpose(0, 2, 1) / np.sqrt(d)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            ctx = (s @ v).transpose(1, 0, 2).reshape(n, heads * d)
            x = _layer_norm(lin(ctx, "attention.output.dense") + x,
                            w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"], eps)
            h = _gelu(lin(x, "intermediate.dense"))
            x = _layer_norm(lin(h, "output.dense") + x,
                            w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"], eps)
        v = x[0].astype(np.float32)          # [CLS]
        return v / np.linalg.norm(v)

    def query(self, text: str) -> np.ndarray:
        return self.encode(QUERY_INSTRUCTION + text)


# ---- the text vectors of a library ------------------------------------------------------------------

def work_text(title: str | None, abstract: str | None) -> str:
    """The text of a work that is encoded: "<title>. <abstract>"."""
    return f"{title or ''}. {abstract or ''}".strip()


_ENCODER: TextEncoder | None = None
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _start(model_dir: str) -> None:
    global _ENCODER
    _ENCODER = TextEncoder(model_dir, "config.json", "vocab.txt", "model.safetensors")


def _encode(text: str) -> np.ndarray:
    return _ENCODER.encode(text)


def build_text_index(snapshot_dir: str | Path, model_dir: str | Path, out_dir: str | Path,
                     name: str | None = None, revision: str | None = None, workers: int = 1) -> dict:
    """Encode every work of a snapshot and write the text files and text_model.json into out_dir.

    model_dir holds config.json, vocab.txt and model.safetensors of a BERT encoder (the layout of a
    Hugging Face download). name and revision describe the model; when not given they are read from
    SOURCE.json in model_dir ("repo", "revision") if there is one. Returns the content of text_model.json.
    """
    from .build import sha256_file
    from .core import Snapshot
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    snap = Snapshot(snapshot_dir)
    rows = snap.conn.execute("SELECT id, title, abstract FROM works ORDER BY id").fetchall()
    texts = [work_text(r["title"], r["abstract"]) for r in rows]
    _start(str(model_dir))
    if workers > 1:
        # Each worker computes with one thread. BLAS libraries otherwise start one thread per core in every
        # process (24 workers on a 64-core machine: 1,500 threads). The thread count is read when numpy is
        # loaded, so the workers are started fresh (spawn) with the limit in their environment.
        import multiprocessing
        saved = {v: os.environ.get(v) for v in BLAS_THREAD_VARS}
        os.environ.update({v: "1" for v in BLAS_THREAD_VARS})
        try:
            with multiprocessing.get_context("spawn").Pool(workers, _start, (str(model_dir),)) as pool:
                vectors = pool.map(_encode, texts, chunksize=16)
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old
    else:
        vectors = [_encode(t) for t in texts]
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), dtype=np.float32)
    source = json.loads((model_dir / "SOURCE.json").read_text()) if (model_dir / "SOURCE.json").is_file() else {}
    out_dir.mkdir(parents=True, exist_ok=True)

    def put(target: str, write) -> None:      # temporary name, then rename
        tmp = out_dir / f".{target}.tmp"
        write(tmp)
        os.replace(tmp, out_dir / target)

    def save(path: Path) -> None:
        with open(path, "wb") as f:
            np.save(f, matrix)

    put(TEXT_VECTORS_NAME, save)
    for src, target in (("model.safetensors", TEXT_WEIGHTS_NAME), ("vocab.txt", TEXT_VOCAB_NAME),
                        ("config.json", TEXT_CONFIG_NAME)):
        put(target, lambda p, src=src: shutil.copyfile(model_dir / src, p))
    info = {"name": name or source.get("repo") or model_dir.name,
            "revision": revision or source.get("revision"),
            "licence": source.get("license"),
            "release": snap.release,
            "rows": int(matrix.shape[0]), "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
            "work_text": f"<title>. <abstract>, at most {_ENCODER.max_tokens} tokens",
            "pooling": "[CLS], L2-normalised",
            "query_instruction": QUERY_INSTRUCTION,
            "weights_sha256": sha256_file(out_dir / TEXT_WEIGHTS_NAME)}
    put(TEXT_INFO_NAME, lambda p: p.write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n"))
    return info
