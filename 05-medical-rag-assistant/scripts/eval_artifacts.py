"""Guards for evaluation artefacts: embedding caches and result files.

Embedding caches are only reused when they were built from the same texts, ids,
model, revision, pooling, maximum length, chunking and tokenizer library, and
when the stored matrix has the recorded shape, finite values and unit rows.
Result files are written exclusively: an existing file, an input, a cache or
anything inside an input directory is refused before any model is loaded.

Pure Python apart from torch.load/torch.save, so the checks are testable without torch.
"""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

CACHE_FORMAT = 2
POOLING = "mean+l2"
NORM_TOLERANCE = 1e-3


class CacheMismatch(ValueError):
    """The cache on disk does not describe the embeddings this run needs."""


class UnsafeOutput(ValueError):
    """The requested output path could overwrite evidence or inputs."""


def _digest(items):
    h = hashlib.sha256()
    for item in items:
        data = str(item).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))  # length prefix: ["ab","c"] != ["a","bc"]
        h.update(data)
    return h.hexdigest()


def library_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001 - absent library is recorded as None
        return None


def cache_fingerprint(ids, texts, model, revision, max_length, text_field, chunking=None, owners=None,
                      tokenizer_library=None):
    """Everything that determines the stored vectors, independent of the vectors themselves."""
    ids, texts = list(ids), list(texts)
    owners = list(range(len(ids))) if owners is None else list(owners)
    if len(owners) != len(texts):
        raise ValueError("owners must have one entry per embedded text")
    return {"format": CACHE_FORMAT, "model": model, "revision": revision, "pooling": POOLING,
            "max_length": int(max_length), "text_field": text_field, "chunking": chunking,
            "tokenizer_library": tokenizer_library if tokenizer_library is not None
            else {"transformers": library_version("transformers")},
            "n_ids": len(ids), "ids_sha256": _digest(ids),
            "n_texts": len(texts), "texts_sha256": _digest(texts), "owners_sha256": _digest(owners)}


def _matrix_stats(vectors):
    """(rows, dim, all_finite, max |norm - 1|) for a torch tensor or a list of lists."""
    if hasattr(vectors, "shape"):
        import torch
        if vectors.dim() != 2:
            raise CacheMismatch(f"cached vectors must be 2-D, got shape {tuple(vectors.shape)}")
        finite = bool(torch.isfinite(vectors).all())
        deviation = float((vectors.float().norm(dim=1) - 1).abs().max()) if finite and len(vectors) else 0.0
        return int(vectors.shape[0]), int(vectors.shape[1]), finite, deviation
    rows = [list(r) for r in vectors]
    dims = {len(r) for r in rows}
    if len(dims) > 1:
        raise CacheMismatch("cached vectors are ragged")
    finite = all(isinstance(x, (int, float)) and math.isfinite(x) for r in rows for x in r)
    deviation = max((abs(math.sqrt(sum(x * x for x in r)) - 1) for r in rows), default=0.0) if finite else 0.0
    return len(rows), dims.pop() if dims else 0, finite, deviation


def validate_payload(payload, expected, path="cache"):
    """Raise CacheMismatch unless ``payload`` matches the ``expected`` fingerprint and is sound."""
    if not isinstance(payload, dict) or not {"meta", "vectors", "dim"} <= set(payload):
        raise CacheMismatch(f"{path}: not a format-{CACHE_FORMAT} embedding cache "
                            "(older caches recorded only ids and revision; rebuild them)")
    meta = payload["meta"]
    differing = sorted(k for k in set(meta) | set(expected) if meta.get(k) != expected.get(k))
    if differing:
        detail = {k: {"cached": meta.get(k), "expected": expected.get(k)} for k in differing}
        raise CacheMismatch(f"{path}: built with different settings or inputs: {json.dumps(detail)[:800]}")
    rows, dim, finite, deviation = _matrix_stats(payload["vectors"])
    if rows != expected["n_texts"]:
        raise CacheMismatch(f"{path}: {rows} vectors for {expected['n_texts']} texts")
    if dim != payload["dim"] or dim < 1:
        raise CacheMismatch(f"{path}: vector width {dim} differs from recorded {payload['dim']}")
    if not finite:
        raise CacheMismatch(f"{path}: vectors contain NaN or infinite values")
    if deviation > NORM_TOLERANCE:
        raise CacheMismatch(f"{path}: rows are not unit length ({POOLING} pooling), max deviation {deviation:.2e}")
    return payload["vectors"]


def load_cache(path, expected):
    import torch
    payload = torch.load(path, weights_only=True)  # tensors and plain containers only, no pickled code
    return validate_payload(payload, expected, path)


def save_cache(path, vectors, expected):
    """Validate, then create ``path`` exclusively; an existing cache is never replaced."""
    rows, dim, _, _ = _matrix_stats(vectors)
    payload = {"meta": expected, "vectors": vectors, "dim": dim}
    validate_payload(payload, expected, path)

    def write(handle_path):
        import torch
        torch.save(payload, handle_path)
    _write_exclusive(Path(path), write)


def _resolved(path):
    return Path(os.path.abspath(os.path.expanduser(str(path)))).resolve()


def check_output(output, inputs=(), caches=()):
    """Refuse an output that exists, equals a cache, or equals or lies inside an input.

    Call before loading any model so a bad destination costs nothing. Returns the
    resolved path. ``inputs`` may be files or directories (dataset roots).
    """
    target = _resolved(output)
    if target.exists() or target.is_symlink():
        raise UnsafeOutput(f"{target} already exists; results are never overwritten, choose a new name")
    for cache in caches:
        if cache is not None and _resolved(cache) == target:
            raise UnsafeOutput(f"{target} is also the embedding cache")
    for source in inputs:
        if source is None:
            continue
        source = _resolved(source)
        if target == source or source in target.parents:
            raise UnsafeOutput(f"{target} would be written inside the input {source}")
    if not target.parent.is_dir():
        raise UnsafeOutput(f"{target.parent} does not exist")
    return target


def check_cache_path(cache, inputs=()):
    """A cache may already exist (it is then validated), but never inside an input."""
    if cache is None:
        return None
    target = _resolved(cache)
    for source in inputs:
        if source is not None and (_resolved(source) == target or _resolved(source) in target.parents):
            raise UnsafeOutput(f"embedding cache {target} lies inside the input {_resolved(source)}")
    return target


def _write_exclusive(target, write):
    """Write through a temporary file in the same directory, then hard-link it into place.

    os.link fails if the target exists, so a concurrent or repeated run cannot
    replace a file, and a crash never leaves a partial result under the final name.
    """
    target = Path(target)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        write(tmp)
        try:
            os.link(tmp, target)
        except FileExistsError:
            raise UnsafeOutput(f"{target} appeared while writing; not replaced") from None
    finally:
        os.unlink(tmp)


def write_json_exclusive(target, obj):
    def write(path):
        Path(path).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    _write_exclusive(target, write)
