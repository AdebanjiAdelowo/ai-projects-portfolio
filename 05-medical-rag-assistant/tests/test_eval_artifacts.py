"""Embedding-cache validation and exclusive result writes (synthetic, offline, no torch)."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import eval_artifacts as art  # noqa: E402  (same module object the runners import)
IDS = ["GARD_0000001_Sec1.txt", "GARD_0000002_Sec1.txt"]
TEXTS = ["What is asthma ? Asthma narrows airways.", "What is gout ? Uric acid crystals."]
TOKENIZER = {"transformers": "5.19.0"}


def fingerprint(**overrides):
    args = dict(ids=IDS, texts=TEXTS, model="sentence-transformers/all-MiniLM-L6-v2", revision="c9745ed",
                max_length=256, text_field="question_and_answer", tokenizer_library=TOKENIZER)
    args.update(overrides)
    return art.cache_fingerprint(**args)


def unit_rows(n=2, dim=3):
    return [[1.0 if j == i % dim else 0.0 for j in range(dim)] for i in range(n)]


def payload(meta=None, vectors=None):
    vectors = unit_rows() if vectors is None else vectors
    return {"meta": meta or fingerprint(), "vectors": vectors, "dim": len(vectors[0]) if vectors else 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- cache validation -------------------------------------------------------------

def test_matching_cache_is_accepted():
    assert art.validate_payload(payload(), fingerprint()) == unit_rows()


@pytest.mark.parametrize("change", [
    {"texts": [TEXTS[0], "What is gout ? Changed answer text."]},   # same ids, edited answer
    {"ids": ["GARD_0000001_Sec1.txt", "GARD_0000003_Sec1.txt"]},
    {"ids": list(reversed(IDS)), "texts": list(reversed(TEXTS))},     # same set, different order
    {"model": "sentence-transformers/all-mpnet-base-v2"},
    {"revision": "1110a24"},
    {"max_length": 512},
    {"text_field": "answer"},
    {"chunking": {"method": "maxp", "window_tokens": 254, "stride_tokens": 128}},
    {"tokenizer_library": {"transformers": "4.44.0"}},
])
def test_cache_built_differently_is_rejected(change):
    cached = payload(meta=fingerprint())
    with pytest.raises(art.CacheMismatch):
        art.validate_payload(cached, fingerprint(**change))


def test_pooling_and_format_are_part_of_the_identity():
    meta = dict(fingerprint(), pooling="cls")
    with pytest.raises(art.CacheMismatch, match="pooling"):
        art.validate_payload(payload(meta=meta), fingerprint())
    meta = dict(fingerprint(), format=1)
    with pytest.raises(art.CacheMismatch, match="format"):
        art.validate_payload(payload(meta=meta), fingerprint())


def test_legacy_cache_with_only_ids_and_revision_is_rejected():
    legacy = {"doc_ids": IDS, "revision": "c9745ed", "vectors": unit_rows()}
    with pytest.raises(art.CacheMismatch, match="rebuild"):
        art.validate_payload(legacy, fingerprint())


@pytest.mark.parametrize("vectors, message", [
    (unit_rows(n=3), "3 vectors for 2 texts"),
    ([[1.0, 0.0], [0.0, 1.0, 0.0]], "ragged"),
    ([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0]], "NaN"),
    ([[math.inf, 0.0, 0.0], [0.0, 1.0, 0.0]], "NaN or infinite"),
    ([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "unit length"),
])
def test_unsound_vectors_are_rejected(vectors, message):
    cached = {"meta": fingerprint(), "vectors": vectors, "dim": 3}
    with pytest.raises(art.CacheMismatch, match=message):
        art.validate_payload(cached, fingerprint())


def test_recorded_width_must_match():
    cached = dict(payload(), dim=384)
    with pytest.raises(art.CacheMismatch, match="width"):
        art.validate_payload(cached, fingerprint())


def test_chunk_owner_mapping_is_part_of_the_identity():
    texts = ["chunk a1", "chunk a2", "chunk b1"]
    built = fingerprint(texts=texts, owners=[0, 0, 1], chunking={"method": "maxp"})
    other = fingerprint(texts=texts, owners=[0, 1, 1], chunking={"method": "maxp"})
    with pytest.raises(art.CacheMismatch, match="owners"):
        art.validate_payload(payload(meta=built, vectors=unit_rows(3)), other)
    with pytest.raises(ValueError):
        fingerprint(texts=texts, owners=[0, 1])


def test_invalid_vectors_are_never_saved(tmp_path):
    target = tmp_path / "cache.pt"
    with pytest.raises(art.CacheMismatch):
        art.save_cache(target, [[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0]], fingerprint())
    assert not target.exists() and list(tmp_path.iterdir()) == []


def test_runner_rejects_mismatched_cache_before_embedding_or_scoring(tmp_path, monkeypatch):
    rr = _load("rerank_liveqa_eval")
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps(payload(meta=fingerprint(model="sentence-transformers/all-MiniLM-L6-v2",
                                                         revision="c9745ed", max_length=256))))
    before = sha(cache)
    # Stand-in for torch.load so the wiring is tested without torch.
    monkeypatch.setattr(rr, "load_cache", lambda path, expected: art.validate_payload(
        json.loads(Path(path).read_text()), expected, path))

    def embed(*_):
        raise AssertionError("must not embed when a cache exists")

    args = type("Args", (), {"model": "sentence-transformers/all-MiniLM-L6-v2", "model_revision": "c9745ed",
                             "embedding_cache": cache})()
    edited = [TEXTS[0], "What is gout ? Edited after the cache was built."]
    monkeypatch.setattr(art, "library_version", lambda name: TOKENIZER["transformers"])
    with pytest.raises(art.CacheMismatch, match="texts_sha256"):
        rr.corpus_vectors(IDS, edited, args, embed)
    assert sha(cache) == before


# --- output destinations ---------------------------------------------------------

@pytest.fixture
def inputs(tmp_path):
    medquad = tmp_path / "MedQuAD"
    (medquad / "2_GARD_QA").mkdir(parents=True)
    (medquad / "2_GARD_QA" / "0000001.xml").write_text("<Document/>")
    qrels = tmp_path / "qrels"
    qrels.mkdir()
    (qrels / "All-qrels.txt").write_text("1 4-Excellent GARD_0000001_Sec1.txt\n")
    results = tmp_path / "results"
    results.mkdir()
    (results / "liveqa_bm25_v1_conflict_max.json").write_text('{"status": "measured"}\n')
    return {"medquad": medquad, "qrels": qrels, "results": results}


def snapshot(*roots):
    return {str(p): sha(p) for root in roots for p in sorted(Path(root).rglob("*")) if p.is_file()}


def test_rejected_destinations_leave_inputs_unchanged(inputs, tmp_path):
    roots = (inputs["medquad"], inputs["qrels"], inputs["results"])
    before = snapshot(*roots)
    sources = (inputs["medquad"], inputs["qrels"])
    cache = tmp_path / "cache.pt"
    link_dir = tmp_path / "link_to_qrels"
    link_dir.symlink_to(inputs["qrels"], target_is_directory=True)
    rejected = [
        inputs["results"] / "liveqa_bm25_v1_conflict_max.json",     # existing evidence
        inputs["qrels"] / "All-qrels.txt",                          # an input file
        inputs["medquad"] / "2_GARD_QA" / "new.json",               # inside an input directory
        inputs["qrels"],                                            # the input directory itself
        link_dir / "new.json",                                      # inside an input via a symlink
        cache,                                                      # the embedding cache
        tmp_path / "missing_dir" / "out.json",                      # no parent directory
    ]
    for target in rejected:
        with pytest.raises(art.UnsafeOutput):
            art.check_output(target, inputs=sources, caches=(cache,))
    assert snapshot(*roots) == before
    assert not (inputs["medquad"] / "2_GARD_QA" / "new.json").exists()


def test_cache_inside_an_input_is_rejected(inputs):
    with pytest.raises(art.UnsafeOutput):
        art.check_cache_path(inputs["medquad"] / "cache.pt", inputs=(inputs["medquad"],))
    assert art.check_cache_path(None) is None


def test_exclusive_write_creates_once_and_never_replaces(inputs):
    target = inputs["results"] / "liveqa_rerank_v3_conflict_max.json"
    art.check_output(target, inputs=(inputs["medquad"], inputs["qrels"]))
    art.write_json_exclusive(target, {"status": "measured", "run": 1})
    first = sha(target)
    with pytest.raises(art.UnsafeOutput):
        art.check_output(target)
    with pytest.raises(art.UnsafeOutput):
        art.write_json_exclusive(target, {"status": "measured", "run": 2})
    assert sha(target) == first
    assert not [p for p in inputs["results"].iterdir() if p.name.endswith(".tmp")]


def test_failed_write_leaves_no_file(tmp_path):
    target = tmp_path / "out.json"

    def broken(path):
        Path(path).write_text("partial")
        raise RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        art._write_exclusive(target, broken)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("script", ["rerank_liveqa_eval", "liveqa_diagnostics", "medquad_dev_eval"])
def test_runners_refuse_existing_output_before_loading_anything(script, inputs, monkeypatch):
    module = _load(script)

    def forbidden(*_, **__):
        raise AssertionError("data or models were loaded before the destination check")
    for name in ("build_benchmark", "load_medquad", "cross_encoder_scorer"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, forbidden)
    before = snapshot(inputs["medquad"], inputs["qrels"], inputs["results"])
    existing = inputs["results"] / "liveqa_bm25_v1_conflict_max.json"
    argv = ["--medquad", str(inputs["medquad"]), "--liveqa", str(inputs["medquad"]),
            "--qrels-dir", str(inputs["qrels"]), "--output", str(existing)]
    with pytest.raises(art.UnsafeOutput):
        module.main(argv)
    inside = ["--output", str(inputs["qrels"] / "result.json")]
    with pytest.raises(art.UnsafeOutput):
        module.main(argv[:-2] + inside)
    assert snapshot(inputs["medquad"], inputs["qrels"], inputs["results"]) == before
