"""CPU benchmark logic; model tests use a tiny random BERT built offline from a config."""
import csv
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fin01_cpu_benchmark", ROOT / "scripts/cpu_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

WORDS = ["profit", "rose", "loss", "fell", "shares", "flat", "company", "said", "quarter", "sales"]


def test_model_spec_requires_pinned_hub_revision(tmp_path):
    assert bench.parse_model_spec(f"kd={tmp_path}") == ("kd", str(tmp_path), None)
    assert bench.parse_model_spec("teacher=ProsusAI/finbert@abc") == ("teacher", "ProsusAI/finbert", "abc")
    for bad in ["teacher=ProsusAI/finbert", "=x", "noequals"]:
        with pytest.raises(ValueError):
            bench.parse_model_spec(bad)


def test_agreement_rejects_unpaired_predictions():
    assert bench.agreement([0, 1, 2, 2], [0, 1, 1, 2]) == 0.75
    for a, b in [([], []), ([0, 1], [0])]:
        with pytest.raises(ValueError):
            bench.agreement(a, b)


def test_reference_check_uses_matching_run_and_teacher_column():
    reference = {"seed42_kd": {"test": [{"id": f"test{i:05d}", "label": y, "prediction": p, "teacher": t}
                                        for i, (y, p, t) in enumerate([(0, 0, 1), (1, 1, 1), (2, 0, 2)])]}}
    gold = {"test": [0, 1, 2], "validation": [0]}
    student = bench.compare_reference("seed42_kd", {"test": [0, 1, 0]}, gold, reference)
    assert student["test"]["agreement_with_gpu"] == 1.0 and student["test"]["n_disagreements"] == 0
    teacher = bench.compare_reference("teacher", {"test": [1, 1, 2]}, gold, reference)
    assert teacher["test"]["agreement_with_gpu"] == 1.0
    assert bench.compare_reference("seed99_ce", {"test": [0, 1, 2]}, gold, reference) is None
    with pytest.raises(ValueError, match="labels differ"):
        bench.compare_reference("seed42_kd", {"test": [0, 1, 0]}, {"test": [2, 1, 2]}, reference)


@pytest.fixture
def tiny_setup(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    config = transformers.BertConfig(vocab_size=len(WORDS) + 5, hidden_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
                                     num_labels=3, id2label={0: "positive", 1: "negative", 2: "neutral"},
                                     label2id={"positive": 0, "negative": 1, "neutral": 2})
    model_dir = tmp_path / "tiny_student"
    transformers.BertForSequenceClassification(config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    lines = []
    for i in range(60):
        label = ["positive", "negative", "neutral"][i % 3]
        lines.append(f"{WORDS[i % 10]} {WORDS[(i * 3) % 10]} {WORDS[(i * 7) % 10]} {i}@{label}")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
                         "\n".join(lines).encode("iso-8859-1"))
    phrasebank = tmp_path / "phrasebank.zip"
    phrasebank.write_bytes(buffer.getvalue())
    external = tmp_path / "external.csv"
    with external.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label"])
        for i in range(12):
            writer.writerow([f"{WORDS[i % 10]} {WORDS[(i + 4) % 10]}", i % 3])
    return model_dir, phrasebank, external


def test_benchmark_end_to_end_on_tiny_model(tiny_setup, tmp_path):
    model_dir, phrasebank, external = tiny_setup
    output = tmp_path / "out" / "bench.json"
    args = ["--phrasebank-zip", str(phrasebank), "--external-csv", str(external),
            "--model", f"a={model_dir}", "--model", f"b={model_dir}",
            "--variants", "fp32", "int8-dynamic", "--threads", "1", "--repeats", "2",
            "--latency-texts", "4", "--output", str(output)]
    assert bench.main(args) == 0
    report = json.loads(output.read_text())
    assert report["n"] == {"validation": 5, "test": 12, "external": 12}
    a, b = report["models"]["a"], report["models"]["b"]
    assert a["variants"]["fp32"]["scores"] == b["variants"]["fp32"]["scores"]  # deterministic inference
    assert a["weights_sha256"] == b["weights_sha256"] and len(a["weights_sha256"]) == 64
    int8 = a["variants"]["int8-dynamic"]
    assert set(int8["fidelity_vs_fp32"]) == {"validation", "test", "external"}
    assert isinstance(int8["accepted_on_validation"], bool)
    assert int8["quantized_engine"] not in (None, "none") and a["variants"]["fp32"]["quantized_engine"] is None
    assert int8["serialized_state_dict_mb"] < a["variants"]["fp32"]["serialized_state_dict_mb"]
    latency = report["latency"]["results"]
    assert set(latency) == {"a/fp32", "a/int8-dynamic", "b/fp32", "b/int8-dynamic"}
    assert all(len(v["batch_1"]["runs_ms_per_sample"]) == 2 for v in latency.values())
    with pytest.raises(SystemExit):  # never overwrite a measured result
        bench.main(args)


def test_benchmark_requires_fp32_reference(tiny_setup, tmp_path):
    model_dir, phrasebank, _ = tiny_setup
    with pytest.raises(SystemExit):
        bench.main(["--phrasebank-zip", str(phrasebank), "--model", f"a={model_dir}",
                    "--variants", "int8-dynamic", "--output", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()
