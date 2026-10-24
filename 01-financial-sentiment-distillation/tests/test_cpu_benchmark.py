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


def reference_rows(prefix, labels, predictions, teacher):
    return [{"id": f"{prefix}{i:05d}", "label": y, "prediction": p, "teacher": t}
            for i, (y, p, t) in enumerate(zip(labels, predictions, teacher))]


@pytest.fixture
def reference():
    return {"seed42_kd": {"test": reference_rows("test", [0, 1, 2], [0, 1, 0], [1, 1, 2])},
            "seed42_ce": {"test": reference_rows("test", [0, 1, 2], [2, 1, 2], [1, 1, 2])}}


def test_reference_check_uses_matching_run_and_teacher_column(reference):
    gold = {"test": [0, 1, 2], "validation": [0]}
    student = bench.compare_reference("seed42_kd", {"test": [0, 1, 0]}, gold, reference)
    assert student["verified"] and student["splits"]["test"]["n_disagreements"] == 0
    teacher = bench.compare_reference("teacher", {"test": [1, 1, 2]}, gold, reference)
    assert teacher["verified"] and teacher["splits"]["test"]["agreement_with_gpu"] == 1.0


def test_reference_prediction_mismatch_fails_verification(reference):
    check = bench.compare_reference("seed42_ce", {"test": [2, 1, 1]}, {"test": [0, 1, 2]}, reference)
    assert check["verified"] is False
    assert check["splits"]["test"]["n_disagreements"] == 1
    assert check["splits"]["test"]["disagreeing_ids"] == ["test00002"]


def test_missing_reference_run_raises(reference):
    with pytest.raises(bench.ReferenceError, match="No reference run named 'seed99_ce'"):
        bench.compare_reference("seed99_ce", {"test": [0, 1, 2]}, {"test": [0, 1, 2]}, reference)
    with pytest.raises(bench.ReferenceError, match="empty"):
        bench.reference_run("teacher", {})


@pytest.mark.parametrize("corruption", ["reordered", "duplicated", "renamed", "short", "labels", "split"])
def test_reference_ids_order_labels_and_splits_are_validated(reference, corruption):
    rows = reference["seed42_kd"]["test"]
    predictions, gold, match = {"test": [0, 1, 0]}, {"test": [0, 1, 2]}, "IDs"
    if corruption == "reordered":  # same rows and labels, IDs swapped: order must be checked
        rows[0]["id"], rows[1]["id"] = rows[1]["id"], rows[0]["id"]
    elif corruption == "duplicated":
        rows[2]["id"] = rows[1]["id"]
    elif corruption == "renamed":
        rows[0]["id"] = "ext00000"
    elif corruption == "short":
        rows.pop()
        match = "rows"
    elif corruption == "labels":
        gold, match = {"test": [2, 1, 2]}, "labels differ"
    elif corruption == "split":  # reference has an external split that was not evaluated
        reference["seed42_kd"]["external"] = reference_rows("ext", [0], [0], [0])
        match = "not evaluated"
    with pytest.raises(bench.ReferenceError, match=match):
        bench.compare_reference("seed42_kd", predictions, gold, reference)


def test_smoke_reference_compares_prefix_only(reference):
    with pytest.raises(bench.ReferenceError, match="rows"):
        bench.compare_reference("seed42_kd", {"test": [0, 1]}, {"test": [0, 1]}, reference)
    check = bench.compare_reference("seed42_kd", {"test": [0, 1]}, {"test": [0, 1]}, reference, smoke=True)
    assert check["verified"] and check["smoke_prefix_only"]


def test_teacher_reference_must_be_consistent_across_runs(reference):
    reference["seed42_ce"]["test"][0]["teacher"] = 0
    with pytest.raises(bench.ReferenceError, match="Teacher predictions differ"):
        bench.reference_run("teacher", reference)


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
    assert report["status"] == "measured" and report["smoke"] is None
    assert "reference_verification" not in report
    with pytest.raises(SystemExit):  # never overwrite a measured result
        bench.main(args)


def test_benchmark_requires_fp32_reference(tiny_setup, tmp_path):
    model_dir, phrasebank, _ = tiny_setup
    with pytest.raises(SystemExit):
        bench.main(["--phrasebank-zip", str(phrasebank), "--model", f"a={model_dir}",
                    "--variants", "int8-dynamic", "--output", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_fp32_is_computed_first_for_any_variant_order(tiny_setup, tmp_path):
    model_dir, phrasebank, _ = tiny_setup
    reports = {}
    for order in (["int8-dynamic", "fp32"], ["fp32", "int8-dynamic"], ["int8-dynamic", "fp32", "int8-dynamic"]):
        output = tmp_path / f"{'_'.join(order)}.json"
        assert bench.main(["--phrasebank-zip", str(phrasebank), "--model", f"a={model_dir}",
                           "--variants", *order, "--threads", "1", "--skip-latency",
                           "--output", str(output)]) == 0
        reports[tuple(order)] = json.loads(output.read_text())["models"]["a"]["variants"]
    first, *others = reports.values()
    assert list(first) == ["fp32", "int8-dynamic"]
    assert all(r == first for r in others)  # identical results, fp32 reference first
    assert first["int8-dynamic"]["fidelity_vs_fp32"]["validation"]["agreement_with_fp32"] > 0


def tiny_reference(model_dir, phrasebank, external, run_names, flip=None):
    """Reference built from the tiny model's own fp32 CPU predictions, as distill.py writes IDs."""
    model, tokenizer = bench.load_model(str(model_dir), None)
    splits = bench.make_splits(*bench.load_phrasebank(phrasebank), 42)
    data = {"test": (list(splits["test"][0]), list(splits["test"][1])),
            "external": bench.load_external(external, "twitter-fin")}
    split_rows = {}
    for split, (texts, labels) in data.items():
        predictions = bench.predict(model, tokenizer, texts, "cpu")[0]
        split_rows[split] = reference_rows(bench.REFERENCE_ID_PREFIXES[split], labels, predictions, predictions)
    reference = {name: json.loads(json.dumps(split_rows)) for name in run_names}
    if flip:
        row = reference[flip]["external"][3]
        row["prediction"] = (row["prediction"] + 1) % 3
    return reference


def write_reference(path, reference):
    path.write_text(json.dumps(reference))
    return str(path)


def reference_args(model_dir, phrasebank, external, reference_path, output, *extra):
    return ["--phrasebank-zip", str(phrasebank), "--external-csv", str(external),
            "--model", f"teacher={model_dir}", "--model", f"seed42_kd={model_dir}",
            "--reference-predictions", reference_path, "--threads", "1", "--repeats", "1",
            "--latency-texts", "2", "--output", str(output), *extra]


def test_matching_reference_verifies_checkpoints(tiny_setup, tmp_path):
    model_dir, phrasebank, external = tiny_setup
    ref = write_reference(tmp_path / "ref.json",
                          tiny_reference(model_dir, phrasebank, external, ["seed42_kd", "seed42_ce"]))
    output = tmp_path / "bench.json"
    assert bench.main(reference_args(model_dir, phrasebank, external, ref, output)) == 0
    report = json.loads(output.read_text())
    assert report["status"] == "measured"
    assert report["reference_verification"]["verified"] and report["reference_verification"]["failed_models"] == []
    for name in ("teacher", "seed42_kd"):
        check = report["models"][name]["variants"]["fp32"]["reference_check"]
        assert check["verified"] and set(check["splits"]) == {"test", "external"}
    assert "latency" in report


def test_prediction_mismatch_fails_verification_with_diagnostic_report(tiny_setup, tmp_path, capsys):
    model_dir, phrasebank, external = tiny_setup
    ref = write_reference(tmp_path / "ref.json",
                          tiny_reference(model_dir, phrasebank, external, ["seed42_kd"], flip="seed42_kd"))
    output = tmp_path / "bench.json"
    assert bench.main(reference_args(model_dir, phrasebank, external, ref, output)) == 1
    assert "verification FAILED" in capsys.readouterr().err
    report = json.loads(output.read_text())
    assert report["status"] == "reference_verification_failed"
    assert report["reference_verification"] == {"source": ref, "verified": False, "failed_models": ["seed42_kd"]}
    check = report["models"]["seed42_kd"]["variants"]["fp32"]["reference_check"]
    assert check["splits"]["external"]["disagreeing_ids"] == ["ext00003"]
    assert report["models"]["teacher"]["variants"]["fp32"]["reference_check"]["verified"]
    assert "latency" not in report  # no timing for unverified checkpoints


def test_missing_reference_run_fails_before_loading_models(tiny_setup, tmp_path):
    model_dir, phrasebank, external = tiny_setup
    ref = write_reference(tmp_path / "ref.json",
                          tiny_reference(model_dir, phrasebank, external, ["seed42_ce"]))
    output = tmp_path / "bench.json"
    args = reference_args(model_dir, phrasebank, external, ref, output)
    args[args.index(f"seed42_kd={model_dir}")] = "seed42_kd=not/a-local-model@deadbeef"  # never loaded
    with pytest.raises(SystemExit) as caught:
        bench.main(args)
    assert caught.value.code == 2 and not output.exists()


def test_reference_split_not_evaluated_fails_without_output(tiny_setup, tmp_path):
    model_dir, phrasebank, external = tiny_setup
    ref = write_reference(tmp_path / "ref.json",
                          tiny_reference(model_dir, phrasebank, external, ["seed42_kd"]))
    output = tmp_path / "bench.json"
    args = reference_args(model_dir, phrasebank, external, ref, output)
    del args[2:4]  # drop --external-csv while the reference has an external split
    with pytest.raises(SystemExit) as caught:
        bench.main(args)
    assert caught.value.code == 2 and not output.exists()


def test_max_eval_examples_runs_are_labelled_smoke(tiny_setup, tmp_path):
    model_dir, phrasebank, external = tiny_setup
    ref = write_reference(tmp_path / "ref.json",
                          tiny_reference(model_dir, phrasebank, external, ["seed42_kd"]))
    output = tmp_path / "bench.json"
    assert bench.main(reference_args(model_dir, phrasebank, external, ref, output,
                                     "--max-eval-examples", "3", "--latency-texts", "6")) == 0
    report = json.loads(output.read_text())
    assert report["status"] == "smoke"
    assert report["smoke"]["max_eval_examples"] == 3 and "not a measured result" in report["smoke"]["warning"]
    assert report["n"] == {"validation": 3, "test": 3, "external": 3}
    assert report["models"]["seed42_kd"]["variants"]["fp32"]["reference_check"]["smoke_prefix_only"]
    assert report["latency"]["n_texts"] == 6  # latency texts are not truncated by smoke runs
    with pytest.raises(SystemExit):
        bench.main(["--phrasebank-zip", str(phrasebank), "--model", f"a={model_dir}",
                    "--max-eval-examples", "0", "--output", str(tmp_path / "zero.json")])
