import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "external_holdout_eval", Path(__file__).resolve().parents[1] / "external_holdout_eval.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def example(id, text, label, baseline, student):
    return {"id": id, "text": text, "label": label,
            "baseline_pred": baseline, "student_pred": student}


def test_paired_scores():
    rows = [example("a", "Shares rose", 0, 0, 0),
            example("b", "Losses widened", 1, 1, 0),
            example("c", "Results unchanged", 2, 2, 2)]
    result = mod.evaluate(rows)
    assert result["baseline"]["accuracy"] == 1
    assert result["baseline"]["macro_f1"] == 1
    assert result["student"]["accuracy"] == pytest.approx(2 / 3)
    assert result["paired_disagreements"] == 1


def test_duplicate_text_rejected():
    with pytest.raises(ValueError, match="Duplicate test text"):
        mod.evaluate([example("a", "Shares rose", 0, 0, 0),
                      example("b", "shares rose!", 0, 0, 0)])


def test_invalid_label_rejected():
    with pytest.raises(ValueError, match="class IDs"):
        mod.evaluate([example("a", "Shares rose", 3, 0, 0)])


def test_mcnemar_exact_matches_binomial():
    # 1 vs 6 discordant pairs: 2 * P(X <= 1 | n=7, p=0.5) = 2 * 8/128
    assert mod.mcnemar_exact_p(1, 6) == pytest.approx(16 / 128)
    assert mod.mcnemar_exact_p(0, 0) == 1.0
    assert mod.mcnemar_exact_p(3, 3) == 1.0


def test_mcnemar_counts_in_report():
    rows = [example("a", "Shares rose", 0, 0, 0),
            example("b", "Losses widened", 1, 1, 0),
            example("c", "Results unchanged", 2, 0, 2)]
    result = mod.evaluate(rows)["mcnemar"]
    assert result["only_baseline_correct"] == 1
    assert result["only_student_correct"] == 1


def test_paired_bootstrap_is_deterministic_and_brackets_estimate():
    y = [i % 3 for i in range(60)]
    base = list(y)
    student = [t if i % 5 else (t + 1) % 3 for i, t in enumerate(y)]
    first = mod.paired_bootstrap(y, base, student, n_resamples=300, seed=7)
    assert first == mod.paired_bootstrap(y, base, student, n_resamples=300, seed=7)
    low, high = first["accuracy_delta_ci"]
    assert low <= -12 / 60 <= high <= 0


def test_training_overlap_rejected_after_normalization():
    rows = [example("a", "Shares rose 5%", 0, 0, 0), example("b", "New text", 2, 2, 2)]
    with pytest.raises(ValueError, match="1 held-out texts"):
        mod.check_training_overlap(rows, ["shares ROSE 5 %"])
    assert mod.check_training_overlap(rows, ["unrelated"])["exact_overlap"] == 0


def test_cli_reports_bootstrap_and_overlap(tmp_path):
    import csv
    import json
    import subprocess
    import sys

    data = tmp_path / "heldout.csv"
    train = tmp_path / "train.txt"
    out = tmp_path / "out.json"
    with data.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "baseline_pred", "student_pred"])
        writer.writeheader()
        writer.writerows([example("a", "Shares rose", 0, 0, 0), example("b", "Losses widened", 1, 1, 0)])
    train.write_text("Completely different sentence\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "external_holdout_eval.py"
    subprocess.run([sys.executable, str(script), "--csv", str(data), "--training-texts", str(train),
                    "--bootstrap", "50", "--output", str(out)], check=True, capture_output=True)
    report = json.loads(out.read_text())
    assert report["training_overlap_check"]["exact_overlap"] == 0
    assert report["bootstrap"]["n_resamples"] == 50
    train.write_text("shares rose\n", encoding="utf-8")
    failed = subprocess.run([sys.executable, str(script), "--csv", str(data), "--training-texts",
                             str(train), "--output", str(out)], capture_output=True, text=True)
    assert failed.returncode != 0 and "also occur in training data" in failed.stderr


def test_baseline_only_scoring_and_bootstrap():
    rows = [{"id": str(i), "text": f"sentence {i}", "label": i % 3, "baseline_pred": i % 3 if i % 4 else 2}
            for i in range(40)]
    result = mod.evaluate(rows)
    assert result["status"] == "measured_baseline_only"
    assert result["student"].startswith("not_run")
    y, base, student = mod.paired_labels(rows)
    assert student is None
    ci = mod.bootstrap_single(y, base, n_resamples=200)
    assert ci["accuracy_ci"][0] <= result["baseline"]["accuracy"] <= ci["accuracy_ci"][1]


def _predict_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "predict_sentiment.py"
    predict_spec = importlib.util.spec_from_file_location("predict_sentiment", script)
    module = importlib.util.module_from_spec(predict_spec)
    predict_spec.loader.exec_module(module)
    return module


def test_model_labels_are_mapped_by_name_not_index():
    predict = _predict_module()

    class Config:
        id2label = {0: "Neutral", 1: "Positive", 2: "Negative"}

    assert predict.model_to_project(Config()) == {0: 2, 1: 0, 2: 1}
    Config.id2label = {0: "bullish", 1: "bearish", 2: "neutral"}
    with pytest.raises(ValueError, match="not positive/negative/neutral"):
        predict.model_to_project(Config())


def test_twitter_label_map_matches_project_convention():
    predict = _predict_module()
    # Bearish -> negative (1), Bullish -> positive (0), Neutral -> neutral (2)
    assert predict.LABEL_MAPS["twitter-fin"] == {0: 1, 1: 0, 2: 2}


def _distill_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "distill.py"
    distill_spec = importlib.util.spec_from_file_location("distill", script)
    module = importlib.util.module_from_spec(distill_spec)
    distill_spec.loader.exec_module(module)
    return module


def test_phrasebank_zip_parsing_and_reproducible_splits(tmp_path):
    import math
    import zipfile
    distill = _distill_module()
    lines = [f"Sentence number {i} with caf\xe9 , rose .@{['positive', 'negative', 'neutral'][i % 3]}"
             for i in range(60)] + ["Contains @ inside text .@neutral"]
    archive = tmp_path / "FinancialPhraseBank-v1.0.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
                        ("\n".join(lines) + "\n").encode("iso-8859-1"))
    texts, labels = distill.load_phrasebank(archive)
    assert len(texts) == 61 and texts[0].endswith("caf\xe9 , rose .")
    assert texts[-1] == "Contains @ inside text ." and labels[-1] == 2
    assert labels[:3] == [0, 1, 2]
    splits = distill.make_splits(texts, labels)
    assert splits == distill.make_splits(texts, labels)
    assert len(splits["test"][0]) == math.ceil(0.2 * 61)  # sklearn rounds the test size up
    train, val, test = (set(splits[k][0]) for k in ("train", "validation", "test"))
    assert not (train & test or val & test or train & val)
    assert set(splits["notebook_train"][0]) == train | val


def _analysis_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_fin01.py"
    analysis_spec = importlib.util.spec_from_file_location("analyze_fin01", script)
    module = importlib.util.module_from_spec(analysis_spec)
    analysis_spec.loader.exec_module(module)
    return module


def test_fin01_analysis_confusion_paired_stats_and_cli(tmp_path):
    import csv
    import json
    analysis = _analysis_module()
    labels = [i % 3 for i in range(90)]
    teacher = list(labels)
    student = [t if i % 6 else (t + 1) % 3 for i, t in enumerate(labels)]   # 15 errors
    dropped = [2] * 90
    for name in ("test_predictions.csv", "external_predictions.csv"):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "text", "label", "teacher", "layer_dropped_no_kd", "distilled_student"])
            for i in range(90):
                writer.writerow([f"r{i}", f"text {i}", labels[i], teacher[i], dropped[i], student[i]])
    assert analysis.main(["--run-dir", str(tmp_path), "--bootstrap", "200",
                          "--output", str(tmp_path / "analysis.json")]) == 0
    report = json.loads((tmp_path / "analysis.json").read_text())["external_twitter_valid"]
    assert report["models"]["teacher"]["confusion_matrix_true_rows_pred_cols"] == [[30, 0, 0], [0, 30, 0], [0, 0, 30]]
    s = report["models"]["distilled_student"]
    assert sum(map(sum, s["confusion_matrix_true_rows_pred_cols"])) == 90
    assert s["accuracy"] == pytest.approx(75 / 90)
    pair = report["paired"]["distilled_student_minus_teacher"]
    assert pair["accuracy_delta"] == pytest.approx(-15 / 90)
    assert pair["accuracy_delta_ci95"][1] < 0
    assert pair["mcnemar"] == {"only_teacher_correct": 15, "only_distilled_student_correct": 0,
                               "exact_two_sided_p": pytest.approx(2 * 0.5 ** 15)}
    assert report["models"]["layer_dropped_no_kd"]["per_class"]["neutral"]["recall"] == 1.0
