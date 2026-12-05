"""CPU tests for the PEFT job's data, statistics and preflight logic (no torch needed)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("peft_job", ROOT / "scripts" / "peft_job.py")
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def rows(n):
    return [{"act": f"Role {i}", "prompt": f"I want you to act as role number {i}."} for i in range(n)]


def test_split_is_prompt_disjoint_deduplicated_and_deterministic():
    data = rows(50) + [{"act": "Dup", "prompt": "i want you to ACT as role number 3"}]
    first = job.split_prompts(data, seed=1)
    assert first == job.split_prompts(list(reversed(data)), seed=1)
    assert sum(len(v) for v in first.values()) == 50
    assert sum(r["duplicates_dropped"] for v in first.values() for r in v) == 1
    job.assert_disjoint(first)
    assert {k: len(v) for k, v in first.items()} == {"test": 10, "validation": 5, "train": 35}
    assert first != job.split_prompts(data, seed=2)


def test_assert_disjoint_detects_leak():
    with pytest.raises(ValueError, match="both"):
        job.assert_disjoint({"train": [{"prompt": "Act as X."}], "test": [{"prompt": "act as x"}]})


def test_prepare_cli_writes_manifest_and_locates_notebook_prompt(tmp_path):
    import csv
    source = tmp_path / "prompts.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["act", "prompt"])
        writer.writeheader()
        writer.writerows(rows(30) + [{"act": "Motivational Coach",
                                      "prompt": "I want you to act as a motivational coach. Go."}])
    out = tmp_path / "splits"
    assert job.main(["prepare", "--csv", str(source), "--revision", "abc123",
                     "--output-dir", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["source"]["revision"] == "abc123"
    assert manifest["notebook_eval_prompt_split"] in {"train", "validation", "test"}
    assert sum(manifest["counts"].values()) == 31
    assert job.load_splits(out)["test"]


def test_jsonl_line_separator_inside_strings(tmp_path):
    path = tmp_path / "x.jsonl"
    job.write_jsonl(path, [{"prompt": "a b"}, {"prompt": "c"}])
    assert [r["prompt"] for r in job.read_jsonl(path)] == ["a b", "c"]


def test_paired_bootstrap_and_token_weighting():
    result = job.paired_bootstrap_mean_diff([1.0, 2.0, 3.0], [2.0, 2.5, 3.5], n_resamples=200)
    assert result["mean"] == pytest.approx(-2 / 3)
    assert result["ci95"][0] <= result["mean"] <= result["ci95"][1] <= 0
    assert result["fraction_improved"] == 1.0
    weighted = job.token_weighted([2.0, 6.0], [1, 3])
    assert weighted["mean_token_nll"] == 2.0 and weighted["tokens"] == 4
    with pytest.raises(ValueError):
        job.paired_bootstrap_mean_diff([1.0], [])


def test_preflight_refuses_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "environment", lambda method=None: {
        "cuda_available": False, "hf_token_present": False, "disk_free_gb": 5.0,
        "torch": "unavailable: ImportError", "transformers": "unavailable: ImportError",
        "peft": "unavailable: ImportError", "bitsandbytes": "unavailable: ImportError"})
    out = tmp_path / "preflight.json"
    code = job.main(["preflight", "--method", "qlora", "--gated", "--output", str(out)])
    report = json.loads(out.read_text())
    assert code == 2 and not report["ok"]
    assert any("CUDA" in p for p in report["problems"])
    assert any("bitsandbytes" in p for p in report["problems"])
    assert any("HF_TOKEN" in p for p in report["problems"])


def test_kaggle_smoke_removes_incompatible_torchao_before_training():
    # PEFT 0.21 rejects Kaggle's preinstalled torchao 0.10.0 during LoRA injection.
    source = (ROOT / "scripts" / "kaggle_peft_smoke.py").read_text()
    uninstall = source.index('invoke("-m", "pip", "uninstall", "-y", "-q", "torchao")')
    assert source.index('"-r", req)') < uninstall < source.index('invoke(runner, "train"')
