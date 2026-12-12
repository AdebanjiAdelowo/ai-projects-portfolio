"""CPU tests for the full-run orchestration: the test split stays unread until selection is frozen."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_peft_full", ROOT / "scripts" / "kaggle_peft_full.py")
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)


def write_split(path, rows):
    path.write_text("".join(json.dumps({"id": f"{path.stem}-{i}", "prompt": f"p{i}"}) + "\n"
                            for i in range(rows)))
    return path


@pytest.fixture
def mounts(tmp_path):
    trainval, sealed = tmp_path / "trainval", tmp_path / "sealed"
    trainval.mkdir()
    sealed.mkdir()
    files = {"train": write_split(trainval / "train.jsonl", 4),
             "validation": write_split(trainval / "validation.jsonl", 2),
             "test": write_split(sealed / "test.jsonl", 3)}
    manifest = {"counts": {k: n for k, n in (("train", 4), ("validation", 2), ("test", 3))},
                "files_sha256": {f"{k}.jsonl": hashlib.sha256(p.read_bytes()).hexdigest()
                                 for k, p in files.items()}}
    return trainval, sealed / "test.jsonl", manifest


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, command, *args):
        opts = dict(zip(args[::2], args[1::2]))
        data = Path(opts["--data-dir"])
        self.calls.append((command, opts["--method"], sorted(p.name for p in data.iterdir())))
        if command == "train":
            assert not (data / "test.jsonl").exists()
            best = Path(opts["--output-dir"]) / "best"
            best.mkdir(parents=True)
            (best / "adapter_model.safetensors").write_bytes(opts["--method"].encode())
            (best.parent / "run_manifest.json").write_text(json.dumps({"best": {"step": 50}}))
        else:
            assert (data / "test.jsonl").exists()
            Path(opts["--output"]).write_text("{}")


def test_trains_without_test_then_evaluates_after_selection(tmp_path, mounts):
    trainval, test_file, manifest = mounts
    runner, timings = FakeRunner(), {}
    full.orchestrate(trainval, test_file, tmp_path / "work", tmp_path / "scratch", runner, manifest, timings)
    assert [(c, m) for c, m, _ in runner.calls] == [
        ("train", "lora"), ("train", "qlora"), ("evaluate", "lora"), ("evaluate", "qlora")]
    assert all("test.jsonl" not in files for c, _, files in runner.calls if c == "train")
    selection = json.loads((tmp_path / "work" / "selection.json").read_text())
    assert selection["lora"]["adapter_sha256"] == hashlib.sha256(b"lora").hexdigest()
    assert set(timings["qlora"]) == {"train_elapsed_seconds", "eval_elapsed_seconds"}
    assert not list((tmp_path / "work").rglob("test.jsonl"))


def test_refuses_test_split_inside_training_mount(tmp_path, mounts):
    trainval, test_file, manifest = mounts
    (trainval / "test.jsonl").write_bytes(test_file.read_bytes())
    with pytest.raises(RuntimeError, match="mounted separately"):
        full.orchestrate(trainval, test_file, tmp_path / "w", tmp_path / "s", FakeRunner(), manifest, {})


def test_checks_test_hash_only_after_training(tmp_path, mounts):
    trainval, test_file, manifest = mounts
    test_file.write_text(test_file.read_text() + "\n")
    runner = FakeRunner()
    with pytest.raises(RuntimeError, match="test"):
        full.orchestrate(trainval, test_file, tmp_path / "w", tmp_path / "s", runner, manifest, {})
    assert [c for c, _, _ in runner.calls] == ["train", "train"]


def test_rejects_changed_training_split(tmp_path, mounts):
    trainval, test_file, manifest = mounts
    (trainval / "validation.jsonl").write_text("{}\n{}\n")
    with pytest.raises(RuntimeError, match="validation"):
        full.orchestrate(trainval, test_file, tmp_path / "w", tmp_path / "s", FakeRunner(), manifest, {})


def test_full_launcher_removes_torchao_before_orchestration():
    source = (ROOT / "scripts" / "kaggle_peft_full.py").read_text()
    uninstall = source.index('call("-m", "pip", "uninstall", "-y", "-q", "torchao")')
    assert source.index('"-r", req)') < uninstall < source.index("        orchestrate(")
    assert full.DEADLINE_SECONDS == 12000
    assert "train_args=TRAIN_ARGS" in source


def test_full_launcher_trains_600_steps_with_matched_settings():
    opts = dict(zip(full.TRAIN_ARGS[::2], full.TRAIN_ARGS[1::2]))
    assert opts == {"--max-steps": 600, "--warmup-steps": 30, "--batch-size": 4,
                    "--grad-accum": 4, "--eval-every": 50, "--keep-checkpoints": 2}


def test_train_args_reach_training_but_not_evaluation(tmp_path, mounts):
    trainval, test_file, manifest = mounts
    seen = []

    def runner(command, *args):
        seen.append((command, args))
        FakeRunner()(command, *args)

    full.orchestrate(trainval, test_file, tmp_path / "work", tmp_path / "scratch", runner,
                     manifest, {}, train_args=full.TRAIN_ARGS)
    for command, args in seen:
        assert ("--max-steps" in args) == (command == "train")
        if command == "train":
            assert args[args.index("--max-steps") + 1] == 600
