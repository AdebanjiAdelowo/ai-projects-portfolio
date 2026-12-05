"""infer.py never overwrites earlier evidence (CPU, synthetic; no model, no torch needed).

Model loading and generation are replaced by stubs that fail the test if a
rejected run reaches them; a stub torch module stands in for the real one.
"""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def infer(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "stub"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    spec = importlib.util.spec_from_file_location("infer_under_test", ROOT / "scripts" / "infer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = {"loads": 0, "options": []}

    def fake_pipeline(*_, **__):
        calls["loads"] += 1
        calls["options"].append(__)
        return types.SimpleNamespace(scheduler=types.SimpleNamespace(), load_lora_weights=lambda *a, **k: None)

    def fake_generate(pipe, prompts, num_images, *_):
        return [Image.new("RGB", (8, 8), (40 * i, 80, 120)) for i in range(len(prompts) * num_images)]

    monkeypatch.setattr(module, "load_base_pipeline", fake_pipeline)
    monkeypatch.setattr(module, "generate_images", fake_generate)
    module.calls = calls
    return module


@pytest.fixture
def adapter(tmp_path):
    folder = tmp_path / "lora"
    folder.mkdir()
    (folder / "pytorch_lora_weights.safetensors").write_bytes(b"adapter-bytes")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a sks glasses in the snow\na red sks glasses\n")
    return folder, prompts


def snapshot(folder):
    return {p.relative_to(folder): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def argv(adapter, run_dir):
    folder, prompts = adapter
    return ["--lora_weights", str(folder), "--prompts_file", str(prompts), "--run_dir", str(run_dir),
            "--num_images", "2", "--device", "cpu"]


def test_fresh_run_writes_all_artifacts(infer, adapter, tmp_path):
    run = tmp_path / "runs" / "r1"
    infer.main(argv(adapter, run))
    names = {p.name for p in run.iterdir()}
    assert names == {"grid.png", "pairs.json", *(f"{k}_{i:03d}.png" for k in ("base", "lora") for i in range(4))}
    manifest = json.loads((run / "pairs.json").read_text())
    assert manifest["lora_sha256"] == hashlib.sha256(b"adapter-bytes").hexdigest()
    assert [p["seed"] for p in manifest["pairs"]] == [42, 43, 42, 43]
    assert infer.calls["loads"] == 2


def test_rerun_into_existing_run_is_rejected_and_evidence_unchanged(infer, adapter, tmp_path):
    run = tmp_path / "r1"
    infer.main(argv(adapter, run))
    before = snapshot(run)
    loads = infer.calls["loads"]
    with pytest.raises(FileExistsError, match="already exists"):
        infer.main(argv(adapter, run))
    assert snapshot(run) == before
    assert infer.calls["loads"] == loads, "a rejected run must not load any model"


@pytest.mark.parametrize("contents", [{}, {"grid.png": b"earlier grid", "notes/review.txt": b"human ratings"}])
def test_existing_directory_is_rejected_even_if_empty(infer, adapter, tmp_path, contents):
    run = tmp_path / "existing"
    run.mkdir()
    for name, data in contents.items():
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_bytes(data)
    before = snapshot(run)
    with pytest.raises(FileExistsError):
        infer.main(argv(adapter, run))
    assert snapshot(run) == before and infer.calls["loads"] == 0


def test_invalid_inputs_fail_before_claiming_the_run_dir(infer, adapter, tmp_path):
    folder, prompts = adapter
    run = tmp_path / "never"
    with pytest.raises(FileNotFoundError):
        infer.main(["--lora_weights", str(tmp_path / "missing"), "--prompts_file", str(prompts),
                    "--run_dir", str(run)])
    short = tmp_path / "one.txt"
    short.write_text("only one line\n")
    with pytest.raises(ValueError, match="one line per prompt"):
        infer.main(argv(adapter, run) + ["--base_prompts_file", str(short)])
    assert not run.exists() and infer.calls["loads"] == 0


def test_exclusive_writers_never_overwrite(infer, tmp_path):
    image_path, text_path = tmp_path / "base_000.png", tmp_path / "pairs.json"
    image_path.write_bytes(b"original image")
    text_path.write_text("original manifest")
    with pytest.raises(FileExistsError):
        infer.save_new_image(Image.new("RGB", (4, 4)), image_path)
    with pytest.raises(FileExistsError):
        infer.save_new_text("{}", text_path)
    assert image_path.read_bytes() == b"original image" and text_path.read_text() == "original manifest"


def test_same_pin_and_offline_policy_reach_both_loads(infer, adapter, tmp_path):
    revision = '462165984030d82259a11f4367a4eed129e94a7b'
    run = tmp_path / 'pinned'
    infer.main(argv(adapter, run) + ['--base_revision', revision, '--weight_variant', 'fp16',
                                    '--local-files-only', '--resolution', '512'])
    assert infer.calls['options'] == [
        {'revision': revision, 'variant': 'fp16', 'local_files_only': True}] * 2
    saved = json.loads((run / 'pairs.json').read_text())
    assert saved['base_revision'] == revision and saved['resolution'] == 512
