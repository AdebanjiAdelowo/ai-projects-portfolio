"""Bounded smoke specification, model pin propagation and numerical guards, no GPU."""
import ast
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preflight = load("identity_smoke_preflight")
runtime = load("sdxl_runtime")


@pytest.fixture
def settings():
    return [json.loads((ROOT / "configs" / name).read_text()) for name in
            ("identity_kaggle_smoke_plan_v1.json", "identity_kaggle_smoke_v1.json",
             "identity_subject_registry_v1.json")]


def test_committed_proposal_is_bounded_and_not_approved(settings):
    assert preflight.check_spec(*settings)["execution_started"] is False
    plan, config, _ = settings
    assert plan["cash_budget_usd"] == 0 and not plan["paid_addons_allowed"]
    assert plan["inference"]["expected_generated_images"] == 4
    assert plan["model"]["selected_download_bytes"] == 6941187536
    assert config["logging"]["report_to"] is None


@pytest.mark.parametrize("change", ["final_subject", "unbounded", "unpinned", "fp32_download",
                                     "flips", "more_steps", "hidden_generation", "approved"])
def test_changed_proposal_is_rejected(settings, change):
    plan, config, registry = copy.deepcopy(settings)
    if change == "final_subject":
        plan["subject"] = "pink_sunglasses"
    elif change == "unbounded":
        plan["max_wall_seconds"] = 36000
    elif change == "unpinned":
        config["model"]["revision"] = "main"
    elif change == "fp32_download":
        config["model"]["variant"] = None
    elif change == "flips":
        config["dataset"]["random_flip"] = True
    elif change == "more_steps":
        config["training"]["max_train_steps"] = 2000
    elif change == "hidden_generation":
        config["validation"]["validation_steps"] = 2
    else:
        plan["owner_execution_approved"] = True
    with pytest.raises(ValueError):
        preflight.check_spec(plan, config, registry)


def test_host_check_refuses_without_approval_before_importing_torch(monkeypatch):
    monkeypatch.delenv("DIFF08_SMOKE_APPROVED", raising=False)
    with pytest.raises(ValueError, match="explicit approval"):
        preflight.host_stats()


@pytest.mark.parametrize("key", ["gpu_free_bytes", "disk_free_bytes", "host_available_bytes"])
def test_resource_shortfall_is_refused(settings, key):
    plan = settings[0]
    stats = {"gpu_name": "Tesla T4", "gpu_free_bytes": 16 * 2**30,
             "disk_free_bytes": 25 * 2**30, "host_available_bytes": 25 * 2**30}
    preflight.check_resources(stats, plan)
    stats[key] = 1
    with pytest.raises(ValueError):
        preflight.check_resources(stats, plan)


def test_weight_variant_is_not_passed_to_tokenizers(settings):
    model = settings[1]["model"]
    assert runtime.component_load_options(model) == {"revision": model["revision"], "local_files_only": True}
    assert runtime.component_load_options(model, weights=True)["variant"] == "fp16"
    assert runtime.component_load_options({}) == {"revision": None, "local_files_only": False}
    with pytest.raises(ValueError):
        runtime.component_load_options({"revision": "main"})


@pytest.mark.parametrize("value", [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_loss_is_refused(value):
    with pytest.raises(FloatingPointError):
        runtime.require_finite_loss(value)
    runtime.require_finite_loss(.25)


def isolated_infer_function(name):
    """Load only a pure orchestrator function, keeping optional packages mocked."""
    tree = ast.parse((ROOT / "scripts/infer.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"Image": Image, "NEGATIVE_PROMPT": "fixture"}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<isolated infer>', 'exec'), namespace)
    return namespace[name]


def test_explicit_variant_and_revision_never_fall_back(monkeypatch, settings):
    calls = []
    def fail(model, **kwargs):
        calls.append(kwargs)
        raise OSError('no staged weights')
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(float16='fp16', float32='fp32'))
    monkeypatch.setitem(sys.modules, 'diffusers', types.SimpleNamespace(
        DiffusionPipeline=types.SimpleNamespace(from_pretrained=fail)))
    function = isolated_infer_function('load_base_pipeline')
    revision = settings[0]['model']['revision']
    with pytest.raises(OSError):
        function('fixture', revision=revision, variant='fp16', local_files_only=True)
    assert len(calls) == 1
    assert calls[0]['revision'] == revision and calls[0]['variant'] == 'fp16'
    assert calls[0]['local_files_only'] is True


def test_requested_resolution_and_paired_seeds_reach_generation(monkeypatch):
    class Generator:
        def __init__(self, device):
            self.device = device
        def manual_seed(self, seed):
            self.seed = seed
            return self
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(Generator=Generator))
    calls = []
    def pipe(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(images=['synthetic fixture'])
    function = isolated_infer_function('generate_images')
    function(pipe, ['one', 'two'], 1, 2, 7.5, 0, 512)
    assert len(calls) == 2
    assert all(c['height'] == c['width'] == 512 for c in calls)
    assert all(c['generator'][0].seed == 0 for c in calls)


def test_trainer_checks_loss_before_backward_and_weights_before_export():
    tree = ast.parse((ROOT / 'scripts/train.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    lines = {n.func.id: n.lineno for n in ast.walk(main)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    backward = next(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == 'backward')
    assert lines['require_finite_loss'] < backward
    export = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'save_lora')
    guard = next(n.lineno for n in ast.walk(export) if isinstance(n, ast.Raise))
    write = next(n.lineno for n in ast.walk(export) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == 'save_pretrained')
    assert guard < write
