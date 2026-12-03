"""Checkpoint hook regression tests; no training or model download."""
import importlib.util
from pathlib import Path
import sys
import types

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/adapter_checkpoint.py'
spec = importlib.util.spec_from_file_location('adapter_checkpoint', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def hooks(monkeypatch):
    class Tensor:
        shape = (2, 2)

        def detach(self):
            return self

        cpu = contiguous = detach

    tensor = Tensor()
    saved = {}
    model = {'adapter': tensor}
    peft = types.ModuleType('peft')
    peft.get_peft_model_state_dict = lambda obj: obj.copy()
    def set_state(obj, state):
        obj.update(state)
        return types.SimpleNamespace(unexpected_keys=[])
    peft.set_peft_model_state_dict = set_state
    storage = types.ModuleType('safetensors.torch')
    storage.save_file = lambda state, path: saved.update({path: state})
    storage.load_file = lambda path: saved[path]
    torch = types.ModuleType('torch')
    torch.isfinite = lambda value: types.SimpleNamespace(all=lambda: True)
    monkeypatch.setitem(sys.modules, 'peft', peft)
    monkeypatch.setitem(sys.modules, 'safetensors.torch', storage)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    accelerator = types.SimpleNamespace(is_main_process=True, unwrap_model=lambda value: value)
    accelerator.register_save_state_pre_hook = lambda hook: setattr(accelerator, 'save', hook)
    accelerator.register_load_state_pre_hook = lambda hook: setattr(accelerator, 'load', hook)
    module.register_adapter_checkpoint_hooks(accelerator)
    return accelerator, model, saved, torch


def test_saves_only_adapter_and_restores_it(hooks, tmp_path):
    accelerator, model, saved, _ = hooks
    full_weights = [{'frozen_base': object()}]
    accelerator.save([model], full_weights, tmp_path)
    assert full_weights == []
    assert set(saved[str(tmp_path / 'adapter_model.safetensors')]) == {'adapter'}
    replacement = {'adapter': type(model['adapter'])()}
    models = [replacement]
    accelerator.load(models, tmp_path)
    assert models == []
    assert replacement['adapter'] is model['adapter']


def test_checkpoint_rejects_nonfinite_before_saving(hooks, tmp_path):
    accelerator, model, saved, torch = hooks
    torch.isfinite = lambda value: types.SimpleNamespace(all=lambda: False)
    weights = [{}]
    with pytest.raises(FloatingPointError):
        accelerator.save([model], weights, tmp_path)
    assert not saved and len(weights) == 1


def test_checkpoint_rejects_changed_keys(hooks, tmp_path):
    accelerator, model, _, _ = hooks
    accelerator.save([model], [{}], tmp_path)
    with pytest.raises(ValueError, match='keys/shapes'):
        accelerator.load([{'different': object()}], tmp_path)


def test_checkpoint_rejects_multiple_models(hooks, tmp_path):
    accelerator, model, _, _ = hooks
    with pytest.raises(ValueError, match='exactly one'):
        accelerator.save([model, model], [{}, {}], tmp_path)
