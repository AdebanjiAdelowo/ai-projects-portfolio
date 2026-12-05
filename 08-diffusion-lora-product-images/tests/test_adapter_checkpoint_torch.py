"""Real tiny adapter save/restore; no optimizer updates, training or downloads."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
peft = pytest.importorskip('peft')
accelerate = pytest.importorskip('accelerate')


def test_accelerate_restores_adapter_without_saving_frozen_base(tmp_path):
    spec = importlib.util.spec_from_file_location('adapter_checkpoint_real',
        Path(__file__).resolve().parents[1] / 'scripts/adapter_checkpoint.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = torch.nn.Sequential(torch.nn.Linear(8, 8))
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, lora_alpha=2, target_modules=['0']))
    accelerator = accelerate.Accelerator(cpu=True)
    model = accelerator.prepare(model)
    module.register_adapter_checkpoint_hooks(accelerator)
    before = {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    checkpoint = tmp_path / 'checkpoint-2'
    accelerator.save_state(str(checkpoint))
    assert (checkpoint / 'adapter_model.safetensors').is_file()
    assert not (checkpoint / 'model.safetensors').exists()
    assert sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()) < 100000
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(1)
    accelerator.load_state(str(checkpoint))
    after = peft.get_peft_model_state_dict(model)
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_sdxl_time_ids_match_the_training_device_and_dtype():
    spec = importlib.util.spec_from_file_location(
        'train_time_ids', Path(__file__).resolve().parents[1] / 'scripts/train.py'
    )
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    batch = {
        'pixel_values': torch.empty(2, 3, 8, 8),
        'original_size': torch.tensor([[300, 400], [480, 640]]),
        'crop_top_left': torch.tensor([[4, 8], [12, 16]]),
    }
    actual = trainer.sdxl_time_ids(batch, 512, torch.device('cpu'), torch.float16)
    assert actual.dtype == torch.float16
    assert actual.tolist() == [[300, 400, 4, 8, 512, 512], [480, 640, 12, 16, 512, 512]]

    # Meta tensors catch cross-device concatenation without a GPU allocation.
    batch = {name: tensor.to('meta') for name, tensor in batch.items()}
    actual = trainer.sdxl_time_ids(batch, 512, torch.device('meta'), torch.float16)
    assert actual.device.type == 'meta' and actual.dtype == torch.float16
    assert actual.shape == (2, 6)
