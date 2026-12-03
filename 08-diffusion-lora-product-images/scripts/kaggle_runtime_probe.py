"""CPU-only hosted compatibility check; never download or run a pretrained model."""
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = Path('/kaggle/working/runtime_probe')


def inspect_environment():
    import torch
    import torchvision
    import diffusers
    import transformers
    import peft
    import accelerate
    if torch.cuda.is_available():
        raise RuntimeError('CPU probe must not have an accessible GPU')
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'torchvision', 'diffusers', 'transformers', 'peft', 'accelerate', 'uv')}
    for name, version in {'diffusers': '0.41.0', 'transformers': '5.19.0',
                          'peft': '0.21.2', 'accelerate': '1.15.0'}.items():
        if versions[name] != version:
            raise RuntimeError(f'Project pin differs: {name}')
    # Check the actual trainer imports and export API using a tiny random UNet.
    # No forward pass, optimizer update, generated image or pretrained load.
    spec = importlib.util.spec_from_file_location('train_runtime_probe', ROOT / 'scripts/train.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    torch.manual_seed(42)
    unet = diffusers.UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'), cross_attention_dim=32,
        attention_head_dim=4, norm_num_groups=8)
    cfg = {'lora': {'rank': 4, 'alpha': 4, 'dropout': 0.0,
                    'target_modules': ['to_q', 'to_k', 'to_v', 'to_out.0']}}
    adapter = trainer.build_lora_unet(unet, cfg)
    trainer.save_lora(adapter, WORK / 'tiny_export')
    if not (WORK / 'tiny_export/pytorch_lora_weights.safetensors').is_file():
        raise RuntimeError('Diffusers adapter export missing')
    test_log = WORK / 'checkpoint_test.txt'
    with test_log.open('x') as handle:
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        str(ROOT / 'tests/test_adapter_checkpoint_torch.py')],
                       stdout=handle, stderr=subprocess.STDOUT, check=True)
    return {'status': 'cpu_runtime_validated', 'python': sys.version,
            'versions': versions, 'trainer_imports': True,
            'random_unet_adapter_export': True, 'checkpoint_restore_test_passed': True,
            'cuda_runtime_validated': False, 'sdxl_model_loading_validated': False,
            'training_started': False, 'model_download_started': False,
            'generated_images': 0}


def main():
    if not Path('/kaggle/working').is_dir() or os.environ.get('DIFF08_CPU_PROBE') != 'yes':
        raise RuntimeError('Run only through the private hosted CPU probe wrapper')
    started = time.monotonic()
    profile = json.loads((ROOT / 'configs' / os.environ.get('DIFF08_RUNTIME_PROFILE', 'kaggle_runtime_v170.json')).read_text())
    if '--inspect' in sys.argv:
        result = inspect_environment()
        (WORK / 'runtime_result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return
    from kaggle_runtime_overlay import prepare_overlay
    python = prepare_overlay(ROOT, WORK, profile)
    subprocess.run([str(python), __file__, '--inspect'], check=True)
    result_path = WORK / 'runtime_result.json'
    result = json.loads(result_path.read_text())
    result['setup_and_check_seconds'] = time.monotonic() - started
    result_path.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
