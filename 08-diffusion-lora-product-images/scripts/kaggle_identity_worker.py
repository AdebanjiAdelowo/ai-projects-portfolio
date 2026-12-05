"""Approved single-subject smoke worker, invoked only by its bounded Kaggle wrapper."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = Path('/kaggle/working/diff08_smoke')


def run(argv, **kwargs):
    print('RUN', json.dumps([str(a) for a in argv]), flush=True)
    subprocess.run([str(a) for a in argv], check=True, **kwargs)


def size_bytes(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def verify_staged_files(root, records):
    for entry in records:
        path = root / entry['path']
        length = path.stat().st_size
        if length != entry['bytes']:
            raise ValueError(f"Size mismatch: {entry['path']}")
        if 'sha256' in entry:
            with path.open('rb') as handle:
                valid = hashlib.file_digest(handle, 'sha256').hexdigest() == entry['sha256']
        else:
            data = path.read_bytes()
            valid = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == entry['git_blob_id']
        if not valid:
            raise ValueError(f"Hash mismatch: {entry['path']}")


def require_approved_host():
    if os.environ.get('DIFF08_SMOKE_APPROVED') != 'yes' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('This worker requires the approved Kaggle wrapper')


def main():
    require_approved_host()
    from identity_smoke_preflight import host_stats, check_resources
    from kaggle_runtime_overlay import prepare_overlay
    plan = json.loads((ROOT / 'configs/identity_kaggle_smoke_plan_v1.json').read_text())
    profile = json.loads((ROOT / 'configs/kaggle_runtime_py313.json').read_text())
    stats = host_stats()
    check_resources(stats, plan)
    WORK.mkdir(exist_ok=False)
    (WORK / 'host_before.json').write_text(json.dumps(stats, indent=2))
    python = prepare_overlay(ROOT, WORK / 'environment', profile)
    run([python, '-c',
         'import torch,train,infer; '
         'from kaggle_runtime_overlay import validate_cuda_runtime; '
         f'validate_cuda_runtime({{"cuda_versions": {profile["cuda_versions"]!r}}}, '
         'torch.cuda.is_available(), torch.version.cuda); '
         'assert (torch.ones(1, device="cuda") + 1).item() == 2'],
        cwd=ROOT / 'scripts')
    # Continue in the isolated overlay, without repeating environment setup.
    run([python, __file__, '--experiment'])


def experiment():
    require_approved_host()
    from huggingface_hub import hf_hub_download
    from identity_smoke_preflight import check_resources, host_stats
    from PIL import Image
    import torch
    from safetensors.torch import load_file
    plan = json.loads((ROOT / 'configs/identity_kaggle_smoke_plan_v1.json').read_text())
    check_resources(host_stats(), plan)
    model = plan['model']
    snapshot = None
    for entry in model['files']:
        path = Path(hf_hub_download(model['id'], entry['path'], revision=model['revision']))
        snapshot = path
        for _ in Path(entry['path']).parts:
            snapshot = snapshot.parent
    verify_staged_files(snapshot, model['files'])
    # Photos are the only staged source data. Validate again before any model loads.
    registry = json.loads((ROOT / 'configs/identity_subject_registry_v1.json').read_text())
    source = registry['subjects']['robot_toy']['images']
    if len(source) != 5 or 'robot_toy' not in registry['roles']['development']:
        raise ValueError('Unexpected smoke subject')
    inputs = WORK / 'inputs'
    inputs.mkdir()
    rows = []
    for entry in source:
        path = ROOT / 'data' / Path(entry['path']).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Image hash mismatch')
        rows.append({'file_path': str(path), 'caption': 'a photo of sks toy', 'split': 'train'})
    with (inputs / 'metadata.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_path', 'caption', 'split'])
        writer.writeheader()
        writer.writerows(rows)
    for name in ('base_prompts', 'lora_prompts'):
        prompts = (ROOT / 'inputs' / f'{name}.txt').read_text().splitlines()[:2]
        if len(prompts) != 2 or not all(prompts):
            raise ValueError('Missing frozen prompts')
        (inputs / f'{name}.txt').write_text('\n'.join(prompts) + '\n')
    cfg = json.loads((ROOT / 'configs/identity_kaggle_smoke_v1.json').read_text())
    if not cfg['training'].get('adapter_only_checkpoints'):
        raise ValueError('Full-base checkpoints exceed the approved output budget')
    config_path = WORK / 'initial.json'
    config_path.write_text(json.dumps(cfg, indent=2))
    initial_start = time.monotonic()
    run([sys.executable, ROOT / 'scripts/train.py', '--config', config_path])
    initial = json.loads((WORK / 'adapter/train_state.json').read_text())
    if initial['final_step'] != 4:
        raise ValueError('Initial run did not complete four steps')
    checkpoint = WORK / 'adapter/checkpoint-2'
    if not (checkpoint / 'adapter_model.safetensors').is_file():
        raise ValueError('Adapter-only checkpoint missing')
    cfg['training']['output_dir'] = str(WORK / 'resumed')
    cfg['training']['resume_from_checkpoint'] = str(checkpoint)
    resumed_config = WORK / 'resume.json'
    resumed_config.write_text(json.dumps(cfg, indent=2))
    run([sys.executable, ROOT / 'scripts/train.py', '--config', resumed_config])
    resumed = json.loads((WORK / 'resumed/train_state.json').read_text())
    if resumed['final_step'] != 4:
        raise ValueError('Resume did not complete to four steps')
    original_weights = load_file(str(WORK / 'adapter/adapter_model.safetensors'))
    resumed_weights = load_file(str(WORK / 'resumed/adapter_model.safetensors'))
    if set(original_weights) != set(resumed_weights):
        raise ValueError('Resume adapter keys differ')
    max_delta = max(float((original_weights[k] - resumed_weights[k]).abs().max()) for k in original_weights)
    if not all(torch.isfinite(v).all() for v in resumed_weights.values()):
        raise ValueError('Non-finite resumed adapter')
    run([sys.executable, ROOT / 'scripts/infer.py', '--base_model', model['id'],
         '--base_revision', model['revision'], '--weight_variant', 'fp16', '--local-files-only',
         '--resolution', '512', '--steps', '2', '--num_images', '1', '--seed', '0',
         '--device', 'cuda', '--dtype', 'float16', '--lora_weights', WORK / 'adapter',
         '--prompts_file', inputs / 'lora_prompts.txt', '--base_prompts_file', inputs / 'base_prompts.txt',
         '--run_dir', WORK / 'paired_images'])
    pairs = json.loads((WORK / 'paired_images/pairs.json').read_text())
    for image in sorted((WORK / 'paired_images').glob('base_*.png')) + sorted((WORK / 'paired_images').glob('lora_*.png')):
        with Image.open(image) as opened:
            if opened.size != (512, 512):
                raise ValueError('Unexpected generated size')
    images = list((WORK / 'paired_images').glob('base_*.png')) + list((WORK / 'paired_images').glob('lora_*.png'))
    if len(images) != 4 or len(pairs['pairs']) != 2:
        raise ValueError('Unexpected output count')
    retained = sum(size_bytes(WORK / name) for name in ('adapter', 'resumed', 'paired_images'))
    if retained > 2 * 2**30:
        raise ValueError('Output artifact budget exceeded')
    result = {'status': 'smoke_completed', 'scientifically_validated': False,
              'initial_final_step': 4, 'resume_from_step': 2, 'resumed_final_step': 4,
              'optimizer_updates_executed': 6, 'generated_images': 4,
              'resume_max_absolute_weight_delta': max_delta,
              'resume_bitwise_equal': max_delta == 0,
              'experiment_seconds': time.monotonic() - initial_start,
              'retained_output_bytes': retained, 'model_revision': model['revision']}
    (WORK / 'smoke_result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    if '--experiment' in sys.argv:
        experiment()
    else:
        main()
