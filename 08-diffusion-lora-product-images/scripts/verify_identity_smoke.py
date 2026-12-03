"""Verify downloaded identity smoke artifacts on CPU without model inference."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(artifacts, adapters):
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    work = artifacts / 'diff08_smoke'
    wrapper = json.loads((artifacts / 'identity_wrapper_result.json').read_text())
    result = json.loads((work / 'smoke_result.json').read_text())
    require(wrapper['status'] == 'completed' and wrapper['returncode'] == 0, 'Wrapper failed')
    require(wrapper['wall_seconds'] <= 2700, 'Wall budget exceeded')
    require(result['status'] == 'smoke_completed', 'Smoke incomplete')
    require(result['model_revision'] == '462165984030d82259a11f4367a4eed129e94a7b', 'Model pin differs')
    require(result['initial_final_step'] == result['resumed_final_step'] == 4, 'Wrong final steps')
    require(result['resume_from_step'] == 2 and result['optimizer_updates_executed'] == 6, 'Wrong resume scope')
    require(result['retained_output_bytes'] <= 2 * 2**30, 'Output budget exceeded')

    for folder in ('adapter', 'resumed'):
        state = json.loads((work / folder / 'train_state.json').read_text())
        require(state['final_step'] == 4 and state['status'] == 'completed', 'Trainer incomplete')
        require(state['finite_training_loss_checked'] and state['finite_adapter_weights_checked'],
                'Numerical checks missing')
        config = state['config']
        require(config['model']['revision'] == result['model_revision'], 'Trainer model pin differs')
        require(config['training']['max_train_steps'] == 4, 'Training budget differs')
        require(config['training']['seed'] == 42 and config['dataset']['random_flip'] is False,
                'Seed or augmentation differs')
        require(config['training']['adapter_only_checkpoints'], 'Full-base checkpoints enabled')
        if folder == 'resumed':
            require(config['training']['resume_from_checkpoint'].endswith('/adapter/checkpoint-2'),
                    'Unexpected resume checkpoint')

    optimizer_checks = {}
    for relative, expected in (('adapter/checkpoint-2/optimizer.bin', 2),
                               ('adapter/checkpoint-4/optimizer.bin', 4),
                               ('resumed/checkpoint-4/optimizer.bin', 4)):
        path = work / relative
        saved = torch.load(path, map_location='cpu', weights_only=True)
        require(bool(saved['state']), 'Empty optimizer state')
        steps = sorted({int(item['step'].item()) for item in saved['state'].values()})
        require(steps == [expected], f'Wrong optimizer steps in {relative}')
        require(len(saved['state']) == sum(len(group['params']) for group in saved['param_groups']),
                'Missing parameter optimizer states')
        optimizer_checks[relative] = {'steps': steps, 'parameter_states': len(saved['state']),
                                      'sha256': digest(path)}
    optimizer_equal = optimizer_checks['adapter/checkpoint-4/optimizer.bin']['sha256'] == optimizer_checks['resumed/checkpoint-4/optimizer.bin']['sha256']
    require(optimizer_equal, 'Resumed optimizer bytes differ')

    first_path = adapters / 'diff08_smoke/adapter/adapter_model.safetensors'
    resumed_path = adapters / 'diff08_smoke/resumed/adapter_model.safetensors'
    first = load_file(str(first_path))
    resumed = load_file(str(resumed_path))
    require(bool(first) and set(first) == set(resumed), 'Adapter key sets differ')
    for name, tensor in first.items():
        require(bool(torch.isfinite(tensor).all()), 'Non-finite adapter tensor')
        require(torch.equal(tensor, resumed[name]), f'Resumed tensor differs at {name}')

    pairs = json.loads((work / 'paired_images/pairs.json').read_text())
    require(pairs['base_revision'] == result['model_revision'], 'Inference model pin differs')
    require(pairs['steps'] == 2 and pairs['resolution'] == 512, 'Inference budget differs')
    require([row['prompt_index'] for row in pairs['pairs']] == [0, 1], 'Wrong prompt coverage')
    require(digest(work / 'adapter/pytorch_lora_weights.safetensors') == pairs['lora_sha256'],
            'Generated images reference another adapter')
    images = {}
    for pair in pairs['pairs']:
        require(pair['seed'] == 0 and pair['image_index'] == 0, 'Pair seed/index differs')
        for field in ('base_image', 'lora_image'):
            name = pair[field]
            require(name == Path(name).name and name not in images, 'Repeated/invalid image path')
            path = work / 'paired_images' / name
            with Image.open(path) as image:
                require(image.format == 'PNG' and image.size == (512, 512), 'Unexpected image format')
                image.load()
                require(any(low < high for low, high in image.convert('RGB').getextrema()),
                        'Uniform image')
            images[name] = {'size': [512, 512], 'sha256': digest(path)}
    require(len(images) == result['generated_images'] == 4, 'Wrong image count')
    require(len({entry['sha256'] for entry in images.values()}) == 4, 'Byte-identical generated images')
    return {'status': 'verified', 'optimizer_checkpoints': optimizer_checks,
            'resumed_optimizer_byte_identical': optimizer_equal,
            'resumed_adapter_tensors_equal': True, 'adapter_tensor_count': len(first),
            'adapter_file_sha256': digest(first_path),
            'resumed_adapter_file_sha256': digest(resumed_path),
            'inference_adapter_sha256': pairs['lora_sha256'], 'images': images,
            'wall_seconds': wrapper['wall_seconds'],
            'scientifically_validated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--adapters', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.artifacts, args.adapters), indent=2))


if __name__ == '__main__':
    main()
