"""Build a private, bounded Kaggle kernel locally; this script never uploads or runs it."""
import argparse
import hashlib
import io
import inspect
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def stage_input(input_root, destination, archive_hash, manifest_hash):
    """Verify and stage either Kaggle's expanded ZIP or its original archive."""
    archives = list(input_root.rglob('identity_bundle.zip'))
    if archives:
        if len(archives) != 1:
            raise ValueError('Expected exactly one private archive')
        payload = archives[0].read_bytes()
        if hashlib.sha256(payload).hexdigest() != archive_hash:
            raise ValueError('Archive hash mismatch')
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()
            if len(set(names)) != len(names):
                raise ValueError('Duplicate archive paths')
            data = {name: archive.read(name) for name in names}
        mode = 'archive'
    else:
        manifests = [p for p in input_root.rglob('bundle_manifest.json')
                     if hashlib.sha256(p.read_bytes()).hexdigest() == manifest_hash]
        if len(manifests) != 1:
            raise ValueError('Expected one verified expanded bundle manifest')
        origin = manifests[0].parent
        records = json.loads(manifests[0].read_text())
        data = {'bundle_manifest.json': manifests[0].read_bytes()}
        for name in records:
            path = origin / name
            if path.is_symlink() or not path.resolve().is_relative_to(origin.resolve()):
                raise ValueError('Input path escapes bundle')
            data[name] = path.read_bytes()
        mode = 'expanded'
    if hashlib.sha256(data['bundle_manifest.json']).hexdigest() != manifest_hash:
        raise ValueError('Manifest hash mismatch')
    records = json.loads(data['bundle_manifest.json'])
    if set(data) != set(records) | {'bundle_manifest.json'}:
        raise ValueError('Bundle file coverage differs')
    for name, sha in records.items():
        if not (destination / name).resolve().is_relative_to(destination.resolve()):
            raise ValueError('Bundle path traversal')
        if hashlib.sha256(data[name]).hexdigest() != sha:
            raise ValueError('Bundle file hash mismatch')
    destination.mkdir(exist_ok=False)
    for name, content in data.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(content)
    return mode


BOOTSTRAP = '''import hashlib, io, json, os, signal, subprocess, sys, time, zipfile
from pathlib import Path
started = time.monotonic()
os.environ.update(CUDA_VISIBLE_DEVICES="0", DIFF08_SMOKE_APPROVED="yes",
                  TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                  HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
root = Path('/kaggle/working/identity_bundle')
stage_mode = stage_input(Path('/kaggle/input'), root, PAYLOAD_HASH, MANIFEST_HASH)
log = Path('/kaggle/working/identity_smoke.log')
result = {'status': 'starting', 'cash_budget_usd': 0, 'max_wall_seconds': 2700,
          'bundle_sha256': PAYLOAD_HASH, 'stage_mode': stage_mode}
with log.open('x') as handle:
    process = subprocess.Popen([sys.executable, str(root / 'scripts/kaggle_identity_worker.py')],
                               stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait(timeout=max(1, 2700 - (time.monotonic() - started)))
        result.update(status='completed' if code == 0 else 'failed', returncode=code)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        result.update(status='timeout', returncode=124)
result['wall_seconds'] = time.monotonic() - started
Path('/kaggle/working/identity_wrapper_result.json').write_text(json.dumps(result, indent=2))
# Return only this job's evidence, not its model cache, input photos or environment.
work = Path('/kaggle/working/diff08_smoke')
selected = [p for p in work.rglob('*') if p.is_file() and '.venv' not in p.parts]
if sum(p.stat().st_size for p in selected) <= 2 * 2**30:
    with zipfile.ZipFile('/kaggle/working/identity_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for p in selected:
            archive.write(p, p.relative_to(work))
print(json.dumps(result), flush=True)
if log.exists():
    print(log.read_text(errors='replace')[-12000:])
if result['returncode']:
    raise RuntimeError('Smoke did not complete; inspect preserved evidence')
'''


def build(image_root, request_dir, destination, slug):
    registry = json.loads((ROOT / 'configs/identity_subject_registry_v1.json').read_text())
    files = {}
    for name in ('train.py', 'infer.py', 'dataset_loader.py', 'sdxl_runtime.py',
                 'adapter_checkpoint.py', 'identity_smoke_preflight.py', 'kaggle_identity_worker.py',
                 'kaggle_runtime_overlay.py'):
        files[f'scripts/{name}'] = (ROOT / 'scripts' / name).read_bytes()
    for name in ('identity_subject_registry_v1.json', 'identity_kaggle_smoke_v1.json',
                 'identity_kaggle_smoke_plan_v1.json', 'kaggle_runtime_py313.json'):
        files[f'configs/{name}'] = (ROOT / 'configs' / name).read_bytes()
    files['requirements.txt'] = (ROOT.parent / 'gpu_jobs/requirements/diff08.txt').read_bytes()
    # Preserve the source project lock for comparison with the generated CUDA overlay lock.
    files['source_uv.lock'] = (ROOT / 'uv.lock').read_bytes()
    for name in ('base_prompts', 'lora_prompts'):
        files[f'inputs/{name}.txt'] = (request_dir / f'{name}.txt').read_bytes()
    subject = registry['subjects']['robot_toy']
    for entry in subject['images']:
        data = (image_root / entry['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('Source photo hash mismatch')
        files[f"data/{Path(entry['path']).name}"] = data
    files['ATTRIBUTION.json'] = json.dumps(subject, indent=2).encode()
    files['SOURCE_LICENSE.md'] = (image_root.parent / 'LICENSE.md').read_bytes()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files['bundle_manifest.json'] = json.dumps(manifest, indent=2).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    payload = stream.getvalue()
    destination.mkdir(parents=True, exist_ok=False)
    dataset_slug = slug + '-inputs'
    dataset = destination / 'dataset'
    dataset.mkdir()
    (dataset / 'identity_bundle.zip').write_bytes(payload)
    dataset_metadata = {'id': f'adebanjiadelowo/{dataset_slug}', 'title': dataset_slug,
                        'licenses': [{'name': 'other'}],
                        'description': 'Private execution inputs. Photo license and attribution are retained inside the bundle; no blanket relicensing.'}
    (dataset / 'dataset-metadata.json').write_text(json.dumps(dataset_metadata, indent=2))
    source = ('PAYLOAD_HASH = ' + repr(hashlib.sha256(payload).hexdigest()) + '\n'
              + 'MANIFEST_HASH = ' + repr(hashlib.sha256(files['bundle_manifest.json']).hexdigest()) + '\n'
              + inspect.getsource(stage_input) + '\n' + BOOTSTRAP)
    (destination / 'kernel.py').write_text(source)
    profile = json.loads(files['configs/kaggle_runtime_py313.json'])
    metadata = {'id': f'adebanjiadelowo/{slug}', 'title': slug,
                'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                'docker_image': profile['gpu_image'], 'docker_image_pinning_type': 'original',
                'dataset_sources': [dataset_metadata['id']], 'competition_sources': [], 'kernel_sources': []}
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    (destination / 'bundle_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'id': metadata['id'], 'private': True,
                      'bundle_bytes': len(payload), 'bundle_sha256': hashlib.sha256(payload).hexdigest()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--request-dir', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--slug', required=True)
    args = parser.parse_args()
    build(args.image_root, args.request_dir, args.destination, args.slug)
