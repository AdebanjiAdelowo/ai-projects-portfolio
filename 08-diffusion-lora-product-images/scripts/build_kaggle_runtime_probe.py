"""Build a small, private CPU compatibility kernel; never submit it automatically."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

WRAPPER = '''import base64, hashlib, io, json, os, signal, subprocess, sys, time, zipfile
from pathlib import Path
started = time.monotonic()
os.environ.update(CUDA_VISIBLE_DEVICES='', DIFF08_CPU_PROBE='yes',
                  ACCELERATE_USE_CPU='true', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                  TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
payload = base64.b64decode(PAYLOAD)
assert hashlib.sha256(payload).hexdigest() == PAYLOAD_HASH
root = Path('/kaggle/working/runtime_source')
root.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        assert (root / name).resolve().is_relative_to(root.resolve())
    archive.extractall(root)
result = {'status': 'starting', 'payload_sha256': PAYLOAD_HASH, 'gpu_enabled': False,
          'max_wall_seconds': 600, 'cash_budget_usd': 0}
with Path('/kaggle/working/runtime_probe.log').open('x') as log:
    process = subprocess.Popen([sys.executable, str(root / 'scripts/kaggle_runtime_probe.py')],
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        code = process.wait(timeout=max(1, 600 - (time.monotonic() - started)))
        result.update(status='completed' if code == 0 else 'failed', returncode=code)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        result.update(status='timeout', returncode=124)
result['wall_seconds'] = time.monotonic() - started
Path('/kaggle/working/runtime_wrapper_result.json').write_text(json.dumps(result, indent=2))
work = Path('/kaggle/working/runtime_probe')
files = [p for p in work.rglob('*') if p.is_file() and '.venv' not in p.parts]
assert sum(p.stat().st_size for p in files) < 20 * 2**20
with zipfile.ZipFile('/kaggle/working/runtime_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
    for p in files:
        archive.write(p, p.relative_to(work))
print(json.dumps(result))
print(Path('/kaggle/working/runtime_probe.log').read_text(errors='replace')[-14000:])
if result['returncode']:
    raise RuntimeError('CPU compatibility check failed; inspect preserved evidence')
'''


def build(destination, slug, profile_name='kaggle_runtime_v170.json'):
    if profile_name not in ('kaggle_runtime_v170.json', 'kaggle_runtime_py313.json'):
        raise ValueError('Unknown runtime profile')
    profile = json.loads((ROOT / 'configs' / profile_name).read_text())
    files = {f'scripts/{p.name}': p.read_bytes() for p in (ROOT / 'scripts').glob('*.py')}
    for name in (profile_name,):
        files[f'configs/{name}'] = (ROOT / 'configs' / name).read_bytes()
    files['tests/test_adapter_checkpoint_torch.py'] = (ROOT / 'tests/test_adapter_checkpoint_torch.py').read_bytes()
    files['requirements.txt'] = (ROOT.parent / 'gpu_jobs/requirements/diff08.txt').read_bytes() + b'\npytest==8.4.2\n'
    files['source_pyproject.toml'] = (ROOT / 'pyproject.toml').read_bytes()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    data = stream.getvalue()
    source = ('import os\nos.environ["DIFF08_RUNTIME_PROFILE"] = ' + repr(profile_name) + '\n'
              + 'PAYLOAD = ' + repr(base64.b64encode(data).decode()) + '\n'
              + 'PAYLOAD_HASH = ' + repr(hashlib.sha256(data).hexdigest()) + '\n' + WRAPPER)
    if len(source.encode()) >= 1000000:
        raise ValueError('Kernel exceeds source limit')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'kernel.py').write_text(source)
    metadata = {'id': f'adebanjiadelowo/{slug}', 'title': slug, 'code_file': 'kernel.py',
                'language': 'python', 'kernel_type': 'script', 'is_private': True,
                'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
                'docker_image': profile['cpu_image'], 'docker_image_pinning_type': 'original',
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    (destination / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({'kernel': metadata['id'], 'source_bytes': len(source.encode()),
                      'payload_sha256': hashlib.sha256(data).hexdigest(), 'gpu': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--profile', choices=('kaggle_runtime_v170.json', 'kaggle_runtime_py313.json'), default='kaggle_runtime_v170.json')
    args = parser.parse_args()
    build(args.destination, args.slug, args.profile)
