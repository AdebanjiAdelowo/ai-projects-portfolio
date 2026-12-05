"""Resolve a small pinned overlay without replacing platform PyTorch/CUDA binaries."""
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request
from urllib.parse import urlparse
import venv


def run(argv, **kwargs):
    subprocess.run([str(a) for a in argv], check=True, **kwargs)


def validate_host(profile, python_version, torch_version, torchvision_version):
    if tuple(python_version[:2]) != tuple(profile['python_minor']):
        raise RuntimeError(f'Expected Python {profile["python_minor"]}, got {list(python_version[:2])}')
    if torch_version.split('+')[0] != profile['torch_version']:
        raise RuntimeError(f'Expected torch {profile["torch_version"]}, got {torch_version}; refuse replacement')
    if torchvision_version.split('+')[0] != profile['torchvision_version']:
        raise RuntimeError(f'Expected torchvision {profile["torchvision_version"]}, got {torchvision_version}; refuse replacement')


def validate_cuda_runtime(profile, available, version):
    if not available or version not in profile['cuda_versions']:
        raise RuntimeError(
            f'Expected working CUDA in {profile["cuda_versions"]}; '
            f'got available={available}, build={version}'
        )


def report_to_lock(report, lengths, profile):
    """Only hashed PyPI wheels may enter the overlay. Platform binaries are external."""
    lines = ['# Generated from pip --dry-run --report; platform inventory stored separately.']
    seen = set()
    total = 0
    for entry in report.get('install', []):
        name = re.sub(r'[-_.]+', '-', entry['metadata']['name']).lower()
        if name in seen or name in ('torch', 'torchvision', 'torchaudio', 'triton') or name.startswith('nvidia-'):
            raise ValueError('Overlay must not install duplicate packages or replace CUDA/platform binaries')
        seen.add(name)
        info = entry['download_info']
        url = info['url']
        # Exact origin and path checks, not a string prefix accepting another host.
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.hostname != 'files.pythonhosted.org' or not parsed.path.endswith('.whl'):
            raise ValueError('Only official PyPI binary wheels are allowed')
        sha = info['archive_info'].get('hashes', {}).get('sha256', '')
        if not re.fullmatch('[0-9a-f]{64}', sha):
            raise ValueError('Missing wheel SHA-256')
        length = lengths[url]
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0 or length > profile['max_dependency_wheel_bytes']:
            raise ValueError('Wheel size is missing or exceeds the dependency budget')
        total += length
        lines.append(f'{name} @ {url} --hash=sha256:{sha}')
    if total > profile['max_dependency_total_bytes']:
        raise ValueError('Dependency overlay exceeds the total download budget')
    return '\n'.join(lines) + '\n', total


def prepare_overlay(root, work, profile):
    torch_version = importlib.metadata.version('torch')
    torchvision_version = importlib.metadata.version('torchvision')
    work.mkdir(parents=True, exist_ok=False)
    host = {'python': sys.version, 'torch': torch_version, 'torchvision': torchvision_version,
            'requested_profile': profile,
            'image_git_commit': Path('/etc/git_commit').read_text().strip() if Path('/etc/git_commit').is_file() else None}
    (work / 'host_observed.json').write_text(json.dumps(host, indent=2))
    validate_host(profile, sys.version_info, torch_version, torchvision_version)
    inventory = {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    (work / 'platform_inventory.json').write_text(json.dumps(inventory, indent=2, sort_keys=True))
    constraints = work / 'platform_constraints.txt'
    constraints.write_text(f'torch=={torch_version}\ntorchvision=={torchvision_version}\n')
    # Kaggle exposes pip through its system packages but lacks working ensurepip.
    env_dir = Path(tempfile.mkdtemp(prefix='diff08-overlay-')) / '.venv'
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(env_dir)
    python = env_dir / 'bin/python'
    # pip's resolver sees already installed +cpu/+cu128 distributions. Resolving
    # those local versions against PyPI alone with uv compile would not find them.
    report_file = work / 'dependency_plan.json'
    run([python, '-m', 'pip', '--isolated', 'install', '--dry-run', '--only-binary=:all:',
         '--disable-pip-version-check', '--report', report_file, '--constraint', constraints,
         '--requirement', root / 'requirements.txt', f"uv=={profile['uv_version']}",
         *profile.get('overlay_requirements', [])])
    report = json.loads(report_file.read_text())
    lengths = {}
    for entry in report.get('install', []):
        url = entry['download_info']['url']
        # Validate origin and wheel hashes before making a HEAD request.
        report_to_lock({'install': [entry]}, {url: 1}, profile)
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
            lengths[url] = int(response.headers.get('Content-Length', '0'))
    lock_text, total = report_to_lock(report, lengths, profile)
    lock = work / 'host_overlay.lock'
    lock.write_text(lock_text)
    (work / 'dependency_sizes.json').write_text(json.dumps({'bytes': total, 'wheels': lengths}, indent=2))
    # Bootstrap only the already validated, hashed uv wheel in this private env.
    uv_entries = [entry for entry in report.get('install', []) if entry['metadata']['name'].lower() == 'uv']
    if uv_entries:
        uv_lock = work / 'uv_bootstrap.lock'
        uv_lock.write_text(report_to_lock({'install': uv_entries}, lengths, profile)[0])
        run([python, '-m', 'pip', '--isolated', 'install', '--no-deps', '--require-hashes', '-r', uv_lock])
    run([python, '-m', 'uv', 'pip', 'install', '--python', python, '--no-deps', '--require-hashes', '-r', lock])
    run([python, '-c', 'import importlib.metadata as m; '
         f'assert m.version("torch") == {torch_version!r}; '
         f'assert m.version("torchvision") == {torchvision_version!r}; '
         f'assert m.version("uv") == {profile["uv_version"]!r}'])
    with (work / 'pip_freeze.txt').open('w') as handle:
        run([python, '-m', 'pip', 'freeze'], stdout=handle)
    return python
