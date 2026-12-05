"""Offline guards for the hosted CPU probe and hashed dependency overlay."""
import ast
import base64
import copy
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


overlay = load('kaggle_runtime_overlay')
builder = load('build_kaggle_runtime_probe')
PROFILE = json.loads((ROOT / 'configs/kaggle_runtime_v170.json').read_text())


def report(name='diffusers', url='https://files.pythonhosted.org/packages/diffusers.whl'):
    return {'install': [{'metadata': {'name': name, 'version': '0.41.0'},
                         'download_info': {'url': url, 'archive_info': {'hashes': {'sha256': 'a' * 64}}}}]}


def test_small_hashed_wheel_is_locked():
    item = report()
    url = item['install'][0]['download_info']['url']
    text, count = overlay.report_to_lock(item, {url: 123}, PROFILE)
    assert '--hash=sha256:' + 'a' * 64 in text and count == 123


@pytest.mark.parametrize('name', ['torch', 'torchvision', 'torchaudio', 'triton', 'nvidia-cublas-cu12'])
def test_platform_binaries_cannot_be_installed(name):
    with pytest.raises(ValueError, match='platform binaries'):
        overlay.report_to_lock(report(name), {}, PROFILE)


@pytest.mark.parametrize('url', ['http://files.pythonhosted.org/package.whl',
                                'https://files.pythonhosted.org.attacker.example/package.whl',
                                'https://files.pythonhosted.org/package.tar.gz'])
def test_non_pypi_wheels_refused(url):
    with pytest.raises(ValueError, match='official PyPI'):
        overlay.report_to_lock(report(url=url), {url: 1}, PROFILE)


@pytest.mark.parametrize('length', [0, -1, True, 500000000])
def test_missing_or_excessive_size_refused(length):
    item = report()
    with pytest.raises(ValueError, match='size'):
        overlay.report_to_lock(item, {item['install'][0]['download_info']['url']: length}, PROFILE)


def test_duplicate_packages_and_total_budget_refused():
    item = report()
    item['install'] *= 2
    url = item['install'][0]['download_info']['url']
    with pytest.raises(ValueError, match='duplicate'):
        overlay.report_to_lock(item, {url: 1}, PROFILE)
    profile = copy.deepcopy(PROFILE)
    profile['max_dependency_total_bytes'] = 1
    with pytest.raises(ValueError, match='total download'):
        overlay.report_to_lock(report(), {url: 2}, profile)


def test_wheel_without_hash_is_refused():
    item = report()
    item['install'][0]['download_info']['archive_info']['hashes'] = {}
    with pytest.raises(ValueError, match='SHA-256'):
        overlay.report_to_lock(item, {}, PROFILE)


@pytest.mark.parametrize('python,torch,vision', [((3, 13), '2.10.0+cpu', '0.25.0+cpu'),
                                              ((3, 12), '2.11.0+cu128', '0.25.0+cu128'),
                                              ((3, 12), '2.10.0+cpu', '0.26.0+cpu')])
def test_unexpected_runtime_refused(python, torch, vision):
    with pytest.raises(RuntimeError):
        overlay.validate_host(PROFILE, python, torch, vision)


def test_cpu_and_cuda_local_versions_are_preserved():
    for suffix in ('cpu', 'cu128'):
        overlay.validate_host(PROFILE, (3, 12), f'2.10.0+{suffix}', f'0.25.0+{suffix}')


def test_current_kaggle_cuda_build_passes_preflight():
    profile = json.loads((ROOT / 'configs/kaggle_runtime_py313.json').read_text())
    overlay.validate_cuda_runtime(profile, True, '13.0')
    with pytest.raises(RuntimeError, match='available=False'):
        overlay.validate_cuda_runtime(profile, False, '13.0')
    with pytest.raises(RuntimeError, match='build=11.8'):
        overlay.validate_cuda_runtime(profile, True, '11.8')


def test_probe_is_private_cpu_and_has_no_photo_payload(tmp_path):
    destination = tmp_path / 'probe'
    builder.build(destination, 'synthetic-probe')
    metadata = json.loads((destination / 'kernel-metadata.json').read_text())
    assert metadata['is_private'] and not metadata['enable_gpu'] and not metadata['enable_tpu']
    assert metadata['docker_image'] == PROFILE['cpu_image']
    assert metadata['dataset_sources'] == []
    tree = ast.parse((destination / 'kernel.py').read_text())
    payload = ast.literal_eval(next(node.value for node in tree.body if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'PAYLOAD'))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
        assert not any(name.lower().endswith(('.jpg', '.png', '.safetensors')) for name in archive.namelist())
        assert 'tests/test_train_smoke.py' not in archive.namelist()
    assert len((destination / 'kernel.py').read_bytes()) < 1000000
