"""Synthetic input-mount checks, including Kaggle's automatic ZIP expansion."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest

spec = importlib.util.spec_from_file_location('bundle_builder',
    Path(__file__).resolve().parents[1] / 'scripts/build_kaggle_identity_bundle.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture
def bundle():
    data = b'verified synthetic input'
    manifest = json.dumps({'data/image.txt': hashlib.sha256(data).hexdigest()}).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        archive.writestr('data/image.txt', data)
        archive.writestr('bundle_manifest.json', manifest)
    raw = stream.getvalue()
    return raw, hashlib.sha256(raw).hexdigest(), hashlib.sha256(manifest).hexdigest()


@pytest.mark.parametrize('expanded', [False, True])
def test_archive_and_expanded_mount_produce_identical_verified_inputs(tmp_path, bundle, expanded):
    raw, sha, manifest_sha = bundle
    inputs = tmp_path / 'input'
    inputs.mkdir()
    if expanded:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(inputs)
    else:
        (inputs / 'identity_bundle.zip').write_bytes(raw)
    output = tmp_path / 'staged'
    mode = builder.stage_input(inputs, output, sha, manifest_sha)
    assert mode == ('expanded' if expanded else 'archive')
    assert (output / 'data/image.txt').read_bytes() == b'verified synthetic input'
    with pytest.raises(FileExistsError):
        builder.stage_input(inputs, output, sha, manifest_sha)


def test_changed_expanded_file_is_rejected_before_staging(tmp_path, bundle):
    raw, sha, manifest_sha = bundle
    inputs = tmp_path / 'input'
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        archive.extractall(inputs)
    (inputs / 'data/image.txt').write_text('changed')
    output = tmp_path / 'staged'
    with pytest.raises(ValueError, match='hash mismatch'):
        builder.stage_input(inputs, output, sha, manifest_sha)
    assert not output.exists()


def test_changed_archive_is_rejected(tmp_path, bundle):
    raw, sha, manifest_sha = bundle
    inputs = tmp_path / 'input'
    inputs.mkdir()
    (inputs / 'identity_bundle.zip').write_bytes(raw + b'changed')
    with pytest.raises(ValueError, match='Archive hash'):
        builder.stage_input(inputs, tmp_path / 'staged', sha, manifest_sha)
