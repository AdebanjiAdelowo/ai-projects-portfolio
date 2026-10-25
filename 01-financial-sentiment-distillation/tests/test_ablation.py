"""Paired experiment integrity; all fixtures are explicit synthetic predictions."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fin01_ablation', ROOT / 'scripts/run_ablation.py')
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


@pytest.fixture
def experiment(tmp_path):
    protocol = json.loads(ablation.DEFAULT_PROTOCOL.read_text())
    for seed in protocol['training_seeds']:
        for arm, alpha in protocol['arms'].items():
            out = tmp_path / f'seed{seed}_{arm}'
            out.mkdir()
            y = [0, 1, 2] * 4
            pred = list(y)
            if arm == 'ce':
                pred[seed % len(y)] = (pred[seed % len(y)] + 1) % 3
            metrics = ablation._metrics(y, pred)
            report = {'hyperparameters': {k: protocol[k] for k in ('epochs', 'batch_size', 'lr', 'temperature')},
                      'split_seed': 42, 'dropped_layers': [0, 1, 11], 'teacher_revision': protocol['teacher_revision'],
                      'teacher': protocol['teacher'], 'deterministic_algorithms': True,
                      'splits': {'train': {'n': 24, 'sha256': 'fixed'}},
                      'best_epoch_by_validation': {'epoch': 2, 'val_macro_f1': .9},
                      'models': {'distilled_student': {'test': metrics, 'external': metrics}}}
            report['hyperparameters'].update(seed=seed, alpha=alpha)
            (out / 'fin01_report.json').write_text(json.dumps(report))
            for name in ('test_predictions.csv', 'external_predictions.csv'):
                with (out / name).open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['id', 'text', 'label', 'teacher', 'distilled_student'])
                    for i, label in enumerate(y):
                        writer.writerow([str(i), 'fixture', label, label, pred[i]])
    return protocol, tmp_path


def test_paired_summary_and_text_free_predictions(experiment):
    protocol, out = experiment
    summary = ablation.summarize(protocol, out)
    primary = summary['summary']['external']['macro_f1']
    assert primary['mean_paired_delta'] > 0
    assert primary['n_seeds'] == 3 and primary['paired_seed_t_ci95'] is not None
    compact = json.loads((out / 'compact_predictions.json').read_text())
    assert len(compact) == 6
    assert all('text' not in row for arm in compact.values() for rows in arm.values() for row in rows)


@pytest.mark.parametrize('change', ['split', 'seed', 'alpha', 'metrics'])
def test_mismatched_protocol_or_metrics_rejected(experiment, change):
    protocol, out = experiment
    path = out / 'seed43_ce/fin01_report.json'
    report = json.loads(path.read_text())
    if change == 'split':
        report['splits']['train']['sha256'] = 'changed'
    elif change in ('seed', 'alpha'):
        report['hyperparameters'][change] = -1
    else:
        report['models']['distilled_student']['external']['macro_f1'] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        ablation.summarize(protocol, out)


def test_changed_examples_between_seeds_rejected(experiment):
    protocol, out = experiment
    for arm in ('kd', 'ce'):
        path = out / f'seed44_{arm}/external_predictions.csv'
        path.write_text(path.read_text().replace('0,fixture', 'different,fixture', 1))
    with pytest.raises(ValueError, match='identical examples'):
        ablation.summarize(protocol, out)


def test_independent_artifact_reanalysis(experiment):
    spec = importlib.util.spec_from_file_location('verify_fin01_ablation', ROOT / 'scripts/verify_ablation.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    protocol, out = experiment
    summary = ablation.summarize(protocol, out)
    compact = json.loads((out / 'compact_predictions.json').read_text())
    checked = verifier.verify(summary, compact)
    assert checked['status'] == 'verified' and checked['examples']['external'] == 12
    summary['summary']['external']['macro_f1']['mean_paired_delta'] += .01
    with pytest.raises(ValueError, match='Aggregate mismatch'):
        verifier.verify(summary, compact)


def test_kaggle_opaque_bundle_keeps_verifiable_archive(tmp_path):
    import hashlib
    import io
    import tarfile
    spec = importlib.util.spec_from_file_location('kaggle_fin01', ROOT.parent / 'gpu_jobs/kaggle_ablation.py')
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    archive = tmp_path / 'source.bundle'
    with tarfile.open(archive, 'w:gz') as handle:
        data = b'frozen source'
        info = tarfile.TarInfo('gpu_jobs/protocol.txt')
        info.size = len(data)
        handle.addfile(info, io.BytesIO(data))
    metadata = tmp_path / 'source-metadata.json'
    metadata.write_text(json.dumps({'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                                    'archive_name': 'source.bundle'}))
    bootstrap.extract_source(metadata, tmp_path / 'repo')
    assert (tmp_path / 'repo/gpu_jobs/protocol.txt').read_bytes() == data
    archive.write_bytes(archive.read_bytes() + b'corrupt')
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        bootstrap.extract_source(metadata, tmp_path / 'other')


def test_kaggle_manifest_hashes_checkpoint_weights_but_not_optimizer_state(tmp_path):
    import hashlib
    spec = importlib.util.spec_from_file_location('kaggle_fin01', ROOT.parent / 'gpu_jobs/kaggle_ablation.py')
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    meta, out = tmp_path / 'ablation_meta', tmp_path / 'ablation_results'
    files = {meta / 'protocol.json': b'{}', out / 'seed42_kd/fin01_report.json': b'{"a": 1}',
             out / 'seed42_kd/best_student/config.json': b'{"layers": 9}',
             out / 'seed42_kd/best_student/model.safetensors': b'kd weights',
             out / 'seed42_ce/best_student/model.safetensors': b'ce weights',
             out / 'seed42_kd/last_epoch.pt': b'optimizer state',
             out / 'seed42_kd/scratch/model.safetensors': b'not a selected checkpoint',
             out / 'seed42_kd/test_predictions.csv': b'id,text\n'}
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = bootstrap.artifact_manifest(tmp_path, meta, out)
    assert set(manifest) == {'ablation_meta/protocol.json', 'ablation_results/seed42_kd/fin01_report.json',
                             'ablation_results/seed42_kd/best_student/config.json',
                             'ablation_results/seed42_kd/best_student/model.safetensors',
                             'ablation_results/seed42_ce/best_student/model.safetensors'}
    for key, entry in manifest.items():
        data = files[tmp_path / key]
        assert entry == {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    assert bootstrap.artifact_manifest(tmp_path, meta, out) == manifest  # deterministic


def test_committed_ablation_can_be_reproduced_without_source_text():
    import gzip
    import hashlib
    import subprocess
    import sys
    results = ROOT / 'results/kd_vs_ce_2026-10-22'
    raw = gzip.decompress((results / 'compact_predictions.json.gz').read_bytes())
    manifest = json.loads((results / 'remote_artifact_manifest.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == manifest['ablation_results/compact_predictions.json']['sha256']
    assert all('text' not in row for arm in json.loads(raw).values() for rows in arm.values() for row in rows)
    run = subprocess.run([sys.executable, str(ROOT / 'scripts/verify_ablation.py'),
                          '--summary', str(results / 'ablation_summary.json'),
                          '--predictions', str(results / 'compact_predictions.json.gz')],
                         capture_output=True, text=True, check=True)
    report = json.loads(run.stdout)
    assert report['status'] == 'verified' and report['n_seeds'] == 3
    assert report['examples'] == {'test': 453, 'external': 2388}
