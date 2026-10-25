"""Kaggle bootstrap for the owner-approved FIN-01 three-seed KD/CE comparison.

Mount a private source dataset containing source.bundle and source-metadata.json
(source commit + sha256). The exact code and experiment protocol are archived
before training starts. This script never installs or runs on the local Mac.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path('/kaggle/working')
META = WORK / 'ablation_meta'
OUT = WORK / 'ablation_results'
KERNEL_TIMEOUT_SECONDS = 1760  # first failed bootstrap consumed ~0.01 GPU-h


def run(command, **kwargs):
    print('+', command, flush=True)
    return subprocess.run(command, check=True, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def artifact_manifest(work=WORK, meta=META, out=OUT):
    """SHA-256 and size of JSON artifacts and selected checkpoint weights, keyed relative to work.

    best_student/*.safetensors are hashed so retrieved checkpoints can be checked byte for
    byte; optimizer state (last_epoch.pt) is not needed for inference and is left out.
    """
    paths = [*meta.glob('*.json'), *out.rglob('*.json'), *out.rglob('best_student/*.safetensors')]
    return {str(p.relative_to(work)): {'sha256': digest(p), 'bytes': p.stat().st_size}
            for p in sorted(set(paths)) if p.is_file()}


def extract_source(metadata_path, repo):
    source = json.loads(metadata_path.read_text())
    name = source.get('archive_name', 'source.bundle')
    if Path(name).name != name:
        raise ValueError('Source archive must be next to its metadata')
    archive = metadata_path.parent / name
    if digest(archive) != source['sha256']:
        raise RuntimeError('Source archive SHA-256 mismatch')
    repo.mkdir()
    with tarfile.open(archive, 'r:gz') as handle:
        handle.extractall(repo, filter='data')
    return source


def main():
    started = time.monotonic()
    META.mkdir(parents=True, exist_ok=True)
    import torch
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This approved job requires a Tesla T4')
    free, total = torch.cuda.mem_get_info(0)
    preflight = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 'gpu': torch.cuda.get_device_name(0), 'vram_free_gb': free / 1e9,
                 'vram_total_gb': total / 1e9, 'disk_free_gb': shutil.disk_usage(WORK).free / 1e9,
                 'torch': torch.__version__, 'python': sys.version}
    (META / 'preflight.json').write_text(json.dumps(preflight, indent=2))
    if free < 12e9 or preflight['disk_free_gb'] < 12:
        raise RuntimeError('Insufficient free disk or VRAM')
    sources = list(Path('/kaggle/input').rglob('source-metadata.json'))
    if len(sources) != 1:
        raise RuntimeError('Expected exactly one private source archive')
    # Kaggle automatically expands files named .tar.gz during dataset ingestion.
    # Keep the tar.gz payload under an opaque suffix so its exact bytes can be
    # hashed before extraction (tarfile detects the compression from the bytes).
    repo = WORK / 'repo'
    source = extract_source(sources[0], repo)
    shutil.copy2(sources[0], META / 'source-metadata.json')
    protocol = repo / 'gpu_jobs/experiments/fin01_kd_vs_ce_v1.json'
    shutil.copy2(protocol, META / 'protocol.json')
    project = repo / '01-financial-sentiment-distillation'
    run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(repo / 'gpu_jobs/requirements/fin01.txt')],
        timeout=120)
    with (META / 'pip_freeze.txt').open('w') as handle:
        run([sys.executable, '-m', 'pip', 'freeze'], stdout=handle, timeout=30)
    data = WORK / 'data'
    run(['bash', str(repo / 'gpu_jobs/fetch_data.sh'), 'FIN-01', str(data)], timeout=90)
    # Total launch budget remains bounded even if package installation/downloads are slow.
    remaining = min(1560, KERNEL_TIMEOUT_SECONDS - 60 - (time.monotonic() - started))
    env = {**os.environ, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TOKENIZERS_PARALLELISM': 'false',
           'CUDA_VISIBLE_DEVICES': '0'}
    monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,memory.used,utilization.gpu',
                                '--format=csv,noheader,nounits', '-l', '5'],
                               stdout=(META / 'gpu_monitor.csv').open('w'))
    code = None
    try:
        with (META / 'experiment.log').open('w') as handle:
            process = subprocess.Popen([sys.executable, str(project / 'scripts/run_ablation.py'),
                '--run', '--protocol', str(protocol), '--output-dir', str(OUT),
                '--phrasebank-zip', str(data / 'FinancialPhraseBank-v1.0.zip'),
                '--external-csv', str(data / 'sent_valid.csv')],
                env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
                code = 124
    finally:
        monitor.terminate()
        summary = {'exit_code': code, 'elapsed_seconds': time.monotonic() - started,
                   'source': source, 'budget_seconds': KERNEL_TIMEOUT_SECONDS,
                   'status': 'complete' if code == 0 else 'failed_or_incomplete'}
        (META / 'execution.json').write_text(json.dumps(summary, indent=2))
        (META / 'artifact_manifest.json').write_text(json.dumps(artifact_manifest(), indent=2))
        print(json.dumps(summary, indent=2), flush=True)
        print((META / 'experiment.log').read_text()[-5000:], flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
