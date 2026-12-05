"""Independently reproduce KD/CE scores and paired-seed intervals from text-free artifacts.

python scripts/verify_ablation.py --summary path/ablation_summary.json \
    --predictions path/compact_predictions.json
"""
import argparse
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_holdout_eval import _metrics  # noqa: E402


def verify(summary, compact):
    from scipy.stats import t
    seeds = summary['protocol']['training_seeds']
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Need at least two distinct paired seeds')
    if set(compact) != {f'seed{seed}_{arm}' for seed in seeds for arm in ('kd', 'ce')}:
        raise ValueError('Missing or unexpected seed/arm predictions')
    saved = {row['seed']: row for row in summary['per_seed']}
    if len(saved) != len(seeds) or set(saved) != set(seeds):
        raise ValueError('Per-seed report mismatch')
    metrics, canonical = {}, {}
    for seed in seeds:
        metrics[seed] = {}
        for arm in ('kd', 'ce'):
            metrics[seed][arm] = {}
            for split in ('test', 'external'):
                rows = compact[f'seed{seed}_{arm}'][split]
                ids = [r['id'] for r in rows]
                if not rows or len(ids) != len(set(ids)):
                    raise ValueError('Empty or duplicated evaluation rows')
                signature = [(r['id'], r['label'], r['teacher']) for r in rows]
                if canonical.setdefault(split, signature) != signature:
                    raise ValueError('Evaluation examples or teacher changed between runs')
                m = _metrics([r['label'] for r in rows], [r['prediction'] for r in rows])
                metrics[seed][arm][split] = m
                for key in ('accuracy', 'macro_f1'):
                    if not math.isclose(m[key], saved[seed]['arms'][arm][split][key], abs_tol=1e-12):
                        raise ValueError(f'Score mismatch: {seed}/{arm}/{split}/{key}')
    checked = {}
    for split in ('test', 'external'):
        checked[split] = {}
        for key in ('accuracy', 'macro_f1'):
            deltas = [metrics[s]['kd'][split][key] - metrics[s]['ce'][split][key] for s in seeds]
            mean, sd = statistics.mean(deltas), statistics.stdev(deltas)
            margin = float(t.ppf(.975, len(seeds) - 1)) * sd / math.sqrt(len(seeds))
            expected = {'kd_mean': statistics.mean(metrics[s]['kd'][split][key] for s in seeds),
                        'ce_mean': statistics.mean(metrics[s]['ce'][split][key] for s in seeds),
                        'mean_paired_delta': mean, 'paired_delta_sample_sd': sd}
            actual = summary['summary'][split][key]
            if actual['n_seeds'] != len(seeds):
                raise ValueError('Seed count mismatch')
            for field, value in expected.items():
                if not math.isclose(actual[field], value, abs_tol=1e-12):
                    raise ValueError(f'Aggregate mismatch: {split}/{key}/{field}')
            ci = [mean - margin, mean + margin]
            if any(not math.isclose(a, b, abs_tol=1e-12)
                   for a, b in zip(ci, actual['paired_seed_t_ci95'])):
                raise ValueError('Confidence interval mismatch')
            checked[split][key] = {**expected, 'paired_seed_t_ci95': ci}
    return {'status': 'verified', 'n_seeds': len(seeds),
            'examples': {k: len(v) for k, v in canonical.items()}, 'recalculated': checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    opener = gzip.open if args.predictions.suffix == '.gz' else open
    with opener(args.predictions, 'rt', encoding='utf-8') as handle:
        predictions = json.load(handle)
    print(json.dumps(verify(json.loads(args.summary.read_text()), predictions), indent=2))


if __name__ == '__main__':
    main()
