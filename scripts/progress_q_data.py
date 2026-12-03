"""Native-pair progress data; keep held-out source groups isolated."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def prepare(cfg):
    root = Path(cfg['root'])
    catalog = root / 'data/catalog_20260927/H2R/episodes.jsonl'
    legacy = root / 'data/progress_q_h2r/legacy_splits.json'
    old = {r['source']: r['split'] for r in json.loads(legacy.read_text())['episodes']}
    rows = [json.loads(x) for x in catalog.read_text().splitlines()]
    groups = collections.defaultdict(set)
    for r in rows:
        groups[r['split_group']].add(old.get(r['source_relative'], 'unassigned'))
    priority = ['quarantine', 'test', 'validation', 'train']
    group_split = {g: next((s for s in priority if s in values), 'quarantine') for g, values in groups.items()}
    records, excluded = [], []
    for r in rows:
        if r['source_relative'] != r['canonical_source']:
            continue
        split = group_split[r['split_group']]
        bad = [f for f in r['flags'] if f != 'coarse_second_timestamps']
        timing = r.get('timing', {})
        if r['status'] != 'indexed' or bad or not timing.get('seconds_verified'):
            excluded.append({'source': r['source_relative'], 'reason': bad or ['invalid_clock'], 'split': split})
            continue
        n = r['cameras']['robot']['frames']
        span = timing['raw_first_to_last_seconds']
        if n < 8 or span < 2:
            excluded.append({'source': r['source_relative'], 'reason': ['too_short'], 'split': split})
            continue
        records.append({
            'episode_id': r['episode_id'], 'path': r['path'], 'source': r['source_relative'],
            'source_sha256': r['source_sha256'], 'split_group': r['split_group'], 'split': split,
            'task': r['task'], 'frames': n, 'source_span_seconds': span,
            'estimated_source_fps': (n - 1) / span,
            'time_precision': 'source integer seconds; subframe time unavailable',
            'cache_name': r['source_sha256'] + '.pt',
        })
    summary = dict(collections.Counter(r['split'] for r in records))
    contract = {
        'schema': cfg['schema'], 'catalog_sha256': sha(catalog), 'legacy_splits_sha256': sha(legacy),
        'records': records, 'excluded': excluded, 'counts': summary,
        'split_policy': 'Keep exact duplicates and normalized source groups together; preserve legacy heldouts with quarantine > test > validation > train priority.',
        'group_conflicts': {g: sorted(values) for g, values in groups.items() if len(values) > 1},
        'labels': 'Native same-source human/robot frame correspondence; never elapsed robot time.',
        'pixels': 'Original H2R arrays are BGR; reverse channels to RGB following existing H2R loader.',
        'test_features_generated': False,
    }
    atomic_json(cfg['manifest'], contract)
    print(json.dumps({'counts': summary, 'excluded_unique_sources': len(excluded),
                      'split_conflict_groups': len(contract['group_conflicts'])}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    prepare(json.loads(Path(args.config).read_text()))
