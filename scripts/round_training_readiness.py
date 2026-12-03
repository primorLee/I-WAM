"""CPU-only complete-cohort gate for the November training round.

Missing files remain pending. They never remove an episode, choose validation
examples, or change the number of optimizer updates allocated to an episode.
"""
from collections import Counter
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

from qc_ready_training_pool import CacheInventory, read, write
from round20261105_holdouts import filter_holdouts, manifest_sha256

POLICY = 'round20261105_full_cohort_v1'
POOL_POLICY = dict(mode='full_cohort', block_on_missing_GPU_cache=False, allow_refresh=False)


def verified_stat(path):
    s = Path(path).stat()
    return dict(device=s.st_dev, inode=s.st_ino, size=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


class InputProofs:
    def __init__(self, cfg):
        self.path = Path(cfg.get('input_verification_cache', Path(cfg['full_data_cache'])/'input_integrity_v1.jsonl'))
        self.entries = {}
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                try:
                    row = json.loads(line)
                    self.entries[row['path']] = row
                except (ValueError, KeyError):
                    pass  # An interrupted final append never constitutes a proof.
        self.hits = self.hashed = self.imported = 0

    def ingest(self, receipt):
        for name, row in read(receipt).get('verified_files', {}).items():
            if isinstance(row, dict):
                self.entries[str(Path(name).resolve())] = dict(row, path=str(Path(name).resolve()))

    def verify(self, path, expected=None):
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError('missing_file:'+str(path))
        before = verified_stat(path)
        name = str(path)
        proof = self.entries.get(name, {})
        # This filesystem timestamps writes at about millisecond granularity.
        # A same-size rewrite within that tick can preserve all stat fields.
        # Fresh publications therefore need a byte hash; settled immutable
        # files can reuse a stat-bound ingestion proof without rereading TBs.
        settled = time.time_ns()-max(before['mtime_ns'],before['ctime_ns']) > 2_000_000_000
        valid = (settled and proof.get('verified_stat') == before and isinstance(proof.get('sha256'), str)
                 and len(proof['sha256']) == 64 and (expected is None or proof['sha256'] == expected))
        if valid:
            actual = proof['sha256'];self.hits += 1
        else:
            actual = sha_file(path);self.hashed += 1
            if verified_stat(path) != before:
                raise ValueError('file_changed_during_verification:'+name)
            if expected is not None and actual != expected:
                raise ValueError('sha256_mismatch:'+name)
            proof = dict(path=name, sha256=actual, verified_stat=before)
            self.entries[name] = proof
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(proof, sort_keys=True)+'\n')
        return dict(path=name, sha256=actual, bytes=before['size'])


def expected_cohorts(cfg, stage):
    if stage not in ('A', 'B', 'C'):
        raise ValueError('Unknown full-cohort training stage')
    if not cfg.get('all_candidate_episodes'):
        raise ValueError('Full-cohort mode requires source-based eligibility, never ready-only manifest construction')
    result = {};sources = {};audits = {}
    for domain, path in [('H2R', cfg['dataset'])] + ([('RH20T', cfg['rh20t_training_manifest'])] if stage == 'A' else []):
        manifest = read(path)
        if not isinstance(manifest.get('records'), list):
            raise ValueError('missing_source_manifest:'+str(path))
        sources[domain] = sha_file(path)
        rows, audits[domain] = filter_holdouts(manifest['records'], stage=stage, source=domain)
        if domain == 'H2R':
            rows = [r for r in rows if (r['source_span_seconds'] >= 4 or cfg.get('confirmed_input_policy')) and r['split'] in ('train', 'validation')]
        else:
            rows = [r for r in rows if (cfg.get('confirmed_input_policy') or (r['robot']['timing']['source_span_seconds'] >= 4
                    and r['human']['timing']['source_span_seconds'] >= 1)) and r['split'] in ('train', 'validation')]
            teacher = read(cfg['rh20t_teacher'])
            source = read(Path(teacher['source_run'])/'manifest.json')
            raw, _ = filter_holdouts(source.get('records', []), stage=stage, source=domain)
            expected = {r['pair_id']:r['split'] for r in raw if (cfg.get('confirmed_input_policy') or (r['robot']['timing']['source_span_seconds'] >= 4
                        and r['human']['timing']['source_span_seconds'] >= 1)) and r['split'] in ('train', 'validation')}
            if not expected or expected != {r['pair_id']:r['split'] for r in rows}:
                raise ValueError('RH20T training manifest does not contain the complete eligible source cohort')
        identifier = 'episode_id' if domain == 'H2R' else 'pair_id'
        if len({r[identifier] for r in rows}) != len(rows):
            raise ValueError('Duplicate episode IDs in '+domain+' source manifest')
        groups = {split: sorted([r for r in rows if r['split'] == split], key=lambda r:r[identifier])
                  for split in ('train', 'validation')}
        if not all(groups.values()):
            raise ValueError('Full-cohort training requires nonempty training and validation splits: '+domain)
        group_field = 'split_group' if domain == 'H2R' else 'dedup_group'
        if all(group_field in row for row in rows):
            if {r[group_field] for r in groups['train']} & {r[group_field] for r in groups['validation']}:
                raise ValueError('Source recording groups cross the training/validation split: '+domain)
        result[domain] = groups
    return result, sources, audits


def fixed_validation_rows(cfg, domain, rows, stage='A'):
    identifier = 'episode_id' if domain == 'H2R' else 'pair_id'
    retained, _ = filter_holdouts(rows, stage=stage, source=domain)
    retained = [r for r in retained if r['split'] == 'validation']
    if domain == 'H2R':
        retained = [r for r in retained if r['source_span_seconds'] >= 4 or cfg.get('confirmed_input_policy')]
    else:
        retained = [r for r in retained if (cfg.get('confirmed_input_policy') or (r['robot']['timing']['source_span_seconds'] >= 4
                    and r['human']['timing']['source_span_seconds'] >= 1))]
    ordered = sorted(retained, key=lambda r:r[identifier])
    return ordered[:cfg['validation_episodes']] if stage == 'A' else ordered


def _h2r_inputs(cfg, row, item, proofs, stage):
    episode = row['episode_id'];base = Path(cfg['annotation_root']);overlay = Path(cfg['h2r_annotation_overlay'])
    rel = Path('data/h2r_q_independent_labels_v4')/episode/'labels.json'
    if stage in ('B', 'C') or (overlay/rel).is_file():
        base = overlay  # This is also the path used by JointObservations.
    label_path = base/rel;labels = read(label_path)
    feature = Path(cfg['teacher_feature_cache'])/row['cache_name'];meta = read(feature.with_suffix('.json'))
    files = [proofs.verify(label_path), proofs.verify(feature, meta['sha256']), proofs.verify(feature.with_suffix('.json'))]
    if meta.get('source_label_sha256') != files[0]['sha256'] or meta.get('source_sha256') != row['source_sha256']:
        raise ValueError('feature_source_or_label_provenance_mismatch:'+episode)
    if all(row.get(side+'_rgb') for side in ('human', 'robot')):
        for side in ('human', 'robot'):
            rgb = row[side+'_rgb']
            if int(rgb['frames']) != int(row['frames']):
                raise ValueError('RGB_source_frame_count_mismatch:'+episode)
            files.append(proofs.verify(rgb['path'], rgb['sha256']))
    else:
        if Path(row['path']).suffix not in ('.h5', '.hdf5'):
            raise ValueError('missing_native_RGB_source:'+episode)
        files.append(proofs.verify(row['path'], row['source_sha256']))
    for side in ('human', 'robot'):
        folder = base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/episode/side
        archive = read(folder/'archive_receipt.json');source = read(folder/'source.json')
        if archive.get('sha256') != labels['geometry_hashes'][side] or int(source.get('frames', -1)) != int(row['frames']):
            raise ValueError('tracked_mask_source_mismatch:'+episode+'/'+side)
        files.append(proofs.verify(folder/'masks.zip', archive['sha256']))
        try:
            with zipfile.ZipFile(folder/'masks.zip') as stream:
                frames={int(Path(name).stem) for name in stream.namelist()
                        if name.endswith('.npz') and Path(name).stem.isdigit()}
        except zipfile.BadZipFile as error:
            raise ValueError('invalid_tracked_mask_archive:'+str(folder/'masks.zip')) from error
        if len(frames)<9 or min(frames)<0 or max(frames)>=row['frames']:
            raise ValueError('insufficient_nine_frame_local_RGB_tracking:'+episode+'/'+side)
        files += [proofs.verify(folder/name) for name in ('archive_receipt.json', 'source.json', 'seeds_selected.json')]
    if stage in ('B', 'C'):
        grip_path = base/'data/h2r_gripper_state_v1/episodes'/(episode+'.json')
        files.append(proofs.verify(grip_path, labels['gripper_state_source']['sha256']))
        grip = read(grip_path);progress = labels['progress_source']
        if (grip.get('frame_count') != row['frames'] or grip.get('episode') != episode or grip.get('source') != row['source']
                or grip.get('convention') != {'0':'closed', '1':'open'} or grip.get('source_field') != '/gripper_state'
                or grip.get('schema') != 'h2r_gripper_state_v1' or grip.get('label_scope') != 'robot_actual_observation'
                or grip.get('physical_contact') is not False or grip.get('source_frame_indices') != list(range(row['frames']))):
            raise ValueError('native_gripper_provenance_mismatch:'+episode)
        if (progress.get('frame_count') != row['frames'] or progress.get('pairing') != 'same original frame in native H&R episode'
                or not labels.get('progress', {}).get('candidate', {}).get('matches')):
            raise ValueError('native_progress_provenance_mismatch:'+episode)
    return dict(item, input_files=files)


def _rh20t_inputs(cfg, row, item, proofs):
    folder = Path(item['feature_folder']);files = [proofs.verify(folder/'features.pt', item['teacher_feature_sha256']),
        proofs.verify(folder/'receipt.json'), proofs.verify(item['labels'], item['labels_sha256'])]
    for side in ('human', 'robot'):
        for field in ('video', 'timestamps'):
            source = row[side][field];files.append(proofs.verify(source['path'], source['sha256']))
        path = folder/'intermediate_v2'/(side+'_regions.pt');receipt = read(path.with_suffix('.pt.json'))
        files += [proofs.verify(path, receipt['sha256']), proofs.verify(path.with_suffix('.pt.json')),
                  proofs.verify(folder/(side+'_regions.json'))]
        records=read(folder/(side+'_regions.json')).get('records',[])
        if not cfg.get('confirmed_input_policy') and sum(bool(r.get('accepted')) for r in records)<9:
            raise ValueError('insufficient_nine_frame_local_RGB_tracking:'+row['pair_id']+'/'+side)
    if cfg.get('confirmed_input_policy') and any(not read(folder/(s+'_regions.json')).get('records') for s in ('human','robot')):
        raise ValueError('missing_local_actor_state_records:'+row['pair_id'])
    return dict(item, input_files=files)


def enforce_full_readiness(cfg, stage, run):
    """Return a real locked receipt, or write a pending receipt and fail on CPU."""
    if not cfg.get('round20261105_full_cohort'):
        return None
    run = Path(run);run.mkdir(parents=True, exist_ok=True)
    with (run/'full_cohort_gate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = dict(schema=POLICY, stage=stage, passed=False, GPU_used=False, optimizer_updates=0)
        try:
            cohorts, sources, audits = expected_cohorts(cfg, stage)
            inventory = CacheInventory(cfg, include_rh20t=stage == 'A');proofs = InputProofs(cfg)
            if stage == 'A':
                teacher = read(cfg['rh20t_teacher'])
                if not teacher.get('frozen') or teacher.get('optimizer_updates_allowed') is not False:
                    raise ValueError('RH20T alignment teacher must be frozen')
                teacher_files = [proofs.verify(teacher['checkpoint'], teacher['sha256']), proofs.verify(cfg['rh20t_teacher'])]
            else:
                teacher_files = []
            training = [];validation = [];pending = []
            train_ids = {};validation_ids = {}
            receipts = Path(cfg.get('preprocessing_receipts', Path(cfg['project_root'])/'receipts/streaming_preprocess'))
            for domain, splits in cohorts.items():
                identifier = 'episode_id' if domain == 'H2R' else 'pair_id'
                train_ids[domain] = [r[identifier] for r in splits['train']]
                fixed = fixed_validation_rows(cfg, domain, splits['validation'], stage)
                validation_ids[domain] = [r[identifier] for r in fixed]
                for split, rows in [('train', splits['train']), ('validation', fixed)]:
                    for row in rows:
                        episode = row[identifier]
                        proofs.ingest(receipts/episode/'COMPLETE.json')
                        try:
                            item, reason = inventory.h2r(row) if domain == 'H2R' else inventory.rh20t(row)
                            if item is None:
                                raise ValueError(reason)
                            actual = (_h2r_inputs(cfg, row, item, proofs, stage) if domain == 'H2R'
                                      else _rh20t_inputs(cfg, row, item, proofs))
                            (training if split == 'train' else validation).append(actual)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            pending.append(dict(dataset=domain, episode=episode, split=split, reason=str(error)))
            report.update(source_manifests=sources, expected_train_ids=train_ids, validation_ids=validation_ids,
                expected_train_counts={k:len(v) for k,v in train_ids.items()}, expected_validation_counts={k:len(v) for k,v in validation_ids.items()},
                ready_train=len(training), ready_validation=len(validation), pending=pending, holdout_exclusion=audits,
                reason_counts=dict(Counter(row['reason'].split(':')[0] for row in pending)),
                files_hashed=proofs.hashed, verified_stat_cache_hits=proofs.hits)
            if pending:
                raise ValueError(f'{len(pending)} required episode inputs remain pending; the full cohort is unchanged')
            if stage == 'A' and len(training) < cfg['effective_batch']:
                raise ValueError('The full training cohort is smaller than the required global batch')
            body = dict(schema='qc_ready_input_pool_v1', cohort_policy=POLICY, source_manifests=sources,
                records=training, counts={k:len(v) for k,v in train_ids.items()}, total=len(training),
                all_rows_are_train=True, validation_records=validation, validation_ids=validation_ids,
                teacher_inputs=teacher_files, holdouts_preserved=True)
            pool_sha = manifest_sha256([body])
            locked = read(run/'full_cohort_lock.json')
            if locked and (locked['pool_sha256'] != pool_sha or locked['source_manifests'] != sources):
                raise ValueError('Locked full-cohort inputs changed; do not resume or compare this run under different inputs')
            directory = run/'ready_pools';directory.mkdir(exist_ok=True)
            # The filename hashes the exact bytes, following the existing pool ABI.
            raw = json.dumps(body, ensure_ascii=False, sort_keys=True).encode();digest = hashlib.sha256(raw).hexdigest()
            path = directory/(digest+'.json')
            if not path.exists():
                temporary = path.with_name(path.name+f'.{os.getpid()}.tmp');temporary.write_bytes(raw);temporary.replace(path)
            pointer = dict(path=str(path.resolve()), sha256=digest, counts=body['counts'], total=len(training), source_manifests=sources)
            policy_path = run/'ready_pool_policy.json';prior_policy = read(policy_path)
            if prior_policy and prior_policy != POOL_POLICY:
                raise ValueError('Full-cohort mode cannot use a legacy ready_first/refresh policy: '+str(policy_path))
            current = read(directory/'current.json')
            if locked and current.get('sha256') != digest:
                raise ValueError('Frozen full-cohort pool pointer changed')
            write(policy_path, POOL_POLICY);write(directory/'current.json', pointer)
            write(run/'full_cohort_lock.json', dict(schema=POLICY, pool_sha256=pool_sha,
                pool_file_sha256=digest, source_manifests=sources))
            report.update(passed=True, pending=[], pool=pointer, pool_content_sha256=pool_sha,
                validation_manifest_sha256=manifest_sha256(validation), refresh_enabled=False,
                partial_ready_first_sampling_allowed=False)
            write(run/'full_cohort_readiness.json', report)
            return report
        except (OSError, ValueError, KeyError, TypeError) as error:
            report['error'] = str(error);write(run/'full_cohort_readiness.json', report)
            raise RuntimeError('Full-cohort readiness failed before GPU initialization: '+str(error)) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True);parser.add_argument('--stage', choices=('A','B','C'), default='A')
    args = parser.parse_args();cfg = read(args.config)
    root=Path(cfg.get('project_root',os.environ.get('IWAM_ROOT',Path(__file__).resolve().parents[1]))).resolve();os.chdir(root)
    if 'dataset' not in cfg and cfg.get('stage_A_checkpoint'):
        # Stage B's small recipe references the source data through stage A.
        # This is a CPU mmap read only; no model is instantiated or moved.
        import torch
        source=torch.load(cfg['stage_A_checkpoint'],map_location='cpu',mmap=True,weights_only=False)
        cfg=dict(source['config'],round20261105_full_cohort=cfg.get('round20261105_full_cohort',False),output_dir=cfg['output'])
        del source
    if not cfg.get('round20261105_full_cohort'):parser.error('The configuration does not opt into the complete-cohort policy')
    receipt = enforce_full_readiness(cfg, args.stage, Path(cfg['output_dir']))
    print(json.dumps({k:receipt[k] for k in ('stage','passed','expected_train_counts','expected_validation_counts','pool')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
