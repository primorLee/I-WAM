"""Task-paired H2R human tokens and synchronized, three-camera simulator targets."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from round20261105_holdouts import filter_holdouts

VIEWS = ('main', 'left_wrist', 'right_wrist')


def canonical_human_row(row,train_rows):
    """Resolve historical simulator references through this round's source IDs."""
    reference=row['human_row'];episode=reference['episode_id']
    if episode not in train_rows:
        raise ValueError('Simulation demonstration is outside the full retained H2R train cohort: '+episode)
    canonical=train_rows[episode]
    if canonical['source_sha256']!=reference['source_sha256']:
        raise ValueError('Simulation demonstration source SHA changed: '+episode)
    if row['task']!=canonical['task']:
        raise ValueError('Simulation demonstration task changed: '+episode)
    if not canonical.get('source','').startswith('data/v'):
        raise ValueError('Canonical demonstration has no native H2R source: '+episode)
    return canonical


def verify_simulation_alignment(row,root):
    """Actual three-camera frames map to measured states and teacher masks."""
    import cv2
    root=Path(root);folder=root/row['folder']
    receipt=json.loads((folder/'receipt.json').read_text())
    if row.get('trajectory_sha256',receipt['trajectory_sha256'])!=receipt['trajectory_sha256']:
        raise ValueError('Canonical trajectory and collection receipt disagree: '+str(folder))
    if row.get('quarantined') or row.get('quarantine') or row.get('cloth_review_passed') is False or row.get('quality_review',{}).get('passed') is False:
        raise ValueError('Canonical simulation row did not pass its quality/quarantine/cloth gate: '+str(folder))
    with np.load(folder/'trajectory.npz',allow_pickle=False) as trajectory:
        mapping=np.asarray(trajectory['video_control_index'])
        clock=np.asarray(trajectory['observation_time'])
        teacher=trajectory['action_teacher']
        mask=trajectory['teacher_label_mask']
        if teacher.ndim!=2 or teacher.shape[1]!=14 or mask.shape!=(len(teacher),):
            raise ValueError('Native teacher action/mask shapes differ: '+str(folder))
        if not np.isin(mask,[False,True]).all() or not np.isfinite(teacher[mask.astype(bool)]).all():
            raise ValueError('Unverified/nonfinite teacher labels: '+str(folder))
        if (mapping.ndim!=1 or len(mapping)!=row['frames'] or not np.issubdtype(mapping.dtype,np.integer)
                or np.any(np.diff(mapping)<0) or mapping.min()<0 or mapping.max()>=len(clock)
                or len(clock)!=len(teacher)+1 or np.any(np.diff(clock)<=0)):
            raise ValueError('Camera/control source indices do not align: '+str(folder))
        if row.get('valid_teacher_controls') is not None and int(mask.astype(bool).sum())!=int(row['valid_teacher_controls']):
            raise ValueError('Canonical count of verified teacher labels changed: '+str(folder))
        valid_controls=int(mask.astype(bool).sum())
    for view in VIEWS:
        path=root/row['views'][view]['path'];cap=cv2.VideoCapture(str(path))
        try:
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or frames!=len(mapping) or abs(fps-float(row['video_fps']))>1e-6:
                raise ValueError('Requested camera stream is not aligned: '+str(path))
            # Decode every requested stream at both ends to reject truncated
            # media whose container still advertises the expected frame count.
            for index in sorted({0,len(mapping)-1}):
                cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,pixels=cap.read()
                if not ok or pixels is None:raise ValueError('Unreadable aligned camera frame: '+str(path))
        finally:cap.release()
    return dict(controls=len(teacher),verified_teacher_controls=valid_controls,
                camera_frames=len(mapping),physical_success=receipt.get('physical_success'),
                action_labels='action_teacher filtered by native teacher_label_mask; never executed learner commands')


def verify_full_simulation_inputs(manifest,root,train_rows,output=None):
    """CPU gate: retain every declared non-held-out sim row and verify assets."""
    from round20261105_holdouts import manifest_sha256,heldout_task
    from round_local_rgb import verified_path,MissingLocalRGB
    root=Path(root);manifest=Path(manifest)
    raw=json.loads(manifest.read_text())
    forbidden_prefixes=[prefix for prefix in raw.get('exclude_task_prefix',[])
                        if heldout_task({'task':prefix.rstrip('/')}) is None]
    if forbidden_prefixes:
        raise ValueError('Legacy simulation manifest excludes additional task families: '+repr(forbidden_prefixes))
    rows,exclusion=filter_holdouts(raw['samples'],stage='C',source='H2R_SIM')
    if raw.get('view_order')!=list(VIEWS) or not rows:
        raise ValueError('Full Stage C simulation manifest needs every configured view and retained episodes')
    ids=[row['folder'] for row in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate Stage C simulator episode identity')
    missing=[];aligned=[]
    for row in rows:
        canonical_human_row(row,train_rows)
        if row['split']!='train' or row['human_row']['split']!='train':
            raise ValueError('Simulation training source crossed a split')
        files=[(root/row['views'][view]['path'],row['views'][view]['sha256']) for view in VIEWS]
        folder=root/row['folder']
        files.append((folder/'receipt.json',row['receipt_sha256']))
        if row.get('verification_sha256'):
            files.append((folder/'INDEPENDENT_VERIFICATION.json',row['verification_sha256']))
        elif not row.get('config_sha256') or not row.get('trajectory_sha256'):
            raise ValueError('No independent verification or complete canonical receipt/config/trajectory provenance: '+row['folder'])
        if row.get('config_sha256'):files.append((folder/'config.json',row['config_sha256']))
        trajectory=row.get('trajectory',{})
        if isinstance(trajectory,dict) and trajectory.get('path') and trajectory.get('sha256'):
            files.append((root/trajectory['path'],trajectory['sha256']))
        else:
            files.append((folder/'trajectory.npz',row['receipt']['trajectory_sha256']))
        before=len(missing)
        for path,sha in files:
            try:verified_path(path,sha)
            except MissingLocalRGB as error:missing.append(dict(episode=row['folder'],path=str(path),error=str(error)))
        if len(missing)==before:
            try:aligned.append(verify_simulation_alignment(row,root))
            except (ValueError,KeyError,OSError) as error:missing.append(dict(episode=row['folder'],error=str(error)))
    receipt=dict(schema='round20261105_stage_C_full_simulation_v1',passed=not missing,
        input_episodes=len(raw['samples']),retained_episodes=len(rows),episode_ids=sorted(ids),
        identity_sha256=manifest_sha256(sorted(ids)),holdout_exclusion=exclusion,missing=missing,
        aligned_episodes=len(aligned),verified_teacher_controls=sum(row['verified_teacher_controls'] for row in aligned),
        scope='every retained row of the locked simulation manifest; no writing/history-prefix drop')
    if output is not None:
        path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(receipt,indent=2)+'\n')
    if missing:
        raise ValueError('Full Stage C simulation assets incomplete: '+repr(missing[:8]))
    return receipt


class SimData:
    def __init__(self, manifest, root, demos):
        self.path = Path(manifest)
        self.root, self.demos = Path(root), demos
        self.manifest = json.loads(self.path.read_text())
        self.rows, self.holdout_exclusion = filter_holdouts(self.manifest['samples'], stage='B/C', source='H2R_SIM', audit_path=self.root/'output/round20261105_holdouts'/self.path.name)
        assert self.rows and self.manifest['view_order'] == list(VIEWS)
        full=bool(getattr(demos,'full_cohort',False))
        canonical={row['episode_id']:row for row in demos.data.records['train']} if full else None
        if full:self.rows=[dict(row,human_row=canonical_human_row(row,canonical)) for row in self.rows]
        for row in self.rows:
            assert row['split'] == row['human_row']['split'] == 'train'
            assert row['task'] == row['human_row']['task']
            if not full:assert not row['task'].startswith('writing/')
            # Full-cohort records bind the canonical H2R source above by ID,
            # SHA and task. New perturbed/recovery collections describe their
            # teacher provenance here and need not repeat a historical path.
            if not full:assert row['source_reference']['source_original'].startswith('data/v')
            assert set(row['views']) == set(VIEWS)

    def load(self, index, start, step=0, rank=0, micro=0, item=0):
        from qc_cached512_data import read_video
        row = self.rows[index]
        fps = row['video_fps']
        indices = tuple(max(0, start + round((i - 24) * fps / 24)) for i in range(121))
        assert max(indices) < row['frames']
        human = row['human_row']
        # Same-task timing is approximate, not a frame-aligned human/robot pair.
        demo_start = min(int(start / row['frames'] * human['frames']),
                         max(0, human['frames'] - round(6 * human['estimated_source_fps'])))
        tokens, metadata, window, audit = self.demos.window(human, demo_start, torch.device('cpu'))
        views = [read_video(self.root / row['views'][v]['path'], indices,
                            self.manifest['view_width'], self.manifest['view_height']) for v in VIEWS]
        hashes = '|'.join(row['views'][v]['sha256'] for v in VIEWS)
        return dict(robot_views=views, robot_latent=None, contact=None,
            source_sha256=hashlib.sha256(hashes.encode()).hexdigest(), robot_source_indices=indices,
            cached_tokens={'human': (tokens, metadata), 'robot': (torch.empty(0, 512), [])},
            window_indices=window, frame_pairs=[], dataset='H2R_SIM', episode=row['folder'],
            split='train', contact_regions_available=False,
            _info=dict(domain='simulation', two_cube=False, robot=row['folder'], start=start,
                demo=human['episode_id'], demo_start=demo_start, human_pairing=row['human_pairing'],
                views=list(VIEWS), step=step, rank=rank, micro=micro, item=item))

    def draw(self, seed, step, rank, micro, item):
        rng = np.random.default_rng([seed, step, rank, micro, item, 818])
        index = int(rng.integers(len(self.rows)))
        row = self.rows[index]
        high = row['frames'] - 1 - round(4 * row['video_fps'])
        assert high >= 0
        return self.load(index, int(rng.integers(high + 1)), step, rank, micro, item)


def simulation_microbatch(update, micro, accum):
    """Alternate entire microbatches so all tensors in a batch share view shape."""
    return (update * accum + micro) % 2 == 1
