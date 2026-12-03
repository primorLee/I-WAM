"""Held-out-layout simulation validation, separate from the training sampler."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from h2r_sim_mixed_data import SimData, VIEWS


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


class HeldoutSimData(SimData):
    def __init__(self, manifest, root, demos, allow_partial=False):
        self.path, self.root, self.demos = Path(manifest), Path(root), demos
        self.manifest = json.loads(self.path.read_text())
        full=bool(getattr(demos,'full_cohort',False))
        if full and allow_partial:raise ValueError('Full-cohort simulation validation cannot use a partial collection')
        accepted=('icl_sim_heldout_layout_validation_v1','icl_sim_full_cohort_validation_v1') if full else ('icl_sim_heldout_layout_validation_v1',)
        assert self.manifest['schema'] in accepted
        assert self.manifest['split'] == 'validation' and not self.manifest['training_eligible']
        assert self.manifest['complete'] or allow_partial, 'Simulation validation collection incomplete'
        assert self.manifest['view_order'] == list(VIEWS)
        train_path = Path(self.manifest['training_manifest'])
        assert file_sha(train_path) == self.manifest['training_manifest_sha256']
        train_rows = json.loads(train_path.read_text())['samples']
        train_paths = {(self.root / x['folder']).resolve() for x in train_rows}
        train_seeds = {x['seed'] for x in train_rows}
        if full:
            from round20261105_holdouts import filter_holdouts
            from h2r_sim_mixed_data import canonical_human_row
            rows,self.holdout_exclusion=filter_holdouts(self.manifest['samples'],stage='C_validation',source='H2R_SIM')
            canonical={row['episode_id']:row for row in demos.data.records['train']}
            self.rows=[dict(row,human_row=canonical_human_row(row,canonical)) for row in rows]
        else:self.rows = self.manifest['samples']
        if not full:assert len({r['task'] for r in self.rows}) == len(self.rows)
        train_sha={row.get('trajectory_sha256',row.get('receipt',{}).get('trajectory_sha256')) for row in train_rows}
        validation_sha=set()
        for row in self.rows:
            assert row['split'] == 'validation'
            if not full:assert row['layout_held_out'] and row['human_demo_seen_in_training']
            assert row['human_row']['split'] == 'train'
            assert row['task'] == row['human_row']['task']
            if not full:assert not row['task'].startswith('writing/')
            if not full:assert row['seed'] not in train_seeds
            folder = (self.root / row['folder']).resolve()
            assert folder not in train_paths
            assert file_sha(folder / 'receipt.json') == row['receipt_sha256']
            if row.get('verification_sha256'):
                assert file_sha(folder / 'INDEPENDENT_VERIFICATION.json') == row['verification_sha256']
            elif not full:raise ValueError('Legacy layout validation needs independent verification')
            elif not row.get('config_sha256') or not row.get('trajectory_sha256'):
                raise ValueError('Full-cohort validation needs canonical receipt/config/trajectory provenance')
            if full:
                identity=row.get('trajectory_sha256',row['receipt']['trajectory_sha256'])
                assert identity not in train_sha and identity not in validation_sha,'Simulator trajectory crossed source splits'
                validation_sha.add(identity)
                assert file_sha(folder/'trajectory.npz')==identity
                if row.get('config_sha256'):assert file_sha(folder/'config.json')==row['config_sha256']
            else:assert row['receipt']['physical_success']

    def load(self, index, start=None, **kwargs):
        if start is None:
            start = self.rows[index]['validation_start_frame']
        result = super().load(index, start, **kwargs)
        result['split'] = 'validation'
        row=self.rows[index]
        result['_info'].update(task=row['task'], family=row['receipt'].get('family',row['task']),
                               layout_held_out=bool(row.get('layout_held_out',False)),human_demo_seen_in_training=True)
        return result


def on_device(sample, device):
    result = dict(sample)
    result['cached_tokens'] = {k:(v.to(device=device, dtype=torch.float32), m)
                               for k,(v,m) in sample['cached_tokens'].items()}
    return result


@torch.no_grad()
def evaluate_one(model, sample, row, latent, schedule, flow_batch, text, device, positions=(250, 500)):
    from qc_token_lora_modules import token_only_control
    from wan5b_vace_control import token_timesteps
    from wan5b_region_loss import weighted_flow_error
    z = latent(sample)
    assert z.ndim == 5 and z.shape[1:3] == (48, 31) and z.shape[-1] % 3 == 0
    anchor = z[:, :, :7].contiguous()
    condition = token_only_control(anchor, z.shape)
    gen = torch.Generator(device=device).manual_seed(row['validation_seed'])
    noise = torch.randn(z.shape, device=device, dtype=z.dtype, generator=gen)
    values = []
    for pos in positions:
        timestep = schedule.timesteps[pos].reshape(1).to(z)
        noisy, velocity, t, _ = flow_batch(schedule, z, anchor, noise=noise, timestep=timestep)
        times = token_timesteps(noisy, t, model.base.config.patch_size, known_frames=7)
        with torch.random.fork_rng(devices=[device.index]), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.manual_seed(row['validation_seed']+pos)
            pred, aux, aux_logs = model(noisy, times, text, condition, [on_device(sample, device)], supervise=True)
        result = dict(task=row['task'], family=row['receipt'].get('family',row['task']), episode=row['folder'],
                      position=pos, seed=row['validation_seed'],
                      loss=weighted_flow_error(pred, velocity, None, known_frames=7).item())
        width = z.shape[-1] // 3
        for i, view in enumerate(VIEWS):
            result[view] = weighted_flow_error(pred[...,i*width:(i+1)*width],
                          velocity[...,i*width:(i+1)*width], None, known_frames=7).item()
        result["joint_auxiliary"]=aux_logs
        values.append(result)
    return values


def summarise(rows):
    groups, families, all_views = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row['task']].append(row['loss'])
        families[row['family']].append(row['loss'])
        for v in VIEWS:
            all_views[v].append(row[v])
    scalars = {}
    if rows:
        scalars['mean_loss'] = float(np.mean([r['loss'] for r in rows]))
        scalars['macro_task_loss'] = float(np.mean([np.mean(v) for v in groups.values()]))
        scalars['task_count'] = len(groups)
        scalars['episode_count'] = len({r['episode'] for r in rows})
        scalars.update({f'task/{k}/flow_loss':float(np.mean(v)) for k,v in groups.items()})
        scalars.update({f'family/{k}/flow_loss':float(np.mean(v)) for k,v in families.items()})
        scalars.update({f'view/{k}/flow_loss':float(np.mean(v)) for k,v in all_views.items()})
    for key in sorted({k for r in rows for k in r.get("joint_auxiliary",{})}):
        measured=[r["joint_auxiliary"][key] for r in rows if key in r.get("joint_auxiliary",{})]
        scalars["joint/"+key]=float(np.mean(measured))
    return dict(scalars=scalars, rows=rows, task_count=len(groups),
                scope='held-out simulator layouts, known human demonstrations; flow loss is not task success')


@torch.no_grad()
def evaluate_distributed(model, data, latent, schedule, flow_batch, text, device, rank, world):
    import torch.distributed as dist
    previous = model.training
    model.eval()
    try:
        local = []
        for index in range(rank, len(data.rows), world):
            local.extend(evaluate_one(model, data.load(index), data.rows[index], latent,
                                     schedule, flow_batch, text, device))
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
        result=summarise([r for part in gathered for r in part])
        if data.manifest['schema']=='icl_sim_full_cohort_validation_v1':
            result['scope']='fixed held-out simulation source split and known human demonstrations; layout generalization is not inferred from split labels; flow loss is not task success'
        return result
    finally:
        model.train(previous)
