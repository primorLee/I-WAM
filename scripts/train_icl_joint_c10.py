"""Counterfactual demo pairing fine-tune on H2R two-cube episodes (C + Wan LoRA).

Does training on demonstrations whose hand path disagrees with the robot's
correct target make the world model take the cube the demo takes? Two arms
share every input except the human demonstration of two-cube samples:
  paired - the robot episode's own synchronised human video (production pairing)
  cf     - another training recording with the same target colour; half the
           time its target sits on the other side of the table
The rest of each batch is general H2R replay (paired, identical in both arms).
Robot episodes, start frames, noise and timesteps are drawn identically in
both arms, so the arms differ only in which demonstration conditions C.

Teacher-forced validation (also `--val-only` for a checkpoint baseline): on
held-out two-cube robot episodes, the flow loss under several held-out demos at
fixed noise and timesteps.
  colour_effect = loss(other colour) - loss(same colour), at equal demo side
  side_effect   = loss(other side)   - loss(same side),   at equal colour
Using the demo's target identity shows as colour_effect > 0; copying the
demo's hand path as side_effect > 0. Both are relative to the per-robot mean.

The source checkpoint, production run and latent cache are read-only; robot
latents missing from the cache are encoded in memory only. Logs stay in
--output while weights and optimizer shards go to --ckpt-dir: fp32 C + LoRA
weights of the latest step and only the latest optimizer state.

  python -m torch.distributed.run --standalone --nproc-per-node 8 scripts/train_icl_joint_c10.py \\
      --arm cf --output DIR [--steps N] [--val-only]
(normally launched through scripts/launch_round_stage_c.py)
"""
import argparse, contextlib, gc, hashlib, json, math, os, re, subprocess, sys, threading, time, traceback
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Optional absolute path prefix stored inside older checkpoint configs; when set,
# it is rewritten to IWAM_ROOT so that relocated runs resolve their inputs.
OLD_ROOT = os.environ.get('IWAM_CHECKPOINT_PATH_PREFIX', '')
ROOT = Path(os.environ.get('IWAM_ROOT', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn import functional as F  # noqa: E402

TARGETS = {'1': 'red', '2': 'green'}  # grab_two_cubes1 / grab_two_cubes2(_v1)
CENSUS = Path(os.environ.get('IWAM_CENSUS', ROOT / 'data/demo_swap_census.json'))
SOURCE = Path(os.environ.get('IWAM_STAGE_A_CHECKPOINT', ROOT / 'runs/round20261105/00/stage_A/qc_step009274.pt'))
OPPOSITE = {'left': 'right', 'right': 'left'}
LOAD_LOCK = threading.Lock()  # dataset packet caches are not thread-safe
FLOW_MATCH = os.environ.get('IWAM_FLOW_MATCH', str(ROOT / 'third_party/diffsynth_flow_match.py'))


def remap(value):
    if isinstance(value, str):
        return str(ROOT) + value[len(OLD_ROOT):] if OLD_ROOT and value.startswith(OLD_ROOT) else value
    if isinstance(value, dict):
        return {k: remap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v) for v in value]
    return value


def task_target(task):
    match = re.search(r'grab_two_cubes([12])', task or '')
    return TARGETS[match.group(1)] if match else None


def stage_c_origin(checkpoint):
    """A fresh A checkpoint's updates are A updates, never Stage C updates."""
    step=int(checkpoint['step'])
    if step<0:raise ValueError('Checkpoint step must be nonnegative')
    if 'joint' not in checkpoint:return step
    updates=int(checkpoint.get('new_updates',0))
    origin=int(checkpoint.get('stage_origin_step',step-updates))
    if updates<0 or origin<0 or step!=origin+updates:
        raise ValueError('Stage C checkpoint origin and update count disagree')
    return origin


def real_future_flow_error(prediction,velocity,weights,sample):
    """Repeated RGB supplies tensor shape, never invented future supervision."""
    from wan5b_region_loss import weighted_flow_error
    end=int(sample.get('valid_target_latent_count',prediction.shape[2]))
    if not 7<end<=prediction.shape[2]:raise ValueError('No real future latent to supervise')
    return weighted_flow_error(prediction[:,:,:end],velocity[:,:,:end],
        weights[:,:,:end] if weights is not None else None,known_frames=7)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def free_gib(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def own_gpu_idle(physical):
    """True if no process is on this physical GPU and it uses <1 GiB (checked before any CUDA call)."""
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    rows = {int(i): (u.strip(), int(m)) for i, u, m in (line.split(',') for line in raw.splitlines() if line.strip())}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    uuid, used = rows[physical]
    return uuid not in {a.strip() for a in apps.splitlines()} and used < 1024


class Demos:
    """Two-cube rows with census labels, and per-rank caches of demo token packets."""

    def __init__(self, data, fs, legacy, pool_episodes):
        self.data, self.fs, self.legacy, self.packets = data, fs, legacy, OrderedDict()
        self.full_cohort=bool(fs.get('round20261105_full_cohort',False))
        self.cohort=full_cohort_identity(data.records,pool_episodes) if self.full_cohort else None
        census = {e['episode_id']: e for e in json.loads(CENSUS.read_text())['episodes'] if 'error' not in e}
        self.label = {}
        for split, rows in data.records.items():
            for row in rows:
                c = census.get(row['episode_id'])
                if task_target(row['task']) and c and c['target'] == task_target(row['task']):
                    self.label[row['episode_id']] = dict(colour=c['target'], robot_side=c['robot_target_side'],
                                                         demo_side=c['human_target_side'])
        if self.full_cohort:
            missing=[r['episode_id'] for rows in data.records.values() for r in rows
                     if task_target(r['task']) and r['episode_id'] not in self.label]
            if missing:
                raise ValueError('Full-cohort two-cube census labels missing: '+repr(missing[:12]))
            train=list(data.records['train'])
        else:
            train = [r for r in data.records['train'] if r['episode_id'] in pool_episodes
                     and r['task'].split('/')[0] != 'writing']
        self.two = [r for r in train if r['episode_id'] in self.label]
        self.general = [r for r in train if not task_target(r['task'])]
        self.by_cell = defaultdict(list)
        for r in self.two:
            l = self.label[r['episode_id']]
            self.by_cell[(l['colour'], l['demo_side'])].append(r)

    def packet(self, row):
        key = row['episode_id']
        if key not in self.packets:
            self.packets[key] = self.legacy.load_human_packet(row, self.fs)[0]
            while len(self.packets) > 400:
                self.packets.popitem(last=False)
        self.packets.move_to_end(key)
        return self.packets[key]

    def window(self, row, start, device):
        tokens, metadata, window, audit = self.legacy.tokens_for_window(
            self.packet(row), row, self.fs, start / row['estimated_source_fps'], device)
        return tokens, metadata, window, audit


def full_cohort_identity(records,pool_episodes):
    """A's immutable pool must cover every retained H2R training identity."""
    from round20261105_holdouts import assert_no_holdouts,manifest_sha256
    all_rows=[row for rows in records.values() for row in rows]
    assert_no_holdouts(all_rows)
    ids={split:[row['episode_id'] for row in rows] for split,rows in records.items()}
    for split,values in ids.items():
        if len(values)!=len(set(values)):
            raise ValueError('Duplicate full-cohort H2R identity in '+split)
    if set(ids.get('train',[]))&set(ids.get('validation',[])):
        raise ValueError('Full-cohort H2R train/validation episode identities overlap')
    expected=set(ids['train']);actual=set(pool_episodes)
    if expected!=actual:
        raise ValueError('Stage A immutable H2R pool differs from full Stage C manifest: '
            +repr(dict(missing=sorted(expected-actual)[:12],unexpected=sorted(actual-expected)[:12])))
    return dict(schema='round20261105_stage_C_full_H2R_v1',
        counts={split:len(values) for split,values in ids.items()},
        episode_ids={split:sorted(values) for split,values in ids.items()},
        identity_sha256={split:manifest_sha256(sorted(values)) for split,values in ids.items()},
        selection='all Stage A retained H2R identities; no historical-pool or writing exclusion')


def validation_start(row):
    """Prefer a 1 s anchor while retaining shorter eligible 4 s episodes."""
    fps=float(row['estimated_source_fps'])
    last=int(row['frames'])-1-round(4*fps)
    if last<0:raise ValueError('Full validation episode cannot supply a real four-second target')
    return min(round(fps),last)


def assert_counterfactual_support(demos):
    for row in demos.two:
        label=demos.label[row['episode_id']]
        for side in ('left','right'):
            if not any(other['episode_id']!=row['episode_id'] for other in demos.by_cell[(label['colour'],side)]):
                raise ValueError('Counterfactual cohort lacks an independent '+label['colour']+'/'+side+' demo for '+row['episode_id'])

def with_demo(sample, demos, demo_row, robot_row, robot_start, device):
    """Replace the human tokens of `sample` with `demo_row` at the matching progress."""
    start = min(demo_row['frames'] - 1, round(robot_start / robot_row['frames'] * demo_row['frames']))
    tokens, metadata, window, audit = demos.window(demo_row, start, device)
    out = dict(sample)
    out['cached_tokens'] = dict(sample['cached_tokens'], human=(tokens, metadata))
    out['window_indices'] = window
    out.pop('joint',None)
    out['frame_pairs']=[]
    out['demo_episode'], out['demo_start'] = demo_row['episode_id'], start
    return out


def no_alignment(sample):
    """The auxiliary token-alignment loss assumes synchronised recordings; it is off in both arms."""
    out = dict(sample)
    out['cached_tokens'] = dict(sample['cached_tokens'], robot=(torch.empty(0, 512), []))
    out['frame_pairs'] = []
    return out


def draw(demos, arm, seed, step, rank, micro, item, frac):
    """One training sample. Robot row/start come from a stream shared by both arms."""
    with LOAD_LOCK:
        return _draw(demos, arm, seed, step, rank, micro, item, frac)


def _draw(demos, arm, seed, step, rank, micro, item, frac):
    g = np.random.default_rng([seed, step, rank, micro, item])
    two = g.random() < frac
    pool = demos.two if two else demos.general
    if not pool:raise ValueError('Configured Stage C mixture selected an empty episode cohort')
    # In this round the episode draw is fixed. Invalid temporal windows may be
    # resampled within that episode, but a difficult/missing episode cannot be
    # replaced by another source and silently disappear from the full cohort.
    fixed=pool[int(g.integers(len(pool)))] if getattr(demos,'full_cohort',False) else None
    cpu = torch.device('cpu')
    for attempt in range(40):
        row = fixed if fixed is not None else pool[int(g.integers(len(pool)))]
        hi = max(0, row['frames'] - 1 - round(4 * row['estimated_source_fps']))
        start = int(g.integers(0, hi + 1))
        try:
            sample = demos.data.load(row, start, cpu)
        except ValueError:
            continue
        info = dict(step=step, rank=rank, micro=micro, item=item, attempt=attempt, two_cube=two,
                    robot=row['episode_id'], start=start, demo=row['episode_id'], demo_start=start)
        if two and arm == 'cf':
            label = demos.label[row['episode_id']]
            gd = np.random.default_rng([seed + 7, step, rank, micro, item, attempt])
            side = OPPOSITE[label['robot_side']] if gd.random() < 0.5 else label['robot_side']
            for k in range(12):
                cands = [h for h in demos.by_cell[(label['colour'], side)] if h['episode_id'] != row['episode_id']]
                if not cands:
                    side = OPPOSITE[side]
                    continue
                demo_row = cands[int(gd.integers(len(cands)))]
                try:
                    sample = with_demo(sample, demos, demo_row, row, start, cpu)
                except ValueError:
                    continue
                info.update(demo=demo_row['episode_id'], demo_start=sample['demo_start'], demo_side=side,
                            robot_side=label['robot_side'], colour=label['colour'])
                break
            else:
                continue
        elif two:
            label = demos.label[row['episode_id']]
            info.update(demo_side=label['demo_side'], robot_side=label['robot_side'], colour=label['colour'])
        sample['_info'] = info
        return sample
    raise RuntimeError(f'forty windows failed at step {step} rank {rank}; episode={fixed["episode_id"] if fixed else "legacy_resampled"}')


def usable(demos, row):
    """A held-out row whose robot window at 1 s and demo tokens both load."""
    try:
        start = round(row['estimated_source_fps'])
        demos.data.load(row, start, torch.device('cpu'))
        demos.window(row, start, torch.device('cpu'))
        return True
    except (ValueError, AssertionError, OSError, KeyError):
        return False


def validation_set(demos, max_robots=None):
    """Full paired video cohort, with a two-cube demo-dependence subpanel."""
    cache = Path(demos.fs['teacher_feature_cache'])
    if getattr(demos,'full_cohort',False):
        if max_robots is not None:
            raise ValueError('A full-cohort round cannot truncate validation with --val-max-robots')
        robots=sorted(demos.data.records['validation'],key=lambda row:row['episode_id'])
        for row in robots:validation_start(row)
        val=[row for row in robots if row['episode_id'] in demos.label]
    else:
        val = sorted((r for r in demos.data.records['validation'] if r['episode_id'] in demos.label
                      and r.get('cached_input_ready') and (cache / r['cache_name']).exists() and usable(demos, r)),
                     key=lambda r: r['episode_id'])
        robots=val
    cells = defaultdict(list)
    for r in val:
        l = demos.label[r['episode_id']]
        cells[(l['colour'], l['demo_side'])].append(r)
    chosen = []
    for key in sorted(cells):
        rows = cells[key]
        # Prefer different recording sessions within a cell (e.g. grab_two_cubes2 and _v1).
        by_task = defaultdict(list)
        for r in rows:
            by_task[r['task']].append(r)
        picks = [v[0] for v in by_task.values()][:2]
        picks += [r for r in rows if r not in picks][:2 - len(picks)]
        chosen += picks
    if max_robots:
        # Round-robin over cells so a short smoke validation still covers both colours and sides.
        groups = [[r for r in val if (demos.label[r['episode_id']]['colour'],
                                       demos.label[r['episode_id']]['robot_side']) == key] for key in sorted(cells)]
        robots = []
        while len(robots) < max_robots and any(groups):
            for g in groups:
                if g and len(robots) < max_robots:
                    robots.append(g.pop(0))
    return robots, chosen


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--arm', choices=['cf', 'paired'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--checkpoint', default=str(SOURCE))
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--micro', type=int, default=2)
    p.add_argument('--accum', type=int, default=2)
    p.add_argument('--two-cube-fraction', type=float, default=0.5)
    p.add_argument('--lr-c', type=float, default=5e-6)
    p.add_argument('--lr-lora', type=float, default=2.5e-6)
    p.add_argument('--warmup', type=int, default=25)
    p.add_argument('--schedule-start-update', type=int, default=0,
                   help='Start a continuation LR schedule at this already completed update count')
    p.add_argument('--min-lr-ratio', type=float, default=0.3)
    p.add_argument('--val-interval', type=int, default=100)
    p.add_argument('--ckpt-interval', type=int, default=250)
    p.add_argument('--val-batch', type=int, default=2)
    p.add_argument('--val-timestep-positions', default='250,500')
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--ckpt-dir', default=os.environ.get('IWAM_CKPT_DIR', str(ROOT / 'checkpoints' / 'stage_C')))
    p.add_argument('--val-max-robots', type=int)
    p.add_argument('--val-only', action='store_true')
    p.add_argument('--resume-check-only', action='store_true')
    p.add_argument('--sim-manifest', help='Verified H2R-only simulation supplement; 50% of microbatches')
    p.add_argument('--sim-val-manifest')
    p.add_argument('--sim-val-allow-partial', action='store_true')
    p.add_argument('--bootstrap-updates',type=int,default=100)
    p.add_argument('--lr-aux',type=float,default=1e-4)
    p.add_argument('--gradient-check-only',action='store_true')
    p.add_argument('--dedicated-pretrained')
    p.add_argument('--budget-profile',choices=['original','reduced_20261106'],default='original')
    p.add_argument('--no-readout-supervision',action='store_true',
                   help='C1: skip Stage B and zero only the five dedicated readout losses')
    args = p.parse_args()
    if args.no_readout_supervision and args.dedicated_pretrained:
        p.error('C1 cannot load a Stage B token-pretraining checkpoint')

    rank, world, local = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('LOCAL_RANK', 0))
    physical = [int(x) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / f'status_rank{rank}.json'

    def status(phase, **kw):
        atomic_json(status_path, dict(phase=phase, pid=os.getpid(), rank=rank, physical_gpu=physical[local],
                                      time=time.time(), **kw))

    try:
        # Full-round asset gates run before selecting or allocating any GPU.
        # mmap reads the source metadata without materializing the WM tensors.
        header=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
        full_round=bool(header['config'].get('round20261105_full_cohort',False))
        if full_round:
            from round_training_readiness import enforce_full_readiness
            readiness_cfg=dict(remap(header['config']),training_stage='C')
            enforce_full_readiness(readiness_cfg,stage='C',run=out)
            if not args.sim_manifest:
                raise ValueError('Full-round Stage C requires the locked simulation manifest for its half-simulation mixture')
            from round20261105_holdouts import filter_holdouts
            from h2r_sim_mixed_data import verify_full_simulation_inputs
            h2r_rows,_=filter_holdouts(json.loads(Path(readiness_cfg['dataset']).read_text())['records'],stage='C',source='H2R')
            eligible={split:[row for row in h2r_rows if row['split']==split and (row['source_span_seconds']>=4 or readiness_cfg.get('confirmed_input_policy'))]
                      for split in ('train','validation')}
            pool=header['active_training_pool'];pool_path=Path(remap(pool['path']))
            if digest(pool_path)!=pool['sha256']:raise ValueError('Stage A immutable pool SHA changed')
            pool_ids={row['episode'] for row in json.loads(pool_path.read_text())['records'] if row['dataset']=='H2R'}
            full_cohort_identity(eligible,pool_ids)
            census={row['episode_id']:row for row in json.loads(CENSUS.read_text())['episodes'] if 'error' not in row}
            missing=[row['episode_id'] for split in eligible.values() for row in split
                     if task_target(row['task']) and (row['episode_id'] not in census
                         or census[row['episode_id']].get('target')!=task_target(row['task']))]
            if missing:raise ValueError('Full Stage C census incomplete: '+repr(missing[:12]))
            verify_full_simulation_inputs(args.sim_manifest,ROOT,{row['episode_id']:row for row in eligible['train']},
                out/f'simulation_readiness_rank{rank}.json')
            expected_updates=10000 if args.budget_profile=='reduced_20261106' else 40000
            if world*args.micro*args.accum!=8 or args.steps!=expected_updates or args.ckpt_interval!=2000:
                raise ValueError(f'Full-round Stage C requires global batch8, {expected_updates}updates, checkpoint interval2000')
            if args.seed!=61110201 or args.bootstrap_updates!=100:
                raise ValueError('First-round Stage C requires seed61110201 and100 auxiliary-only bootstrap updates')
        del header
        # Refuse to start on a GPU that another process already uses, unless the
        # scheduler guarantees exclusive GPUs (set IWAM_ASSUME_EXCLUSIVE_GPUS=1).
        if not os.environ.get('IWAM_ASSUME_EXCLUSIVE_GPUS'):
            assert own_gpu_idle(physical[local]), f'GPU {physical[local]} is in use; nothing was interrupted'
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
        torch.set_num_threads(4)
        dist.init_process_group('nccl', device_id=device)
        import cv2
        cv2.setNumThreads(1)
        import render_qc_cached512_full_rollouts as legacy
        from qc_cached512_data import Cached512H2R
        from icl_joint_c10_model import JointC10 as CachedTokenOnly
        from icl_joint_observations import JointObservations
        from qc_token_lora_modules import token_only_control
        from wan5b_native_weights import load_base, make_native_vae
        from wan5b_long_demo_microbatch import Wan5BMicrobatchRelationRGBControl
        from wan5b_vace_control import token_timesteps
        from wan5b_sketch_objective import flow_batch
        from wan5b_region_loss import weighted_flow_error
        import importlib.util

        status('verifying_source')
        source = Path(args.checkpoint)
        receipt = json.loads(source.with_suffix('.json').read_text())
        assert receipt['complete'] and source.stat().st_size == receipt['bytes']
        if rank == 0:
            assert digest(source) == receipt['sha256']
        dist.barrier()
        cp = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
        cfg = cp['config']
        fs = remap(cfg)
        fs=dict(fs,training_stage='C',holdout_audit_dir=str(out/'holdouts'))
        assert cfg['cached_interaction_tokens']
        if cfg.get('full_demo_rgb_enabled') and not cfg.get('local_rgb_enabled'):
            raise ValueError('Only the tracked local RGB branch may supply demonstration pixels')
        pool_ref = cp['active_training_pool']
        pool_path = remap(pool_ref['path'])
        assert digest(pool_path) == pool_ref['sha256']
        pool_episodes = {r['episode'] for r in json.loads(Path(pool_path).read_text())['records'] if r['dataset'] == 'H2R'}

        status('loading_data')
        data = Cached512H2R(fs)
        data.records = {k: [remap(r) for r in v] for k, v in data.records.items()}
        demos = Demos(data, fs, legacy, pool_episodes)
        if demos.full_cohort:
            if not 0<=args.two_cube_fraction<=1:raise ValueError('Invalid two-cube mixture')
            if args.two_cube_fraction and not demos.two:raise ValueError('Configured two-cube cohort is empty')
            if args.two_cube_fraction<1 and not demos.general:raise ValueError('Configured general cohort is empty')
            if args.arm=='cf' and args.two_cube_fraction:assert_counterfactual_support(demos)
            atomic_json(out/f'H2R_cohort_rank{rank}.json',demos.cohort)
        sim = None
        if args.sim_manifest:
            from h2r_sim_mixed_data import SimData, simulation_microbatch
            sim = SimData(args.sim_manifest, ROOT, demos)
        val_robots, val_demos = validation_set(demos, args.val_max_robots)
        sim_val = None
        if args.sim_val_manifest:
            from icl_joint_validation import HeldoutSimData, evaluate_distributed
            sim_val = HeldoutSimData(args.sim_val_manifest, ROOT, demos, allow_partial=args.sim_val_allow_partial)
        if rank == 0:
            atomic_json(out / 'data.json', dict(
                arm=args.arm, args=vars(args), source=str(source), source_sha256=receipt['sha256'], source_step=cp['step'],
                two_cube_train=len(demos.two), general_train=len(demos.general),
                cells={f'{c}/{s}': len(v) for (c, s), v in sorted(demos.by_cell.items())},
                val_robots=[r['episode_id'] for r in val_robots], val_demos=[r['episode_id'] for r in val_demos],
                labels=demos.label, simulation_episodes=len(sim.rows) if sim else 0,
                full_H2R_cohort=demos.cohort,
                simulation_manifest_sha256=digest(args.sim_manifest) if sim else None,
                simulation_fraction=.5 if sim else 0,
                simulation_views=['main','left_wrist','right_wrist'] if sim else [],
                action_supervision=True, dedicated_token_supervision=not args.no_readout_supervision,
                joint_architecture="c10_preserved_dedicated_q_action_v1", bootstrap_updates=args.bootstrap_updates))

        status('loading_model')
        torch.manual_seed(args.seed)
        control_cfg = remap(json.loads(Path(fs['control_config']).read_text()))
        control = Wan5BMicrobatchRelationRGBControl(load_base(fs), **control_cfg['control'])
        missing, extra = control.load_state_dict(cp['control'], strict=False)
        assert not extra and all(k.startswith('base.') for k in missing)
        model = CachedTokenOnly(control, cfg['lora_rank'], cfg['lora_alpha'], teacher_anchor_weight=0,
                                auxiliary_seed=args.seed if full_round else None).to(device)
        model.configure_readout_supervision(not args.no_readout_supervision)
        params = dict(model.base.named_parameters())
        assert set(cp['lora']) == {n for n in params if '.lora_' in n}
        with torch.no_grad():
            for name, value in cp['lora'].items():
                params[name].copy_(value)
        lora_names = sorted(cp['lora'])
        source_step = stage_c_origin(cp)
        source_checkpoint_step=int(cp['step'])
        source_is_joint='joint' in cp
        model.pretrain_step=int(cp.get('dedicated_pretrain_step',0))
        if 'joint' in cp: model.load_auxiliary_state(cp['joint'])
        elif args.dedicated_pretrained:
            pre=torch.load(args.dedicated_pretrained,map_location='cpu',weights_only=False)
            assert pre['wm_step']==cp['step'] and pre['pretrain_step']>0
            model.dedicated.load_state_dict(pre['dedicated'],strict=True)
            model.pretrain_step=pre['pretrain_step']
            del pre
        cp_config = cfg
        del cp
        gc.collect()
        text = torch.load(ROOT / 'cache/qc_token_text.pt', map_location=device, weights_only=True)
        vae = make_native_vae(fs)
        model.configure_local_rgb(vae,fs)
        joint_data = JointObservations(ROOT,fs,demos,vae,device,[r['human_row'] for d in (sim,sim_val) if d is not None for r in d.rows])
        spec = importlib.util.spec_from_file_location(
            'cf_flow', FLOW_MATCH)
        flow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(flow)
        schedule = flow.FlowMatchScheduler('Wan')
        schedule.set_timesteps(1000, training=True)
        memo = OrderedDict()

        @torch.no_grad()
        def latent(sample):
            z = sample.get('robot_latent')
            if z is None:
                key = (sample['source_sha256'], tuple(sample['robot_source_indices']))
                if key not in memo:
                    views = sample.get('robot_views')
                    if views is None:
                        views = [sample['robot_rgb']]
                    zs = []
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        for view in views:
                            pixels = torch.from_numpy(view).permute(3, 0, 1, 2).to(device).float() / 127.5 - 1
                            zs.append(torch.stack(vae.encode([pixels])).detach().cpu())
                    memo[key] = torch.cat(zs, dim=-1)
                    while len(memo) > 192:
                        memo.popitem(last=False)
                memo.move_to_end(key)
                z = memo[key]
            z = z.to(device)
            if 'robot_views' in sample:
                h, w = sample['robot_views'][0].shape[1:3]
                assert z.shape == (1, 48, 31, h // 16, 3 * (w // 16))
            else:
                assert z.shape == (1, 48, 31, cfg['height'] // 16, cfg['width'] // 16)
            if '_info' not in sample:
                sample['_info']=dict(demo=sample.get('demo_episode',sample['episode']),robot=sample['episode'],start=sample.get('start',0),two_cube=False)
            if 'joint' not in sample:sample['joint']=joint_data.prepare(sample,z)
            return z

        def weights_for(sample, z):
            if sample.get('contact') is None:
                return torch.ones((1, 1, *z.shape[2:]), device=device)
            heat = torch.from_numpy(sample['contact']).to(device)[None, None]
            return 1 + cfg['contact_weight'] * F.interpolate(heat, size=z.shape[2:], mode='trilinear', align_corners=False)

        def to_device(sample):
            s = dict(sample)
            if 'joint' not in s:latent(s)
            s['cached_tokens'] = {k: (v.to(device=device, dtype=torch.float32), m) for k, (v, m) in sample['cached_tokens'].items()}
            return s

        val_positions = [int(x) for x in args.val_timestep_positions.split(',')]

        @torch.no_grad()
        def validate(step):
            """Teacher-forced flow loss of each held-out robot under each held-out demo."""
            model.eval()
            started = time.monotonic()
            jobs = [(i, r) for i, r in enumerate(val_robots)][rank::world]
            rows = []
            for i, robot in jobs:
                fps = robot['estimated_source_fps']
                start = validation_start(robot) if demos.full_cohort else round(fps)
                with LOAD_LOCK:
                    base = demos.data.load(robot, start, torch.device('cpu'))
                    conds = [(robot['episode_id'], base)]
                    if robot['episode_id'] in demos.label:conds += [
                        (d['episode_id'], with_demo(base, demos, d, robot, start, torch.device('cpu')))
                        for d in val_demos if d['episode_id'] != robot['episode_id']]
                z = latent(base)
                anchor = z[:, :, :7].contiguous()
                condition = token_only_control(anchor, z.shape)
                g = torch.Generator(device=device).manual_seed(args.seed + 1000 + i)
                noise = torch.randn(z.shape, device=device, generator=g, dtype=z.dtype)
                for pos in val_positions:
                    timestep = schedule.timesteps[pos].reshape(1).to(z)
                    noisy, velocity, t, _ = flow_batch(schedule, z, anchor, noise=noise, timestep=timestep)
                    times = token_timesteps(noisy, t, model.base.config.patch_size, known_frames=7)
                    for b in range(0, len(conds), args.val_batch):
                        chunk = conds[b:b + args.val_batch]
                        n = len(chunk)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            pred = model(noisy.repeat(n, 1, 1, 1, 1), times.repeat(n, *[1] * (times.ndim - 1)), text,
                                         condition.repeat(n, 1, 1, 1, 1), [to_device(no_alignment(c)) for _, c in chunk],
                                         supervise=False)[0]
                        for j, (demo_id, _) in enumerate(chunk):
                            loss = real_future_flow_error(pred[j:j + 1],velocity,None,chunk[j][1]).item()
                            rows.append(dict(robot=robot['episode_id'], demo=demo_id, position=pos, loss=loss,task=robot['task']))
            gathered = [None] * world
            dist.all_gather_object(gathered, rows)
            sim_result = None
            if sim_val is not None:
                sim_result = evaluate_distributed(model, sim_val, latent, schedule, flow_batch, text, device, rank, world)
            model.train()
            rows = [r for part in gathered for r in part]
            result = summarise_validation(rows, demos.label, step, time.monotonic() - started,full_cohort=demos.full_cohort)
            if demos.full_cohort:result['full_H2R_cohort']=demos.cohort
            if sim_result is not None:
                result['sim_validation'] = sim_result
                result['sim_validation_manifest_sha256'] = digest(args.sim_val_manifest)
            return result

        writer = None
        if rank == 0:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(out / 'tensorboard'))

        def log_validation(result, step):
            if rank == 0:
                with (out / 'validation.jsonl').open('a') as f:
                    f.write(json.dumps(result) + '\n')
                for k, v in result['scalars'].items():
                    writer.add_scalar('val/' + k, v, step)
                for k, v in result.get('sim_validation', {}).get('scalars', {}).items():
                    writer.add_scalar('val_sim/' + k, v, step)
                if sim_val is not None:
                    writer.add_scalar('val_sim/covered_tasks', len(sim_val.rows), step)
                    writer.add_scalar('val_sim/planned_tasks', 28, step)
                writer.flush()

        if args.val_only:
            status('validating', step=source_checkpoint_step)
            result = validate(source_checkpoint_step)
            log_validation(result, source_checkpoint_step)
            if rank == 0:
                atomic_json(out / 'validation_source.json', result)
            status('complete', step=source_checkpoint_step)
            dist.barrier()
            dist.destroy_process_group()
            return

        status('building_optimizers')
        from torch.distributed.optim import ZeroRedundancyOptimizer
        from torch.nn.parallel import DistributedDataParallel as DDP
        model.train()
        c_params = list(control.branch_parameters())
        aux_params=list(model.auxiliary_parameters())
        assert not set(map(id,c_params)) & set(map(id,aux_params))
        opt_aux=torch.optim.AdamW(aux_params,lr=args.lr_aux,weight_decay=cfg['weight_decay'])
        lora_params = [params[n] for n in lora_names]
        opt_c = ZeroRedundancyOptimizer(c_params, optimizer_class=torch.optim.AdamW, lr=args.lr_c,
                                        weight_decay=cfg['weight_decay'], fused=True)
        opt_lora = torch.optim.AdamW(lora_params, lr=args.lr_lora, weight_decay=cfg['weight_decay'], fused=True)
        network = DDP(model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True,
                      find_unused_parameters=True)
        if args.dedicated_pretrained:
            pre=torch.load(args.dedicated_pretrained,map_location='cpu',weights_only=False)
            # Transfer the learned Q optimizer moments by exact parameter name.
            for name,parameter in model.dedicated.named_parameters():
                if name in pre['named_optimizer']:
                    opt_aux.state[parameter]={k:(v.to(device) if torch.is_tensor(v) and k!='step' else v) for k,v in pre['named_optimizer'][name].items()}
            del pre
        new_updates = 0
        aux_updates=0;wm_updates=0;stage_origin_step=source_step
        ckpt_dir = Path(args.ckpt_dir) / out.name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        latest = out / 'latest.json'
        if source_is_joint and not latest.exists():
            raise ValueError('A Stage C source needs its original latest.json and optimizer shards; refusing a weights-only budget reset')
        if latest.exists():
            state = json.loads(latest.read_text())
            weights = torch.load(state['weights'], map_location='cpu', weights_only=False, mmap=True)
            if weights.get('joint_loss_weights')!=model.loss_weights:
                raise ValueError('Resume would change the locked readout/auxiliary loss weights')
            if weights.get('args',{}).get('budget_profile','original')!=args.budget_profile:
                raise ValueError('Resume would change the locked Stage C budget profile')
            if stage_c_origin(weights)!=stage_origin_step or int(state.get('stage_origin_step',stage_origin_step))!=stage_origin_step:
                raise ValueError('Resume weights belong to another Stage C origin')
            if int(weights['step'])!=int(state['step']) or int(weights['new_updates'])!=int(state['new_updates']):
                raise ValueError('Resume pointer and Stage C weights disagree')
            if 'joint' in weights:model.load_auxiliary_state(weights['joint'])
            missing, extra = control.load_state_dict(weights['control'], strict=False)
            assert not extra and all(k.startswith('base.') for k in missing)
            with torch.no_grad():
                for name, value in weights['lora'].items():
                    params[name].copy_(value)
            shard_path = ckpt_dir / f"opt_step{state['step']:06d}_rank{rank}.pt"
            resumed_optimizer = shard_path.exists()
            assert resumed_optimizer, f'Missing optimizer shard: {shard_path}'
            if resumed_optimizer:
                shard = torch.load(shard_path, map_location='cpu', weights_only=False)
                if int(shard.get('stage_origin_step',stage_origin_step))!=stage_origin_step:
                    raise ValueError('Optimizer shard belongs to another Stage C origin')
                if 'reshard' in shard:
                    names={id(p):n for n,p in control.named_parameters()}
                    actual=[names[id(p)] for g in opt_c.optim.param_groups for p in g['params']]
                    assert actual==shard['reshard']['parameter_names'], 'Optimizer parameter ordering mismatch'
                    assert shard['reshard']['target_world_size']==dist.get_world_size()
                opt_c.optim.load_state_dict(shard['c_local'])
                opt_lora.load_state_dict(shard['lora'])
                if 'aux' in shard:opt_aux.load_state_dict(shard['aux'])
                aux_updates=int(shard.get('aux_updates',0))
                wm_updates=int(shard.get('wm_updates',state['new_updates']))
                torch.set_rng_state(shard['rng_cpu'])
                torch.cuda.set_rng_state(shard['rng_cuda'])
                if 'added_rank_cuda_seed' in shard.get('reshard', {}):
                    torch.cuda.manual_seed(shard['reshard']['added_rank_cuda_seed'])
                del shard
            else:
                torch.manual_seed(args.seed + rank + state['new_updates'])
            new_updates = state['new_updates']
            with (out / 'resumes.jsonl').open('a') as f:
                f.write(json.dumps(dict(rank=rank, step=state['step'], new_updates=new_updates,
                                        optimizer_restored=resumed_optimizer, wm_updates=wm_updates,aux_updates=aux_updates,
                                        joint_parameters_restored='joint' in weights,world_size=world, global_batch=world*args.micro*args.accum, physical_gpu=physical[local], unix=time.time())) + '\n')
            del weights
            gc.collect()
        else:
            torch.manual_seed(args.seed + rank)
            if not args.gradient_check_only:log_validation(validate(source_step), source_step)

        if latest.exists():
            assert resumed_optimizer and state['step'] == source_step + new_updates
            for p, st in opt_c.optim.state.items():
                assert st['exp_avg'].shape == p.shape and st['exp_avg_sq'].shape == p.shape
                assert int(st['step']) == wm_updates
            status('optimizer_resume_verified', step=state['step'], new_updates=new_updates, world_size=world, optimizer_restored=True)

        if args.dedicated_pretrained:
            pre=torch.load(args.dedicated_pretrained,map_location='cpu',weights_only=False)
            if pre['pretrain_step']>model.pretrain_step:
                assert pre['wm_step']==state['step']
                from icl_token_checkpoint import apply_pretrained_reader
                protected=[(p, {k:(v.detach().clone() if torch.is_tensor(v) else v) for k,v in opt_aux.state[p].items()}) for p in aux_params if id(p) not in {id(q) for q in model.dedicated.parameters()} and p in opt_aux.state]
                apply_pretrained_reader(model.dedicated,opt_aux,pre)
                for p,states in protected:
                    assert all(torch.equal(v,opt_aux.state[p][k]) if torch.is_tensor(v) else v==opt_aux.state[p][k] for k,v in states.items())
                model.pretrain_step=pre['pretrain_step']
                rngpath=Path(args.dedicated_pretrained).parent/f'rng_step{model.pretrain_step:06d}_rank{rank}.pt'
                rng=torch.load(rngpath,map_location='cpu',weights_only=False)
                torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'])
                atomic_json(out/f'token_extension_restore_rank{rank}.json',dict(complete=True,source_step=state['step'],pretrain_step=model.pretrain_step,wm_updates=wm_updates,aux_updates=aux_updates,non_reader_optimizer_preserved=True))
                del protected,rng
            del pre

        if args.resume_check_only:
            assert latest.exists() and resumed_optimizer
            for p, st in opt_c.optim.state.items():
                assert st['exp_avg'].shape==p.shape and st['exp_avg_sq'].shape==p.shape
            dist.barrier()
            status('resume_verified',step=state['step'],new_updates=new_updates,world_size=dist.get_world_size(),optimizer_restored=True,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            if writer is not None:
                writer.close()
            dist.destroy_process_group()
            return

        def lr_factor(update):
            relative_update = update - args.schedule_start_update
            if relative_update < 0:
                raise ValueError('Checkpoint precedes the requested continuation schedule')
            if relative_update < args.warmup:
                return 0.1 + 0.9 * (relative_update + 1) / args.warmup
            progress = (relative_update - args.warmup) / max(1, args.steps - args.schedule_start_update - args.warmup)
            return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        def save(step):
            """Preserve model weights; replace each optimizer shard only after its new copy is complete."""
            weights_path = ckpt_dir / f'cf_step{step:06d}.pt'
            # Serialize the two arms' temporary optimizer copies on the shared disk.
            save_lock = None
            if rank == 0 and os.environ.get('IWAM_CHECKPOINT_LOCK'):
                import fcntl
                save_lock = open(os.environ['IWAM_CHECKPOINT_LOCK'], 'a')
                fcntl.flock(save_lock, fcntl.LOCK_EX)
            dist.barrier()
            ok = torch.tensor([1], device=device)
            if rank == 0:
                if free_gib(ckpt_dir) > 7 + 60:
                    payload = dict(schema='cf_joint_dedicated_v1',step=step,new_updates=new_updates,wm_updates=wm_updates,aux_updates=aux_updates,
                                   stage_origin_step=stage_origin_step,
                                   joint=model.auxiliary_state_dict(),joint_loss_weights=model.loss_weights,arm=args.arm,dedicated_pretrain_step=model.pretrain_step,
                                   args=vars(args), config=cp_config, source_checkpoint=str(source),
                                   source_sha256=receipt['sha256'], active_training_pool=pool_ref,
                                   simulation_input=(dict(path=args.sim_manifest,sha256=digest(args.sim_manifest),
                                       episodes=len(sim.rows),fraction=.5,views=['main','left_wrist','right_wrist'],
                                       action_supervision=True,dedicated_token_supervision=True) if sim else None),
                                   control={n: v.detach().cpu() for n, v in control.state_dict().items()
                                            if not n.startswith('base.')},
                                   lora={n: params[n].detach().cpu() for n in lora_names})
                    tmp = weights_path.with_name(weights_path.name + '.tmp')
                    torch.save(payload, tmp)
                    tmp.replace(weights_path)
                    del payload
                    atomic_json(weights_path.with_suffix('.json'), dict(
                        complete=True, step=step, path=str(weights_path), bytes=weights_path.stat().st_size,
                        sha256=digest(weights_path)))
                else:
                    ok[0] = 0
            dist.broadcast(ok, 0)
            if not ok.item():
                raise RuntimeError(f'Insufficient disk to save checkpoint at {step}; previous checkpoint retained')
            # Retain the last usable optimizer until its replacement is fully written.
            shard_path = ckpt_dir / f'opt_step{step:06d}_rank{rank}.pt'
            tmp = shard_path.with_name(shard_path.name + '.tmp')
            shard_ok = torch.tensor([1], device=device)
            try:
                if free_gib(ckpt_dir) <= 32 + 18:
                    raise RuntimeError('Insufficient disk for optimizer replacement')
                torch.save(dict(c_local=opt_c.optim.state_dict(), lora=opt_lora.state_dict(),aux=opt_aux.state_dict(),
                                wm_updates=wm_updates,aux_updates=aux_updates,stage_origin_step=stage_origin_step,
                                rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state()), tmp)
            except Exception as exc:
                shard_ok[0] = 0
                status('optimizer_save_failed', step=step, error=repr(exc))
            dist.all_reduce(shard_ok, op=dist.ReduceOp.MIN)
            if not shard_ok.item():
                raise RuntimeError('Optimizer checkpoint incomplete; all previous shards retained')
            tmp.replace(shard_path)
            atomic_json(shard_path.with_suffix('.json'), dict(complete=True, step=step, rank=rank, world_size=world, bytes=shard_path.stat().st_size, sha256=digest(shard_path)))
            dist.barrier()
            if rank == 0:
                previous = json.loads(latest.read_text()) if latest.exists() else None
                atomic_json(latest, dict(step=step,new_updates=new_updates,wm_updates=wm_updates,aux_updates=aux_updates,
                                        stage_origin_step=stage_origin_step,weights=str(weights_path)))
                # Model checkpoints are kept for later evaluation.
            dist.barrier()
            for old in ckpt_dir.glob(f'opt_step*_rank{rank}.pt'):
                if old != shard_path:
                    old.unlink()
                    old.with_suffix('.json').unlink(missing_ok=True)
            dist.barrier()
            if save_lock is not None:
                save_lock.close()

        prefetch = ThreadPoolExecutor(max_workers=1)

        def batch_for(update, micro):
            if sim is not None and simulation_microbatch(update, micro, args.accum):
                with LOAD_LOCK:
                    return [sim.draw(args.seed, update, rank, micro, item) for item in range(args.micro)]
            return [draw(demos, args.arm, args.seed, update, rank, micro, item, args.two_cube_fraction)
                    for item in range(args.micro)]

        probe_microbatches=2 if args.gradient_check_only and sim is not None else args.accum
        pending = {(new_updates, 0): prefetch.submit(batch_for, new_updates, 0)}
        sample_log = (out / f'samples_rank{rank}.jsonl').open('a')
        status('training', new_updates=new_updates)
        initial_updates = new_updates
        while new_updates < args.steps:
            began = time.monotonic()
            step = source_step + new_updates + 1
            for group, base_lr in ((opt_c, args.lr_c), (opt_lora, args.lr_lora)):
                for pg in group.param_groups:
                    pg['lr'] = base_lr * lr_factor(wm_updates)
            sums = defaultdict(float)
            aux_sums=defaultdict(float)
            warming=aux_updates<args.bootstrap_updates
            for group in opt_aux.param_groups:group["lr"]=args.lr_aux*min(1.,(aux_updates+1)/50)
            for micro in range(probe_microbatches):
                samples = pending.pop((new_updates, micro)).result()
                nxt = (new_updates, micro + 1) if micro + 1 < probe_microbatches else (new_updates + 1, 0)
                if nxt[0] < args.steps:
                    pending[nxt] = prefetch.submit(batch_for, *nxt)
                encoded = []
                for s in samples:
                    z = latent(s)
                    anchor = z[:, :, :7].contiguous()
                    encoded.append((z, anchor, token_only_control(anchor, z.shape), weights_for(s, z)))
                noises, velocities, times, token_times = [], [], [], []
                for z, anchor, _, _ in encoded:
                    noisy, velocity, t, _ = flow_batch(schedule, z, anchor)
                    noises.append(noisy)
                    velocities.append(velocity)
                    times.append(t)
                    token_times.append(token_timesteps(noisy, t, model.base.config.patch_size, known_frames=7))
                if args.gradient_check_only and micro == 0 and model.pretrain_step<=1000 and not cfg.get('local_rgb_enabled',False):
                    from qc_cached512_modules import CachedTokenOnly as LegacyModel
                    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                        call=(torch.cat(noises),torch.cat(token_times),text,torch.cat([e[2] for e in encoded]),[to_device(s) for s in samples])
                        old=LegacyModel.forward(model,*call,supervise=False)[0]
                        new=model(*call,supervise=False)[0]
                        error=float((old.float()-new.float()).abs().max())
                        torch.testing.assert_close(new,old,rtol=1e-4,atol=1e-5)
                        atomic_json(out/f'legacy_equivalence_rank{rank}.json',dict(complete=True,max_absolute_error=error,step=source_step+new_updates))
                        del old,new,call
                ctx = network.no_sync() if micro + 1 < probe_microbatches else contextlib.nullcontext()
                with ctx:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        pred,aux_loss,aux_logs = network(torch.cat(noises), torch.cat(token_times), text, torch.cat([e[2] for e in encoded]),
                                       [to_device(s) for s in samples], supervise=True)
                        per = [(schedule.training_weight(t).to(pred) *
                                real_future_flow_error(pred[i:i + 1], velocities[i], encoded[i][3],samples[i])).mean()
                               for i, t in enumerate(times)]
                        video_loss=torch.stack(per).mean()
                        loss=aux_loss if warming else video_loss+aux_loss
                        for name,value in aux_logs.items():aux_sums[name]+=value
                        aux_sums["video_loss"]+=float(video_loss.detach())
                        aux_sums["total_loss"]+=float(loss.detach())
                    (loss / probe_microbatches).backward()
                for s, value in zip(samples, per):
                    kind = 'simulation' if s['_info'].get('domain') == 'simulation' else ('two_cube' if s['_info']['two_cube'] else 'general')
                    sums[kind] += float(value.detach())
                    sums[kind + '_n'] += 1
                    sample_log.write(json.dumps(dict(s['_info'], loss=float(value.detach()))) + '\n')
                del pred, per, loss, encoded, noises, velocities
            grad_norm = torch.nn.utils.clip_grad_norm_(c_params + lora_params, cfg['max_grad_norm'])
            aux_grad_norm=torch.nn.utils.clip_grad_norm_(aux_params,cfg['max_grad_norm'])
            if not torch.isfinite(grad_norm) or not torch.isfinite(aux_grad_norm):raise RuntimeError('Nonfinite gradients; no optimizer update performed')
            gradient_groups={'dedicated':model.dedicated,'bridges':model.bridges,'action_decoder':model.action_decoder}
            gradient_evidence={k:sum(float(p.grad.detach().float().norm()) for p in m.parameters() if p.grad is not None) for k,m in gradient_groups.items()}
            gradient_evidence['old_control']=sum(float(p.grad.detach().float().norm()) for p in c_params if p.grad is not None)
            gradient_evidence['old_lora']=sum(float(p.grad.detach().float().norm()) for p in lora_params if p.grad is not None)
            if args.gradient_check_only:
                if model.pretrain_step>1000:
                    atomic_json(out/f'legacy_equivalence_rank{rank}.json',dict(complete=True,step=source_step+new_updates,mode='trained_residual_preserved_not_zero_initialization',pretrain_step=model.pretrain_step))
                assert all(v>0 for v in gradient_evidence.values()),gradient_evidence
                assert aux_sums['count/action_flow']>0
                if args.no_readout_supervision:
                    assert all(aux_sums['count/'+name]==0 for name in ('object_region','local_feature','gripper_state','relative_position','relative_change'))
                else:assert aux_sums['count/object_region']>0 and aux_sums['count/gripper_state']>0
                atomic_json(out/f'joint_gradients_rank{rank}.json',dict(complete=True,step=source_step+new_updates,optimizer_updates=0,gradients=gradient_evidence,logs=dict(aux_sums),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
                dist.barrier();status('joint_gradient_check_passed',step=source_step+new_updates);dist.destroy_process_group();return
            if not warming:
                opt_c.step();opt_lora.step();wm_updates+=1
            opt_aux.step();aux_updates+=1
            opt_aux.zero_grad(set_to_none=True)
            opt_c.zero_grad(set_to_none=True)
            opt_lora.zero_grad(set_to_none=True)
            new_updates += 1
            sample_log.flush()
            stats = torch.tensor([sums['two_cube'], sums['two_cube_n'], sums['general'], sums['general_n'],
                                  sums['simulation'], sums['simulation_n']], device=device)
            dist.all_reduce(stats)
            names=sorted(aux_sums);aux_vector=torch.tensor([aux_sums[k] for k in names],device=device)
            dist.all_reduce(aux_vector)
            auxiliary_stats={k:float(v/(world*args.accum)) if not k.startswith("count/") else float(v) for k,v in zip(names,aux_vector)}
            seconds = time.monotonic() - began
            if rank == 0:
                scalars = dict(loss_two_cube=(stats[0] / stats[1].clamp(min=1)).item(),
                               loss_general=(stats[2] / stats[3].clamp(min=1)).item(),
                               loss_simulation=(stats[4] / stats[5].clamp(min=1)).item(),
                               simulation_samples=stats[5].item(),
                               global_batch=world*args.micro*args.accum,
                               loss=((stats[0] + stats[2] + stats[4]) / (stats[1] + stats[3] + stats[5])).item(),
                               grad_norm=float(grad_norm), lr_c=opt_c.param_groups[0]['lr'], seconds=seconds)
                scalars['video_loss']=auxiliary_stats.pop('video_loss')
                scalars['loss']=auxiliary_stats.pop('total_loss')
                scalars.update(auxiliary_stats,wm_updates=wm_updates,aux_updates=aux_updates,bootstrap=float(warming),aux_grad_norm=float(aux_grad_norm),lr_aux=opt_aux.param_groups[0]['lr'])
                scalars.update({'gradient/'+k:v for k,v in gradient_evidence.items()})
                for k, v in scalars.items():
                    writer.add_scalar('train/' + k, v, step)
                with (out / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=step, new_updates=new_updates, **scalars)) + '\n')
                writer.flush()
            status('training', step=step, new_updates=new_updates, seconds=seconds)
            # A coordinated request is honored only after a complete optimizer update.
            request = torch.tensor([int(rank == 0 and (out / 'SAVE_AND_STOP').exists())], device=device)
            dist.broadcast(request, 0)
            if request.item():
                status('saving_requested', step=step)
                save(step)
                if writer is not None:
                    writer.flush()
                dist.barrier()
                status('saved_and_stopped', step=step, new_updates=new_updates)
                dist.destroy_process_group()
                return
            if new_updates % args.val_interval == 0 or new_updates == args.steps:
                log_validation(validate(step), step)
            if new_updates % args.ckpt_interval == 0 or new_updates == args.steps or aux_updates==args.bootstrap_updates:
                status('saving', step=step)
                save(step)
        status('complete', step=source_step + new_updates, new_updates=new_updates)
        dist.barrier()
        dist.destroy_process_group()
    except BaseException as exc:
        status('failed', error=repr(exc), traceback=traceback.format_exc())
        raise


def summarise_validation(rows, labels, step, seconds,full_cohort=False):
    """Per-robot-normalised 2x2 cells (colour match x side match) plus the paired reference."""
    by_robot = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_robot[r['robot']][r['demo']].append(r['loss'])
    cells, colour_effects, side_effects, paired_gaps = defaultdict(list), [], [], []
    for robot, demo_losses in by_robot.items():
        if robot not in labels:continue
        rl = labels[robot]
        mean = {d: float(np.mean(v)) for d, v in demo_losses.items()}
        others = {d: v for d, v in mean.items() if d != robot and d in labels}
        if not others:
            continue
        centre = float(np.mean(list(others.values())))
        local = defaultdict(list)
        for d, v in others.items():
            dl = labels[d]
            key = (dl['colour'] == rl['colour'], dl['demo_side'] == rl['robot_side'])
            local[key].append((v - centre) / centre)
            cells[key].append((v - centre) / centre)
        ce = [np.mean(local[(False, s)]) - np.mean(local[(True, s)]) for s in (True, False)
              if local[(False, s)] and local[(True, s)]]
        se = [np.mean(local[(c, False)]) - np.mean(local[(c, True)]) for c in (True, False)
              if local[(c, False)] and local[(c, True)]]
        if ce:
            colour_effects.append(float(np.mean(ce)))
        if se:
            side_effects.append(float(np.mean(se)))
        if robot in mean:
            paired_gaps.append((mean[robot] - centre) / centre)
    name = {(True, True): 'same_colour_same_side', (True, False): 'same_colour_other_side',
            (False, True): 'other_colour_same_side', (False, False): 'other_colour_other_side'}
    scalars = {f'rel_loss_{name[k]}': float(np.mean(v)) for k, v in cells.items()}
    paired=[row['loss'] for row in rows if row['robot']==row['demo']]
    raw_mean=float(np.mean([r['loss'] for r in rows]))
    paired_mean=float(np.mean(paired)) if paired else float('nan')
    scalars.update(colour_effect=float(np.mean(colour_effects)) if colour_effects else float('nan'),
                   side_effect=float(np.mean(side_effects)) if side_effects else float('nan'),
                   paired_gap=float(np.mean(paired_gaps)) if paired_gaps else float('nan'),
                   mean_loss=paired_mean if full_cohort else raw_mean,
                   paired_video_loss=paired_mean,diagnostic_all_conditions_mean_loss=raw_mean,
                   paired_video_episodes=len({row['robot'] for row in rows if row['robot']==row['demo']}))
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan')
    return dict(step=step, seconds=round(seconds, 1), robots=len(by_robot), pairs=len(rows), scalars=scalars,
                colour_effect_se=se(colour_effects), side_effect_se=se(side_effects),
                colour_effect_robots=len(colour_effects), side_effect_robots=len(side_effects),
                colour_effect_positive=int(sum(v > 0 for v in colour_effects)),
                side_effect_positive=int(sum(v > 0 for v in side_effects)), rows=rows)


if __name__ == '__main__':
    main()
