"""Consistent CPU snapshots; no distributed collective runs in a writer thread.

Each ZeRO rank writes its own frozen Adam state. Rank zero reconstructs the
ordinary full optimizer dictionary in the background, preserving the existing
checkpoint/resume format. Only snapshot copies and a small rendezvous block
training. ``latest.pt`` changes after the full file is flushed and hashed.
"""
import copy
import errno
import gc
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


def frozen_cpu_copy(value):
    """Copy mutable storage, including tensors already on the CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        result = type(value)((k, frozen_cpu_copy(v)) for k, v in value.items())
        if hasattr(value, '_metadata'):
            result._metadata = copy.deepcopy(value._metadata)
        return result
    if isinstance(value, list):
        return [frozen_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        values = [frozen_cpu_copy(v) for v in value]
        return type(value)(*values) if hasattr(value, '_fields') else tuple(values)
    return copy.deepcopy(value)


def zero_optimizer_snapshot(optimizer, rank):
    """Capture local optimizer tensors and their native global parameter IDs."""
    local = optimizer.optim.state_dict()
    partition = optimizer._partition_parameters()[rank]
    assert len(local['param_groups']) == len(partition)
    mapping = {}
    for local_group, owned_group in zip(local['param_groups'], partition):
        assert len(local_group['params']) == len(owned_group['params'])
        for local_id, parameter in zip(local_group['params'], owned_group['params']):
            assert local_id not in mapping
            mapping[local_id] = optimizer._param_to_index[parameter]
    assert set(local['state']) <= set(mapping)
    # Optimizer.state_dict skips ZeRO's all-rank consolidation requirement.
    groups = torch.optim.Optimizer.state_dict(optimizer)['param_groups']
    return dict(optimizer=frozen_cpu_copy(local), local_to_global=mapping,
                global_param_groups=frozen_cpu_copy(groups))


def merge_zero_optimizer(shards, global_param_groups):
    """Equivalent to ZeRO.state_dict after consolidation, using CPU shards."""
    parameter_ids = [i for group in global_param_groups for i in group['params']]
    assert len(parameter_ids) == len(set(parameter_ids))
    seen = set()
    state = {}
    for shard in shards:
        assert shard['global_param_groups'] == global_param_groups
        local = shard['optimizer']
        mapping = shard['local_to_global']
        assert set(local['state']) <= set(mapping)
        assert [i for group in local['param_groups'] for i in group['params']] == list(mapping)
        for local_id, global_id in mapping.items():
            assert global_id not in seen
            seen.add(global_id)
            if local_id in local['state']:
                state[global_id] = local['state'][local_id]
    assert seen == set(parameter_ids), 'Optimizer shards do not cover the full model'
    return dict(state=dict(sorted(state.items())), param_groups=global_param_groups)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def fsync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fsync_directory(path.parent)


def save_tensor_file(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, temp)
    with temp.open('rb') as stream:
        os.fsync(stream.fileno())
    temp.replace(path)
    fsync_directory(path.parent)


class AsyncFullCheckpointWriter:
    """One outstanding snapshot per rank, bounded memory, failure propagation."""
    def __init__(self, run, rank, world, session, wait_timeout=1800):
        self.run = Path(run).resolve()
        assert self.run.is_dir()
        assert Path(session).name == session and session not in ('.', '..')
        self.rank, self.world = rank, world
        self.staging_root = self.run / '.async_checkpoint_snapshots' / session
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.wait_timeout = wait_timeout
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-CPU')
        self.future = None
        self.last_result = None

    def check(self):
        if self.future is not None and self.future.done():
            self.last_result = self.future.result()  # Surface exceptions on the training thread.
            self.future = None
        return self.last_result

    def drain(self):
        if self.future is not None:
            self.last_result = self.future.result()
            self.future = None
        return self.last_result

    def close(self):
        self.drain()
        self.executor.shutdown(wait=True)

    def submit(self, shard, payload=None, receipt_fields=None, timings=None):
        self.check()
        assert self.future is None, 'Drain the previous checkpoint before taking another snapshot'
        assert shard['rank'] == self.rank and shard['world_size'] == self.world
        assert payload is None or self.rank == 0
        assert self.rank != 0 or payload is not None
        job = self.staging_root / f"step{shard['step']:06d}"
        job.mkdir(exist_ok=True)
        assert not (job / f'rank{self.rank}.pt').exists()
        assert not (job / f'rank{self.rank}.ready.json').exists()
        self.future = self.executor.submit(self._write, job, shard, payload,
                                           receipt_fields or {}, timings or {})

    def _phase(self, phase, step, **details):
        if self.rank == 0:
            atomic_json(self.run / 'checkpoint_status.json', dict(
                phase=phase, step=step, pid=os.getpid(), background=True,
                updated_unix=time.time(), **details))

    def _current_training_step(self):
        try:
            return json.loads((self.run / 'status.json').read_text())['step']
        except (OSError, ValueError, KeyError):
            return None

    def _write(self, job, shard, payload, receipt_fields, timings):
        step = shard['step']
        try:
            return self._write_impl(job, shard, payload, receipt_fields, timings)
        except Exception as error:
            value = dict(rank=self.rank, step=step, error_type=type(error).__name__,
                         error=str(error), updated_unix=time.time())
            atomic_json(job / f'rank{self.rank}.error.json', value)
            self._phase('failed', step, **{k: v for k, v in value.items() if k not in ('step', 'updated_unix')})
            raise

    def _write_impl(self, job, shard, payload, receipt_fields, timings):
        began = time.monotonic()
        starting_step = self._current_training_step()
        self._phase('writing_optimizer_shards', shard['step'], **timings)
        own_file = job / f'rank{self.rank}.pt'
        save_tensor_file(own_file, shard)
        atomic_json(job / f'rank{self.rank}.ready.json', dict(
            rank=self.rank, step=shard['step'], world_size=self.world,
            bytes=own_file.stat().st_size, shard_write_seconds=time.monotonic() - began))
        # Drop this thread's local snapshot once it is on disk. No GPU is used.
        step = shard['step']
        del shard
        if self.rank != 0:
            return dict(rank=self.rank, step=step, shard_saved=True)

        deadline = time.monotonic() + self.wait_timeout
        while not all((job / f'rank{i}.ready.json').exists() for i in range(self.world)):
            errors = list(job.glob('rank*.error.json'))
            if errors:
                raise RuntimeError('Checkpoint shard writer failed: ' + errors[0].read_text())
            if time.monotonic() > deadline:
                raise TimeoutError('CPU checkpoint shards did not finish before deadline')
            time.sleep(.2)
        self._phase('merging_optimizer_on_CPU', step, **timings)
        merge_started = time.monotonic()
        shards = []
        for i in range(self.world):
            file = job / f'rank{i}.pt'
            receipt = json.loads((job / f'rank{i}.ready.json').read_text())
            assert receipt['rank'] == i and receipt['step'] == step and receipt['world_size'] == self.world
            assert file.stat().st_size == receipt['bytes']
            value = torch.load(file, map_location='cpu', weights_only=False, mmap=True)
            assert (value['rank'], value['world_size'], value['step']) == (i, self.world, step)
            assert value['new_updates'] == payload['new_updates']
            shards.append(value)
        if shards[0]['sharded_optimizer']:
            assert all(s['sharded_optimizer'] for s in shards)
            payload['optimizer'] = merge_zero_optimizer(shards, shards[0]['global_param_groups'])
        else:
            assert not any(s['sharded_optimizer'] for s in shards)
        payload['ranks'] = [dict(rng=s['rng']) for s in shards]
        merge_seconds = time.monotonic() - merge_started
        self._phase('writing_complete_checkpoint', step, **timings)
        file = self.run / f'qc_step{step:06d}.pt'
        assert not file.exists() and not file.with_suffix('.json').exists(), 'Never overwrite a complete checkpoint'
        temporary = job / 'complete.pt'
        save_tensor_file(temporary, payload)
        self._phase('hashing_complete_checkpoint', step, **timings)
        digest = digest_file(temporary)
        size = temporary.stat().st_size
        assert size > 0
        temporary.replace(file)
        fsync_directory(self.run)
        completed_step = self._current_training_step()
        receipt = dict(receipt_fields, path=str(file), step=step, new_updates=payload['new_updates'],
                       bytes=size, sha256=digest, complete=True, asynchronous=True,
                       optimizer_consolidation_seconds=0., background_optimizer_merge_seconds=merge_seconds,
                       background_seconds=time.monotonic() - began,
                       checkpoint_seconds=time.monotonic() - began + timings.get('blocking_snapshot_seconds', 0.),
                       training_step_when_background_started=starting_step,
                       training_step_when_background_completed=completed_step, **timings)
        # The receipt is durable first; a single atomic link replacement commits
        # the new latest. Interrupted publication leaves the old latest usable.
        atomic_json(file.with_suffix('.json'), receipt)
        link = job / 'latest.link'
        os.link(file, link)
        link.replace(self.run / 'latest.pt')
        fsync_directory(self.run)
        self._phase('complete', step, sha256=digest, **timings)
        # Release the final mmap-backed shard too. On NFS an unlinked open
        # mapping leaves a temporary .nfs file until the final reference closes.
        del payload, shards, value
        gc.collect()
        # Only our transient shard files are removed; full checkpoints/data stay.
        assert job.resolve().parent == self.staging_root.resolve()
        for i in range(self.world):
            (job / f'rank{i}.pt').unlink()
            (job / f'rank{i}.ready.json').unlink()
        try:
            job.rmdir()
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            # Publication is already durable and verified. A transient NFS
            # cleanup delay must not abort training or invalidate this save.
            atomic_json(self.run / 'checkpoint_cleanup_pending.json', dict(
                step=step, directory=str(job), reason=str(error),
                checkpoint_complete=True, updated_unix=time.time()))
        return receipt
